"""Launch model processes inside the instances provisioned by OpenSN."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from satlab.config import ROOT, OPENSN
from satlab.resources.limits import check_host_capacity
from satlab.simulation.opensn_controller import run, wait, sdk_class
from satlab.observability.metrics import record_responses
from deploy.opensn.instance_spec import configure


def validate_host(cfg):
    sdk_class()
    if not (OPENSN/"bin/NodeDaemon").is_file() or not (OPENSN/"daemon/config/config.json").is_file():
        raise ValueError("Build the OpenSN host once as described in README.md")
    if cfg["reuse_wsl_runtime"]:
        if not Path("/dev/dxg").exists() or not (Path(cfg["venv"])/"bin/python").is_file() or not Path(cfg["python"]).is_file():
            raise ValueError("WSL GPU device or configured Python environment is missing")
    else:
        subprocess.run(["docker","image","inspect",cfg["image"]],stdout=subprocess.DEVNULL,check=True)
    if cfg["gpu_mode"]=="mps" and not Path(os.environ.get("CUDA_MPS_PIPE_DIRECTORY","/nonexistent")).is_dir():
        raise ValueError("Provide the pipe directory of the running MPS service")
    if cfg.get("satellite_limits"):
        check_host_capacity(cfg["satellite_limits"], cfg.get("resource_policy", "warn"))

def worker_pattern(n):
    return rf"python([0-9.]*)? -u (-m satlab[.]inference[.](worker|proxy_worker)|/app/worker[.]py) {n}$"


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start_gpu_proxy(cfg, state):
    pid_file = state / "gpu-proxy.pid"
    sock_file = state / "gpu-proxy.sock"
    ready_file = state / "gpu-proxy.ready"
    if pid_file.is_file() and sock_file.is_socket() and ready_file.is_file():
        pid_text = pid_file.read_text().strip()
        if pid_text.isdigit() and _pid_alive(int(pid_text)):
            return int(pid_text)
    sock_file.unlink(missing_ok=True)
    ready_file.unlink(missing_ok=True)
    pid_file.unlink(missing_ok=True)
    log_path = state / "logs" / "gpu-proxy.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(
        PYTHONPATH=str(ROOT),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        CUDA_MODULE_LOADING="LAZY",
        CUDA_VISIBLE_DEVICES=str(cfg.get("proxy_gpu", "0")),
        PYTORCH_ALLOC_CONF="expandable_segments:False",
    )
    if cfg.get("reuse_wsl_runtime"):
        env["LD_LIBRARY_PATH"] = "/usr/lib/wsl/lib" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    if cfg.get("worker_env"):
        env.update(cfg["worker_env"])
    log_fp = log_path.open("ab")
    proc = subprocess.Popen(
        [cfg["python"], "-u", "-m", "satlab.inference.gpu_proxy_server", str(state)],
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    log_fp.close()

    def proxy_ready():
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-2200:] if log_path.exists() else ""
            raise RuntimeError(f"gpu_proxy_server exited ({proc.returncode}): {tail}")
        return ready_file.is_file() and sock_file.is_socket()

    wait(proxy_ready, f"Host shared GPU proxy loading; inspect {log_path}", 300)
    return proc.pid


def stop_gpu_proxy(state):
    pid_file = state / "gpu-proxy.pid"
    if pid_file.is_file():
        raw = pid_file.read_text().strip()
        if raw.isdigit():
            pid = int(raw)
            if _pid_alive(pid):
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline and _pid_alive(pid):
                    time.sleep(0.1)
                if _pid_alive(pid):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
        pid_file.unlink(missing_ok=True)
    (state / "gpu-proxy.sock").unlink(missing_ok=True)


def start_workers(controller):
    CFG, STATE, NODES = controller.cfg, controller.state, controller.nodes
    roles = CFG.get("roles", {})
    exec_mode = CFG.get("execution_mode", "container_gpu")
    active_nodes = [n for n in NODES if roles.get(str(n), "pipeline") != "relay"]
    subprocess.run(["bash",str(ROOT/"deploy/opensn/service.sh")],check=True)
    if exec_mode == "shared_gpu_proxy":
        start_gpu_proxy(CFG, STATE)
    if controller.has_instances() and (STATE/"submit.sock").is_socket():
        existing,_ = controller.inventory()
        if all(run("docker","exec",existing[n],"pgrep","-f",worker_pattern(n),check=False)
               and run("docker","exec",existing[n],"cat","/tmp/satellite.ready",check=False) for n in active_nodes):
            print(json.dumps(existing))
            return
    names = controller.initial()

    proxy_python = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else CFG["python"]

    def _launch_one(n):
        name = names[n]
        live = run("docker","exec",name,"pgrep","-f",worker_pattern(n),check=False)
        if live:
            return
        (STATE / "logs" / f"S{n}.ready").unlink(missing_ok=True)
        threads = str(CFG.get("satellite_limits", {}).get(str(n), {}).get("cpu_threads", 1))
        if exec_mode == "shared_gpu_proxy":
            env = dict(PYTHONPATH="/app", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                       SATLAB_CPU_THREADS=threads, HOME="/tmp")
            module = "satlab.inference.proxy_worker"
            py_bin = proxy_python
        else:
            env = dict(PYTHONPATH="/app", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
                       OPENBLAS_NUM_THREADS=threads, SATLAB_CPU_THREADS=threads, HF_HUB_OFFLINE="1", HF_HOME="/tmp/hf", HOME="/tmp", CUDA_MODULE_LOADING="LAZY",
                       TOKENIZERS_PARALLELISM="false", TRITON_CACHE_DIR="/state/triton-cache", PYTORCH_ALLOC_CONF="expandable_segments:False")
            if CFG.get("worker_env"):
                env.update(CFG["worker_env"])
            if CFG["reuse_wsl_runtime"]:
                env.update(CUDA_VISIBLE_DEVICES=CFG["gpus"][n-1], LD_LIBRARY_PATH="/usr/lib/wsl/lib")
            if CFG["gpu_mode"]=="mps":
                env.update(CUDA_MPS_PIPE_DIRECTORY="/mps", CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=str(CFG.get("mps_percent",100)))
            module = "satlab.inference.worker"
            py_bin = CFG["python"]
        args = ["docker","exec","-d"]
        for k,v in env.items(): args.extend(["-e",k+"="+v])
        args.extend([name,"sh","-c",f'rm -f /tmp/satellite.ready; exec "$1" -u -m {module} "$2" >>"/state/logs/S$2.log" 2>&1',"worker",py_bin,str(n)])
        run(*args)

    if len(active_nodes) <= 4:
        for n in active_nodes:
            _launch_one(n)
    else:
        with ThreadPoolExecutor(max_workers=min(12, len(active_nodes))) as pool:
            list(pool.map(_launch_one, active_nodes))

    if exec_mode == "shared_gpu_proxy":
        def ready():
            missing = [n for n in active_nodes if not (STATE / "logs" / f"S{n}.ready").is_file()]
            if not missing and (STATE / "submit.sock").is_socket():
                return True
            for n in missing[:8]:
                p = STATE / "logs" / f"S{n}.log"
                if p.exists() and p.stat().st_size > 0 and not run("docker","exec",names[n],"pgrep","-f",worker_pattern(n),check=False):
                    raise RuntimeError(f"S{n} exited: "+p.read_text(errors="replace")[-2200:])
            return False
    else:
        def ready():
            for n in active_nodes:
                p = STATE/"logs"/f"S{n}.log"
                # Defer reporting to the caller until the live worker exits.
                if p.exists() and not run("docker","exec",names[n],"pgrep","-f",worker_pattern(n),check=False):
                    raise RuntimeError(f"S{n} exited: "+p.read_text(errors="replace")[-2200:])
            return (STATE/"submit.sock").is_socket() and all(run("docker","exec",names[n],"cat","/tmp/satellite.ready",check=False) for n in active_nodes)
    wait(ready,f"Workers loading or connecting; inspect {STATE}/logs/S*.log",600)
    print(json.dumps(names))

def submit(state, prompts, tokens, timeout_s=480, meta=None):
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(timeout_s)
        client.connect(str(state/"submit.sock"))
        body = dict(prompts=prompts, max_new_tokens=tokens)
        if meta is not None:
            body["meta"] = meta
        client.sendall((json.dumps(body)+"\n").encode())
        with client.makefile("rb") as stream:
            line = stream.readline()
            if not line:
                raise RuntimeError("S1 closed the stream before returning a response; see the worker logs")
            response = json.loads(line)
    if "error" in response: raise RuntimeError(response["error"])
    response["run"] = state.name
    record_responses(state, response["results"])
    return response


def status(controller):
    CFG, STATE, NODES = controller.cfg, controller.state, controller.nodes
    roles = CFG.get("roles", {})
    names, links = controller.inventory()
    result=dict(run=STATE.name, satellites=len(NODES), layers=CFG["layers"],
                stage_order=CFG.get("stage_order",NODES), roles=roles,
                moe=CFG.get("moe"), nodes={},links={})

    def _inspect_node(item):
        n, name = item
        role = roles.get(str(n), "pipeline")
        host_cfg = json.loads(run("docker","inspect","-f","{{json .HostConfig}}",name))
        worker_proc = None if role == "relay" else run("docker","exec",name,"pgrep","-af",worker_pattern(n),check=False)
        return n, dict(
            container=name,
            role=role,
            pid=run("docker","inspect","-f","{{.State.Pid}}",name),
            worker=worker_proc,
            resources=dict(cpu_quota=host_cfg.get("CpuQuota"),cpu_period=host_cfg.get("CpuPeriod"),
                           memory=host_cfg.get("Memory"),cpuset_cpus=host_cfg.get("CpusetCpus")),
        )

    with ThreadPoolExecutor(max_workers=min(12, max(1, len(names)))) as pool:
        for n, info in pool.map(_inspect_node, list(names.items())):
            result["nodes"][n] = info
    for edge,row in links.items():
        result["links"][str(edge)]=[run("tc","-s","qdisc","show","dev",row["link_id"]+s) for s in ["-0","-1"]]
    return result
