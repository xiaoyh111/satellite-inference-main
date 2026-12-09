"""Prepare the private OpenSN build and lab container mounts on the Docker host."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
APP = ROOT / "satlab"
BASE = ROOT / "runtime/opensn"
GO_HOOK = '''
        if instance.Type == "satellite" {
            var spec struct {
                Binds          []string
                GPUs           map[string]string
                WSL            bool
                CPUQuota       map[string]int64
                MemoryByte     map[string]int64
                Cpuset         map[string]string
                CpusetOverride map[string]bool
            }
            buf, err := os.ReadFile("config/satellite.json")
            if err != nil { return err }
            if err = json.Unmarshal(buf, &spec); err != nil { return err }
            name, ok := instance.Extra["sat"]
            if !ok { return fmt.Errorf("missing satellite label") }
            gpu, ok := spec.GPUs[name]
            if !ok { return fmt.Errorf("no GPU for %s", name) }
            hostConfig.Binds = append(hostConfig.Binds, spec.Binds...)
            if quota, ok := spec.CPUQuota[name]; ok && quota > 0 {
                hostConfig.Resources.CPUQuota = quota
            }
            if mem, ok := spec.MemoryByte[name]; ok && mem > 0 {
                hostConfig.Resources.Memory = mem
            }
            if spec.CpusetOverride[name] {
                hostConfig.Resources.CpusetCpus = spec.Cpuset[name]
            }
            if gpu != "" {
                if spec.WSL {
                    hostConfig.Devices = append(hostConfig.Devices, container.DeviceMapping{PathOnHost:"/dev/dxg",PathInContainer:"/dev/dxg",CgroupPermissions:"rwm"})
                } else {
                    hostConfig.DeviceRequests = []container.DeviceRequest{{Driver:"nvidia",DeviceIDs:[]string{gpu},Capabilities:[][]string{{"gpu"}}}}
                }
            }
        }
'''

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("OpenSN source mismatch at " + old)
    return text.replace(old, new)

def configure(cfg, state):
    runtime = BASE / "daemon"
    cfgdir = runtime / "config"
    cfgdir.mkdir(parents=True, exist_ok=True)
    model = Path(cfg["model_path"]).resolve()
    model_bind = (f"{model.parent.parent}:/checkpoint:ro" if cfg["container_model_path"].startswith("/checkpoint/")
                  else f"{model}:/model:ro")
    binds = [f"{APP}:/app/satlab:ro", f"{state}:/state", model_bind]
    devices = cfg["gpus"]
    if len(devices) != cfg["satellites"]:
        raise ValueError("One GPU selector per satellite required")
    wsl = cfg["reuse_wsl_runtime"]
    if wsl:
        venv = Path(cfg["venv"]).resolve()
        interpreter = (venv / "bin/python").resolve().parents[1]
        for path in [venv, interpreter, Path("/usr/bin"), Path("/usr/sbin"), Path("/usr/lib"), Path("/usr/lib64"), Path("/usr/libexec"), Path("/usr/include"), Path("/usr/share/zoneinfo")]:
            binds.append(f"{path}:{path}:ro")
        python_link = venv / "bin/python"
        if python_link.is_symlink() and python_link.readlink().is_absolute():
            alias = python_link.readlink().parents[1]
            if alias != interpreter:
                binds.append(f"{interpreter}:{alias}:ro")
        binds.append("/etc/ld.so.cache:/etc/ld.so.cache:ro")
        # The base supplies only the filesystem layout; the matching WSL ABI is mounted read-only.
        if subprocess.run(["docker","image","inspect",cfg["image"]],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode:
            with tarfile.open(BASE / "rootfs.tar", "w") as tar:
                for name in ["bin","sbin","lib","lib64","etc/passwd","etc/group","etc/nsswitch.conf"]:
                    tar.add("/"+name, arcname=name, recursive=False)
                for name in ["tmp","usr","etc","run","var","root","dev","proc","sys","opt","home"]:
                    item = tarfile.TarInfo(name); item.type = tarfile.DIRTYPE
                    item.mode = 0o1777 if name == "tmp" else 0o755
                    tar.addfile(item)
            subprocess.run(["docker","import","--change",'CMD ["/bin/sleep","infinity"]', str(BASE / "rootfs.tar"), cfg["image"]],check=True)
    if cfg["gpu_mode"] == "mps":
        pipe = Path(os.environ["CUDA_MPS_PIPE_DIRECTORY"])
        if not pipe.is_dir():
            raise ValueError("MPS pipe directory missing")
        binds.append(f"{pipe}:/mps")
    sat_spec = dict(Binds=binds, GPUs={f"S{i}":g for i,g in enumerate(devices,1)}, WSL=wsl)
    satellite_limits = cfg.get("satellite_limits")
    if satellite_limits:
        from satlab.resources.limits import allocate_cpusets
        cpusets = allocate_cpusets(satellite_limits, os.cpu_count() or 1)
        sat_spec["CPUQuota"] = {f"S{i}": satellite_limits[str(i)]["cpu_quota_us"] for i in range(1, cfg["satellites"]+1)}
        sat_spec["MemoryByte"] = {f"S{i}": satellite_limits[str(i)]["memory_byte_int"] for i in range(1, cfg["satellites"]+1)}
        sat_spec["Cpuset"] = {name: val for name, (val, _) in cpusets.items()}
        sat_spec["CpusetOverride"] = {name: flag for name, (_, flag) in cpusets.items()}
    (cfgdir/"satellite.json").write_text(json.dumps(sat_spec))
    daemonfile = cfgdir/"config.json"
    daemon = json.loads(daemonfile.read_text())
    daemon["app"]["instance_capacity"] = cfg["satellites"]
    daemonfile.write_text(json.dumps(daemon))


def build(src):
    cfgdir = BASE / "daemon" / "config"
    cfgdir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src/"config/config.json").read_text())
    cfg["app"].update(listen_port=18080, is_servant=False, enable_monitor=False, enable_code_server=False, parallel_num=4)
    cfg["dependency"].update(etcd_addr="127.0.0.1", etcd_port=12379)
    (cfgdir/"config.json").write_text(json.dumps(cfg))
    rel = "pkg/module/instance_module.go"
    code = (src/rel).read_text()
    code = replace_once(code, '"encoding/json"', '"encoding/json"\n "os"')
    code = replace_once(code, "_, err := utils.DockerClient.ContainerCreate(", GO_HOOK+"\n _, err := utils.DockerClient.ContainerCreate(")
    hooks = BASE/"instance.go"
    hooks.write_text(code)
    listen = "pkg/module/master_node_module.go"
    listener = BASE/"listener.go"
    listener.write_text(replace_once((src/listen).read_text(), 'fmt.Sprintf("0.0.0.0:%d", config.GlobalConfig.App.ListenPort)', 'fmt.Sprintf("127.0.0.1:%d", config.GlobalConfig.App.ListenPort)'))
    (BASE/"overlay.json").write_text(json.dumps({"Replace":{str(src/rel):str(hooks), str(src/listen):str(listener)}}))

if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
