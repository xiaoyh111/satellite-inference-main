"""Coordinate a single active experiment on a host."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import threading
import time
import uuid
import yaml

from satlab.config import RUNTIME, RUNS, ACTIVE, active_state
from satlab.observability.events import append_event, collect
from satlab.planning.plan import deployment_plan
from satlab.resources.placement import resource_map
from satlab.simulation.trace import encode, snapshots
from satlab.simulation.opensn_controller import OpenSNController
from satlab.simulation.replay import replay, link_state
from . import deployment


@contextmanager
def locked(path, exclusive=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze(cfg, directory):
    plan = deployment_plan(cfg)
    opt = cfg.get("partition", {})
    if "profiles_file" in opt:
        profile = Path(opt["profiles_file"])
        raw = profile.read_bytes()
        profile_digest = hashlib.sha256(raw).hexdigest()
        if plan.get("profile_sha256", profile_digest) != profile_digest:
            raise ValueError("Node profiles changed after planning")
        (directory/"node-profiles.yaml").write_bytes(raw)
    if cfg.get("requests_file"):
        shutil.copyfile(cfg["requests_file"], directory/"workload.jsonl")
    act_prof = (cfg.get("moe") or {}).get("activation_profile")
    if act_prof:
        act_path = Path(act_prof)
        act_raw = act_path.read_bytes()
        act_digest = hashlib.sha256(act_raw).hexdigest()
        if plan.get("activation_profile_sha256", act_digest) != act_digest:
            raise ValueError("Activation profile changed after planning")
        (directory/"activation-profile.json").write_bytes(act_raw)
    trace = directory/"topology-trace.jsonl"
    with trace.open("w") as stream:
        for row in snapshots(cfg, opt.get("window_s", cfg["trace_window_s"]),
                              opt.get("step_s", cfg["trace_step_s"])):
            stream.write(encode(row))
    checksum = digest(trace)
    if plan.get("trace_sha256", checksum) != checksum:
        raise ValueError("Topology changed after partition planning")
    write_json(directory/"partition-plan.json", plan)
    write_json(directory/"resource-map.json", resource_map(cfg))
    write_json(directory/"scenario.json", cfg)
    (directory/"resolved-config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    write_json(directory/"input-hashes.json", {p.name: digest(p) for p in directory.iterdir() if p.is_file()})
    (directory/"logs").mkdir()


@contextmanager
def controller_for(state):
    ctrl = OpenSNController(json.loads((state/"scenario.json").read_text()), state)
    try:
        yield ctrl
    finally:
        ctrl.close()


def provision(cfg, fresh=False):
    deployment.validate_host(cfg)
    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
        inputs = Path(tmp)
        freeze(cfg, inputs)
        if fresh:
            workload_rows(inputs/'workload.jsonl', cfg['max_new_tokens'])
        if ACTIVE.exists():
            previous = active_state()
            with controller_for(previous) as previous_controller:
                manifest = previous/"input-hashes.json"
                if (not fresh and manifest.is_file() and manifest.read_bytes() == (inputs/"input-hashes.json").read_bytes()
                        and (previous/"online").exists()):
                    deployment.start_workers(previous_controller)
                    return previous
                deployment.stop_gpu_proxy(previous)
                previous_controller.stop_deployment()
            ACTIVE.unlink()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        state = RUNS / f"{stamp}-{cfg['satellites']}s-{uuid.uuid4().hex[:8]}"
        RUNS.mkdir(exist_ok=True)
        state.mkdir()
        for artifact in inputs.iterdir():
            artifact.replace(state/artifact.name)
    deployment.configure(cfg, state)
    marker = ACTIVE.with_suffix(".tmp")
    marker.write_text(state.name+"\n")
    marker.replace(ACTIVE)
    with controller_for(state) as controller:
        write_json(state/"opensn-topology.json", controller.topology_spec())
        deployment.start_workers(controller)
    (state/"online").touch()
    return state


def planned_trace(state):
    path = state/"topology-trace.jsonl"
    if path.exists():
        hashes = json.loads((state/"input-hashes.json").read_text())
        checksum = hashes[path.name]
    else:
        path = state/"planning-trace.jsonl"
        cfg = json.loads((state/"scenario.json").read_text())
        if not path.exists() or "partition_plan" not in cfg:
            raise ValueError("Active deployment has no archived planning window")
        checksum = cfg["partition_plan"]["trace_sha256"]
    if digest(path) != checksum:
        raise ValueError("Archived trace checksum mismatch")
    return path


def workload_rows(path, default_tokens):
    rows = []
    for index, line in enumerate(path.read_text().splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        arrival = row.get("arrival_ms", 0)
        prompt = row["prompt"]
        tokens = row.get("max_new_tokens", default_tokens)
        if ((arrival is not None and (type(arrival) is not int or arrival < 0))
                or not isinstance(prompt, str) or not prompt.strip()
                or type(tokens) is not int or tokens < 1):
            raise ValueError(f"Invalid request in {path}")
        meta = {k: row[k] for k in ("dataset", "sample_id", "is_warmup") if k in row}
        rows.append((arrival, index, prompt, tokens, meta or None))
    if not rows:
        raise ValueError(f"Empty workload in {path}")
    if all(row[0] is not None for row in rows):
        return sorted(rows, key=lambda row: (row[0], row[1]))
    return rows


def run_workload(controller):
    state, cfg = controller.state, controller.cfg
    requests = workload_rows(state/"workload.jsonl", cfg["max_new_tokens"])
    trace = planned_trace(state)
    with trace.open() as stream:
        first = json.loads(next(stream))
    if first["t_s"] != 0:
        raise ValueError("Scheduled runs require an initial snapshot at t_s=0")
    loop = bool(cfg.get("trace_loop", False))
    pacing = cfg.get("workload_pacing", "arrival")
    timeout_s = int(cfg.get("submit_timeout_s", 480))
    init_meta = {"cycle": 0, "trace_index": 0} if loop else None
    controller.apply(link_state(first), cfg["hold_ms"], meta=init_meta)
    origin = time.monotonic_ns()
    append_event(state/"network-events.jsonl", dict(event="workload_origin", origin_ns=origin, trace_loop=loop))
    stop_event = threading.Event() if loop else None
    use_sequential = (pacing == "sequential") or any(row[0] is None for row in requests)
    with ThreadPoolExecutor(max_workers=1) as network, ThreadPoolExecutor(
            max_workers=1 if use_sequential else max(1, cfg["max_pending"]+cfg["max_active"])) as clients:
        clock = network.submit(replay, controller, trace, cfg["hold_ms"], origin, True, loop, stop_event)
        try:
            if use_sequential:
                for arrival, _, prompt, tokens, meta in requests:
                    if arrival is not None:
                        time.sleep(max(0, (origin+arrival*1_000_000-time.monotonic_ns())/1e9))
                    if clock.done(): clock.result()
                    deployment.submit(state, [prompt], tokens, timeout_s=timeout_s, meta=[meta] if meta else None)
            else:
                submissions = []
                for arrival, _, prompt, tokens, meta in requests:
                    time.sleep(max(0, (origin+arrival*1_000_000-time.monotonic_ns())/1e9))
                    if clock.done(): clock.result()
                    submissions.append(clients.submit(
                        deployment.submit, state, [prompt], tokens, timeout_s, [meta] if meta else None
                    ))
                for task in submissions: task.result()
        finally:
            if stop_event is not None:
                stop_event.set()
        clock.result()


def execute(args, cfg=None):
    cmd = args.command
    with locked(RUNTIME/"deployment.lock", cmd in ("up","down","run")):
        if cmd in ("up","run"):
            state = provision(cfg, fresh=cmd == 'run')
            if cmd == "up": return {"run": state.name}
        if not ACTIVE.exists():
            if cmd in ("status","down"): return {"running":False}
            raise ValueError("No active deployment. Use satctl up.")
        state = active_state()
        with controller_for(state) as ctrl:
            if cmd == "generate":
                result = deployment.submit(state,args.prompts,args.tokens)
                if args.out:
                    args.out.parent.mkdir(parents=True,exist_ok=True)
                    write_json(args.out,result)
                return result
            with locked(state/"control.lock"):
                if cmd == "status": return deployment.status(ctrl)
                if cmd == "down":
                    deployment.stop_gpu_proxy(state)
                    ctrl.stop_deployment()
                    ACTIVE.unlink()
                    keep = RUNTIME/"state"
                    if keep.is_dir(): (keep/"keepalive.stop").touch()
                    return {"running":False}
                if cmd == "evidence":
                    collect(ctrl,args.results)
                    return {"evidence":str(args.results.parent/"evidence.json")}
                if cmd == "run":
                    run_workload(ctrl)
                    return {"run":state.name, "metrics":str(state/"metrics.json")}
                if args.hold_ms < 0: raise ValueError("hold-ms must be nonnegative")
                if cmd == "replay":
                    if args.planned == (args.trace is not None):
                        raise ValueError("Choose a trace file or --planned")
                    replay(ctrl, planned_trace(state) if args.planned else args.trace,args.hold_ms)
                else:
                    edge = tuple(sorted(args.link or ctrl.cfg["switch_link"]))
                    if edge not in ctrl.edges: raise ValueError(f"Unknown link {edge}")
                    active = ctrl.current()
                    if cmd == "cut": active.pop(edge,None)
                    else: active[edge] = ctrl.edge_defaults(edge)
                    ctrl.apply(active,args.hold_ms)
