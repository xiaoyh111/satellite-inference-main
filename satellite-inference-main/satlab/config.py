"""Load component configuration files and resolve an experiment for deployment."""
import json
from pathlib import Path
from satlab.models.registry import adapter_type
from satlab.resources.devices import selectors, validate_mode
from satlab.resources.nodes import integer, number, satellite_count
from satlab.simulation.orbits import make_orbits
from satlab.simulation.topology import make_edges, endpoint_pair

APP = Path(__file__).resolve().parent
ROOT = APP.parent
RUNTIME = ROOT / "runtime"
OPENSN = RUNTIME / "opensn"
ACTIVE = RUNTIME / "active-run"
RUNS = RUNTIME / "runs"


def read_mapping(path):
    import yaml
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return data


def merge(base, values):
    result = dict(base)
    if "gpus" in values: result.pop("gpu_pool", None)
    if "gpu_pool" in values: result.pop("gpus", None)
    if values.get("topology") in ("ring", "ring_chord"): result.pop("edges", None)
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            value = merge(result[key], value)
        result[key] = value
    return result


def load_profile(path, parents=()):
    path = path.expanduser().resolve()
    if path in parents:
        raise ValueError(f"Circular configuration reference at {path}")
    data = read_mapping(path)
    visited = (*parents, path)
    parent = data.pop("extends", None)
    result = load_profile(path.parent/parent, visited) if parent else {}
    parts = data.pop("components", {})
    for name, filename in parts.items():
        if name not in {"host","model","constellation","network","workload","node_profiles"}:
            raise ValueError(f"Unknown component {name}")
        component = (path.parent / filename).resolve()
        if name == "node_profiles":
            if not component.is_file(): raise FileNotFoundError(component)
            result = merge(result, {"partition": {"profiles_file": str(component)}})
        else:
            result = merge(result, load_profile(component, visited))
    if "satellite_count" in data:
        data["satellites"] = data.pop("satellite_count")
    for key in ("model_path", "venv", "requests_file"):
        if key in data:
            data[key] = str((path.parent / Path(data[key]).expanduser()).resolve())
    for section, key in (("orbit_source","path"), ("partition","profiles_file")):
        if isinstance(data.get(section), dict) and key in data[section]:
            data[section][key] = str((path.parent / Path(data[section][key]).expanduser()).resolve())
    return merge(result, data)


def resolve(raw, directory, *, plan=True):
    cfg = dict(raw)
    keys = {"satellites","model_path","venv","image","reuse_wsl_runtime","python","gpu_mode","gpus","gpu_pool","mps_percent","layers","dtype","max_active","max_pending","max_context","link_mbps","edges","topology","delay_us","return_delay_us","orbit_elements","switch_link","acquire_km","switch_acquire_km","hysteresis_km","stage_order","partition","orbit_source","model_id","revision","host","routing_mode","requests_file","trace_window_s","trace_step_s","max_new_tokens","hold_ms","container_limits"}
    unknown = cfg.keys()-keys
    if unknown:
        raise ValueError(f"Unknown scenario fields: {sorted(unknown)}")
    counts = cfg.get("layers")
    n = satellite_count(cfg.get("satellites", len(counts) if isinstance(counts, list) else None))
    if cfg.get("host", "localhost") != "localhost":
        raise ValueError("This deployment backend supports one physical host")
    if cfg.get("routing_mode", "centralized") != "centralized":
        raise ValueError("Supported route mode: centralized")
    if "model_id" in cfg:
        if "model_path" in cfg:
            raise ValueError("Choose model_path or model_id")
        from huggingface_hub import snapshot_download
        cfg["model_path"] = snapshot_download(cfg["model_id"], revision=cfg.get("revision"), local_files_only=True)
    if not cfg.get("model_path"):
        raise ValueError("Specify model_path or a locally cached model_id")
    for key, default, minimum in [("trace_window_s",120,1),("trace_step_s",5,1),("max_new_tokens",20,1),("hold_ms",0,0)]:
        cfg[key] = integer(cfg.get(key, default), key, minimum)
    for key in ("model_path","venv"):
        if key in cfg:
            cfg[key] = str((directory / Path(cfg[key]).expanduser()).resolve())
    if cfg.get("reuse_wsl_runtime") and cfg.get("venv"):
        cfg.setdefault("python", str(Path(cfg["venv"]) / "bin/python"))
    root = Path(cfg["model_path"])
    cached_snapshot = root.parent.name == "snapshots" and (root.parent.parent / "blobs").is_dir()
    cfg["container_model_path"] = f"/checkpoint/snapshots/{root.name}" if cached_snapshot else "/model"
    limits = cfg.get("container_limits", {"nano_cpu": "1G", "memory_byte": "4G"})
    if not isinstance(limits,dict) or set(limits) != {"nano_cpu","memory_byte"} or not all(isinstance(v,str) and v for v in limits.values()):
        raise ValueError("container_limits requires OpenSN nano_cpu and memory_byte strings")
    cfg["container_limits"] = limits
    meta = json.loads((Path(cfg["model_path"])/"config.json").read_text())
    adapter_type(meta)
    total = integer(meta["num_hidden_layers"],"model depth")
    if n>total:
        raise ValueError(f"{total} decoder layers can populate at most {total} compute stages")
    layers = cfg.get("layers","auto")
    strategy = cfg.get("partition", {}).get("strategy", "balanced" if layers == "auto" else "manual")
    if strategy not in ("balanced","manual","evaluate","profiled","orbit_aware"):
        raise ValueError(f"Unknown partition strategy {strategy}")
    if strategy == "balanced" and layers != "auto":
        raise ValueError("Balanced strategy requires layers: auto")
    if strategy == "manual" and layers == "auto":
        raise ValueError("Manual strategy requires explicit layer counts")
    from satlab.planning.planner import initial_layers
    layers = initial_layers(layers, total, n)
    devices = selectors(cfg, n)
    edges = make_edges(cfg,n)
    pairs = {(a,b) for a,b,_ in edges}
    mid = (n+1)//2
    default_edge = (mid,mid+1)
    if default_edge not in pairs:
        default_edge = min(pairs)
    cut = endpoint_pair(cfg.get("switch_link",default_edge),n)
    if cut not in pairs:
        raise ValueError("switch_link must be a configured edge")
    source=cfg.get("orbit_source")
    if source is None:
        elements=make_orbits(cfg,n)
    else:
        from datetime import datetime, timedelta
        if source["kind"] not in ("positions","link_trace","tle") or not Path(source["path"]).is_file() or not isinstance(source.get("source"),str) or not source["source"].strip():
            raise ValueError("orbit_source requires kind, an existing path and a source label")
        if source["kind"]=="positions" and not source.get("frame"):
            raise ValueError("Specify the common Earth-centred coordinate frame")
        if source.get("epoch_utc") or source["kind"] in ("positions","tle"):
            epoch=datetime.fromisoformat(source["epoch_utc"].replace("Z","+00:00"))
            if epoch.utcoffset()!=timedelta(0): raise ValueError("epoch_utc must specify UTC")
        if cfg.get("orbit_elements","auto")!="auto": raise ValueError("Choose orbit_elements or an external orbit_source")
        elements=None
    for key in ("gpu_pool","topology","delay_us","return_delay_us"):
        cfg.pop(key,None)
    cfg.update(satellites=n, layers=layers, gpus=devices, edges=edges, orbit_elements=elements, switch_link=list(cut))
    for key,default,minimum in [("max_active",2,1),("max_pending",32,0),("max_context",512,2)]:
        cfg[key]=integer(cfg.get(key,default),key,minimum)
    for key,default in [("link_mbps",100),("acquire_km",1650),("switch_acquire_km",1100),("hysteresis_km",50)]:
        cfg[key]=number(cfg.get(key,default),key,0 if key=="hysteresis_km" else 0.000001)
    cfg["gpu_mode"] = validate_mode(cfg)
    if cfg.get("dtype") not in ("bfloat16","float16","float32"):
        raise ValueError("Unsupported activation dtype")
    if cfg.get("reuse_wsl_runtime") and not cfg.get("venv"):
        raise ValueError("WSL runtime reuse requires a host venv")
    if type(cfg.get("reuse_wsl_runtime")) is not bool or not cfg.get("image") or not cfg.get("python"):
        raise ValueError("Choose image, python and reuse_wsl_runtime")
    if source is not None:
        cfg.pop("orbit_elements")
    if "stage_order" in cfg:
        from satlab.planning.plan import order_for
        order_for(cfg["stage_order"],n)
    opt=cfg.get("partition")
    if opt is not None:
        opt = dict(opt)
        opt.setdefault("window_s", cfg["trace_window_s"])
        opt.setdefault("step_s", cfg["trace_step_s"])
        cfg["partition"] = opt
    if opt is not None and plan and strategy in ("profiled","orbit_aware","evaluate"):
        from satlab.planning.planner import choose
        if raw.get("layers","auto")!="auto" and strategy in ("profiled","orbit_aware"):
            raise ValueError("Use strategy=evaluate for a prescribed layer allocation")
        result=choose(cfg,meta,opt,layers)
        result["orbit_source"]=(source or {"kind":"circular","source":("synthetic two-plane preset" if raw.get("orbit_elements","auto")=="auto" else "scenario-supplied circular elements")})
        cfg.update(layers=result["layers"],stage_order=result["stage_order"],partition_plan=result)
    return cfg

def active_state():
    if not ACTIVE.is_file():
        raise ValueError("No active deployment. Use satctl up.")
    run=(RUNS / ACTIVE.read_text().strip()).resolve()
    if run.parent != RUNS.resolve() or not (run/"scenario.json").is_file():
        raise ValueError("Invalid active deployment pointer")
    return run
