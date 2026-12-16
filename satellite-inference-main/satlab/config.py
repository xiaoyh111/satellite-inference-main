"""Load component configuration files and resolve an experiment for deployment."""
import json
import math
from pathlib import Path
from satlab.models.registry import adapter_type
from satlab.resources.devices import selectors, validate_mode
from satlab.resources.limits import (
    RESOURCE_POLICIES,
    resolve_link_limits,
    resolve_satellite_limits,
)
from satlab.resources.nodes import integer, number, satellite_count
from satlab.simulation.orbits import make_orbits, parse_constellation_grid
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
    if values.get("topology") in ("ring", "ring_chord", "cylindrical_grid"): result.pop("edges", None)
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
    for section, key in (("orbit_source","path"), ("partition","profiles_file"), ("moe","activation_profile")):
        if isinstance(data.get(section), dict) and key in data[section]:
            data[section][key] = str((path.parent / Path(data[section][key]).expanduser()).resolve())
    return merge(result, data)


def resolve(raw, directory, *, plan=True):
    cfg = dict(raw)
    keys = {"satellites","model_path","venv","image","reuse_wsl_runtime","python","execution_mode","gpu_mode","gpus","gpu_pool","mps_percent","layers","dtype","max_active","max_pending","max_context","link_mbps","edges","topology","delay_us","return_delay_us","orbit_elements","constellation_grid","switch_link","acquire_km","switch_acquire_km","hysteresis_km","max_los_angular_rate_rad_s","max_los_angular_rate_deg_s","space_weather_survival_prob","space_weather_seed","stage_order","partition","orbit_source","model_id","revision","host","routing_mode","network_apply_mode","requests_file","trace_window_s","trace_step_s","trace_loop","workload_pacing","submit_timeout_s","worker_env","max_new_tokens","hold_ms","container_limits","relay_limits","proxy_limits","role_limits","node_limits","link_limits","resource_policy","moe"}
    unknown = cfg.keys()-keys
    if unknown:
        raise ValueError(f"Unknown scenario fields: {sorted(unknown)}")
    grid = None
    if cfg.get("constellation_grid") is not None:
        grid = parse_constellation_grid(cfg["constellation_grid"])
        cfg["constellation_grid"] = grid
    counts = cfg.get("layers")
    inferred_n = (grid["planes"] * grid["sats_per_plane"] if grid is not None
                  else (len(counts) if isinstance(counts, list) else None))
    n = satellite_count(cfg.get("satellites", inferred_n))
    if grid is not None and n != grid["planes"] * grid["sats_per_plane"]:
        raise ValueError("satellite_count differs from constellation_grid planes * sats_per_plane")
    execution_mode = cfg.get("execution_mode", "container_gpu")
    if execution_mode not in ("container_gpu", "shared_gpu_proxy"):
        raise ValueError("execution_mode must be 'container_gpu' or 'shared_gpu_proxy'")
    cfg["execution_mode"] = execution_mode
    if execution_mode == "shared_gpu_proxy":
        pool = cfg.get("gpu_pool")
        raw_gpus = cfg.get("gpus")
        if isinstance(pool, list) and pool:
            cfg["proxy_gpu"] = str(pool[0])
        elif isinstance(raw_gpus, list) and any(str(g).strip() for g in raw_gpus):
            cfg["proxy_gpu"] = next(str(g) for g in raw_gpus if str(g).strip())
        else:
            cfg["proxy_gpu"] = "0"
    if cfg.get("host", "localhost") != "localhost":
        raise ValueError("This deployment backend supports one physical host")
    if cfg.get("routing_mode", "centralized") != "centralized":
        raise ValueError("Supported route mode: centralized")
    net_apply_mode = cfg.get("network_apply_mode", "serial")
    if net_apply_mode not in ("serial", "concurrent"):
        raise ValueError("network_apply_mode must be 'serial' or 'concurrent'")
    cfg["network_apply_mode"] = net_apply_mode
    if "model_id" in cfg:
        if "model_path" in cfg:
            raise ValueError("Choose model_path or model_id")
        from huggingface_hub import snapshot_download
        cfg["model_path"] = snapshot_download(cfg["model_id"], revision=cfg.get("revision"), local_files_only=True)
    if not cfg.get("model_path"):
        raise ValueError("Specify model_path or a locally cached model_id")
    for key, default, minimum in [("trace_window_s",120,1),("trace_step_s",5,1),("max_new_tokens",20,1),("hold_ms",0,0),("submit_timeout_s",480,1)]:
        cfg[key] = integer(cfg.get(key, default), key, minimum)
    trace_loop = cfg.get("trace_loop", False)
    if type(trace_loop) is not bool:
        raise ValueError("trace_loop must be a boolean")
    cfg["trace_loop"] = trace_loop
    workload_pacing = cfg.get("workload_pacing", "arrival")
    if workload_pacing not in ("arrival", "sequential"):
        raise ValueError("workload_pacing must be 'arrival' or 'sequential'")
    cfg["workload_pacing"] = workload_pacing
    worker_env = cfg.get("worker_env")
    if worker_env is not None:
        if not isinstance(worker_env, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in worker_env.items()):
            raise ValueError("worker_env must be a string-to-string mapping")
        cfg["worker_env"] = dict(worker_env)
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
    layers_raw = cfg.get("layers", "auto")
    strategy = cfg.get("partition", {}).get("strategy", "balanced" if layers_raw == "auto" else "manual")
    from satlab.planning.strategies.spacemoe import (
        SPACEMOE_STRATEGIES,
        default_moe_stage_layers,
        parse_moe_split_layers,
    )
    all_strategies = ("balanced", "manual", "evaluate", "profiled", "orbit_aware", *SPACEMOE_STRATEGIES)
    if strategy not in all_strategies:
        raise ValueError(f"Unknown partition strategy {strategy}")
    if strategy == "balanced" and layers_raw != "auto":
        raise ValueError("Balanced strategy requires layers: auto")
    if strategy == "manual" and layers_raw == "auto":
        raise ValueError("Manual strategy requires explicit layer counts")

    moe = cfg.get("moe")
    is_spacemoe_auto = moe is not None and strategy in SPACEMOE_STRATEGIES
    if moe is not None:
        allowed_moe_keys = {"layer", "layers", "gateway", "experts", "join", "activation_profile", "activation_probs", "stage_count"}
        if not isinstance(moe, dict) or (set(moe) - allowed_moe_keys):
            raise ValueError("moe requires layer/layers and optional gateway/experts/join/activation_profile/activation_probs/stage_count")
        if meta.get("model_type") not in ("qwen3_moe", "mixtral"):
            raise ValueError("moe requires a qwen3_moe or mixtral checkpoint")
        if strategy not in ("manual", "balanced", *SPACEMOE_STRATEGIES):
            raise ValueError("MoE partition supports manual, balanced, spacemoe, rand_intra_cg, rand_intra, or rand_place")
        split_layers = parse_moe_split_layers(moe, total)
        full_split = (split_layers == list(range(1, total + 1)))
        layer = split_layers[0]
        model_experts = integer(meta.get("num_experts") or meta.get("num_local_experts") or 0, "model experts")
        top_k = integer(meta.get("num_experts_per_tok", 1), "model top-k")
        if not 1 <= top_k <= model_experts:
            raise ValueError("model top-k exceeds expert count")

        if is_spacemoe_auto:
            if layers_raw == "auto":
                req_stages = integer(moe["stage_count"], "moe.stage_count", 2) if "stage_count" in moe else None
                layers = default_moe_stage_layers(total, split_layers, req_stages)
            else:
                from satlab.planning.planner import initial_layers
                if not isinstance(layers_raw, list) or not layers_raw:
                    raise ValueError("layers must be 'auto' or a nonempty list of stage layer counts")
                layers = initial_layers(layers_raw, total, len(layers_raw))
            stage_count = len(layers)
            total_experts_needed = len(split_layers) * model_experts
            if stage_count + total_experts_needed > n:
                raise ValueError(
                    f"Constellation size {n} cannot host {stage_count} stages + {len(split_layers)}x{model_experts} experts"
                )
            # Provisional placeholders until topology & snapshots are resolved below when plan=True
            gateway = moe.get("gateway")
            join = moe.get("join")
            experts = list(moe.get("experts", []))
            pipeline_nodes = list(cfg.get("stage_order", list(range(1, stage_count + 1))))
            stage_order = list(pipeline_nodes)
            moe = dict(moe, layers=split_layers, full_split=full_split, num_experts=model_experts, top_k=top_k)
            if len(split_layers) == 1:
                moe["layer"] = split_layers[0]
        else:
            if len(split_layers) != 1:
                raise ValueError("Manual/balanced moe currently supports a single split layer; use spacemoe strategies for multi-layer splits")
            for req_key in ("gateway", "experts", "join"):
                if req_key not in moe:
                    raise ValueError(f"Manual/balanced moe requires moe.{req_key}")
            gateway = integer(moe["gateway"], "moe.gateway")
            join = integer(moe["join"], "moe.join")
            experts = moe["experts"]
            if (not isinstance(experts, list) or not experts or any(type(item) is not int for item in experts)
                    or len(set(experts)) != len(experts) or min(experts) < 1 or max(experts) > n):
                raise ValueError("moe.experts must be a nonempty list of distinct satellite IDs")
            if len(experts) != model_experts:
                raise ValueError("moe.experts must match the checkpoint's expert count")
            if gateway in experts or join in experts or gateway == join:
                raise ValueError("moe gateway/join must be pipeline satellites distinct from experts")
            explicit_order = cfg.get("stage_order")
            if explicit_order is not None:
                if not isinstance(explicit_order, list) or not explicit_order:
                    raise ValueError("stage_order must be a nonempty list")
                if any(type(x) is not int or x < 1 or x > n for x in explicit_order) or len(set(explicit_order)) != len(explicit_order):
                    raise ValueError("stage_order must contain distinct valid satellite IDs")
                if set(explicit_order) & set(experts):
                    raise ValueError("stage_order cannot overlap with moe.experts")
                pipeline_nodes = list(explicit_order)
            else:
                if 1 in experts:
                    raise ValueError("moe gateway/join must be pipeline satellites distinct from experts")
                pipeline_nodes = [item for item in range(1, n+1) if item not in experts]
            if gateway not in pipeline_nodes or join not in pipeline_nodes:
                raise ValueError("moe gateway/join must be pipeline satellites")
            stage_count = len(pipeline_nodes)
            if stage_count < 2 or stage_count > total:
                raise ValueError(f"{stage_count} pipeline stages cannot cover {total} decoder layers")
            from satlab.planning.planner import initial_layers
            layers = initial_layers(layers_raw, total, stage_count)
            from satlab.planning.plan import order_for
            stage_order = list(cfg.get("stage_order", pipeline_nodes))
            has_relays = (stage_count + len(experts)) < n
            order_for(stage_order, pipeline_nodes, require_s1=not has_relays)
            rank = stage_order.index(gateway) + 1
            if layers[rank-1] != 1 or sum(layers[:rank-1]) != layer-1:
                raise ValueError("moe.gateway must own exactly moe.layer")
            if rank >= stage_count or stage_order[rank] != join:
                raise ValueError("moe.join must immediately follow the gateway stage")
            moe = dict(layer=layer, gateway=gateway, experts=list(experts), join=join,
                       num_experts=len(experts), top_k=top_k)
    else:
        layer = gateway = join = None
        experts = []
        pipeline_nodes = list(range(1, n+1))
        stage_count = n
        top_k = 1
        if stage_count > total:
            raise ValueError(f"{total} decoder layers can populate at most {total} compute stages")
        from satlab.planning.planner import initial_layers
        layers = initial_layers(layers_raw, total, stage_count)
        from satlab.planning.plan import order_for
        stage_order = list(cfg.get("stage_order", pipeline_nodes))
        order_for(stage_order, pipeline_nodes, require_s1=True)

    roles = {str(item): "relay" for item in range(1, n + 1)}
    for item in pipeline_nodes:
        roles[str(item)] = "pipeline"
    if moe is not None and not is_spacemoe_auto:
        roles[str(gateway)] = "gateway"
        roles[str(join)] = "join"
        for item in experts:
            roles[str(item)] = "expert"
    devices = selectors(cfg, n, roles=None if is_spacemoe_auto else roles)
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
    if source is not None and grid is not None:
        raise ValueError("Choose constellation_grid or an external orbit_source")
    for key,default in [("link_mbps",100),("acquire_km",1650),("switch_acquire_km",1100),("hysteresis_km",50)]:
        cfg[key]=number(cfg.get(key,default),key,0 if key=="hysteresis_km" else 0.000001)
    if cfg.get("max_los_angular_rate_rad_s") is not None and cfg.get("max_los_angular_rate_deg_s") is not None:
        raise ValueError("Choose max_los_angular_rate_deg_s or max_los_angular_rate_rad_s")
    if cfg.get("max_los_angular_rate_deg_s") is not None:
        deg_s = float(number(cfg["max_los_angular_rate_deg_s"], "max_los_angular_rate_deg_s", 1e-9))
        cfg["max_los_angular_rate_deg_s"] = deg_s
        cfg["max_los_angular_rate_rad_s"] = math.radians(deg_s)
    elif cfg.get("max_los_angular_rate_rad_s") is not None:
        cfg["max_los_angular_rate_rad_s"] = float(number(cfg["max_los_angular_rate_rad_s"], "max_los_angular_rate_rad_s", 1e-9))
    if cfg.get("space_weather_survival_prob") is not None:
        prob = float(number(cfg["space_weather_survival_prob"], "space_weather_survival_prob", 0.0))
        if prob > 1.0:
            raise ValueError("space_weather_survival_prob must be <= 1.0")
        cfg["space_weather_survival_prob"] = prob
    if "space_weather_seed" in cfg and cfg["space_weather_seed"] is not None:
        cfg["space_weather_seed"] = integer(cfg["space_weather_seed"], "space_weather_seed", 0)
    policy = cfg.get("resource_policy", "warn")
    if policy not in RESOURCE_POLICIES:
        raise ValueError(f"resource_policy must be one of {RESOURCE_POLICIES}")
    satellite_limits = resolve_satellite_limits(cfg, n, roles=None if is_spacemoe_auto else roles)
    resolved_links = resolve_link_limits(cfg, edges, satellite_limits)
    for key in ("gpu_pool","topology","delay_us","return_delay_us"):
        cfg.pop(key,None)
    cfg.update(satellites=n, stage_count=stage_count, layers=layers, stage_order=stage_order,
               pipeline_nodes=pipeline_nodes, roles=roles, gpus=devices, edges=edges,
               orbit_elements=elements, switch_link=list(cut),
               resource_policy=policy, satellite_limits=satellite_limits,
               resolved_links=resolved_links)
    if moe is not None:
        cfg["moe"] = moe
    else:
        cfg.pop("moe", None)
    for key,default,minimum in [("max_active",2,1),("max_pending",32,0),("max_context",512,2)]:
        cfg[key]=integer(cfg.get(key,default),key,minimum)
    cfg["gpu_mode"] = validate_mode(cfg)
    if cfg.get("dtype") not in ("bfloat16","float16","float32"):
        raise ValueError("Unsupported activation dtype")
    if cfg.get("reuse_wsl_runtime") and not cfg.get("venv"):
        raise ValueError("WSL runtime reuse requires a host venv")
    if type(cfg.get("reuse_wsl_runtime")) is not bool or not cfg.get("image") or not cfg.get("python"):
        raise ValueError("Choose image, python and reuse_wsl_runtime")
    if source is not None:
        cfg.pop("orbit_elements")
    opt=cfg.get("partition")
    if opt is not None:
        opt = dict(opt)
        opt.setdefault("window_s", cfg["trace_window_s"])
        opt.setdefault("step_s", cfg["trace_step_s"])
        cfg["partition"] = opt
    if opt is not None and plan and strategy in ("profiled","orbit_aware","evaluate", *SPACEMOE_STRATEGIES):
        from satlab.planning.planner import choose
        if raw.get("layers","auto")!="auto" and strategy in ("profiled","orbit_aware"):
            raise ValueError("Use strategy=evaluate for a prescribed layer allocation")
        result=choose(cfg,meta,opt,layers)
        result["orbit_source"]=(source or {"kind":"circular","source":(
            "cylindrical constellation_grid" if grid is not None else
            ("synthetic two-plane preset" if raw.get("orbit_elements","auto")=="auto" else "scenario-supplied circular elements")
        )})
        if strategy in SPACEMOE_STRATEGIES:
            roles = result["roles"]
            raw_gpu_cfg = {k: raw[k] for k in ("gpus", "gpu_pool") if k in raw}
            gpu_input = {k: v for k, v in cfg.items() if k != "gpus"}
            gpu_input.update(raw_gpu_cfg)
            devices = selectors(gpu_input, n, roles=roles)
            satellite_limits = resolve_satellite_limits(cfg, n, roles=roles)
            resolved_links = resolve_link_limits(cfg, cfg["edges"], satellite_limits)
            cfg.update(
                layers=result["layers"],
                stage_order=result["stage_order"],
                pipeline_nodes=list(result["stage_order"]),
                roles=roles,
                moe=result["moe"],
                gpus=devices,
                satellite_limits=satellite_limits,
                resolved_links=resolved_links,
                partition_plan=result,
            )
            cfg["gpu_mode"] = validate_mode(cfg)
        else:
            cfg.update(layers=result["layers"],stage_order=result["stage_order"],partition_plan=result)
    return cfg

def active_state():
    if not ACTIVE.is_file():
        raise ValueError("No active deployment. Use satctl up.")
    run=(RUNS / ACTIVE.read_text().strip()).resolve()
    if run.parent != RUNS.resolve() or not (run/"scenario.json").is_file():
        raise ValueError("Invalid active deployment pointer")
    return run
