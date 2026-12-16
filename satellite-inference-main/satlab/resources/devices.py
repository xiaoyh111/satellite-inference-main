"""Resolve device selectors passed to Docker or CUDA."""
def selectors(cfg, n, roles=None):
    if "gpus" in cfg and "gpu_pool" in cfg:
        raise ValueError("Choose gpu_pool or explicit per-stage gpus")
    if cfg.get("execution_mode") == "shared_gpu_proxy":
        # Containers never mount GPU devices in Route 4; only the single host GPU proxy service uses the GPU.
        return [""] * n
    has_relays = isinstance(roles, dict) and "relay" in roles.values()
    active_ids = ([i for i in range(1, n + 1) if roles.get(str(i)) != "relay"]
                  if has_relays else list(range(1, n + 1)))
    devices = cfg.get("gpus")
    if devices is None:
        pool = cfg.get("gpu_pool")
        if not isinstance(pool, list) or not pool or not all(isinstance(g, str) and g.strip() for g in pool):
            raise ValueError("gpu_pool must be a nonempty array")
        if not has_relays:
            return [pool[i % len(pool)] for i in range(n)]
        result = []
        active_idx = 0
        for sid in range(1, n + 1):
            if roles.get(str(sid)) == "relay":
                result.append("")
            else:
                result.append(pool[active_idx % len(pool)])
                active_idx += 1
        return result
    if not isinstance(devices, list):
        raise ValueError(f"Provide {n} GPU selectors or use gpu_pool")
    if has_relays and len(devices) == len(active_ids):
        if not all(isinstance(g, str) and g.strip() for g in devices):
            raise ValueError("Active satellite GPU selectors must be nonempty strings")
        it = iter(devices)
        return ["" if roles.get(str(sid)) == "relay" else next(it) for sid in range(1, n + 1)]
    if len(devices) != n:
        raise ValueError(f"Provide {n} GPU selectors or use gpu_pool")
    if has_relays:
        out = []
        for sid, g in enumerate(devices, start=1):
            if not isinstance(g, str):
                raise ValueError("GPU selector must be a string")
            if roles.get(str(sid)) == "relay":
                out.append("")
            else:
                if not g.strip():
                    raise ValueError(f"Active satellite S{sid} requires a nonempty GPU selector")
                out.append(g)
        return out
    if not all(isinstance(g, str) and g.strip() for g in devices):
        raise ValueError(f"Provide {n} GPU selectors or use gpu_pool")
    return devices


def validate_mode(cfg):
    mode = cfg.get("gpu_mode", "shared")
    if mode not in ("shared", "mps", "mig"):
        raise ValueError("Unknown GPU sharing mode")
    if cfg.get("execution_mode") == "shared_gpu_proxy":
        if not str(cfg.get("proxy_gpu", "")).strip():
            raise ValueError("shared_gpu_proxy mode requires a non-empty proxy_gpu selector")
        return mode
    active_gpus = [d for d in cfg["gpus"] if d]
    if not active_gpus:
        raise ValueError("At least one active compute satellite must have a GPU selector")
    if mode == "mig" and (cfg.get("reuse_wsl_runtime") or
                          any(not device.startswith("MIG-") for device in active_gpus)):
        raise ValueError("MIG mode requires preconfigured MIG UUIDs on a native host")
    if mode == "mps" and not 1 <= cfg.get("mps_percent", 100) <= 100:
        raise ValueError("mps_percent must be between 1 and 100")
    return mode
