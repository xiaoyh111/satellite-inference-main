"""Resolve device selectors passed to Docker or CUDA."""
def selectors(cfg, n):
    if "gpus" in cfg and "gpu_pool" in cfg:
        raise ValueError("Choose gpu_pool or explicit per-stage gpus")
    devices = cfg.get("gpus")
    if devices is None:
        pool = cfg.get("gpu_pool")
        if not isinstance(pool,list) or not pool:
            raise ValueError("gpu_pool must be a nonempty array")
        devices = [pool[i%len(pool)] for i in range(n)]
    if not isinstance(devices,list) or len(devices)!=n or not all(isinstance(g,str) and g.strip() for g in devices):
        raise ValueError(f"Provide {n} GPU selectors or use gpu_pool")
    return devices


def validate_mode(cfg):
    mode = cfg.get("gpu_mode", "shared")
    if mode not in ("shared", "mps", "mig"):
        raise ValueError("Unknown GPU sharing mode")
    if mode == "mig" and (cfg.get("reuse_wsl_runtime") or
                          any(not device.startswith("MIG-") for device in cfg["gpus"])):
        raise ValueError("MIG mode requires preconfigured MIG UUIDs on a native host")
    if mode == "mps" and not 1 <= cfg.get("mps_percent", 100) <= 100:
        raise ValueError("mps_percent must be between 1 and 100")
    return mode
