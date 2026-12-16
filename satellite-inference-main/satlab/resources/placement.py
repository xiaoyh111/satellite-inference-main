"""Physical placement and per-satellite compute/memory/network limits indexed by satellite ID."""
def resource_map(cfg):
    limits = cfg.get("satellite_limits", {})
    roles = cfg.get("roles", {})
    mapping = {}
    exec_mode = cfg.get("execution_mode", "container_gpu")
    for node, device in enumerate(cfg["gpus"], start=1):
        role = roles.get(str(node), "pipeline")
        mode = ("none" if role == "relay" else
                ("shared_gpu_proxy" if exec_mode == "shared_gpu_proxy" else (cfg["gpu_mode"] if device else "none")))
        entry = {
            "host": cfg.get("host", "localhost"),
            "role": role,
            "execution_mode": exec_mode,
            "gpu": device if device else None,
            "mode": mode,
        }
        node_limit = limits.get(str(node))
        if node_limit:
            entry.update(
                nano_cpu=node_limit["nano_cpu"],
                nano_cpu_int=node_limit["nano_cpu_int"],
                cpu_period_us=node_limit["cpu_period_us"],
                cpu_quota_us=node_limit["cpu_quota_us"],
                memory_byte=node_limit["memory_byte"],
                memory_byte_int=node_limit["memory_byte_int"],
                cpuset=node_limit["cpuset"],
                cpu_threads=node_limit["cpu_threads"],
                link_mbps=node_limit["link_mbps"],
                extra_delay_ms=node_limit["extra_delay_ms"],
            )
        mapping[f"S{node}"] = entry
    return mapping
