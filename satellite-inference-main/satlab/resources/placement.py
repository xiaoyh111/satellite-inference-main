"""Physical placement and per-satellite compute/memory/network limits indexed by satellite ID."""
def resource_map(cfg):
    limits = cfg.get("satellite_limits", {})
    mapping = {}
    for node, device in enumerate(cfg["gpus"], start=1):
        entry = {"host": cfg.get("host", "localhost"), "gpu": device, "mode": cfg["gpu_mode"]}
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
