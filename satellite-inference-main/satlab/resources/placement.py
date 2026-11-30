"""Physical placement indexed by satellite ID, independent of pipeline order."""
def resource_map(cfg):
    return {f"S{node}": {"host": cfg.get("host", "localhost"), "gpu": device,
                         "mode": cfg["gpu_mode"]}
            for node, device in enumerate(cfg["gpus"], start=1)}
