"""Import torch and Transformers only in a worker process."""
from importlib import import_module

ADAPTERS = {"qwen3": "satlab.models.adapters.qwen3",
            "qwen3_moe": "satlab.models.adapters.qwen3_moe"}


def adapter_type(metadata):
    kind = metadata.get("model_type")
    if kind not in ADAPTERS:
        raise ValueError(f"Unsupported model_type {kind!r}. Available: {', '.join(ADAPTERS)}")
    if (metadata.get("use_sliding_window") or
            "sliding_attention" in (metadata.get("layer_types") or [])):
        raise ValueError("The Qwen3 adapters require dense full attention")
    return kind


def load_stage(kind, role, rank, node, cfg, root):
    if kind == "qwen3":
        if role != "pipeline":
            raise ValueError("The dense Qwen3 adapter has no MoE roles")
        from satlab.models.adapters.qwen3 import QwenStage
        return QwenStage(rank, cfg, root)
    module = import_module(ADAPTERS[kind])
    if role == "expert":
        return module.Qwen3MoeExpertStage(node, cfg, root)
    if role == "gateway":
        return module.Qwen3MoeRouterStage(rank, cfg, root)
    if role == "join":
        return module.Qwen3MoeJoinStage(rank, cfg, root)
    return module.Qwen3MoeStage(rank, cfg, root)
