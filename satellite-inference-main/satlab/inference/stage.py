import json
from pathlib import Path
from satlab.models.adapters.base import DecoderStage
from satlab.models.registry import adapter_type, load_stage


def build_stage(role, rank, node, cfg, root=Path("/model")) -> DecoderStage:
    meta = json.loads((root / "config.json").read_text())
    return load_stage(adapter_type(meta), role, rank, node, cfg, root)
