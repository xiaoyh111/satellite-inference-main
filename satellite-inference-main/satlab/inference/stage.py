import json
from pathlib import Path
from satlab.models.adapters.base import DecoderStage
from satlab.models.registry import adapter_type, load_stage


def build_stage(rank, cfg, root=Path("/model")) -> DecoderStage:
    meta = json.loads((root / "config.json").read_text())
    return load_stage(adapter_type(meta), rank, cfg, root)
