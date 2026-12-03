import json
import math
import struct
from pathlib import Path

def weight_sizes(root, meta, bpe):
    """Read shape metadata only. Count tensors at the deployed dtype."""
    root=Path(root)
    index=root/"model.safetensors.index.json"
    files=set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    layers=[0]*meta["num_hidden_layers"]
    ends={}
    for name in sorted(files):
        with (root/name).open("rb") as f:
            length=struct.unpack("<Q",f.read(8))[0]
            if length>100_000_000: raise ValueError("Invalid safetensors header length")
            header=json.loads(f.read(length))
        for key,tensor in header.items():
            if key.startswith("model.layers."):
                layers[int(key.split(".")[2])] += bpe*math.prod(tensor["shape"])
            elif key in ("model.embed_tokens.weight","model.norm.weight","lm_head.weight"):
                ends[key]=bpe*math.prod(tensor["shape"])
    if not all(layers): raise ValueError("Checkpoint is missing decoder layers")
    embed=ends["model.embed_tokens.weight"]
    head=ends.get("lm_head.weight",embed if meta.get("tie_word_embeddings") else None)
    if head is None: raise ValueError("Missing output projection")
    return layers,embed,head+ends["model.norm.weight"]
