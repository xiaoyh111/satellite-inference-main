import json
from pathlib import Path

import torch
from safetensors import safe_open


class Weights:
    def __init__(self, root):
        self.root = Path(root)
        index = self.root / "model.safetensors.index.json"
        if index.exists():
            self.files = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(self.root / "model.safetensors", framework="pt") as archive:
                self.files = dict.fromkeys(archive.keys(), "model.safetensors")

    def load(self, module, prefix, dtype, fallback=None):
        state = {}
        for name in module.state_dict():
            key = prefix + "." + name
            if key not in self.files and fallback:
                key = fallback + "." + name
            with safe_open(self.root / self.files[key], framework="pt") as archive:
                state[name] = archive.get_tensor(key).to(device="cuda", dtype=dtype)
        module.load_state_dict(state, assign=True)
        return module.eval()
