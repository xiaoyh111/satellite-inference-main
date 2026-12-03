import torch
from transformers import AutoConfig
from satlab.models.adapters.qwen3_moe import Qwen3MoeLayer

c = AutoConfig.from_pretrained("/home/satlab/satellite-inference/models/Huihui-MoE-1B-A0.6B-SFT", local_files_only=True)
c._attn_implementation = "eager"
layer = Qwen3MoeLayer(c, 13)
keys = list(layer.state_dict())
print("mlp keys:", [key for key in keys if "mlp" in key][:10])
print("key count:", len(keys))
