import torch
from transformers import AutoConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeRotaryEmbedding
from satlab.models.adapters.qwen3_moe import Qwen3MoeLayer

c = AutoConfig.from_pretrained("/home/satlab/satellite-inference/models/Huihui-MoE-1B-A0.6B-SFT", local_files_only=True)
c._attn_implementation = "eager"
layer = Qwen3MoeLayer(c, 13).to("cuda", dtype=torch.bfloat16).eval()
x = torch.randn(1, 8, c.hidden_size, device="cuda", dtype=torch.bfloat16)
positions = torch.arange(8, device="cuda").unsqueeze(0)
future = torch.arange(8, device="cuda")[None, :] > positions.T
mask = torch.zeros((8, 8), dtype=torch.bfloat16, device="cuda").masked_fill_(future, torch.finfo(torch.bfloat16).min)[None, None, :, :]
rope = Qwen3MoeRotaryEmbedding(c).to("cuda")(x, positions)
with torch.inference_mode():
    y = layer(x, attention_mask=mask, position_ids=positions, position_embeddings=rope)
print(y.shape, float(y.float().abs().mean()))
