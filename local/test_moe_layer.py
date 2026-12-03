"""Compare one local Qwen3Moe layer with the A + expert + J split."""
import sys
from pathlib import Path

import torch
from transformers import AutoConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeAttention,
    Qwen3MoeMLP,
    Qwen3MoeRMSNorm,
    Qwen3MoeRotaryEmbedding,
    Qwen3MoeTopKRouter,
)

sys.path.insert(0, "/home/satlab/satellite-inference")
from satlab.models.adapters.qwen3_moe import Qwen3MoeLayer
from satlab.models.loader import Weights

ROOT = Path("/home/satlab/satellite-inference/models/Huihui-MoE-1B-A0.6B-SFT")
LAYER = 13
DTYPE = torch.bfloat16


def main():
    torch.manual_seed(0)
    c = AutoConfig.from_pretrained(ROOT, local_files_only=True)
    c._attn_implementation = "eager"
    weights = Weights(ROOT)
    torch.cuda.manual_seed_all(0)

    local_layer = Qwen3MoeLayer(c, LAYER)
    weights.load(local_layer, f"model.layers.{LAYER}", DTYPE)

    attn = Qwen3MoeAttention(c, LAYER)
    inorm = Qwen3MoeRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
    postnorm = Qwen3MoeRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
    gate = Qwen3MoeTopKRouter(c)
    prefix = f"model.layers.{LAYER}"
    weights.load(attn, prefix + ".self_attn", DTYPE)
    weights.load(inorm, prefix + ".input_layernorm", DTYPE)
    weights.load(postnorm, prefix + ".post_attention_layernorm", DTYPE)
    weights.load(gate, prefix + ".mlp.gate", DTYPE)
    experts = []
    for index in range(c.num_experts):
        expert = Qwen3MoeMLP(c, c.moe_intermediate_size)
        weights.load(expert, prefix + f".mlp.experts.{index}", DTYPE)
        experts.append(expert)

    n = 8
    x = torch.randn(1, n, c.hidden_size, device="cuda", dtype=DTYPE)
    positions = torch.arange(n, device="cuda").unsqueeze(0)
    future = torch.arange(n, device="cuda")[None, :] > positions.T
    mask = torch.zeros((n, n), dtype=DTYPE, device="cuda").masked_fill_(
        future, torch.finfo(DTYPE).min)[None, None, :, :]
    rotary = Qwen3MoeRotaryEmbedding(c).to("cuda")
    rope = rotary(x, positions)

    with torch.inference_mode():
        local = local_layer(x, attention_mask=mask, position_ids=positions,
                            position_embeddings=rope, past_key_values=None, use_cache=False)
        residual = x
        hidden = inorm(x)
        hidden, _ = attn(hidden, position_embeddings=rope, attention_mask=mask,
                         past_key_values=None, use_cache=False)
        hidden = residual + hidden
        z = postnorm(hidden)
        flat = z.reshape(-1, c.hidden_size)
        _, scores, indices = gate(flat)
        out = torch.zeros_like(flat)
        counts = []
        for expert_index, expert in enumerate(experts):
            mask_e = indices == expert_index
            tokens, slots = torch.where(mask_e)
            counts.append(len(tokens))
            if len(tokens):
                y = expert(flat[tokens])
                out.index_add_(0, tokens, y * scores[tokens, slots, None].to(y.dtype))
        distributed = hidden + out.reshape(1, n, c.hidden_size)

    diff = (local.float() - distributed.float()).abs()
    print("expert token counts:", counts)
    print("max abs diff:", float(diff.max()))
    print("mean abs diff:", float(diff.mean()))
    torch.testing.assert_close(distributed, local, rtol=2e-2, atol=2e-2)
    print("OK: local layer and A+experts+J split agree")


if __name__ == "__main__":
    main()
