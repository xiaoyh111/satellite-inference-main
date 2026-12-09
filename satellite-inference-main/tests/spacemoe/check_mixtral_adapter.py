"""GPU unit test for MixtralStage, RouterStage, ExpertStage, JoinStage equivalence and Top-2 activation profiling."""
import asyncio
import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import MixtralConfig

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from satlab.models.adapters.mixtral import (
    MixtralExpertStage,
    MixtralJoinStage,
    MixtralLayer,
    MixtralRouterStage,
    MixtralStage,
)


def create_synthetic_mixtral_checkpoint(directory: Path):
    torch.manual_seed(123)
    cfg = MixtralConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=256,
        sliding_window=256,
        tie_word_embeddings=False,
    )
    cfg.save_pretrained(directory)
    tensors = {
        "model.embed_tokens.weight": torch.randn(256, 64, dtype=torch.bfloat16) * 0.05,
        "model.norm.weight": torch.ones(64, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(256, 64, dtype=torch.bfloat16) * 0.05,
    }
    for l_idx in range(4):
        p = f"model.layers.{l_idx}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.q_proj.weight"] = torch.randn(64, 64, dtype=torch.bfloat16) * 0.05
        tensors[f"{p}.self_attn.k_proj.weight"] = torch.randn(32, 64, dtype=torch.bfloat16) * 0.05
        tensors[f"{p}.self_attn.v_proj.weight"] = torch.randn(32, 64, dtype=torch.bfloat16) * 0.05
        tensors[f"{p}.self_attn.o_proj.weight"] = torch.randn(64, 64, dtype=torch.bfloat16) * 0.05
        # Bias expert 0 and expert 2 strongly to test skewed Top-2 routing
        gate_w = torch.randn(4, 64, dtype=torch.bfloat16) * 0.1
        gate_w[0] += 0.25
        tensors[f"{p}.block_sparse_moe.gate.weight"] = gate_w
        for e_idx in range(4):
            ep = f"{p}.block_sparse_moe.experts.{e_idx}"
            tensors[f"{ep}.w1.weight"] = torch.randn(128, 64, dtype=torch.bfloat16) * 0.05
            tensors[f"{ep}.w2.weight"] = torch.randn(64, 128, dtype=torch.bfloat16) * 0.05
            tensors[f"{ep}.w3.weight"] = torch.randn(128, 64, dtype=torch.bfloat16) * 0.05
    save_file(tensors, str(directory / "model.safetensors"))


async def run_equivalence():
    with tempfile.TemporaryDirectory(prefix="mixtral-test-") as tmp:
        root = Path(tmp)
        create_synthetic_mixtral_checkpoint(root)

        # Single-process reference: all 4 layers in 1 MixtralStage
        ref_stage = MixtralStage(1, {"layers": [4], "dtype": "bfloat16", "max_context": 128}, root)

        # Distributed split: Stage 1 (L1) -> Stage 2 Router (L2) + 4 Experts (S10..S13) -> Stage 3 Join (L3..L4)
        dist_cfg = {
            "layers": [1, 1, 2],
            "dtype": "bfloat16",
            "max_context": 128,
            "moe": {"layer": 2, "gateway": 2, "experts": [10, 11, 12, 13], "join": 3},
        }
        s1 = MixtralStage(1, dist_cfg, root)
        gw = MixtralRouterStage(2, dist_cfg, root)
        experts = {sat: MixtralExpertStage(sat, dist_cfg, root) for sat in [10, 11, 12, 13]}
        jn = MixtralJoinStage(3, dist_cfg, root)

        prompt_ids = [1, 15, 42, 88, 120, 7]
        ref_tokens = []
        dist_tokens = []

        # Prefill + 6 decode steps
        pos = 0
        cur_ref = list(prompt_ids)
        cur_dist = list(prompt_ids)
        for step_idx in range(7):
            n = len(cur_ref)
            t_ref = await ref_stage.step("r1", pos, n, cur_ref)
            ref_tokens.append(t_ref)

            b1 = await s1.step("r1", pos, n, cur_dist)
            hidden, z, scores, indices = await gw.step("r1", pos, n, b1)
            assert indices.shape == (n, 2)
            # Verify Top-2 scores sum to 1.0 per token (Paper Eq. 15 renormalization)
            assert torch.allclose(scores.float().sum(dim=-1), torch.ones(n, device="cuda"), atol=1e-4)

            combined = torch.zeros_like(hidden)
            routed_total = 0
            for exp_idx, sat in enumerate([10, 11, 12, 13]):
                mask = indices == exp_idx
                if not bool(mask.any()):
                    continue
                tok_rows, slots = torch.where(mask)
                routed_total += int(tok_rows.numel())
                payload_in = z[0, tok_rows].contiguous().view(torch.uint8).cpu().numpy().tobytes()
                payload_out = experts[sat].expert_step(payload_in, int(tok_rows.numel()), 64)
                y = torch.frombuffer(bytearray(payload_out), dtype=torch.bfloat16).reshape(int(tok_rows.numel()), 64).to("cuda")
                w = scores[tok_rows, slots].to(y.dtype)
                combined[0, tok_rows] += y * w[:, None]
            assert routed_total == n * 2
            t_dist = await jn.join_step("r1", pos, n, hidden + combined)
            dist_tokens.append(t_dist)

            pos += n
            cur_ref = [t_ref]
            cur_dist = [t_dist]

        assert ref_tokens == dist_tokens, f"Token mismatch: {ref_tokens} != {dist_tokens}"
        print("OK: Mixtral Top-2 distributed split matches single-process reference token-for-token:", ref_tokens)


if __name__ == "__main__":
    asyncio.run(run_equivalence())
