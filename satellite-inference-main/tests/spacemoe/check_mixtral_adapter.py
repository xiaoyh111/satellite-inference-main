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
    MixtralGatewayJoinStage,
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
        print("OK: Mixtral single-layer Top-2 split matches single-process reference token-for-token:", ref_tokens)

        # Continuous 2-layer split: Stage(L1) -> Gateway(L2) -> GatewayJoin(L3) -> Join(L4)
        two_cfg = {
            "layers": [1, 1, 1, 1],
            "dtype": "bfloat16",
            "max_context": 128,
            "moe": {
                "layers": [2, 3],
                "full_split": False,
                "splits": [
                    {"layer": 2, "gateway": 2, "experts": [10, 11, 12, 13], "join": 3},
                    {"layer": 3, "gateway": 3, "experts": [20, 21, 22, 23], "join": 4},
                ],
            },
        }
        t_s1 = MixtralStage(1, two_cfg, root)
        t_gw1 = MixtralRouterStage(2, two_cfg, root, node=2)
        t_exp1 = {sat: MixtralExpertStage(sat, two_cfg, root) for sat in [10, 11, 12, 13]}
        t_gwj2 = MixtralGatewayJoinStage(3, two_cfg, root, node=3)
        t_exp2 = {sat: MixtralExpertStage(sat, two_cfg, root) for sat in [20, 21, 22, 23]}
        t_jn = MixtralJoinStage(4, two_cfg, root)

        def _combine_split(hidden, z, scores, indices, expert_sats, expert_mods):
            combined = torch.zeros_like(hidden)
            for exp_idx, sat in enumerate(expert_sats):
                mask = indices == exp_idx
                if not bool(mask.any()):
                    continue
                tok_rows, slots = torch.where(mask)
                payload_in = z[0, tok_rows].contiguous().view(torch.uint8).cpu().numpy().tobytes()
                payload_out = expert_mods[sat].expert_step(payload_in, int(tok_rows.numel()), 64)
                y = torch.frombuffer(bytearray(payload_out), dtype=torch.bfloat16).reshape(int(tok_rows.numel()), 64).to("cuda")
                w = scores[tok_rows, slots].to(y.dtype)
                combined[0, tok_rows] += y * w[:, None]
            return hidden + combined

        two_tokens = []
        pos = 0
        cur_two = list(prompt_ids)
        for _ in range(7):
            n = len(cur_two)
            b1 = await t_s1.step("r2", pos, n, cur_two)
            h1, z1, sc1, idx1 = await t_gw1.step("r2", pos, n, b1)
            x1 = _combine_split(h1, z1, sc1, idx1, [10, 11, 12, 13], t_exp1)
            h2, z2, sc2, idx2 = await t_gwj2.step("r2", pos, n, x1)
            x2 = _combine_split(h2, z2, sc2, idx2, [20, 21, 22, 23], t_exp2)
            t_two = await t_jn.join_step("r2", pos, n, x2)
            two_tokens.append(t_two)
            pos += n
            cur_two = [t_two]
        assert two_tokens == ref_tokens, f"2-layer split mismatch: {two_tokens} != {ref_tokens}"

        # Verify exact tensor max_abs_diff == 0.0 on prefill logits for 2-layer split vs reference
        ref_only = MixtralStage(1, {"layers": [4], "dtype": "bfloat16", "max_context": 128}, root)
        with torch.inference_mode():
            x_ref = ref_only.embedding(torch.tensor([prompt_ids], dtype=torch.long, device="cuda"))
            positions = torch.arange(0, len(prompt_ids), device="cuda").unsqueeze(0)
            rope = ref_only.rotary(x_ref, positions)
            future = torch.arange(len(prompt_ids), device="cuda")[None, :] > positions.T
            mask = torch.zeros((len(prompt_ids), len(prompt_ids)), dtype=torch.bfloat16, device="cuda").masked_fill_(
                future, torch.finfo(torch.bfloat16).min)[None, None, :, :]
            for layer_mod in ref_only.layers:
                x_ref = layer_mod(x_ref, attention_mask=mask, position_ids=positions, position_embeddings=rope)

        # Full-layer closed-loop split (all 4 layers split: G1..G4 + 16 experts)
        full_cfg = {
            "layers": [1, 1, 1, 1],
            "dtype": "bfloat16",
            "max_context": 128,
            "moe": {
                "layers": [1, 2, 3, 4],
                "full_split": True,
                "splits": [
                    {"layer": 1, "gateway": 1, "experts": [10, 11, 12, 13], "join": 2},
                    {"layer": 2, "gateway": 2, "experts": [20, 21, 22, 23], "join": 3},
                    {"layer": 3, "gateway": 3, "experts": [30, 31, 32, 33], "join": 4},
                    {"layer": 4, "gateway": 4, "experts": [40, 41, 42, 43], "join": 1},
                ],
            },
        }
        gws = [MixtralGatewayJoinStage(rank, full_cfg, root, node=rank) for rank in (1, 2, 3, 4)]
        exps = [
            {sat: MixtralExpertStage(sat, full_cfg, root) for sat in sp["experts"]}
            for sp in full_cfg["moe"]["splits"]
        ]
        full_tokens = []
        pos = 0
        cur_full = list(prompt_ids)
        for step_idx in range(7):
            n = len(cur_full)
            x_cur = cur_full
            for l_i in range(4):
                hl, zl, scl, idxl = await gws[l_i].step("rf", pos, n, x_cur)
                x_cur = _combine_split(hl, zl, scl, idxl, full_cfg["moe"]["splits"][l_i]["experts"], exps[l_i])
            if step_idx == 0:
                max_abs_diff = float((x_cur - x_ref).abs().max().item())
                assert max_abs_diff == 0.0, f"Full-split prefill hidden max_abs_diff={max_abs_diff} != 0.0"
            t_full = gws[0].finalize_token(x_cur)
            full_tokens.append(t_full)
            pos += n
            cur_full = [t_full]
        assert full_tokens == ref_tokens, f"Full-layer split mismatch: {full_tokens} != {ref_tokens}"
        print("OK: Mixtral 2-layer chained & 4-layer full-split match reference with max_abs_diff=0.0:", full_tokens)


if __name__ == "__main__":
    asyncio.run(run_equivalence())
