import asyncio
import sys
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from satlab.models.adapters.qwen3_moe import (
    Qwen3MoeRouterStage,
    Qwen3MoeExpertStage,
    Qwen3MoeJoinStage,
)

ROOT = PROJECT / "models/Huihui-MoE-1B-A0.6B-SFT"
CFG = {
    "layers": [6, 7, 1, 5, 5, 4],
    "dtype": "bfloat16",
    "moe": {"layer": 14, "gateway": 3, "experts": [4, 5, 6], "join": 7,
            "num_experts": 3, "top_k": 1},
}


async def main():
    router = Qwen3MoeRouterStage(3, CFG, ROOT)
    experts = {node: Qwen3MoeExpertStage(node, CFG, ROOT) for node in (4, 5, 6)}
    join = Qwen3MoeJoinStage(4, CFG, ROOT)
    x = torch.randn(1, 8, router.config.hidden_size, device="cuda", dtype=torch.bfloat16)
    payload = x.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    hidden, z, scores, indices = await router.step("r1", 0, 8, payload)
    output = torch.zeros(1, 8, router.config.hidden_size, device="cuda", dtype=torch.bfloat16)
    for expert_index, node in enumerate((4, 5, 6)):
        mask = indices == expert_index
        if not bool(mask.any()):
            continue
        tokens, slots = torch.where(mask)
        rows = z[0, tokens].contiguous().view(torch.uint8).cpu().numpy().tobytes()
        expert = experts[node]
        y_bytes = expert.expert_step(rows, len(tokens), router.config.hidden_size)
        y = torch.frombuffer(bytearray(y_bytes), dtype=torch.bfloat16).reshape(
            len(tokens), router.config.hidden_size).to("cuda")
        output[0, tokens] += y * scores[tokens, slots, None]
    result = await join.join_step("r1", 0, 8, hidden + output)
    print("router", hidden.shape, z.shape, scores.shape, indices.shape)
    print("join output bytes", len(result))


if __name__ == "__main__":
    asyncio.run(main())
