"""Profile empirical per-layer expert activation probabilities Pi = Pr(i in S_hat) on a real MoE checkpoint."""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from satlab.inference.scheduler import encode_user_prompt
from satlab.models.registry import adapter_type, load_stage

DEFAULT_CALIBRATION_PROMPTS = [
    "Explain how low-Earth-orbit laser inter-satellite links route data packets across orbital planes.",
    "Write a concise Python function that computes shortest paths in an undirected weighted graph using Dijkstra.",
    "List five key differences between prime numbers and composite numbers with short examples.",
    "Describe why solar panels in space harvest energy more consistently than ground-based photovoltaic arrays.",
    "Summarize Newton's laws of motion and give one everyday application for each law.",
    "How does key-value caching reduce computational complexity during autoregressive transformer decoding?",
    "Compare freshwater ecosystems and marine ecosystems in terms of salinity and biodiversity.",
    "Calculate the step-by-step product of 24 and 17 and verify the result by division.",
]


async def profile_checkpoint(
    model_path: Path,
    prompts: list[str],
    *,
    max_new_tokens: int = 24,
    phase: str = "all",
    dtype: str = "bfloat16",
    max_context: int = 512,
):
    model_path = model_path.expanduser().resolve()
    meta = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    kind = adapter_type(meta)
    if kind not in ("mixtral", "qwen3_moe"):
        raise ValueError(f"Activation profiling requires an MoE model_type, got {kind!r}")
    num_layers = int(meta["num_hidden_layers"])
    num_experts = int(meta.get("num_experts") or meta.get("num_local_experts"))
    top_k = int(meta.get("num_experts_per_tok", 1))

    cfg = {"layers": [num_layers], "dtype": dtype, "max_context": max_context}
    stage = load_stage(kind, "pipeline", 1, 1, cfg, model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    gen_file = model_path / "generation_config.json"
    gen = json.loads(gen_file.read_text(encoding="utf-8")) if gen_file.exists() else {}
    eos = gen.get("eos_token_id", tokenizer.eos_token_id)
    eos_set = set(eos if isinstance(eos, list) else ([eos] if eos is not None else []))

    counts = {layer_idx + 1: [0] * num_experts for layer_idx in range(num_layers)}
    tokens_seen = {layer_idx + 1: 0 for layer_idx in range(num_layers)}
    current_step_is_prefill = {"value": True}

    handles = []
    for layer_idx, layer_mod in enumerate(stage.layers):
        moe_block = getattr(layer_mod, "block_sparse_moe", None) or getattr(layer_mod, "mlp")
        gate_mod = moe_block.gate

        def make_hook(one_based_layer):
            def _hook(_module, _inputs, outputs):
                if phase == "prefill" and not current_step_is_prefill["value"]:
                    return
                if phase == "decode" and current_step_is_prefill["value"]:
                    return
                indices = outputs[2].detach().cpu()
                n_tok = int(indices.shape[0])
                tokens_seen[one_based_layer] += n_tok
                for exp_id in range(num_experts):
                    counts[one_based_layer][exp_id] += int((indices == exp_id).sum().item())

            return _hook

        handles.append(gate_mod.register_forward_hook(make_hook(layer_idx + 1)))

    try:
        for idx, prompt in enumerate(prompts):
            prompt_ids = encode_user_prompt(tokenizer, prompt)
            if len(prompt_ids) + max_new_tokens > max_context:
                prompt_ids = prompt_ids[: max(1, max_context - max_new_tokens)]
            rid = f"calib-{idx}"
            current_step_is_prefill["value"] = True
            tok = await stage.step(rid, 0, len(prompt_ids), prompt_ids)
            pos = len(prompt_ids)
            generated = [tok]
            while tok not in eos_set and len(generated) < max_new_tokens:
                current_step_is_prefill["value"] = False
                tok = await stage.step(rid, pos, 1, [tok])
                pos += 1
                generated.append(tok)
            stage.cache.pop(rid, None)
    finally:
        for h in handles:
            h.remove()

    layers_out = {}
    for layer_1b in range(1, num_layers + 1):
        n_tok = max(1, tokens_seen[layer_1b])
        c_list = counts[layer_1b]
        # Pi = Pr(i in S_hat) in [0, 1], summing to top_k across i=0..I-1
        probs = [c / n_tok for c in c_list]
        shares = [c / max(1, sum(c_list)) for c in c_list]
        layers_out[str(layer_1b)] = {
            "tokens": tokens_seen[layer_1b],
            "counts": c_list,
            "probabilities": [round(p, 6) for p in probs],
            "shares": [round(s, 6) for s in shares],
        }

    return {
        "model_path": model_path.name,
        "model_type": kind,
        "num_hidden_layers": num_layers,
        "num_experts": num_experts,
        "top_k": top_k,
        "phase": phase,
        "prompts_count": len(prompts),
        "max_new_tokens": max_new_tokens,
        "layers": layers_out,
    }


def load_prompts(requests_path: Path | None) -> list[str]:
    if requests_path is None:
        return list(DEFAULT_CALIBRATION_PROMPTS)
    prompts = []
    for line in requests_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompts.append(row["prompt"])
    if not prompts:
        raise ValueError(f"No prompts found in {requests_path}")
    return prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local MoE checkpoint directory")
    parser.add_argument("--requests", type=Path, help="optional JSONL workload file; defaults to built-in calibration prompts")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--phase", choices=("all", "prefill", "decode"), default="all")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--max-context", type=int, default=512)
    parser.add_argument("--out", type=Path, required=True, help="output JSON path")
    args = parser.parse_args()

    prompts = load_prompts(args.requests)
    profile = asyncio.run(
        profile_checkpoint(
            args.model,
            prompts,
            max_new_tokens=args.max_new_tokens,
            phase=args.phase,
            dtype=args.dtype,
            max_context=args.max_context,
        )
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved activation profile ({profile['model_type']}, L={profile['num_hidden_layers']}, "
          f"E={profile['num_experts']}, K={profile['top_k']}) to {args.out}")


if __name__ == "__main__":
    main()
