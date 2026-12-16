"""Compare distributed greedy token IDs with a single-process full model."""
import asyncio
import json
import os
import sys
from pathlib import Path

# Inherit cuBLAS workspace config from scenario.json before CUDA initialization so GEMM kernels match identically.
if len(sys.argv) in (2, 3):
    _scen_file = Path(sys.argv[1]) / "scenario.json"
    if _scen_file.is_file():
        _wenv = json.loads(_scen_file.read_text(encoding="utf-8")).get("worker_env") or {}
        if "CUBLAS_WORKSPACE_CONFIG" in _wenv and "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = str(_wenv["CUBLAS_WORKSPACE_CONFIG"])

import torch
from transformers import AutoTokenizer

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from satlab.inference.scheduler import encode_user_prompt
from satlab.models.registry import adapter_type, load_stage

DEFAULT_ROOT = PROJECT / "models/Huihui-MoE-1B-A0.6B-SFT"


async def generate(stage, tokenizer, prompt, limit, eos, rid):
    prompt_ids = encode_user_prompt(tokenizer, prompt)
    output = []
    pos = len(prompt_ids)
    token = await stage.step(rid, 0, len(prompt_ids), prompt_ids)
    while True:
        output.append(token)
        if token in eos or len(output) >= limit:
            break
        token = await stage.step(rid, pos, 1, [token])
        pos += 1
    return output


async def main(run_dir, model_override=None):
    scenario_file = run_dir / "scenario.json"
    if model_override is not None:
        root = Path(model_override)
        max_ctx = 512
        dtype = "bfloat16"
    elif scenario_file.is_file():
        scen = json.loads(scenario_file.read_text(encoding="utf-8"))
        root = Path(scen["model_path"])
        max_ctx = scen.get("max_context", 512)
        dtype = scen.get("dtype", "bfloat16")
    else:
        root = DEFAULT_ROOT
        max_ctx = 512
        dtype = "bfloat16"
    meta = json.loads((root / "config.json").read_text(encoding="utf-8"))
    kind = adapter_type(meta)
    num_layers = int(meta["num_hidden_layers"])
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    rows = [json.loads(line) for line in (run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    gen_file = root / "generation_config.json"
    generation = json.loads(gen_file.read_text(encoding="utf-8")) if gen_file.exists() else {}
    eos = generation.get("eos_token_id", tokenizer.eos_token_id)
    eos = set(eos if isinstance(eos, list) else ([eos] if eos is not None else []))
    stage = load_stage(kind, "pipeline", 1, 1, {"layers": [num_layers], "dtype": dtype, "max_context": max_ctx}, str(root))
    mismatches = 0
    for index, row in enumerate(rows):
        expected = row["token_ids"]
        actual = await generate(stage, tokenizer, row["prompt"], len(expected), eos,
                                f"reference-{index}")
        same = actual == expected
        print(f"{'MATCH' if same else 'MISMATCH'} {row['prompt']!r}")
        print(f"  expected: {expected}")
        print(f"  actual:   {actual}")
        mismatches += 0 if same else 1
    if mismatches:
        raise SystemExit(f"{mismatches} prompt(s) differ")
    print(f"OK: {len(rows)} prompt(s) match token-for-token ({kind})")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        raise SystemExit("usage: check_end_to_end_tokens.py <run-dir> [model-path]")
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) == 3 else None))
