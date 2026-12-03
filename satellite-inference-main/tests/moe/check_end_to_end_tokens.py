"""Compare distributed greedy token IDs with a single-process full model."""
import asyncio
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from satlab.models.adapters.qwen3_moe import Qwen3MoeStage

ROOT = PROJECT / "models/Huihui-MoE-1B-A0.6B-SFT"


async def generate(stage, tokenizer, prompt, limit, eos, rid):
    text = tokenizer.apply_chat_template(
        [dict(role="user", content=prompt)],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    prompt_ids = tokenizer.encode(text, add_special_tokens=False)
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


async def main(run_dir):
    rows = [json.loads(line) for line in (run_dir / "responses.jsonl").read_text().splitlines() if line.strip()]
    generation = json.loads((ROOT / "generation_config.json").read_text())
    eos = generation.get("eos_token_id", tokenizer.eos_token_id)
    eos = set(eos if isinstance(eos, list) else [eos])
    stage = Qwen3MoeStage(1, {"layers": [28], "dtype": "bfloat16"}, str(ROOT))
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
    print(f"OK: {len(rows)} prompt(s) match token-for-token")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: check_end_to_end_tokens.py <run-dir>")
    tokenizer = AutoTokenizer.from_pretrained(ROOT, local_files_only=True)
    asyncio.run(main(Path(sys.argv[1])))
