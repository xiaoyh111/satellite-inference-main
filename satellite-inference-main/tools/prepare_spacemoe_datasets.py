"""Download, cache, and format the 8 standard SpaceMoE paper benchmarks with strict train/eval separation.

Paper benchmarks (Sec. VII-A2 & Table II):
  1. OpenBookQA  (allenai/openbookqa, main)
  2. PIQA        (baber/piqa)
  3. ARC-E       (allenai/ai2_arc, ARC-Easy)
  4. ARC-C       (allenai/ai2_arc, ARC-Challenge)
  5. WinoGrande  (allenai/winogrande, winogrande_xl)
  6. BoolQ       (google/boolq)
  7. SciQ        (allenai/sciq)
  8. HellaSwag   (Rowan/hellaswag)
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq


DATASET_SPECS = [
    {
        "name": "openbookqa",
        "display": "OpenBookQA",
        "repo": "allenai/openbookqa",
        "calib_file": "main/train-00000-of-00001.parquet",
        "eval_file": "main/test-00000-of-00001.parquet",
        "calib_split": "train",
        "eval_split": "test",
    },
    {
        "name": "piqa",
        "display": "PIQA",
        "repo": "baber/piqa",
        "calib_file": "piqa_train.parquet",
        "eval_file": "piqa_validation.parquet",
        "calib_split": "train",
        "eval_split": "validation",
    },
    {
        "name": "arc_easy",
        "display": "ARC-E",
        "repo": "allenai/ai2_arc",
        "calib_file": "ARC-Easy/train-00000-of-00001.parquet",
        "eval_file": "ARC-Easy/test-00000-of-00001.parquet",
        "calib_split": "train",
        "eval_split": "test",
    },
    {
        "name": "arc_challenge",
        "display": "ARC-C",
        "repo": "allenai/ai2_arc",
        "calib_file": "ARC-Challenge/train-00000-of-00001.parquet",
        "eval_file": "ARC-Challenge/test-00000-of-00001.parquet",
        "calib_split": "train",
        "eval_split": "test",
    },
    {
        "name": "winogrande",
        "display": "WinoGrande",
        "repo": "allenai/winogrande",
        "calib_file": "winogrande_xl/train-00000-of-00001.parquet",
        "eval_file": "winogrande_xl/validation-00000-of-00001.parquet",
        "calib_split": "train",
        "eval_split": "validation",
    },
    {
        "name": "boolq",
        "display": "BoolQ",
        "repo": "google/boolq",
        "calib_file": "data/train-00000-of-00001.parquet",
        "eval_file": "data/validation-00000-of-00001.parquet",
        "calib_split": "train",
        "eval_split": "validation",
    },
    {
        "name": "sciq",
        "display": "SciQ",
        "repo": "allenai/sciq",
        "calib_file": "data/train-00000-of-00001.parquet",
        "eval_file": "data/test-00000-of-00001.parquet",
        "calib_split": "train",
        "eval_split": "test",
    },
    {
        "name": "hellaswag",
        "display": "HellaSwag",
        "repo": "Rowan/hellaswag",
        "calib_file": "data/train-00000-of-00001.parquet",
        "eval_file": "data/validation-00000-of-00001.parquet",
        "calib_split": "train",
        "eval_split": "validation",
    },
]

WARMUP_PROMPT = (
    "Answer the following multiple-choice science question.\n"
    "Question: Which force keeps low-Earth-orbit satellites moving in circular paths around Earth?\n"
    "Choices:\n"
    "A. Gravity\n"
    "B. Friction\n"
    "C. Magnetism\n"
    "D. Buoyancy\n"
    "Answer:"
)


def _clean(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _truncate_words(text, max_words):
    words = _clean(text).split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + "..."


def format_row(name, row, idx):
    if name == "openbookqa":
        stem = _clean(row["question_stem"])
        choices = row["choices"]
        labels = list(choices["label"])
        texts = list(choices["text"])
        lines = [f"{lab}. {_clean(txt)}" for lab, txt in zip(labels, texts)]
        prompt = (
            "Answer the following multiple-choice science question.\n"
            f"Question: {stem}\n"
            "Choices:\n" + "\n".join(lines) + "\nAnswer:"
        )
        return prompt, str(row.get("answerKey", ""))

    if name == "piqa":
        goal = _clean(row["goal"])
        s1 = _truncate_words(row["sol1"], 60)
        s2 = _truncate_words(row["sol2"], 60)
        prompt = (
            "Choose the more plausible physical solution.\n"
            f"Question: {goal}\n"
            "Choices:\n"
            f"A. {s1}\n"
            f"B. {s2}\n"
            "Answer:"
        )
        lab = row.get("label")
        ans = "A" if lab == 0 else ("B" if lab == 1 else str(lab))
        return prompt, ans

    if name in ("arc_easy", "arc_challenge"):
        q = _clean(row["question"])
        choices = row["choices"]
        labels = list(choices["label"])
        texts = list(choices["text"])
        lines = [f"{lab}. {_truncate_words(txt, 40)}" for lab, txt in zip(labels, texts)]
        prompt = (
            "Answer the following multiple-choice science question.\n"
            f"Question: {q}\n"
            "Choices:\n" + "\n".join(lines) + "\nAnswer:"
        )
        return prompt, str(row.get("answerKey", ""))

    if name == "winogrande":
        sent = _clean(row["sentence"])
        o1 = _clean(row["option1"])
        o2 = _clean(row["option2"])
        prompt = (
            "Fill in the blank '_' in the sentence with the better option.\n"
            f"Sentence: {sent}\n"
            "Choices:\n"
            f"A. {o1}\n"
            f"B. {o2}\n"
            "Answer:"
        )
        raw_ans = str(row.get("answer", ""))
        ans = "A" if raw_ans == "1" else ("B" if raw_ans == "2" else raw_ans)
        return prompt, ans

    if name == "boolq":
        passage = _truncate_words(row["passage"], 150)
        q = _clean(row["question"]).rstrip("?")
        prompt = (
            "Read the passage and answer the yes/no question.\n"
            f"Passage: {passage}\n"
            f"Question: {q}?\n"
            "Answer (Yes or No):"
        )
        ans = "Yes" if bool(row.get("answer")) else "No"
        return prompt, ans

    if name == "sciq":
        support = _truncate_words(row.get("support", ""), 110)
        q = _clean(row["question"])
        opts = [
            ("correct", _clean(row["correct_answer"])),
            ("d1", _clean(row["distractor1"])),
            ("d2", _clean(row["distractor2"])),
            ("d3", _clean(row["distractor3"])),
        ]
        rng = random.Random(f"sciq:{idx}:{q}")
        rng.shuffle(opts)
        letters = ["A", "B", "C", "D"]
        ans = ""
        lines = []
        for letter, (tag, text) in zip(letters, opts):
            lines.append(f"{letter}. {text}")
            if tag == "correct":
                ans = letter
        ctx_line = f"Context: {support}\n" if support else ""
        prompt = (
            "Answer the following science question.\n"
            f"{ctx_line}"
            f"Question: {q}\n"
            "Choices:\n" + "\n".join(lines) + "\nAnswer:"
        )
        return prompt, ans

    if name == "hellaswag":
        activity = _clean(row.get("activity_label", ""))
        ctx = _truncate_words(row.get("ctx", ""), 90)
        endings = [_truncate_words(e, 45) for e in list(row["endings"])]
        letters = ["A", "B", "C", "D"]
        lines = [f"{lab}. {txt}" for lab, txt in zip(letters, endings)]
        prompt = (
            "Choose the most plausible continuation for the scenario.\n"
            f"Topic: {activity}\n"
            f"Context: {ctx}\n"
            "Choices:\n" + "\n".join(lines) + "\nAnswer:"
        )
        raw_lab = str(row.get("label", ""))
        ans = letters[int(raw_lab)] if raw_lab.isdigit() and int(raw_lab) < 4 else raw_lab
        return prompt, ans

    raise ValueError(f"Unsupported dataset {name!r}")


def _sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sample_formatted(name, table_path: Path, count: int, seed: int, split_label: str):
    table = pq.read_table(table_path)
    rows = table.to_pylist()
    rng = random.Random(f"{seed}:{name}:{split_label}")
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    out = []
    seen_prompts = set()
    for idx in indices:
        prompt, ans = format_row(name, rows[idx], idx)
        if not prompt.strip() or prompt in seen_prompts:
            continue
        # Keep every prompt safely within 512-token context across both tokenizers
        if len(prompt.split()) > 240:
            continue
        seen_prompts.add(prompt)
        out.append({
            "dataset": name,
            "split": split_label,
            "sample_id": f"{name}-{split_label}-{idx}",
            "prompt": prompt,
            "reference_answer": ans,
        })
        if len(out) >= count:
            break
    if len(out) < count:
        raise RuntimeError(f"{name}/{split_label} yielded only {len(out)} valid rows (< {count})")
    return out


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="cache & output root (e.g. runtime/datasets/spacemoe-8bench)")
    parser.add_argument("--calib-per-dataset", type=int, default=16, help="train samples per dataset for activation profiling")
    parser.add_argument("--eval-per-dataset", type=int, default=8, help="eval samples per dataset for online benchmark")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    args = parser.parse_args()

    os.environ["HF_ENDPOINT"] = args.endpoint
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    out_dir = args.out_dir.expanduser().resolve()
    raw_dir = out_dir / "raw"
    calib_dir = out_dir / "calibration"
    eval_dir = out_dir / "eval"
    for d in (raw_dir, calib_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    all_calib = []
    all_eval_base = []
    manifest_datasets = []

    for spec in DATASET_SPECS:
        name = spec["name"]
        ds_raw = raw_dir / name
        ds_raw.mkdir(parents=True, exist_ok=True)
        print(f"[download] {spec['display']} ({spec['repo']}) ...", flush=True)
        calib_pq = Path(hf_hub_download(
            repo_id=spec["repo"],
            filename=spec["calib_file"],
            repo_type="dataset",
            local_dir=str(ds_raw),
            endpoint=args.endpoint,
        ))
        eval_pq = Path(hf_hub_download(
            repo_id=spec["repo"],
            filename=spec["eval_file"],
            repo_type="dataset",
            local_dir=str(ds_raw),
            endpoint=args.endpoint,
        ))
        calib_rows = _sample_formatted(name, calib_pq, args.calib_per_dataset, args.seed, spec["calib_split"])
        eval_rows = _sample_formatted(name, eval_pq, args.eval_per_dataset, args.seed + 100, spec["eval_split"])

        # Assert strict disjointness between calibration and evaluation prompts
        overlap = {r["prompt"] for r in calib_rows} & {r["prompt"] for r in eval_rows}
        if overlap:
            raise RuntimeError(f"Leakage detected in {name}: {len(overlap)} overlapping prompts")

        _write_jsonl(calib_dir / f"{name}.jsonl", calib_rows)
        _write_jsonl(eval_dir / f"{name}.jsonl", eval_rows)
        all_calib.extend(calib_rows)
        all_eval_base.extend(eval_rows)
        manifest_datasets.append({
            "name": name,
            "display": spec["display"],
            "repo": spec["repo"],
            "calib_file": spec["calib_file"],
            "calib_split": spec["calib_split"],
            "calib_count": len(calib_rows),
            "calib_parquet_sha256": _sha256(calib_pq),
            "eval_file": spec["eval_file"],
            "eval_split": spec["eval_split"],
            "eval_count": len(eval_rows),
            "eval_parquet_sha256": _sha256(eval_pq),
            "mean_eval_words": round(sum(len(r["prompt"].split()) for r in eval_rows) / len(eval_rows), 1),
        })

    _write_jsonl(calib_dir / "all_8datasets_calib.jsonl", all_calib)

    # Combined online evaluation workloads (1 warmup + 8*eval_per_dataset prompts, sequential pacing via arrival_ms=null)
    for tok_budget in (16, 12):
        combined = [{
            "arrival_ms": None,
            "dataset": "warmup",
            "sample_id": "warmup-0",
            "is_warmup": True,
            "prompt": WARMUP_PROMPT,
            "max_new_tokens": tok_budget,
        }]
        for r in all_eval_base:
            combined.append({
                "arrival_ms": None,
                "dataset": r["dataset"],
                "sample_id": r["sample_id"],
                "is_warmup": False,
                "prompt": r["prompt"],
                "max_new_tokens": tok_budget,
            })
        _write_jsonl(eval_dir / f"all_8datasets_eval_{tok_budget}tok.jsonl", combined)

    manifest = {
        "endpoint": args.endpoint,
        "seed": args.seed,
        "calib_per_dataset": args.calib_per_dataset,
        "eval_per_dataset": args.eval_per_dataset,
        "total_calib_prompts": len(all_calib),
        "total_eval_prompts": len(all_eval_base),
        "datasets": manifest_datasets,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"OK: prepared 8 datasets ({len(all_calib)} calib + {len(all_eval_base)} eval prompts) under {out_dir}")


if __name__ == "__main__":
    main()
