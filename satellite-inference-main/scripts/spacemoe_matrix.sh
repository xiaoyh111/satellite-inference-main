#!/usr/bin/env bash
# Run the 48-satellite SpaceMoE real-container comparison matrix one strategy at a time.
# Usage: sudo -v; bash scripts/spacemoe_matrix.sh <experiment.yaml> [strategy ...]
set -euo pipefail
cd "$(dirname "$0")/.."
cfg=${1:?usage: spacemoe_matrix.sh <experiment.yaml> [strategy ...]}
shift
strategies=("$@")
[ ${#strategies[@]} -gt 0 ] || strategies=(spacemoe rand_intra_cg rand_intra rand_place)
py=runtime/worker/python/bin/python
summary=runtime/spacemoe-matrix-$(date -u +%Y%m%dT%H%M%SZ).tsv
printf 'strategy\trun\tmean_ttft_ms\tmean_tpot_ms\twarm_tpot_ms\tdecode_combine_wait_median_ms\tgpu_mib\n' > "$summary"
for strat in "${strategies[@]}"; do
  echo "================ STRATEGY: $strat ================"
  sudo ./satctl run --config "$cfg" --strategy "$strat"
  run=$(cat runtime/active-run)
  run_dir="runtime/runs/$run"
  gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)
  ./satctl verify "$run_dir"
  PYTHONPATH=. "$py" tools/analyze_moe_run.py "$run_dir"
  PYTHONPATH=. "$py" - "$run_dir" "$strat" "$gpu" >> "$summary" <<'EOF'
import json, statistics, sys
run_dir, strat, gpu = sys.argv[1:4]
m = json.load(open(f"{run_dir}/metrics.json"))
rows = [json.loads(l) for l in open(f"{run_dir}/responses.jsonl")]
warm = [r["tpot_ms"] for r in rows[1:] if r.get("tpot_ms")]
ev = [json.loads(l) for l in open(f"{run_dir}/inference-events.jsonl")]
waits = [e["wait_ms"] for e in ev if e.get("event") == "moe_combine" and e.get("n") == 1]
print("\t".join(map(str, [strat, run_dir.rsplit("/", 1)[-1], round(m["mean_ttft_ms"], 1),
      round(m["mean_request_tpot_ms"], 1), round(statistics.mean(warm), 1) if warm else "",
      round(statistics.median(waits), 1) if waits else "", gpu])))
EOF
  sudo ./satctl down
done
echo "--- summary: $summary ---"
cat "$summary"
