"""Comprehensive analyzer for SpaceMoE multi-dataset, multi-split-layer, and Route 4 proxy runs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median


def _records(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _stats(values):
    if not values:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": round(mean(values), 3),
        "median": round(median(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def analyze_run(run_dir: Path):
    plan = json.loads((run_dir / "partition-plan.json").read_text(encoding="utf-8"))
    scenario_file = run_dir / "scenario.json"
    scenario = json.loads(scenario_file.read_text(encoding="utf-8")) if scenario_file.is_file() else {}
    responses = _records(run_dir / "responses.jsonl")
    events = _records(run_dir / "inference-events.jsonl")
    net_events = _records(run_dir / "network-events.jsonl") if (run_dir / "network-events.jsonl").is_file() else []

    moe = plan.get("moe") or {}
    splits = moe.get("splits") or (
        [{"layer": moe["layer"], "gateway": moe["gateway"], "experts": moe["experts"], "join": moe["join"]}]
        if "layer" in moe else []
    )
    split_layers = [int(s["layer"]) for s in splits]
    full_split = bool(moe.get("full_split", False))

    # Identify warmup vs evaluation responses
    eval_responses = [r for r in responses if not r.get("is_warmup")]
    warmup_ids = {r["request_id"] for r in responses if r.get("is_warmup")}
    eval_ids = {r["request_id"] for r in eval_responses}
    # If no explicit warmup marker, treat Request #1 as cold for warm-only aggregate
    cold_id = responses[0]["request_id"] if (responses and not warmup_ids) else None
    warm_eval_responses = [r for r in eval_responses if r["request_id"] != cold_id]
    warm_eval_ids = {r["request_id"] for r in warm_eval_responses}
    rid_to_dataset = {r["request_id"]: r.get("dataset", "default") for r in responses}

    def _active_prefill_ms(r):
        return float(r["ttft_ms"]) - float(r.get("queue_ms", 0.0))

    # Global & per-dataset response summaries
    global_summary = {
        "run": run_dir.name,
        "strategy": plan.get("strategy", "manual"),
        "execution_mode": scenario.get("execution_mode", "container_gpu"),
        "network_apply_mode": scenario.get("network_apply_mode", "serial"),
        "satellites": plan.get("active_satellites", 0) + plan.get("relay_satellites", 0),
        "active_satellites": plan.get("active_satellites"),
        "relay_satellites": plan.get("relay_satellites"),
        "split_layers": split_layers,
        "full_split": full_split,
        "total_requests": len(responses),
        "warmup_requests": len(warmup_ids),
        "eval_requests": len(eval_responses),
        "all_mean_ttft_ms": round(mean(r["ttft_ms"] for r in responses), 2) if responses else None,
        "eval_mean_ttft_ms": round(mean(r["ttft_ms"] for r in eval_responses), 2) if eval_responses else None,
        "eval_active_prefill_ttft_ms": _stats([_active_prefill_ms(r) for r in eval_responses]),
        "warm_active_prefill_ttft_ms": _stats([_active_prefill_ms(r) for r in warm_eval_responses]),
        "eval_tpot_ms": _stats([r["tpot_ms"] for r in eval_responses if r.get("tpot_ms") is not None]),
        "warm_tpot_ms": _stats([r["tpot_ms"] for r in warm_eval_responses if r.get("tpot_ms") is not None]),
        "total_generated_tokens_eval": sum(len(r["token_ids"]) for r in eval_responses),
        "mean_prompt_tokens_eval": round(mean(r["prompt_tokens"] for r in eval_responses), 2) if eval_responses else None,
    }

    by_dataset = defaultdict(list)
    for r in eval_responses:
        by_dataset[r.get("dataset", "default")].append(r)

    # Index events by (rid, pos, layer)
    routes_by_key = {}
    combines_by_key = {}
    experts_by_key = defaultdict(list)
    all_ipc_ms = []
    all_gpu_ms = []
    all_ipc_queue_ms = []
    peak_mem_by_node = {}
    role_by_node = {}

    for ev in events:
        kind = ev.get("event")
        node = ev.get("node")
        if kind == "ready":
            role_by_node[node] = ev.get("role", "pipeline")
            res = ev.get("resources") or {}
            if res.get("memory_peak_bytes"):
                peak_mem_by_node[node] = max(peak_mem_by_node.get(node, 0), int(res["memory_peak_bytes"]))
        elif kind == "release":
            if ev.get("memory_peak_bytes"):
                peak_mem_by_node[node] = max(peak_mem_by_node.get(node, 0), int(ev["memory_peak_bytes"]))
        if ev.get("ipc_ms") is not None and ev.get("id") in warm_eval_ids:
            all_ipc_ms.append(float(ev["ipc_ms"]))
        if ev.get("gpu_compute_ms") is not None and ev.get("id") in warm_eval_ids:
            all_gpu_ms.append(float(ev["gpu_compute_ms"]))
        if ev.get("ipc_queue_ms") is not None and ev.get("id") in warm_eval_ids:
            all_ipc_queue_ms.append(float(ev["ipc_queue_ms"]))

        rid = ev.get("id")
        if rid not in eval_ids:
            continue
        pos = ev.get("pos")
        layer = ev.get("layer")
        if layer is None and len(split_layers) == 1:
            layer = split_layers[0]
        if kind == "moe_route" and layer is not None:
            routes_by_key[(rid, pos, int(layer))] = ev
        elif kind == "moe_combine" and layer is not None:
            combines_by_key[(rid, pos, int(layer))] = ev
        elif kind == "expert_forward" and layer is not None:
            experts_by_key[(rid, pos, int(layer))].append(ev)

    # Per-split-layer stats (Prefill pos==0 vs warm Decode pos>0)
    per_layer_stats = {}
    for layer in split_layers:
        layer_out = {}
        for phase_name, is_prefill in (("prefill", True), ("warm_decode", False)):
            dispatches, ack_waits, comb_waits, combines, exp_max_cmps, exp_mean_cmps, ipcs = [], [], [], [], [], [], []
            for (rid, pos, lyr), rev in routes_by_key.items():
                if lyr != layer:
                    continue
                if is_prefill and pos != 0:
                    continue
                if not is_prefill and (pos == 0 or rid not in warm_eval_ids):
                    continue
                dispatches.append(float(rev["dispatch_ms"]))
                ack_waits.append(float(rev["ack_wait_ms"]))
                if rev.get("ipc_ms") is not None:
                    ipcs.append(float(rev["ipc_ms"]))
                cev = combines_by_key.get((rid, pos, lyr))
                if cev is not None:
                    comb_waits.append(float(cev["wait_ms"]))
                    combines.append(float(cev["combine_ms"]))
                eevs = experts_by_key.get((rid, pos, lyr), [])
                if eevs:
                    cmps = [float(e["compute_ms"]) for e in eevs]
                    exp_max_cmps.append(max(cmps))
                    exp_mean_cmps.extend(cmps)
            layer_out[phase_name] = {
                "dispatch_ms": _stats(dispatches),
                "ack_wait_ms": _stats(ack_waits),
                "combine_wait_ms": _stats(comb_waits),
                "combine_ms": _stats(combines),
                "expert_max_compute_ms": _stats(exp_max_cmps),
                "expert_compute_ms": _stats(exp_mean_cmps),
                "route_ipc_ms": _stats(ipcs),
            }
        per_layer_stats[str(layer)] = layer_out

    # Isolated contiguous split-layers closed-loop metric (especially for 2-layer split in Task 1)
    isolated_split = None
    if len(split_layers) >= 2 and not full_split:
        first_l, last_l = split_layers[0], split_layers[-1]
        isolated_split = {
            "split_layers": split_layers,
            "surrogate_split_layers_total_ms": (plan.get("spacemoe_metrics") or {}).get("surrogate_split_layers_total_ms"),
            "phases": {},
            "by_dataset_warm_decode": {},
        }
        ds_e2e = defaultdict(list)
        ds_net = defaultdict(list)
        for phase_name, is_prefill in (("prefill", True), ("warm_decode", False)):
            e2e_vals, cmp_vals, net_vals, net_ratio_vals = [], [], [], []
            for (rid, pos, lyr), rev_first in routes_by_key.items():
                if lyr != first_l:
                    continue
                if is_prefill and pos != 0:
                    continue
                if not is_prefill and (pos == 0 or rid not in warm_eval_ids):
                    continue
                cev_last = combines_by_key.get((rid, pos, last_l))
                if cev_last is None:
                    continue
                t_start = rev_first.get("start_ns")
                t_end = cev_last.get("combine_end_ns") or cev_last.get("ns")
                if t_start is None or t_end is None or t_end < t_start:
                    continue
                e2e_ms = (t_end - t_start) / 1e6
                cmp_ms = 0.0
                for sl in split_layers:
                    r_sl = routes_by_key.get((rid, pos, sl))
                    c_sl = combines_by_key.get((rid, pos, sl))
                    e_sl = experts_by_key.get((rid, pos, sl), [])
                    if r_sl is not None:
                        cmp_ms += float(r_sl.get("dispatch_ms", 0.0))
                    if c_sl is not None:
                        cmp_ms += float(c_sl.get("combine_ms", 0.0))
                    if e_sl:
                        cmp_ms += max(float(e.get("compute_ms", 0.0)) for e in e_sl)
                net_ms = max(0.0, e2e_ms - cmp_ms)
                e2e_vals.append(e2e_ms)
                cmp_vals.append(cmp_ms)
                net_vals.append(net_ms)
                if e2e_ms > 0:
                    net_ratio_vals.append(net_ms / e2e_ms)
                if not is_prefill:
                    ds = rid_to_dataset.get(rid, "default")
                    ds_e2e[ds].append(e2e_ms)
                    ds_net[ds].append(net_ms)
            surr = isolated_split["surrogate_split_layers_total_ms"]
            phase_rec = {
                "e2e_ms": _stats(e2e_vals),
                "compute_ms": _stats(cmp_vals),
                "pure_network_ms": _stats(net_vals),
                "network_share_mean": round(mean(net_ratio_vals), 4) if net_ratio_vals else None,
                "network_share_median": round(median(net_ratio_vals), 4) if net_ratio_vals else None,
            }
            if surr is not None and net_vals:
                phase_rec["surrogate_vs_pure_net_median_err_pct"] = round(
                    100.0 * (median(net_vals) - surr) / max(1e-9, surr), 2
                )
                phase_rec["surrogate_vs_pure_net_mean_err_pct"] = round(
                    100.0 * (mean(net_vals) - surr) / max(1e-9, surr), 2
                )
            isolated_split["phases"][phase_name] = phase_rec
        for ds in sorted(ds_e2e):
            isolated_split["by_dataset_warm_decode"][ds] = {
                "e2e_ms": _stats(ds_e2e[ds]),
                "pure_network_ms": _stats(ds_net[ds]),
            }

    # Per-dataset table
    per_dataset = {}
    for ds_name in sorted(by_dataset):
        rows = by_dataset[ds_name]
        warm_rows = [r for r in rows if r["request_id"] in warm_eval_ids]
        tpots = [r["tpot_ms"] for r in rows if r.get("tpot_ms") is not None]
        warm_tpots = [r["tpot_ms"] for r in warm_rows if r.get("tpot_ms") is not None]
        entry = {
            "requests": len(rows),
            "mean_prompt_tokens": round(mean(r["prompt_tokens"] for r in rows), 1),
            "generated_tokens": sum(len(r["token_ids"]) for r in rows),
            "ttft_ms": _stats([float(r["ttft_ms"]) for r in rows]),
            "active_prefill_ttft_ms": _stats([_active_prefill_ms(r) for r in rows]),
            "tpot_ms": _stats(tpots),
            "warm_tpot_ms": _stats(warm_tpots),
        }
        if isolated_split and ds_name in isolated_split["by_dataset_warm_decode"]:
            entry["split_layers_warm_decode"] = isolated_split["by_dataset_warm_decode"][ds_name]
        per_dataset[ds_name] = entry

    # Network apply() stats & cgroup memory peak stats by role
    route_apply_ms = [
        (e["routes_installed_ns"] - e["start_ns"]) / 1e6
        for e in net_events if e.get("event") == "routes" and e.get("start_ns") and e.get("routes_installed_ns")
    ]
    links_apply_ms = [
        (e["links_applied_ns"] - e["start_ns"]) / 1e6
        for e in net_events if e.get("event") == "routes" and e.get("start_ns") and e.get("links_applied_ns")
    ]
    fib_install_ms = [
        (e["routes_installed_ns"] - e["links_applied_ns"]) / 1e6
        for e in net_events if e.get("event") == "routes" and e.get("links_applied_ns") and e.get("routes_installed_ns")
    ]
    mem_by_role = defaultdict(list)
    for node, peak_b in peak_mem_by_node.items():
        mem_by_role[role_by_node.get(node, "unknown")].append(peak_b / (1024 * 1024))

    return {
        "summary": global_summary,
        "planner_metrics": plan.get("spacemoe_metrics"),
        "per_dataset": per_dataset,
        "per_split_layer": per_layer_stats,
        "isolated_split_layers": isolated_split,
        "proxy_ipc": {
            "ipc_ms": _stats(all_ipc_ms),
            "gpu_compute_ms": _stats(all_gpu_ms),
            "ipc_queue_ms": _stats(all_ipc_queue_ms),
        } if all_ipc_ms else None,
        "network_refresh": {
            "network_apply_mode": scenario.get("network_apply_mode", "serial"),
            "route_snapshots": len(route_apply_ms),
            "apply_total_ms": _stats(route_apply_ms),
            "links_apply_ms": _stats(links_apply_ms),
            "fib_install_ms": _stats(fib_install_ms),
        },
        "cgroup_memory_peak_mib_by_role": {
            role: _stats(vals) for role, vals in sorted(mem_by_role.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    report = analyze_run(args.run_dir)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
