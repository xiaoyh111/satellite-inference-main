"""Check a completed, unmodified satctl run using its archived measurements."""
from collections import Counter
from itertools import zip_longest
import json
from math import ceil, isclose
from pathlib import Path

from satlab.resources.limits import parse_cpuset_ids
from satlab.simulation.replay import link_state


def verify(directory: Path):
    def records(name):
        with (directory / name).open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)

    def check(condition, message):
        if not condition:
            raise ValueError(f"{directory.name}: {message}")

    plan = json.loads((directory / "partition-plan.json").read_text())
    scenario_path = directory / "scenario.json"
    scenario = json.loads(scenario_path.read_text()) if scenario_path.is_file() else {}
    metrics = json.loads((directory / "metrics.json").read_text())
    responses = list(records("responses.jsonl"))
    prompts = Counter(row["prompt"] for row in records("workload.jsonl"))
    check(prompts and prompts == Counter(row["prompt"] for row in responses), "request workload mismatch")
    check(metrics["requests"] == len(responses), "metrics request count differs")

    moe = plan.get("moe")
    moe_splits = []
    if moe:
        if moe.get("splits"):
            moe_splits = list(moe["splits"])
        elif "layer" in moe:
            moe_splits = [{"layer": moe["layer"], "gateway": moe.get("gateway"),
                           "experts": moe.get("experts", []), "join": moe.get("join")}]
    full_split = bool((moe or {}).get("full_split", False))
    roles_map = plan.get("roles") or {}
    relay_nodes = {int(k) for k, v in roles_map.items() if v == "relay"}
    expert_stages = {row["node"]: row for row in plan.get("expert_stages", [])}
    assigned = {stage["node"]: stage for stage in plan["stages"]}
    expected_layers = {node: list(range(stage["begin"], stage["end"]))
                       for node, stage in assigned.items()}
    stage_roles = {node: stage.get("role", "pipeline") for node, stage in assigned.items()}
    stage_ranks = {node: stage.get("rank") for node, stage in assigned.items()}

    forward_steps, route_steps, combine_steps = Counter(), Counter(), Counter()
    route_expert, expert_tokens = Counter(), Counter()
    expert_calls = 0
    ready = {}
    for event in records("inference-events.jsonl"):
        kind = event["event"]
        if kind == "ready":
            ready[event["node"]] = event
        elif kind == "forward":
            forward_steps[event["id"], event["node"]] += 1
        elif kind == "moe_route":
            route_steps[event["id"], event["node"]] += 1
            expected = event.get("n", 0) * (moe or {}).get("top_k", 1)
            check(sum(int(value) for value in event["counts"].values()) == expected,
                  "routed token count differs from step width")
            for expert, count in event["counts"].items():
                route_expert[event["id"], int(expert)] += int(count)
        elif kind == "moe_combine":
            combine_steps[event["id"], event["node"]] += 1
        elif kind == "expert_forward":
            expert_calls += 1
            expert_tokens[event["id"], event["expert"]] += event["tokens"]
        elif kind == "peer_failure":
            raise ValueError(f"{directory.name}: pipeline peer failed")

    check(not (relay_nodes & set(ready)), "relay satellite unexpectedly started a model worker")
    exec_mode = scenario.get("execution_mode", "container_gpu")
    if exec_mode == "shared_gpu_proxy":
        check((directory / "gpu-proxy.ready").is_file() or any(ev.get("execution_mode") == "shared_gpu_proxy" for ev in ready.values()),
              "missing shared_gpu_proxy ready metadata")
        for node, ev in ready.items():
            check(ev.get("execution_mode") == "shared_gpu_proxy", f"S{node} missing execution_mode=shared_gpu_proxy")
            check(ev.get("proxy_stdlib_only") is True, f"S{node} did not confirm pure-stdlib proxy execution")
    for node, layers in expected_layers.items():
        check(node in ready, f"missing ready event for S{node}")
        check(ready[node].get("layers") == layers, f"loaded layers differ for S{node}")
        check(ready[node].get("role", "pipeline") == stage_roles[node],
              f"role differs for S{node}")
    for node, row in expert_stages.items():
        check(node in ready, f"missing ready event for expert S{node}")
        event = ready[node]
        check(event.get("role") == "expert", f"S{node} is not marked as expert")
        check(event.get("layer") == row["layer"], f"expert layer differs for S{node}")
        check(event.get("expert") == row["expert"], f"expert index differs for S{node}")
        check(event.get("gateway") == row["gateway"], f"expert gateway differs for S{node}")
        check(event.get("join") == row["join"], f"expert join differs for S{node}")

    res_map_path = directory / "resource-map.json"
    if res_map_path.is_file():
        res_map = json.loads(res_map_path.read_text())
        for node, expected in ((int(k[1:]), v) for k, v in res_map.items() if k.startswith("S") and k[1:].isdigit()):
            actual = ready.get(node, {}).get("resources")
            if not isinstance(actual, dict) or "memory_byte_int" not in expected:
                continue
            check(actual.get("memory_max_bytes") == expected["memory_byte_int"],
                  f"memory limit differs for S{node}: {actual.get('memory_max_bytes')} != {expected['memory_byte_int']}")
            check(actual.get("cpu_period_us") == expected["cpu_period_us"],
                  f"cpu period differs for S{node}: {actual.get('cpu_period_us')} != {expected['cpu_period_us']}")
            # Docker's systemd cgroup v2 driver converts CpuQuota/CpuPeriod to an integer percentage
            # rounded up to 1%, so cpu.max can be up to period/100 microseconds above CpuQuota.
            quota = actual.get("cpu_quota_us")
            period = expected["cpu_period_us"]
            min_quota = expected["cpu_quota_us"]
            max_quota = min_quota + max(1, (period + 99) // 100)
            check(isinstance(quota, int) and min_quota <= quota <= max_quota,
                  f"cpu quota differs for S{node}: {quota} not in [{min_quota}, {max_quota}]")
            check(actual.get("cpu_threads") == expected["cpu_threads"],
                  f"cpu threads differs for S{node}: {actual.get('cpu_threads')} != {expected['cpu_threads']}")
            cpuset_spec = expected.get("cpuset", "auto")
            effective = actual.get("cpuset_effective")
            if cpuset_spec == "unpinned":
                check(bool(effective), f"empty cpuset_effective for unpinned S{node}")
            elif cpuset_spec == "auto":
                check(bool(effective), f"missing cpuset_effective for S{node}")
                expected_cores = max(1, ceil(expected["nano_cpu_int"] / 1_000_000_000))
                actual_cores = len(parse_cpuset_ids(effective))
                check(actual_cores == expected_cores,
                      f"auto cpuset core count differs for S{node}: {effective}")
            else:
                check(bool(effective) and parse_cpuset_ids(effective) == parse_cpuset_ids(cpuset_spec),
                      f"cpuset differs for S{node}: {effective} != {cpuset_spec}")

    expected_forward, expected_route, expected_combine = Counter(), Counter(), Counter()
    request_ids = set()
    token_count = 0
    token_by_request = {}
    prompt_by_request = {}
    for row in responses:
        rid = row["request_id"]
        check(rid not in request_ids, "duplicate response")
        request_ids.add(rid)
        times = row["token_ns"]
        count = len(row["token_ids"])
        check(count > 0 and len(times) == count, "token count differs")
        check(row["accepted_ns"] <= row["admitted_ns"] <= times[0]
              and all(a <= b for a, b in zip(times, times[1:])), "invalid token timestamps")
        check(isclose(row["ttft_ms"], (times[0]-row["accepted_ns"])/1e6), "TTFT differs")
        if count > 1:
            check(isclose(row["tpot_ms"], (times[-1]-times[0])/(count-1)/1e6), "TPOT differs")
        else:
            check(row["tpot_ms"] is None, "single-token TPOT should be null")
        for node, role in stage_roles.items():
            if role == "gateway":
                expected_route[rid, node] = count
            elif role == "gateway_join":
                expected_route[rid, node] = count
                expected_combine[rid, node] = count
                if full_split and stage_ranks.get(node) == 1:
                    expected_forward[rid, node] = count
            else:
                expected_forward[rid, node] = count
                if role == "join":
                    expected_combine[rid, node] = count
        token_by_request[rid] = count
        prompt_by_request[rid] = row["prompt_tokens"]
        token_count += count

    check(forward_steps == expected_forward, "stage execution counts differ")
    check(route_steps == expected_route, "MoE router execution counts differ")
    check(combine_steps == expected_combine, "MoE combine counts differ")
    if expert_stages:
        split_count = max(1, len(moe_splits))
        for rid, count in token_by_request.items():
            # Each split MoE layer runs on the prefill (prompt_tokens) and on every
            # subsequent decode step (count-1), routing n*top_k rows per split layer.
            expected_moe_tokens = split_count * (prompt_by_request[rid] + count - 1) * (moe or {}).get("top_k", 1)
            check(sum(value for (request, _), value in expert_tokens.items() if request == rid) == expected_moe_tokens,
                  f"expert token total differs for {rid}")
            for expert in expert_stages:
                check(expert_tokens[rid, expert] == route_expert[rid, expert],
                      f"expert token count differs for {rid}/S{expert}")

    def installed_routes():
        for event in records("network-events.jsonl"):
            if event["event"] == "link_parameters":
                check(event["effective"], "kernel did not confirm a link update")
            elif event["event"] == "routes":
                yield {(a, b): (d, bw) for a, b, d, bw in event["links"]}
    trace_rows = list(records("topology-trace.jsonl"))
    frames = 0
    if scenario.get("trace_loop"):
        check(bool(trace_rows), "empty trace")
        cycle_rows = trace_rows[:-1] if (len(trace_rows) > 1 and trace_rows[-1]["t_s"] > 0) else trace_rows
        expected_cycle = [link_state(row) for row in cycle_rows]
        for actual in installed_routes():
            check(actual == expected_cycle[frames % len(expected_cycle)],
                  f"applied cyclic links differ from trace at frame {frames}")
            frames += 1
    else:
        for actual, snapshot in zip_longest(installed_routes(), trace_rows):
            check(actual is not None and snapshot is not None, "incomplete or extra route snapshots")
            check(actual == link_state(snapshot), "applied links differ from trace")
            frames += 1
    check(frames > 0, "empty trace")
    total_sats = len(roles_map) if roles_map else (len(assigned) + len(expert_stages))
    summary = {"run": directory.name, "satellites": total_sats,
               "experts": len(expert_stages),
               "requests": len(responses), "tokens": token_count,
               "forward_events": sum(forward_steps.values()),
               "moe_routes": sum(route_steps.values()),
               "moe_combines": sum(combine_steps.values()),
               "expert_forward_events": expert_calls,
               "route_snapshots": frames}
    if relay_nodes:
        summary["active_satellites"] = len(assigned) + len(expert_stages)
        summary["relay_satellites"] = len(relay_nodes)
    return summary
