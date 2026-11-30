"""Check a completed, unmodified satctl run using its archived measurements."""
from collections import Counter
from itertools import zip_longest
import json
from math import isclose
from pathlib import Path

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
    metrics = json.loads((directory / "metrics.json").read_text())
    responses = list(records("responses.jsonl"))
    prompts = Counter(row["prompt"] for row in records("workload.jsonl"))
    check(prompts and prompts == Counter(row["prompt"] for row in responses), "request workload mismatch")
    check(metrics["requests"] == len(responses), "metrics request count differs")
    steps = Counter()
    ready = {}
    for event in records("inference-events.jsonl"):
        if event["event"] == "ready":
            ready[event["node"]] = event["layers"]
        elif event["event"] == "forward":
            steps[event["id"], event["node"]] += 1
        elif event["event"] == "peer_failure":
            raise ValueError(f"{directory.name}: pipeline peer failed")
    assigned = {s["node"]: list(range(s["begin"], s["end"])) for s in plan["stages"]}
    check(ready == assigned, "loaded layers differ from the partition plan")

    expected = Counter()
    request_ids = set()
    token_count = 0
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
        for node in assigned:
            expected[rid, node] = count
        token_count += count
    check(steps == expected, "stage execution counts differ")

    def installed_routes():
        for event in records("network-events.jsonl"):
            if event["event"] == "link_parameters":
                check(event["effective"], "kernel did not confirm a link update")
            elif event["event"] == "routes":
                yield {(a, b): (d, bw) for a, b, d, bw in event["links"]}
    frames = 0
    for actual, snapshot in zip_longest(installed_routes(), records("topology-trace.jsonl")):
        check(actual is not None and snapshot is not None, "incomplete or extra route snapshots")
        check(actual == link_state(snapshot), "applied links differ from trace")
        frames += 1
    check(frames > 0, "empty trace")
    return {"run": directory.name, "satellites": len(assigned), "requests": len(responses),
            "tokens": token_count, "forward_events": sum(steps.values()), "route_snapshots": frames}
