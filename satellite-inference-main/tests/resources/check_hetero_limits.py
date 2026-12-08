"""Offline unit tests for per-satellite CPU/memory/cpuset and link bandwidth/latency heterogeneity."""
import io
import json
import sys
import tempfile
from contextlib import redirect_stderr
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from satlab.config import load_profile, resolve
from satlab.observability.verify import verify
from satlab.resources.limits import (
    allocate_cpusets,
    check_host_capacity,
    cpu_quota_for,
    parse_bin_number,
    parse_cpuset_ids,
    parse_dec_number,
    resolve_link_limits,
    resolve_satellite_limits,
)
from satlab.resources.placement import resource_map
from satlab.simulation.orbits import position
from satlab.simulation.topology import from_positions


def expect_error(fn, substr):
    try:
        fn()
    except ValueError as exc:
        assert substr in str(exc), f"Expected {substr!r} in {exc!r}"
        return
    raise AssertionError(f"Expected ValueError containing {substr!r}")


def test_parsers():
    assert parse_dec_number("1G") == 1_000_000_000
    assert parse_dec_number("500M") == 500_000_000
    assert parse_bin_number("2G") == 2 * (1 << 30)
    assert parse_bin_number("1536M") == 1536 * (1 << 20)
    assert cpu_quota_for(1_000_000_000) == 5001
    assert cpu_quota_for(2_000_000_000) == 10001
    assert cpu_quota_for(500_000_000) == 2501
    assert parse_cpuset_ids("0-1,4,3") == [0, 1, 3, 4]
    expect_error(lambda: parse_dec_number("0G"), "Invalid")
    expect_error(lambda: parse_bin_number("1.5G"), "Invalid")
    expect_error(lambda: parse_cpuset_ids("2-1"), "Invalid range")
    expect_error(lambda: parse_cpuset_ids("1,1"), "Duplicate core")


def test_resolution_and_links():
    path = PROJECT / "examples/local-rtx4060-moe-9sat-ep/experiment-hetero.yaml"
    cfg = resolve(load_profile(path), path.parent, plan=False)
    limits = cfg["satellite_limits"]
    assert limits["1"]["nano_cpu_int"] == 2_000_000_000
    assert limits["1"]["cpu_quota_us"] == 10001
    assert limits["1"]["cpu_threads"] == 2
    assert limits["3"]["memory_byte_int"] == 1536 * (1 << 20)
    assert limits["5"]["cpu_quota_us"] == 2501
    assert limits["5"]["cpu_threads"] == 1

    links = cfg["resolved_links"]
    assert links["3-7"]["link_mbps"] == 200.0
    assert links["3-7"]["delay_mode"] == "orbital"
    assert links["5-7"]["delay_mode"] == "fixed"
    assert links["5-7"]["delay_ms"] == 8.0
    assert links["5-7"]["init_delay_us"] == 8000
    assert links["6-7"]["delay_mode"] == "orbital"
    assert links["6-7"]["extra_delay_ms"] == 6.0
    assert links["1-3"]["link_mbps"] == 150.0  # min(200, 150)
    assert links["1-3"]["extra_delay_ms"] == 0.5  # 0.0 + 0.5

    snaps = list(from_positions(cfg, [(0, [position(o, 0) for o in cfg["orbit_elements"]])]))
    by_edge = {tuple(row["nodes"]): row for row in snaps[0]["links"]}
    assert by_edge[(5, 7)]["one_way_ms"] == 8.0
    assert by_edge[(5, 7)]["rate_mbps_each_direction"] == 50.0
    assert by_edge[(3, 7)]["rate_mbps_each_direction"] == 200.0
    assert by_edge[(6, 7)]["rate_mbps_each_direction"] == 40.0
    assert by_edge[(6, 7)]["one_way_ms"] > 6.0

    # Validation failures
    bad_cfg = {"container_limits": {"nano_cpu": "1G", "memory_byte": "4G"}, "link_mbps": 100,
               "node_limits": {"10": {"nano_cpu": "1G"}}}
    expect_error(lambda: resolve_satellite_limits(bad_cfg, 9), "out of range")
    expect_error(
        lambda: resolve_link_limits(
            {"link_limits": {"99-1": {"link_mbps": 10}}},
            [(1, 3, 2000)],
            resolve_satellite_limits({"container_limits": {"nano_cpu": "1G", "memory_byte": "4G"}, "link_mbps": 100}, 3),
        ),
        "not in configured edges",
    )
    expect_error(
        lambda: resolve_link_limits(
            {"link_limits": {"1-3": {"delay_ms": 5, "extra_delay_ms": 1}}},
            [(1, 3, 2000)],
            resolve_satellite_limits({"container_limits": {"nano_cpu": "1G", "memory_byte": "4G"}, "link_mbps": 100}, 3),
        ),
        "cannot set both delay_ms and extra_delay_ms",
    )


def test_cpuset_and_capacity():
    limits = resolve_satellite_limits(
        {
            "container_limits": {"nano_cpu": "1G", "memory_byte": "2G"},
            "link_mbps": 100,
            "node_limits": {
                "1": {"nano_cpu": "2G", "cpuset": "auto"},
                "2": {"nano_cpu": "1G", "cpuset": "unpinned"},
                "3": {"nano_cpu": "2G", "cpuset": "4-5"},
            },
        },
        3,
    )
    allocated = allocate_cpusets(limits, host_cpus=6)
    assert allocated["S1"] == ("0,1", True)
    assert allocated["S2"] == ("", True)
    assert allocated["S3"] == ("4-5", True)
    expect_error(lambda: allocate_cpusets(limits, host_cpus=4), "exceeds host CPU range")

    summary = check_host_capacity(limits, "forbid", host_cpus=6, host_mem_bytes=8 * (1 << 30))
    assert not summary["cpu_oversubscribed"] and not summary["memory_oversubscribed"]

    auto_limits = resolve_satellite_limits(
        {
            "container_limits": {"nano_cpu": "2G", "memory_byte": "2G"},
            "link_mbps": 100,
        },
        3,
    )
    expect_error(
        lambda: check_host_capacity(auto_limits, "forbid", host_cpus=4, host_mem_bytes=8 * (1 << 30)),
        "Aggregate satellite limits exceed host capacity",
    )
    buf = io.StringIO()
    with redirect_stderr(buf):
        warn_summary = check_host_capacity(auto_limits, "warn", host_cpus=4, host_mem_bytes=4 * (1 << 30))
    assert warn_summary["cpu_oversubscribed"] and warn_summary["memory_oversubscribed"]
    assert "WARNING:" in buf.getvalue()
    allow_summary = check_host_capacity(auto_limits, "allow", host_cpus=4, host_mem_bytes=4 * (1 << 30))
    assert allow_summary["cpu_oversubscribed"]


def test_verify_hetero():
    path = PROJECT / "examples/local-rtx4060-moe-9sat-ep/experiment-hetero.yaml"
    cfg = resolve(load_profile(path), path.parent, plan=False)
    rmap = resource_map(cfg)

    def write_run(tamper=None):
        root = Path(tempfile.mkdtemp(prefix="verify-hetero-"))
        stages = [
            {"rank": 1, "node": 1, "begin": 0, "end": 6, "next_node": 2, "role": "pipeline"},
            {"rank": 2, "node": 2, "begin": 6, "end": 13, "next_node": 3, "role": "pipeline"},
            {"rank": 3, "node": 3, "begin": 13, "end": 14, "next_node": 7, "role": "gateway"},
            {"rank": 4, "node": 7, "begin": 14, "end": 19, "next_node": 8, "role": "join"},
            {"rank": 5, "node": 8, "begin": 19, "end": 24, "next_node": 9, "role": "pipeline"},
            {"rank": 6, "node": 9, "begin": 24, "end": 28, "next_node": 1, "role": "pipeline"},
        ]
        moe = {"layer": 14, "gateway": 3, "experts": [4, 5, 6], "join": 7, "num_experts": 3, "top_k": 1}
        experts = [{"node": node, "expert": i, "layer": 14, "gateway": 3, "join": 7}
                   for i, node in enumerate([4, 5, 6])]
        (root / "partition-plan.json").write_text(json.dumps(
            {"stage_order": [1, 2, 3, 7, 8, 9], "layers": [6, 7, 1, 5, 5, 4],
             "stages": stages, "moe": moe, "expert_stages": experts}))
        (root / "resource-map.json").write_text(json.dumps(rmap))
        (root / "metrics.json").write_text(json.dumps({"requests": 1}))
        (root / "workload.jsonl").write_text(json.dumps({"prompt": "x"}) + "\n")
        (root / "responses.jsonl").write_text(json.dumps({
            "request_id": "r1", "prompt": "x", "text": "ok", "token_ids": [1, 2],
            "prompt_tokens": 5, "finish_reason": "length",
            "accepted_ns": 1000, "admitted_ns": 1000, "token_ns": [2000, 3000],
            "queue_ms": 0.0, "ttft_ms": 0.001, "token_intervals_ms": [0.001], "tpot_ms": 0.001,
        }) + "\n")

        cpusets = allocate_cpusets(cfg["satellite_limits"], host_cpus=12)
        events = []
        for node, layers, role, rank in [
            (1, list(range(0, 6)), "pipeline", 1),
            (2, list(range(6, 13)), "pipeline", 2),
            (3, [13], "gateway", 3),
            (7, list(range(14, 19)), "join", 4),
            (8, list(range(19, 24)), "pipeline", 5),
            (9, list(range(24, 28)), "pipeline", 6),
        ]:
            lim = cfg["satellite_limits"][str(node)]
            res = {
                "cpu_quota_us": lim["cpu_quota_us"],
                "cpu_period_us": lim["cpu_period_us"],
                "memory_max_bytes": lim["memory_byte_int"],
                "cpuset_effective": cpusets[f"S{node}"][0],
                "cpu_threads": lim["cpu_threads"],
            }
            if tamper == ("mem", node):
                res["memory_max_bytes"] -= 1024
            if tamper == ("quota", node):
                res["cpu_quota_us"] = 5001
            events.append({"event": "ready", "node": node, "layers": layers, "role": role, "rank": rank, "resources": res})
        for idx, node in enumerate([4, 5, 6]):
            lim = cfg["satellite_limits"][str(node)]
            res = {
                "cpu_quota_us": lim["cpu_quota_us"],
                "cpu_period_us": lim["cpu_period_us"],
                "memory_max_bytes": lim["memory_byte_int"],
                "cpuset_effective": cpusets[f"S{node}"][0],
                "cpu_threads": lim["cpu_threads"],
            }
            if tamper == ("cpuset", node):
                res["cpuset_effective"] = "0,1"  # wrong core count for 500M
            events.append({"event": "ready", "node": node, "layers": [], "role": "expert",
                           "rank": None, "layer": 14, "expert": idx, "gateway": 3, "join": 7, "resources": res})
        for node in (1, 2, 7, 8, 9):
            events += [{"event": "forward", "id": "r1", "node": node, "pos": p, "n": n, "start_ns": 1, "active_kv": 1}
                       for p, n in ((0, 5), (5, 1))]
        events += [
            {"event": "moe_route", "id": "r1", "node": 3, "pos": 0, "n": 5, "counts": {"4": 2, "5": 2, "6": 1}},
            {"event": "moe_route", "id": "r1", "node": 3, "pos": 5, "n": 1, "counts": {"4": 1, "5": 0, "6": 0}},
            {"event": "moe_combine", "id": "r1", "node": 7, "pos": 0, "n": 5},
            {"event": "moe_combine", "id": "r1", "node": 7, "pos": 5, "n": 1},
            {"event": "expert_forward", "id": "r1", "node": 4, "expert": 4, "pos": 0, "tokens": 2},
            {"event": "expert_forward", "id": "r1", "node": 4, "expert": 4, "pos": 5, "tokens": 1},
            {"event": "expert_forward", "id": "r1", "node": 5, "expert": 5, "pos": 0, "tokens": 2},
            {"event": "expert_forward", "id": "r1", "node": 6, "expert": 6, "pos": 0, "tokens": 1},
        ]
        (root / "inference-events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        links = [{"nodes": spec["nodes"],
                  "one_way_ms": spec["delay_ms"] if spec["delay_mode"] == "fixed" else 2.0 + spec["extra_delay_ms"],
                  "rate_mbps_each_direction": spec["link_mbps"]}
                 for spec in cfg["resolved_links"].values()]
        (root / "topology-trace.jsonl").write_text(json.dumps({"t_s": 0, "links": links}) + "\n")
        (root / "network-events.jsonl").write_text(json.dumps({
            "event": "routes",
            "links": [[l["nodes"][0], l["nodes"][1], round(l["one_way_ms"] * 1000), l["rate_mbps_each_direction"]]
                      for l in links],
        }) + "\n")
        return root

    ok_dir = write_run()
    summary = verify(ok_dir)
    assert summary["satellites"] == 9 and summary["experts"] == 3
    expect_error(lambda: verify(write_run(("mem", 1))), "memory limit differs")
    expect_error(lambda: verify(write_run(("quota", 1))), "cpu quota differs")
    expect_error(lambda: verify(write_run(("cpuset", 5))), "auto cpuset core count differs")


if __name__ == "__main__":
    test_parsers()
    test_resolution_and_links()
    test_cpuset_and_capacity()
    test_verify_hetero()
    print("OK: all heterogeneous resource tests passed")
