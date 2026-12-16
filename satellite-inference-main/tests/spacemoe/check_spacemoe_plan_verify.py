"""Offline integration tests for 48-sat SpaceMoE planning, zero-VRAM relay roles, Top-2 verify, and legacy regressions."""
import json
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from satlab.config import load_profile, resolve
from satlab.inference.transport import ip
from satlab.observability.verify import verify
from satlab.planning.plan import deployment_plan
from satlab.resources.placement import resource_map
from satlab.simulation.opensn_controller import bus, matches_shape, parse_all_qdiscs
from satlab.simulation.orbits import make_orbits, position, sid_to_grid
from satlab.simulation.topology import geometry, make_edges
from satlab.simulation.trace import snapshots


def _write_fake_mixtral_meta(root: Path, layers=12, experts=4, top_k=2, hidden=1024):
    (root / "config.json").write_text(json.dumps({
        "model_type": "mixtral",
        "num_hidden_layers": layers,
        "num_local_experts": experts,
        "num_experts_per_tok": top_k,
        "hidden_size": hidden,
        "intermediate_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "max_position_embeddings": 32768,
    }), encoding="utf-8")


def test_ip_addressing_beyond_255():
    assert ip(1) == bus(1) == "10.251.0.1"
    assert ip(48) == bus(48) == "10.251.0.48"
    assert ip(255) == bus(255) == "10.251.0.255"
    assert ip(256) == bus(256) == "10.251.1.0"
    assert ip(1056) == bus(1056) == "10.251.4.32"


def test_48sat_spacemoe_strategies_and_relays():
    with tempfile.TemporaryDirectory(prefix="plan-48sat-") as tmp:
        root = Path(tmp)
        model_dir = root / "fake-mixtral"
        model_dir.mkdir()
        _write_fake_mixtral_meta(model_dir, layers=12, experts=4, top_k=2)

        profile_path = root / "activation-profile.json"
        profile_path.write_text(json.dumps({
            "model_type": "mixtral",
            "num_hidden_layers": 12,
            "num_experts": 4,
            "top_k": 2,
            "layers": {
                "6": {
                    "tokens": 200,
                    "counts": [40, 150, 120, 90],
                    "probabilities": [0.20, 0.75, 0.60, 0.45],
                }
            },
        }), encoding="utf-8")

        base_raw = {
            "host": "localhost",
            "image": "local/satlab-wsl:ubuntu26.04",
            "reuse_wsl_runtime": False,
            "python": "/usr/bin/python3",
            "gpu_mode": "shared",
            "gpu_pool": ["0"],
            "model_path": str(model_dir),
            "dtype": "bfloat16",
            "constellation_grid": {
                "planes": 6,
                "sats_per_plane": 8,
                "phasing": 1,
                "altitude_km": 550.0,
                "inclination_deg": 87.0,
                "raan_span_deg": 90.0,
                "seam": True,
            },
            "topology": "cylindrical_grid",
            "link_mbps": 100.0,
            "acquire_km": 6000.0,
            "switch_acquire_km": 6000.0,
            "hysteresis_km": 50.0,
            "max_los_angular_rate_deg_s": 0.10,
            "space_weather_survival_prob": 0.95,
            "space_weather_seed": 2026,
            "trace_window_s": 180,
            "trace_step_s": 30,
            "layers": [5, 1, 3, 3],
            "moe": {
                "layer": 6,
                "activation_profile": str(profile_path),
            },
            "partition": {
                "strategy": "spacemoe",
                "window_s": 180,
                "step_s": 30,
                "outage_penalty_ms": 500.0,
                "placement_seed": 42,
            },
        }

        plans = {}
        for strat in ("spacemoe", "rand_intra_cg", "rand_intra", "rand_place"):
            raw = json.loads(json.dumps(base_raw))
            raw["partition"]["strategy"] = strat
            cfg = resolve(raw, root, plan=True)
            plan = deployment_plan(cfg)
            plans[strat] = (cfg, plan)

            assert cfg["satellites"] == 48
            assert plan["active_satellites"] == 8
            assert plan["relay_satellites"] == 40
            roles = cfg["roles"]
            assert sum(v == "relay" for v in roles.values()) == 40
            assert sum(v == "expert" for v in roles.values()) == 4
            assert sum(v == "gateway" for v in roles.values()) == 1
            assert sum(v == "join" for v in roles.values()) == 1
            assert sum(v == "pipeline" for v in roles.values()) == 2

            # Verify zero-VRAM relay GPU assignment and lightweight relay cgroup defaults
            rmap = resource_map(cfg)
            for sid_int in range(1, 49):
                entry = rmap[f"S{sid_int}"]
                if roles[str(sid_int)] == "relay":
                    assert cfg["gpus"][sid_int - 1] == ""
                    assert entry["gpu"] is None and entry["mode"] == "none"
                    assert entry["memory_byte"] == "128M"
                    assert entry["cpuset"] == "unpinned"
                else:
                    assert cfg["gpus"][sid_int - 1] == "0"
                    assert entry["gpu"] == "0" and entry["mode"] == "shared"

        # Verify Theorem 1 monotonicity on SpaceMoE: highest-prob expert (idx 1: 0.75) gets lowest expected_path_ms!
        _, sm_plan = plans["spacemoe"]
        exp_rows = sorted(sm_plan["expert_stages"], key=lambda r: -r["activation_prob"])
        path_latencies = [r["expected_path_ms"] for r in exp_rows]
        assert path_latencies == sorted(path_latencies), f"Theorem 1 violated: {exp_rows}"

        # SpaceMoE surrogate MoE layer latency must be <= RandIntra-CG on the exact same central gateway & join!
        assert sm_plan["moe"]["gateway"] == plans["rand_intra_cg"][1]["moe"]["gateway"]
        assert (sm_plan["spacemoe_metrics"]["surrogate_moe_layer_ms"]
                <= plans["rand_intra_cg"][1]["spacemoe_metrics"]["surrogate_moe_layer_ms"] + 1e-9)

        # Verify offline run verifier accepts a 48-sat Top-2 run with 40 silent relay satellites
        sm_cfg, sm_plan = plans["spacemoe"]
        run_dir = root / "synthetic-run-48s"
        run_dir.mkdir()
        (run_dir / "partition-plan.json").write_text(json.dumps(sm_plan), encoding="utf-8")
        (run_dir / "resource-map.json").write_text(json.dumps(resource_map(sm_cfg)), encoding="utf-8")
        (run_dir / "metrics.json").write_text(json.dumps({"requests": 1}), encoding="utf-8")
        (run_dir / "workload.jsonl").write_text(json.dumps({"prompt": "hi"}) + "\n", encoding="utf-8")
        (run_dir / "responses.jsonl").write_text(json.dumps({
            "request_id": "req1", "prompt": "hi", "text": "hello",
            "token_ids": [10, 20], "prompt_tokens": 4, "finish_reason": "length",
            "accepted_ns": 100, "admitted_ns": 100, "token_ns": [500, 900],
            "queue_ms": 0.0, "ttft_ms": 0.0004, "token_intervals_ms": [0.0004], "tpot_ms": 0.0004,
        }) + "\n", encoding="utf-8")

        events = []
        for stg in sm_plan["stages"]:
            node = stg["node"]
            lim = sm_cfg["satellite_limits"][str(node)]
            res = {
                "cpu_quota_us": lim["cpu_quota_us"],
                "cpu_period_us": lim["cpu_period_us"],
                "memory_max_bytes": lim["memory_byte_int"],
                "cpuset_effective": "0",
                "cpu_threads": lim["cpu_threads"],
            }
            events.append({
                "event": "ready", "node": node,
                "layers": list(range(stg["begin"], stg["end"])),
                "role": stg["role"], "rank": stg["rank"], "resources": res,
            })
            if stg["role"] != "gateway":
                for pos, width in ((0, 4), (4, 1)):
                    events.append({"event": "forward", "id": "req1", "node": node, "pos": pos, "n": width, "start_ns": 1})
                if stg["role"] == "join":
                    for pos, width in ((0, 4), (4, 1)):
                        events.append({"event": "moe_combine", "id": "req1", "node": node, "pos": pos, "n": width})

        exp_nodes = sm_plan["moe"]["experts"]
        gw_node = sm_plan["moe"]["gateway"]
        for exp_row in sm_plan["expert_stages"]:
            node = exp_row["node"]
            lim = sm_cfg["satellite_limits"][str(node)]
            res = {
                "cpu_quota_us": lim["cpu_quota_us"],
                "cpu_period_us": lim["cpu_period_us"],
                "memory_max_bytes": lim["memory_byte_int"],
                "cpuset_effective": "0",
                "cpu_threads": lim["cpu_threads"],
            }
            events.append({
                "event": "ready", "node": node, "layers": [], "role": "expert", "rank": None,
                "layer": 6, "expert": exp_row["expert"], "gateway": gw_node,
                "join": sm_plan["moe"]["join"], "resources": res,
            })

        # Top-2 routing: prefill n=4 -> 8 expert tokens; decode n=1 -> 2 expert tokens
        events.append({
            "event": "moe_route", "id": "req1", "node": gw_node, "pos": 0, "n": 4,
            "counts": {str(exp_nodes[0]): 1, str(exp_nodes[1]): 3, str(exp_nodes[2]): 2, str(exp_nodes[3]): 2},
        })
        events.append({
            "event": "moe_route", "id": "req1", "node": gw_node, "pos": 4, "n": 1,
            "counts": {str(exp_nodes[1]): 1, str(exp_nodes[2]): 1},
        })
        for sat_id, tok_c in ((exp_nodes[0], 1), (exp_nodes[1], 3), (exp_nodes[2], 2), (exp_nodes[3], 2)):
            events.append({"event": "expert_forward", "id": "req1", "node": sat_id, "expert": sat_id, "pos": 0, "tokens": tok_c})
        for sat_id, tok_c in ((exp_nodes[1], 1), (exp_nodes[2], 1)):
            events.append({"event": "expert_forward", "id": "req1", "node": sat_id, "expert": sat_id, "pos": 4, "tokens": tok_c})

        (run_dir / "inference-events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
        (run_dir / "topology-trace.jsonl").write_text(json.dumps({"t_s": 0, "links": [{"nodes": [1, 2], "one_way_ms": 5.0, "rate_mbps_each_direction": 100}]}) + "\n", encoding="utf-8")
        (run_dir / "network-events.jsonl").write_text(json.dumps({"event": "routes", "links": [[1, 2, 5000, 100]]}) + "\n", encoding="utf-8")

        summary = verify(run_dir)
        assert summary["satellites"] == 48
        assert summary["active_satellites"] == 8
        assert summary["relay_satellites"] == 40
        assert summary["experts"] == 4


def test_48sat_example_constellation_zero_occlusion():
    ex_dir = PROJECT / "examples" / "local-rtx4060-spacemoe-48sat"
    const = load_profile(ex_dir / "constellation.yaml")
    net = load_profile(ex_dir / "network.yaml")
    grid = const["constellation_grid"]
    assert grid["planes"] == 6
    assert grid["sats_per_plane"] == 8
    assert grid["phasing"] == 1
    assert grid["altitude_km"] == 550.0
    assert grid["inclination_deg"] == 87.0
    assert grid["raan_span_deg"] == 90.0
    assert grid["seam"] is True
    assert const["topology"] == "cylindrical_grid"
    assert net["acquire_km"] == 6000
    assert net["max_los_angular_rate_deg_s"] == 0.10

    n = grid["planes"] * grid["sats_per_plane"]
    assert n == 48
    edges = make_edges(const, n)
    assert len(edges) == 88
    orbits = make_orbits(const, n)
    assert len(orbits) == 48

    # Check zero Earth occlusion and distance <= acquire_km across a full 550 km orbital period (~5739 s)
    # as well as every 5 s snapshot in the 180 s experiment window.
    sample_times = sorted(set(range(0, 5761, 60)) | set(range(0, 181, 5)))
    for t in sample_times:
        coords = [position(el, t) for el in orbits]
        for a, b, _ in edges:
            km, visible = geometry(coords[a - 1], coords[b - 1])
            assert visible, f"Earth occlusion at t={t}s on edge S{a}-S{b} (km={km:.1f})"
            assert km <= net["acquire_km"], f"Distance {km:.1f} > acquire_km at t={t}s on S{a}-S{b}"

    # Verify snapshot behavior: ideal=88 edges, PAT(0.10 deg/s) drops high-latitude inter-orbit links
    # while preserving all 48 intra-orbit edges, and space weather adds further stochastic drops.
    base_cfg = {
        "satellites": n,
        "constellation_grid": grid,
        "orbit_elements": orbits,
        "edges": edges,
        "switch_link": [1, 2],
        "link_mbps": float(net["link_mbps"]),
        "acquire_km": float(net["acquire_km"]),
        "switch_acquire_km": float(net["switch_acquire_km"]),
        "hysteresis_km": float(net["hysteresis_km"]),
    }
    ideal_snaps = list(snapshots(base_cfg, 180, 5))
    assert all(len(s["links"]) == 88 for s in ideal_snaps)

    pat_cfg = {**base_cfg, "max_los_angular_rate_deg_s": float(net["max_los_angular_rate_deg_s"])}
    pat_snaps = list(snapshots(pat_cfg, 180, 5))
    assert all(len(s["links"]) < 88 for s in pat_snaps), "Expected PAT to drop polar inter-orbit links"
    for s in pat_snaps:
        intra_count = sum(
            1 for link in s["links"]
            if sid_to_grid(link["nodes"][0], 8)[0] == sid_to_grid(link["nodes"][1], 8)[0]
        )
        assert intra_count == 48, f"Expected all 48 intra-orbit links to survive PAT at t={s['t_s']}s, got {intra_count}"

    full_cfg = {
        **pat_cfg,
        "space_weather_survival_prob": float(net["space_weather_survival_prob"]),
        "space_weather_seed": int(net["space_weather_seed"]),
    }
    full_snaps = list(snapshots(full_cfg, 180, 5))
    assert all(50 < len(s["links"]) < 88 for s in full_snaps)


def test_48sat_two_layer_chained_plan_role_limits_and_cyclic_verify():
    with tempfile.TemporaryDirectory(prefix="plan-48sat-2layer-") as tmp:
        root = Path(tmp)
        model_dir = root / "fake-mixtral"
        model_dir.mkdir()
        _write_fake_mixtral_meta(model_dir, layers=12, experts=4, top_k=2)

        profile_path = root / "activation-profile.json"
        layers_profile = {
            str(l): {
                "tokens": 200,
                "counts": [40, 150, 120, 90] if l % 2 == 0 else [140, 60, 150, 50],
                "probabilities": [0.20, 0.75, 0.60, 0.45] if l % 2 == 0 else [0.70, 0.30, 0.75, 0.25],
            }
            for l in range(1, 13)
        }
        profile_path.write_text(json.dumps({
            "model_type": "mixtral", "num_hidden_layers": 12, "num_experts": 4, "top_k": 2,
            "layers": layers_profile,
        }), encoding="utf-8")

        raw = {
            "host": "localhost",
            "image": "local/satlab-wsl:ubuntu26.04",
            "reuse_wsl_runtime": False,
            "python": "/usr/bin/python3",
            "gpu_mode": "shared",
            "gpu_pool": ["0"],
            "container_limits": {"nano_cpu": "1G", "memory_byte": "1536M"},
            "relay_limits": {"nano_cpu": "200M", "memory_byte": "128M", "cpuset": "unpinned"},
            "role_limits": {
                "gateway": {"memory_byte": "1024M"},
                "gateway_join": {"memory_byte": "1024M"},
                "expert": {"memory_byte": "1024M"},
            },
            "model_path": str(model_dir),
            "dtype": "bfloat16",
            "constellation_grid": {
                "planes": 6, "sats_per_plane": 8, "phasing": 1,
                "altitude_km": 550.0, "inclination_deg": 87.0, "raan_span_deg": 90.0, "seam": True,
            },
            "topology": "cylindrical_grid",
            "link_mbps": 100.0,
            "acquire_km": 6000.0, "switch_acquire_km": 6000.0, "hysteresis_km": 50.0,
            "max_los_angular_rate_deg_s": 0.10,
            "space_weather_survival_prob": 0.95, "space_weather_seed": 2026,
            "trace_window_s": 60, "trace_step_s": 30, "trace_loop": True,
            "layers": [7, 1, 1, 3],
            "moe": {"layers": [8, 9], "activation_profile": str(profile_path)},
            "partition": {"strategy": "spacemoe", "window_s": 60, "step_s": 30, "outage_penalty_ms": 500.0, "placement_seed": 42},
        }
        cfg = resolve(raw, root, plan=True)
        plan = deployment_plan(cfg)
        assert plan["active_satellites"] == 12
        assert plan["relay_satellites"] == 36
        roles = plan["roles"]
        assert sum(v == "pipeline" for v in roles.values()) == 1
        assert sum(v == "gateway" for v in roles.values()) == 1
        assert sum(v == "gateway_join" for v in roles.values()) == 1
        assert sum(v == "join" for v in roles.values()) == 1
        assert sum(v == "expert" for v in roles.values()) == 8
        assert sum(v == "relay" for v in roles.values()) == 36
        # Verify role_limits took effect
        rmap = resource_map(cfg)
        for sid_int in range(1, 49):
            r = roles[str(sid_int)]
            mem = rmap[f"S{sid_int}"]["memory_byte"]
            if r in ("pipeline", "join"):
                assert mem == "1536M"
            elif r in ("gateway", "gateway_join", "expert"):
                assert mem == "1024M"
            else:
                assert mem == "128M"
        # Verify disjoint expert satellites across layers 8 and 9 and Theorem 1 on both
        splits = plan["moe"]["splits"]
        assert len(splits) == 2 and [s["layer"] for s in splits] == [8, 9]
        assert not (set(splits[0]["experts"]) & set(splits[1]["experts"]))
        for split_layer in (8, 9):
            rows = sorted([e for e in plan["expert_stages"] if e["layer"] == split_layer], key=lambda r: -r["activation_prob"])
            lats = [r["expected_path_ms"] for r in rows]
            assert lats == sorted(lats), f"Theorem 1 violated on layer {split_layer}: {rows}"

        # Synthetic cyclic trace_loop + gateway_join verify() check
        run_dir = root / "synthetic-run-2layer"
        run_dir.mkdir()
        (run_dir / "scenario.json").write_text(json.dumps(cfg), encoding="utf-8")
        (run_dir / "partition-plan.json").write_text(json.dumps(plan), encoding="utf-8")
        (run_dir / "resource-map.json").write_text(json.dumps(rmap), encoding="utf-8")
        (run_dir / "metrics.json").write_text(json.dumps({"requests": 1}), encoding="utf-8")
        (run_dir / "workload.jsonl").write_text(json.dumps({"prompt": "hi", "dataset": "openbookqa"}) + "\n", encoding="utf-8")
        (run_dir / "responses.jsonl").write_text(json.dumps({
            "request_id": "req1", "prompt": "hi", "dataset": "openbookqa", "text": "hello",
            "token_ids": [10, 20], "prompt_tokens": 4, "finish_reason": "length",
            "accepted_ns": 100, "admitted_ns": 100, "token_ns": [500, 900],
            "queue_ms": 0.0, "ttft_ms": 0.0004, "token_intervals_ms": [0.0004], "tpot_ms": 0.0004,
        }) + "\n", encoding="utf-8")

        events = []
        for stg in plan["stages"]:
            node = stg["node"]
            lim = cfg["satellite_limits"][str(node)]
            res = {
                "cpu_quota_us": lim["cpu_quota_us"], "cpu_period_us": lim["cpu_period_us"],
                "memory_max_bytes": lim["memory_byte_int"], "cpuset_effective": "0", "cpu_threads": lim["cpu_threads"],
            }
            events.append({"event": "ready", "node": node, "layers": list(range(stg["begin"], stg["end"])),
                           "role": stg["role"], "rank": stg["rank"], "resources": res})
            for pos, width in ((0, 4), (4, 1)):
                if stg["role"] == "pipeline":
                    events.append({"event": "forward", "id": "req1", "node": node, "pos": pos, "n": width, "start_ns": 1})
                elif stg["role"] == "join":
                    events.append({"event": "moe_combine", "id": "req1", "node": node, "pos": pos, "n": width, "layer": 9})
                    events.append({"event": "forward", "id": "req1", "node": node, "pos": pos, "n": width, "start_ns": 2})
                elif stg["role"] == "gateway_join":
                    events.append({"event": "moe_combine", "id": "req1", "node": node, "pos": pos, "n": width, "layer": 8})
        for exp_row in plan["expert_stages"]:
            node = exp_row["node"]
            lim = cfg["satellite_limits"][str(node)]
            res = {
                "cpu_quota_us": lim["cpu_quota_us"], "cpu_period_us": lim["cpu_period_us"],
                "memory_max_bytes": lim["memory_byte_int"], "cpuset_effective": "0", "cpu_threads": lim["cpu_threads"],
            }
            events.append({"event": "ready", "node": node, "layers": [], "role": "expert", "rank": None,
                           "layer": exp_row["layer"], "expert": exp_row["expert"],
                           "gateway": exp_row["gateway"], "join": exp_row["join"], "resources": res})
        for sp in splits:
            gw_node, exps = sp["gateway"], sp["experts"]
            events.append({"event": "moe_route", "id": "req1", "node": gw_node, "pos": 0, "n": 4, "layer": sp["layer"],
                           "counts": {str(exps[0]): 2, str(exps[1]): 2, str(exps[2]): 2, str(exps[3]): 2}})
            events.append({"event": "moe_route", "id": "req1", "node": gw_node, "pos": 4, "n": 1, "layer": sp["layer"],
                           "counts": {str(exps[0]): 1, str(exps[1]): 1}})
            for sat in exps:
                events.append({"event": "expert_forward", "id": "req1", "node": sat, "expert": sat, "pos": 0, "tokens": 2, "layer": sp["layer"]})
            for sat in exps[:2]:
                events.append({"event": "expert_forward", "id": "req1", "node": sat, "expert": sat, "pos": 4, "tokens": 1, "layer": sp["layer"]})
        (run_dir / "inference-events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
        # 2-slot trace (t=0,30,60 -> cycle of 2 slots [t=0, t=30]), 5 applied route frames (cyclic)
        trace = [
            {"t_s": 0, "links": [{"nodes": [1, 2], "one_way_ms": 5.0, "rate_mbps_each_direction": 100}]},
            {"t_s": 30, "links": [{"nodes": [1, 2], "one_way_ms": 6.0, "rate_mbps_each_direction": 100}]},
            {"t_s": 60, "links": [{"nodes": [1, 2], "one_way_ms": 7.0, "rate_mbps_each_direction": 100}]},
        ]
        (run_dir / "topology-trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in trace), encoding="utf-8")
        net_evs = [
            {"event": "routes", "cycle": k // 2, "trace_index": k % 2, "links": [[1, 2, 5000 if k % 2 == 0 else 6000, 100]]}
            for k in range(5)
        ]
        (run_dir / "network-events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in net_evs), encoding="utf-8")
        summary = verify(run_dir)
        assert summary["active_satellites"] == 12 and summary["experts"] == 8 and summary["route_snapshots"] == 5
        assert cfg["network_apply_mode"] == "serial"
        raw_conc = dict(raw, network_apply_mode="concurrent")
        assert resolve(raw_conc, root, plan=False)["network_apply_mode"] == "concurrent"
        sample_tc = (
            "qdisc netem 1: dev v1-0 root refcnt 2 limit 1000 delay 12.5ms\n"
            "qdisc tbf 2: dev v1-0 parent 1:1 rate 100Mbit burst 16Kb lat 50ms\n"
            "qdisc netem 1: dev v1-1 root refcnt 2 limit 1000 delay 12.5ms\n"
            "qdisc tbf 2: dev v1-1 parent 1:1 rate 100Mbit burst 16Kb lat 50ms\n"
        )
        grouped = parse_all_qdiscs(sample_tc)
        assert matches_shape(grouped["v1-0"], 12500, 100.0) and matches_shape(grouped["v1-1"], 12500, 100.0)


if __name__ == "__main__":
    test_ip_addressing_beyond_255()
    test_48sat_spacemoe_strategies_and_relays()
    test_48sat_example_constellation_zero_occlusion()
    test_48sat_two_layer_chained_plan_role_limits_and_cyclic_verify()
    print("OK: 48-satellite SpaceMoE (1-layer & 2-layer chained), role_limits, cyclic replay verify, and 6x8@550km zero-occlusion verified")
