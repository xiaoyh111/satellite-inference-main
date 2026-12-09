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
from satlab.simulation.opensn_controller import bus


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
                "raan_span_deg": 360.0,
                "seam": True,
            },
            "topology": "cylindrical_grid",
            "link_mbps": 100.0,
            "acquire_km": 6000.0,
            "switch_acquire_km": 6000.0,
            "hysteresis_km": 50.0,
            "max_los_angular_rate_deg_s": 0.12,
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


if __name__ == "__main__":
    test_ip_addressing_beyond_255()
    test_48sat_spacemoe_strategies_and_relays()
    print("OK: 48-satellite SpaceMoE planning, zero-VRAM relays, Top-2 verify, and 10.251.x.y addressing verified")
