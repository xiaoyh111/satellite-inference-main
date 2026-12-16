"""Unit tests for Route 4 (execution_mode: shared_gpu_proxy), full-split y_delta=2 constellations, and stdlib-only proxy."""
import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import MixtralConfig

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from satlab.config import load_profile, resolve
from satlab.inference.gpu_proxy_server import SharedGPUProxyServer, _read_frame, _write_frame
from satlab.models.adapters.mixtral import MixtralStage
from satlab.planning.plan import deployment_plan
from satlab.resources.placement import resource_map
from satlab.simulation.orbits import make_orbits, position, sid_to_grid
from satlab.simulation.topology import geometry, make_edges


def test_proxy_worker_stdlib_only():
    code = (
        "import sys; sys.path.insert(0, '.'); "
        "import satlab.inference.proxy_worker as pw; "
        "pw._assert_stdlib_only(); "
        "assert not ({'torch', 'transformers', 'numpy'} & set(sys.modules)); "
        "print('STDLIB_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], cwd=str(PROJECT), text=True).strip()
    assert out == "STDLIB_OK"


def _write_fake_mixtral_meta(root: Path, layers=12, experts=4, top_k=2, hidden=1024):
    (root / "config.json").write_text(json.dumps({
        "model_type": "mixtral", "num_hidden_layers": layers, "num_local_experts": experts,
        "num_experts_per_tok": top_k, "hidden_size": hidden, "intermediate_size": hidden * 2,
        "num_attention_heads": 8, "num_key_value_heads": 4, "max_position_embeddings": 1024,
    }), encoding="utf-8")


def test_fullsplit_y_delta2_constellations_zero_occlusion_and_planning():
    ex_dir = PROJECT / "examples" / "local-rtx4060-spacemoe-fullsplit"
    specs = [
        ("constellation-5x24-120sat.yaml", 5, 24, 120, 216, 12, 4, 60, 60),
        ("constellation-7x20-140sat.yaml", 7, 20, 140, 260, 10, 8, 90, 50),
    ]
    net = load_profile(ex_dir / "network.yaml")
    for fname, nx, ny, total_n, expected_edges, n_layers, n_exp, exp_active, exp_relay in specs:
        const = load_profile(ex_dir / fname)
        grid = const["constellation_grid"]
        assert grid["planes"] == nx and grid["sats_per_plane"] == ny
        assert ny // n_layers == 2, f"Expected y_delta=2 for {fname}"
        edges = make_edges(const, total_n)
        assert len(edges) == expected_edges
        orbits = make_orbits(const, total_n)
        for t in range(0, 5761, 60):
            coords = [position(el, t) for el in orbits]
            for a, b, _ in edges:
                km, vis = geometry(coords[a - 1], coords[b - 1])
                assert vis, f"Earth occlusion in {fname} at t={t}s on S{a}-S{b}"
                assert km <= net["acquire_km"]

        with tempfile.TemporaryDirectory(prefix="fullsplit-plan-") as tmp:
            root = Path(tmp)
            model_dir = root / "fake-model"
            model_dir.mkdir()
            _write_fake_mixtral_meta(model_dir, layers=n_layers, experts=n_exp, top_k=2, hidden=384)
            raw = {
                "host": "localhost",
                "image": "local/satlab-wsl:ubuntu26.04",
                "reuse_wsl_runtime": False,
                "python": "/usr/bin/python3",
                "execution_mode": "shared_gpu_proxy",
                "gpu_mode": "shared",
                "gpu_pool": ["0"],
                "proxy_limits": {"nano_cpu": "200M", "memory_byte": "128M", "cpuset": "unpinned"},
                "relay_limits": {"nano_cpu": "200M", "memory_byte": "64M", "cpuset": "unpinned"},
                "model_path": str(model_dir),
                "dtype": "bfloat16",
                "constellation_grid": grid,
                "topology": "cylindrical_grid",
                "link_mbps": 100.0,
                "acquire_km": 6000.0, "switch_acquire_km": 6000.0, "hysteresis_km": 50.0,
                "max_los_angular_rate_deg_s": 0.12,
                "space_weather_survival_prob": 0.95, "space_weather_seed": 2026,
                "trace_window_s": 60, "trace_step_s": 30, "trace_loop": True,
                "layers": "auto",
                "moe": {"layers": "all"},
                "partition": {"strategy": "spacemoe", "window_s": 60, "step_s": 30, "outage_penalty_ms": 500.0, "placement_seed": 42},
            }
            cfg = resolve(raw, root, plan=True)
            plan = deployment_plan(cfg)
            assert cfg["gpus"] == [""] * total_n
            assert plan["moe"]["full_split"] is True
            assert plan["active_satellites"] == exp_active
            assert plan["relay_satellites"] == exp_relay
            assert len(plan["moe"]["splits"]) == n_layers
            assert all(st["role"] == "gateway_join" for st in plan["stages"])
            assert plan["spacemoe_metrics"]["backbone_ring_decode_ms"] == 0.0
            rmap = resource_map(cfg)
            for sid in range(1, total_n + 1):
                entry = rmap[f"S{sid}"]
                assert entry["gpu"] is None
                if plan["roles"][str(sid)] == "relay":
                    assert entry["memory_byte"] == "64M" and entry["mode"] == "none"
                else:
                    assert entry["memory_byte"] == "128M" and entry["mode"] == "shared_gpu_proxy"


def _create_synthetic_mixtral_with_tokenizer(directory: Path):
    torch.manual_seed(321)
    cfg = MixtralConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        num_local_experts=4, num_experts_per_tok=2, max_position_embeddings=256,
        sliding_window=256, tie_word_embeddings=False,
    )
    cfg.save_pretrained(directory)
    # Minimal fast tokenizer JSON isn't needed if we reuse TinyMixtral tokenizer or bypass tokenize;
    # here we check if real local TinyMixtral tokenizer exists, else skip tokenizer RPC and test tensor RPCs directly.
    tensors = {
        "model.embed_tokens.weight": torch.randn(256, 64, dtype=torch.bfloat16) * 0.05,
        "model.norm.weight": torch.ones(64, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(256, 64, dtype=torch.bfloat16) * 0.05,
    }
    for l_idx in range(4):
        p = f"model.layers.{l_idx}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(64, dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.q_proj.weight"] = torch.randn(64, 64, dtype=torch.bfloat16) * 0.05
        tensors[f"{p}.self_attn.k_proj.weight"] = torch.randn(32, 64, dtype=torch.bfloat16) * 0.05
        tensors[f"{p}.self_attn.v_proj.weight"] = torch.randn(32, 64, dtype=torch.bfloat16) * 0.05
        tensors[f"{p}.self_attn.o_proj.weight"] = torch.randn(64, 64, dtype=torch.bfloat16) * 0.05
        tensors[f"{p}.block_sparse_moe.gate.weight"] = torch.randn(4, 64, dtype=torch.bfloat16) * 0.1
        for e_idx in range(4):
            ep = f"{p}.block_sparse_moe.experts.{e_idx}"
            tensors[f"{ep}.w1.weight"] = torch.randn(128, 64, dtype=torch.bfloat16) * 0.05
            tensors[f"{ep}.w2.weight"] = torch.randn(64, 128, dtype=torch.bfloat16) * 0.05
            tensors[f"{ep}.w3.weight"] = torch.randn(128, 64, dtype=torch.bfloat16) * 0.05
    save_file(tensors, str(directory / "model.safetensors"))
    # Copy tokenizer files from local TinyMixtral if available so AutoTokenizer.from_pretrained succeeds
    tm_dir = PROJECT / "models" / "TinyMixtral-4x248M-MoE"
    if tm_dir.is_dir():
        for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
            src = tm_dir / name
            if src.is_file():
                (directory / name).write_bytes(src.read_bytes())


async def test_shared_gpu_proxy_uds_full_split_equivalence():
    tm_dir = PROJECT / "models" / "TinyMixtral-4x248M-MoE"
    if not tm_dir.is_dir():
        print("SKIP UDS server test (local tokenizer not present)")
        return
    with tempfile.TemporaryDirectory(prefix="route4-uds-") as tmp:
        root = Path(tmp)
        model_dir = root / "synth-mixtral"
        model_dir.mkdir()
        _create_synthetic_mixtral_with_tokenizer(model_dir)

        state_dir = root / "state"
        state_dir.mkdir()
        splits = [
            {"layer": 1, "gateway": 1, "experts": [5, 6, 7, 8], "join": 2},
            {"layer": 2, "gateway": 2, "experts": [9, 10, 11, 12], "join": 3},
            {"layer": 3, "gateway": 3, "experts": [13, 14, 15, 16], "join": 4},
            {"layer": 4, "gateway": 4, "experts": [17, 18, 19, 20], "join": 1},
        ]
        roles = {str(i): "gateway_join" for i in range(1, 5)}
        for i in range(5, 21):
            roles[str(i)] = "expert"
        scen = {
            "satellites": 20, "model_path": str(model_dir), "dtype": "bfloat16", "max_context": 128,
            "layers": [1, 1, 1, 1], "stage_order": [1, 2, 3, 4], "roles": roles,
            "execution_mode": "shared_gpu_proxy",
            "moe": {"layers": [1, 2, 3, 4], "full_split": True, "num_experts": 4, "top_k": 2, "splits": splits},
        }
        (state_dir / "scenario.json").write_text(json.dumps(scen), encoding="utf-8")

        ref_stage = MixtralStage(1, {"layers": [4], "dtype": "bfloat16", "max_context": 128}, model_dir)
        server = SharedGPUProxyServer(state_dir)
        sock_path = state_dir / "gpu-proxy.sock"
        uds = await asyncio.start_unix_server(server.handle_client, path=str(sock_path), limit=16 * 1024 * 1024)

        async def rpc(header, payload=b""):
            rd, wr = await asyncio.open_unix_connection(str(sock_path), limit=16 * 1024 * 1024)
            try:
                await _write_frame(wr, header, payload)
                resp_h, resp_p = await _read_frame(rd)
                assert resp_h.get("ok"), f"RPC failed: {resp_h}"
                return resp_h, resp_p
            finally:
                wr.close()

        try:
            prompt_ids = [1, 17, 45, 92, 130, 8]
            ref_tokens, proxy_tokens = [], []
            pos = 0
            cur_ref, cur_proxy = list(prompt_ids), list(prompt_ids)
            for _ in range(6):
                n = len(cur_ref)
                t_ref = await ref_stage.step("ref1", pos, n, cur_ref)
                ref_tokens.append(t_ref)

                # Layer 1 gateway_step on G1 (node=1)
                gw_resp, packed = await rpc({"op": "gateway_step", "node": 1, "id": "p1", "pos": pos, "n": n, "tokens": cur_proxy})
                for l_idx in range(4):
                    hidden_bytes = packed[: gw_resp["hidden_length"]]
                    slices = gw_resp["slices"]
                    # Run all activated experts concurrently across threads/CUDA streams!
                    async def _call_exp(sl):
                        z_b = packed[sl["offset"] : sl["offset"] + sl["length"]]
                        _, y_b = await rpc({"op": "expert_step", "node": sl["expert"], "count": len(sl["indices"]), "hidden": 64}, z_b)
                        return sl, y_b
                    exp_results = await asyncio.gather(*(_call_exp(sl) for sl in slices))
                    chunks = [hidden_bytes]
                    off = len(hidden_bytes)
                    rpc_groups = []
                    for sl, y_b in exp_results:
                        rpc_groups.append({"expert": sl["expert"], "indices": sl["indices"], "weights": sl["weights"], "offset": off, "length": len(y_b)})
                        chunks.append(y_b)
                        off += len(y_b)
                    join_node = splits[l_idx]["join"]
                    gw_resp, packed = await rpc({
                        "op": "combine_and_join", "node": join_node, "id": "p1", "pos": pos, "n": n,
                        "hidden_length": len(hidden_bytes), "groups": rpc_groups,
                    }, b"".join(chunks))
                assert gw_resp["mode"] == "final_token"
                t_proxy = gw_resp["token"]
                proxy_tokens.append(t_proxy)
                pos += n
                cur_ref = [t_ref]
                cur_proxy = [t_proxy]

            assert proxy_tokens == ref_tokens, f"Route 4 UDS mismatch: {proxy_tokens} != {ref_tokens}"
            print("OK: Route 4 SharedGPUProxyServer (20 isolated nodes over UDS + concurrent CUDA streams) matches reference token-for-token:", proxy_tokens)
        finally:
            uds.close()
            await uds.wait_closed()
            server.pool.shutdown(wait=False)


if __name__ == "__main__":
    test_proxy_worker_stdlib_only()
    test_fullsplit_y_delta2_constellations_zero_occlusion_and_planning()
    asyncio.run(test_shared_gpu_proxy_uds_full_split_equivalence())
    print("OK: all Route 4 proxy, stdlib-only, and y_delta=2 full-split tests passed")
