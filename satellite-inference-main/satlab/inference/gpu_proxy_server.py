"""Host-side shared single-GPU inference service for Route 4 (execution_mode: shared_gpu_proxy).

Strict experimental discipline:
  - Holds ONE CUDA/PyTorch process on the host GPU with logically isolated per-satellite modules
    and per-satellite KV caches keyed by satellite ID.
  - NEVER forwards tensors between satellites internally. Every RPC accepts bytes that arrived
    at satellite S_u over OpenSN's real Linux network stack and returns result bytes to S_u so
    that container S_u itself transmits them over OpenSN TCP/IP routing to the next satellite.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import struct
import sys
import threading
from time import monotonic_ns as now

import torch
from transformers import AutoTokenizer

from satlab.inference.scheduler import encode_user_prompt
from satlab.inference.stage import build_stage


def _cfg_moe_splits(cfg):
    moe = cfg.get("moe") or {}
    if moe.get("splits"):
        return moe["splits"]
    if "layer" in moe:
        return [{
            "layer": moe["layer"],
            "gateway": moe.get("gateway"),
            "experts": moe.get("experts", []),
            "join": moe.get("join"),
        }]
    return []


async def _read_frame(reader):
    hsize, size = struct.unpack("!II", await reader.readexactly(8))
    if hsize > 262144 or size > 256 * 1024 * 1024:
        raise ValueError(f"IPC frame exceeds limit: hsize={hsize}, size={size}")
    header = json.loads(await reader.readexactly(hsize))
    payload = await reader.readexactly(size) if size else b""
    return header, payload


async def _write_frame(writer, header, payload=b""):
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    writer.write(struct.pack("!II", len(encoded), len(payload)) + encoded + payload)
    await writer.drain()


class SharedGPUProxyServer:
    def __init__(self, state_dir: Path):
        self.state = state_dir
        self.cfg = json.loads((state_dir / "scenario.json").read_text(encoding="utf-8"))
        self.model_root = Path(self.cfg["model_path"])
        self.roles = self.cfg.get("roles", {})
        self.count = len(self.cfg["layers"])
        self.order = self.cfg.get("stage_order", self.cfg.get("pipeline_nodes", list(range(1, self.count + 1))))
        self.splits = _cfg_moe_splits(self.cfg)
        self.out_splits = {s["gateway"]: s for s in self.splits if s.get("gateway") is not None}
        self.in_splits = {s["join"]: s for s in self.splits if s.get("join") is not None}
        self.full_split = bool((self.cfg.get("moe") or {}).get("full_split", False))

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_root, local_files_only=True)
        gen_file = self.model_root / "generation_config.json"
        gen = json.loads(gen_file.read_text(encoding="utf-8")) if gen_file.exists() else {}
        eos = gen.get("eos_token_id", self.tokenizer.eos_token_id)
        self.eos_ids = list(eos if isinstance(eos, list) else ([eos] if eos is not None else []))

        self.stages = {}
        self.node_locks = {}
        self.stage_meta = {}
        for sid in range(1, self.cfg["satellites"] + 1):
            role = self.roles.get(str(sid), "pipeline")
            if role == "relay":
                continue
            rank = (self.order.index(sid) + 1) if role != "expert" else 0
            stage = build_stage(role, rank, sid, self.cfg, self.model_root)
            self.stages[sid] = stage
            self.node_locks[sid] = threading.Lock()
            layer = getattr(stage, "layer", None)
            self.stage_meta[sid] = {
                "role": role,
                "rank": rank if role != "expert" else None,
                "layers": list(stage.indices),
                "layer": (layer + 1) if layer is not None else None,
                "expert": getattr(stage, "expert", None),
                "hidden_size": int(stage.config.hidden_size),
                "max_position_embeddings": int(stage.config.max_position_embeddings),
                "final_join": bool(getattr(stage, "final_join", False)),
            }

        self.device_name = torch.cuda.get_device_name()
        self.weight_bytes = int(torch.cuda.memory_allocated())
        self.tok_lock = threading.Lock()
        self._tls = threading.local()
        workers = int(os.environ.get("SATLAB_PROXY_WORKERS", "8"))
        self.pool = ThreadPoolExecutor(max_workers=max(2, workers))

    def _thread_stream(self):
        stream = getattr(self._tls, "cuda_stream", None)
        if stream is None:
            stream = torch.cuda.Stream()
            self._tls.cuda_stream = stream
        return stream

    def _pack_gateway_outputs(self, node, hidden, z, scores, indices):
        out_split = self.out_splits[node]
        chunks = []
        offset = 0
        hidden_bytes = hidden.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        chunks.append(hidden_bytes)
        hidden_len = len(hidden_bytes)
        offset += hidden_len

        slices = []
        for expert_index, expert_sat in enumerate(out_split["experts"]):
            mask = indices == expert_index
            if not bool(mask.any()):
                continue
            tokens, slots = torch.where(mask)
            rows = tokens.tolist()
            weights = scores[tokens, slots].float().tolist()
            z_bytes = z[0, tokens].contiguous().view(torch.uint8).cpu().numpy().tobytes()
            slices.append({
                "expert": expert_sat,
                "indices": rows,
                "weights": weights,
                "offset": offset,
                "length": len(z_bytes),
            })
            chunks.append(z_bytes)
            offset += len(z_bytes)
        return hidden_len, slices, b"".join(chunks)

    def _combine_tensors(self, stage, n, hidden_bytes, groups, payload):
        hidden_size = stage.config.hidden_size
        hidden = torch.frombuffer(bytearray(hidden_bytes), dtype=stage.dtype).reshape(1, n, hidden_size).to("cuda")
        output = torch.zeros_like(hidden)
        for grp in groups:
            off = grp["offset"]
            length = grp["length"]
            rows_list = grp["indices"]
            y_raw = payload[off : off + length]
            y = torch.frombuffer(bytearray(y_raw), dtype=stage.dtype).reshape(len(rows_list), hidden_size).to("cuda")
            weights = torch.tensor(grp["weights"], dtype=y.dtype, device="cuda")
            rows = torch.tensor(rows_list, dtype=torch.long, device="cuda")
            output[0, rows] += y * weights[:, None]
        return hidden + output

    def _execute_sync(self, header, payload, enqueued_ns):
        op = header["op"]
        started_ns = now()
        ipc_queue_ms = (started_ns - enqueued_ns) / 1e6

        if op == "info":
            node = header.get("node")
            meta = self.stage_meta.get(node, {}) if node is not None else {}
            return {
                "ok": True,
                "gpu": self.device_name,
                "torch": torch.__version__,
                "pid": os.getpid(),
                "weight_bytes": self.weight_bytes,
                "eos_ids": self.eos_ids,
                "stage": meta,
                "ipc_queue_ms": ipc_queue_ms,
                "gpu_compute_ms": 0.0,
            }, b""

        if op == "tokenize":
            with self.tok_lock:
                ids = encode_user_prompt(self.tokenizer, header["prompt"])
            return {"ok": True, "prompt_ids": ids, "ipc_queue_ms": ipc_queue_ms, "gpu_compute_ms": 0.0}, b""

        if op == "decode_tokens":
            with self.tok_lock:
                text = self.tokenizer.decode(header["token_ids"], skip_special_tokens=True)
            return {"ok": True, "text": text, "ipc_queue_ms": ipc_queue_ms, "gpu_compute_ms": 0.0}, b""

        node = int(header["node"])
        stage = self.stages[node]
        role = self.roles.get(str(node), "pipeline")

        if op == "release":
            with self.node_locks[node]:
                stage.cache.pop(header["id"], None)
            return {"ok": True, "ipc_queue_ms": ipc_queue_ms, "gpu_compute_ms": 0.0}, b""

        stream = self._thread_stream()
        with self.node_locks[node]:
            t0 = now()
            with torch.cuda.stream(stream):
                if op == "stage_step":
                    data = header["tokens"] if "tokens" in header else payload
                    # stage.step is async only by signature; execute its coroutine body directly
                    res = _run_coro_sync(stage.step(header["id"], header["pos"], header["n"], data))
                    stream.synchronize()
                    gpu_ms = (now() - t0) / 1e6
                    if isinstance(res, int):
                        return {
                            "ok": True, "token": res, "active_kv": len(stage.cache),
                            "gpu_compute_ms": gpu_ms, "ipc_queue_ms": ipc_queue_ms,
                        }, b""
                    return {
                        "ok": True, "active_kv": len(stage.cache),
                        "gpu_compute_ms": gpu_ms, "ipc_queue_ms": ipc_queue_ms,
                    }, res

                if op == "gateway_step":
                    data = header["tokens"] if "tokens" in header else payload
                    hidden, z, scores, indices = _run_coro_sync(
                        stage.step(header["id"], header["pos"], header["n"], data)
                    )
                    hidden_len, slices, out_bytes = self._pack_gateway_outputs(node, hidden, z, scores, indices)
                    stream.synchronize()
                    gpu_ms = (now() - t0) / 1e6
                    return {
                        "ok": True, "hidden_length": hidden_len, "slices": slices,
                        "active_kv": len(stage.cache),
                        "gpu_compute_ms": gpu_ms, "ipc_queue_ms": ipc_queue_ms,
                    }, out_bytes

                if op == "expert_step":
                    y_bytes = stage.expert_step(payload, int(header["count"]), int(header["hidden"]))
                    stream.synchronize()
                    gpu_ms = (now() - t0) / 1e6
                    return {
                        "ok": True, "gpu_compute_ms": gpu_ms, "ipc_queue_ms": ipc_queue_ms,
                    }, y_bytes

                if op == "combine_and_join":
                    n = int(header["n"])
                    hidden_len = int(header["hidden_length"])
                    hidden_bytes = payload[:hidden_len]
                    groups = header["groups"]
                    c0 = now()
                    x = self._combine_tensors(stage, n, hidden_bytes, groups, payload)
                    stream.synchronize()
                    c1 = now()
                    combine_ms = (c1 - c0) / 1e6

                    if role == "gateway_join":
                        if getattr(stage, "final_join", False):
                            h0 = now()
                            tok = stage.finalize_token(x)
                            stream.synchronize()
                            h1 = now()
                            gpu_ms = (h1 - t0) / 1e6
                            return {
                                "ok": True, "mode": "final_token", "token": tok,
                                "combine_ms": combine_ms, "head_ms": (h1 - h0) / 1e6,
                                "gpu_compute_ms": gpu_ms, "ipc_queue_ms": ipc_queue_ms,
                                "active_kv": len(stage.cache),
                            }, b""
                        g0 = now()
                        hidden, z, scores, indices = _run_coro_sync(
                            stage.step(header["id"], header["pos"], n, x)
                        )
                        out_h_len, slices, out_bytes = self._pack_gateway_outputs(node, hidden, z, scores, indices)
                        stream.synchronize()
                        g1 = now()
                        gpu_ms = (g1 - t0) / 1e6
                        return {
                            "ok": True, "mode": "gateway_next",
                            "hidden_length": out_h_len, "slices": slices,
                            "combine_ms": combine_ms, "dispatch_gpu_ms": (g1 - g0) / 1e6,
                            "gpu_compute_ms": gpu_ms, "ipc_queue_ms": ipc_queue_ms,
                            "active_kv": len(stage.cache),
                        }, out_bytes

                    # Normal join stage
                    j0 = now()
                    res = _run_coro_sync(stage.join_step(header["id"], header["pos"], n, x))
                    stream.synchronize()
                    j1 = now()
                    gpu_ms = (j1 - t0) / 1e6
                    if isinstance(res, int):
                        return {
                            "ok": True, "mode": "join_token", "token": res,
                            "combine_ms": combine_ms, "join_gpu_ms": (j1 - j0) / 1e6,
                            "gpu_compute_ms": gpu_ms, "ipc_queue_ms": ipc_queue_ms,
                            "active_kv": len(stage.cache),
                        }, b""
                    return {
                        "ok": True, "mode": "join_hidden",
                        "combine_ms": combine_ms, "join_gpu_ms": (j1 - j0) / 1e6,
                        "gpu_compute_ms": gpu_ms, "ipc_queue_ms": ipc_queue_ms,
                        "active_kv": len(stage.cache),
                    }, res

                raise ValueError(f"Unknown GPU proxy op: {op!r}")

    async def handle_client(self, reader, writer):
        loop = asyncio.get_running_loop()
        try:
            while True:
                try:
                    header, payload = await _read_frame(reader)
                except asyncio.IncompleteReadError:
                    return
                enqueued_ns = now()
                try:
                    resp_header, resp_payload = await loop.run_in_executor(
                        self.pool, self._execute_sync, header, payload, enqueued_ns
                    )
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    resp_header, resp_payload = {"ok": False, "error": repr(exc)}, b""
                await _write_frame(writer, resp_header, resp_payload)
        finally:
            writer.close()

    async def serve(self):
        sock_path = self.state / "gpu-proxy.sock"
        sock_path.unlink(missing_ok=True)
        server = await asyncio.start_unix_server(self.handle_client, path=str(sock_path), limit=16 * 1024 * 1024)
        os.chmod(sock_path, 0o666)
        ready_info = {
            "pid": os.getpid(),
            "gpu": self.device_name,
            "torch": torch.__version__,
            "weight_bytes": self.weight_bytes,
            "active_nodes": sorted(self.stages),
            "socket": str(sock_path),
        }
        (self.state / "gpu-proxy.pid").write_text(str(os.getpid()), encoding="utf-8")
        tmp = self.state / "gpu-proxy.ready.tmp"
        tmp.write_text(json.dumps(ready_info, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state / "gpu-proxy.ready")
        print(f"[gpu_proxy_server] ready pid={os.getpid()} nodes={len(self.stages)} gpu={self.device_name} weight_mib={self.weight_bytes / 1048576:.1f}", flush=True)
        stop_ev = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, stop_ev.set)
            except NotImplementedError:
                pass
        async with server:
            await stop_ev.wait()
        self.pool.shutdown(wait=False)
        sock_path.unlink(missing_ok=True)


def _run_coro_sync(coro):
    """Execute a non-yielding async stage method synchronously inside a worker thread."""
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise RuntimeError("Stage coroutine unexpectedly yielded inside GPU proxy worker thread")


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("SATLAB_CPU_THREADS", "2")))
    asyncio.run(SharedGPUProxyServer(Path(sys.argv[1])).serve())
