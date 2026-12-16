"""Ultra-light pure-stdlib satellite container proxy for Route 4 (execution_mode: shared_gpu_proxy).

STRICT CONSTRAINTS:
  - Uses ONLY Python standard library modules. NEVER imports torch, transformers, or numpy.
  - Receives and transmits all inter-satellite activation tensors over OpenSN's real Linux
    network namespace, veth links, tc netem/tbf shaping, and kernel IP routing table.
  - Calls the host shared GPU service over local Unix Domain Socket (/state/gpu-proxy.sock)
    strictly for THIS satellite's local operator compute, recording exact ipc_ms & gpu_compute_ms.
"""
import asyncio
from collections import deque
import fcntl
import json
import os
from pathlib import Path
import socket
import struct
import sys
import time
from time import monotonic_ns as now
import uuid

PORT = 43106


def _assert_stdlib_only():
    for forbidden in ("torch", "transformers", "numpy"):
        if forbidden in sys.modules:
            raise RuntimeError(f"proxy_worker must never import {forbidden}")


def ip(rank):
    return f"10.251.{rank // 256}.{rank % 256}"


async def frame(reader):
    hsize, size = struct.unpack("!II", await reader.readexactly(8))
    if hsize > 262144 or size > 256 * 1024 * 1024:
        raise ValueError("frame exceeds limit")
    return json.loads(await reader.readexactly(hsize)), (await reader.readexactly(size) if size else b"")


async def send_frame(stream, header, payload=b""):
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    stream.write(struct.pack("!II", len(encoded), len(payload)) + encoded + payload)
    await stream.drain()


def append_event(path, record):
    with Path(path).open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()


def stage_event(state, node, event, **fields):
    record = dict(event=event, ns=now(), node=node, **fields)
    append_event(state / "inference-events.jsonl", record)
    append_event(state / "logs" / f"S{node}.jsonl", record)


def read_cgroup_memory_peak():
    peak_file = Path("/sys/fs/cgroup/memory.peak")
    if peak_file.is_file():
        raw = peak_file.read_text().strip()
        if raw.isdigit():
            return int(raw)
    return None


def read_cgroup_resources(cpu_threads):
    quota_us = period_us = mem_bytes = None
    cpuset = None
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    if cpu_max.is_file():
        parts = cpu_max.read_text().strip().split()
        if len(parts) == 2:
            if parts[0].isdigit():
                quota_us = int(parts[0])
            if parts[1].isdigit():
                period_us = int(parts[1])
    mem_max = Path("/sys/fs/cgroup/memory.max")
    if mem_max.is_file():
        raw = mem_max.read_text().strip()
        if raw.isdigit():
            mem_bytes = int(raw)
    cpuset_file = Path("/sys/fs/cgroup/cpuset.cpus.effective")
    if cpuset_file.is_file():
        raw = cpuset_file.read_text().strip()
        if raw:
            cpuset = raw
    return {
        "cpu_quota_us": quota_us,
        "cpu_period_us": period_us,
        "memory_max_bytes": mem_bytes,
        "memory_peak_bytes": read_cgroup_memory_peak(),
        "cpuset_effective": cpuset,
        "cpu_threads": cpu_threads,
    }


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


def _latency(accepted, admitted, tokens):
    gaps = [(b - a) / 1e6 for a, b in zip(tokens, tokens[1:])]
    return dict(
        queue_ms=(admitted - accepted) / 1e6,
        ttft_ms=(tokens[0] - accepted) / 1e6,
        token_intervals_ms=gaps,
        tpot_ms=(sum(gaps) / len(gaps)) if gaps else None,
    )


class IPCClient:
    """Pooled Unix Domain Socket client to the host shared GPU proxy service."""

    def __init__(self, sock_path: Path, pool_size: int = 2):
        self.sock_path = str(sock_path)
        self.pool_size = pool_size
        self._pool = asyncio.Queue()
        self._created = 0

    async def _acquire(self):
        if not self._pool.empty():
            return self._pool.get_nowait()
        if self._created < self.pool_size:
            self._created += 1
            return await asyncio.open_unix_connection(self.sock_path, limit=16 * 1024 * 1024)
        return await self._pool.get()

    async def call(self, header, payload=b""):
        t0 = now()
        rd, wr = await self._acquire()
        try:
            await send_frame(wr, header, payload)
            resp_header, resp_payload = await frame(rd)
            self._pool.put_nowait((rd, wr))
        except Exception:
            wr.close()
            self._created = max(0, self._created - 1)
            raise
        t1 = now()
        if not resp_header.get("ok"):
            raise RuntimeError(f"GPU proxy error on {header.get('op')}: {resp_header.get('error')}")
        rpc_ms = (t1 - t0) / 1e6
        gpu_ms = float(resp_header.get("gpu_compute_ms", 0.0))
        resp_header["rpc_total_ms"] = rpc_ms
        resp_header["ipc_ms"] = max(0.0, rpc_ms - gpu_ms)
        return resp_header, resp_payload


class ProxyScheduler:
    """Stdlib-only ingress request scheduler; delegates tokenization to host proxy RPC."""

    def __init__(self, cfg, ipc: IPCClient, eos_ids, max_pos, process, on_release, log):
        self.cfg = cfg
        self.ipc = ipc
        self.eos = set(eos_ids)
        self.max_pos = max_pos
        self.process = process
        self.on_release = on_release
        self.log = log
        self.active = {}
        self.pending = deque()

    async def reply_token(self, h):
        rid, token = h["id"], h["token"]
        r = self.active[rid]
        stamp = now()
        self.log("token", id=rid, token_index=len(r["ids"]), received_ns=stamp)
        r["times"].append(stamp)
        r["ids"].append(token)
        if token not in self.eos and len(r["ids"]) < r["limit"]:
            pos = len(r["prompt_ids"]) + len(r["ids"]) - 1
            await self.process(dict(kind="step", id=rid, pos=pos, n=1), [token])
            return
        await self.on_release(rid)
        del self.active[rid]
        dec_resp, _ = await self.ipc.call({"op": "decode_tokens", "token_ids": r["ids"]})
        times = r["times"]
        result_row = dict(
            request_id=rid, prompt=r["prompt"], text=dec_resp["text"], token_ids=r["ids"],
            prompt_tokens=len(r["prompt_ids"]),
            finish_reason="eos" if token in self.eos else "length",
            accepted_ns=r["accepted"], admitted_ns=r["admitted"], token_ns=times,
            **_latency(r["accepted"], r["admitted"], times),
        )
        if r.get("meta"):
            for k, v in r["meta"].items():
                if k not in result_row:
                    result_row[k] = v
        r["future"].set_result(result_row)
        await self.admit()

    async def admit(self):
        while self.pending and len(self.active) < self.cfg["max_active"]:
            r = self.pending.popleft()
            rid = r["id"]
            self.active[rid] = r
            r["admitted"] = now()
            await self.process(dict(kind="step", id=rid, pos=0, n=len(r["prompt_ids"])), r["prompt_ids"])

    async def submit(self, rd, wr):
        try:
            msg = json.loads(await rd.readline())
            accepted = now()
            prompts, limit = msg["prompts"], msg["max_new_tokens"]
            meta_list = msg.get("meta")
            if meta_list is not None and (not isinstance(meta_list, list) or len(meta_list) != len(prompts)):
                raise ValueError("meta must match prompts length")
            if (not isinstance(prompts, list) or not prompts
                    or len(prompts) + len(self.active) + len(self.pending) > self.cfg["max_pending"] + self.cfg["max_active"]):
                raise ValueError("queue full or empty submission")
            if not isinstance(limit, int) or not 1 <= limit < self.cfg["max_context"]:
                raise ValueError("invalid generation limit")
            rows = []
            for idx, prompt in enumerate(prompts):
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("empty prompt")
                tok_resp, _ = await self.ipc.call({"op": "tokenize", "prompt": prompt})
                tokens = tok_resp["prompt_ids"]
                if len(tokens) + limit > min(self.cfg["max_context"], self.max_pos):
                    raise ValueError("context budget exceeded")
                row_meta = meta_list[idx] if (meta_list and isinstance(meta_list[idx], dict)) else None
                rows.append(dict(
                    id=uuid.uuid4().hex, accepted=accepted, prompt=prompt, prompt_ids=tokens,
                    ids=[], times=[], limit=limit, meta=row_meta,
                    future=asyncio.get_running_loop().create_future(),
                ))
            self.pending.extend(rows)
            await self.admit()
            result = {"results": await asyncio.gather(*(r["future"] for r in rows))}
        except (ValueError, KeyError, TypeError) as exc:
            result = {"error": str(exc)}
        try:
            wr.write((json.dumps(result, ensure_ascii=False) + "\n").encode("utf-8"))
            await wr.drain()
        finally:
            wr.close()


class ProxyWorker:
    def __init__(self, node: int, state: Path):
        _assert_stdlib_only()
        self.state = state
        self.node = node
        self.cfg = json.loads((state / "scenario.json").read_text(encoding="utf-8"))
        self.role = self.cfg.get("roles", {}).get(str(node), "pipeline")
        self.count = len(self.cfg["layers"])
        self.order = self.cfg.get("stage_order", self.cfg.get("pipeline_nodes", list(range(1, self.count + 1))))
        self.rank = self.order.index(node) + 1 if self.role != "expert" else None
        self.splits = _cfg_moe_splits(self.cfg)
        self.out_split = next((s for s in self.splits if s.get("gateway") == node), None)
        self.in_split = next((s for s in self.splits if s.get("join") == node), None)
        self.expert_split = next((s for s in self.splits if node in s.get("experts", [])), None)
        self.is_ingress = (self.rank == 1 and self.role != "expert")
        self.final_join = bool((self.cfg.get("moe") or {}).get("full_split") and self.is_ingress)
        self.ipc = IPCClient(state / "gpu-proxy.sock", pool_size=2 if self.is_ingress else 1)
        self.proxy_info = None
        self.stage_meta = None
        self.scheduler = None
        self.outgoing = None
        self.join_reader = None
        self.join_writer = None
        self.expert_writers = {}
        self.pending = {}
        self.results = {}
        self.ready = asyncio.Event()
        self._token_queue = asyncio.Queue() if self.final_join else None

    def log(self, event, **fields):
        stage_event(self.state, self.node, event, **fields)

    async def send(self, header, payload=b""):
        await self.ready.wait()
        await send_frame(self.outgoing, header, payload)

    async def connect_pair(self, host):
        deadline = time.monotonic() + 600
        while True:
            try:
                reader, writer = await asyncio.open_connection(
                    host, PORT, local_addr=(ip(self.node), 0), limit=16 * 1024 * 1024
                )
                writer.get_extra_info("socket").setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return reader, writer
            except OSError:
                if time.monotonic() > deadline:
                    raise
                await asyncio.sleep(0.2)

    async def connect(self, host):
        _, writer = await self.connect_pair(host)
        return writer

    async def _ingress_process(self, h, data):
        if self.role in ("gateway", "gateway_join"):
            await self.process_gateway(h, data)
        else:
            await self.process(h, data)

    async def release_from_ingress(self, rid):
        await self.ipc.call({"op": "release", "node": self.node, "id": rid})
        for key in [k for k in self.pending if k[0] == rid]:
            self.pending.pop(key, None)
        for key in [k for k in self.results if k[0] == rid]:
            self.results.pop(key, None)
        if self.role in ("gateway", "gateway_join"):
            await self.ready.wait()
            sends = [send_frame(writer, dict(kind="release", id=rid), b"")
                     for writer in self.expert_writers.values()]
            if self.rank < self.count:
                sends.append(send_frame(self.join_writer, dict(kind="release", id=rid), b""))
            await asyncio.gather(*sends)
        elif self.rank < self.count:
            await self.send(dict(kind="release", id=rid))
        self.log("release", id=rid, memory_peak_bytes=read_cgroup_memory_peak())

    async def process(self, h, data):
        start = now()
        req = {"op": "stage_step", "node": self.node, "id": h["id"], "pos": h["pos"], "n": h["n"]}
        payload = b""
        if isinstance(data, list):
            req["tokens"] = data
        else:
            payload = data
        resp, out_bytes = await self.ipc.call(req, payload)
        self.log(
            "forward", id=h["id"], pos=h["pos"], n=h["n"], start_ns=start, end_ns=now(),
            recv_bytes=len(payload), send_bytes=len(out_bytes),
            active_kv=resp["active_kv"],
            gpu_compute_ms=resp["gpu_compute_ms"], ipc_ms=resp["ipc_ms"],
            ipc_queue_ms=resp["ipc_queue_ms"],
        )
        if self.rank == self.count:
            await self.send(dict(kind="token", id=h["id"], token=resp["token"]))
        else:
            await self.send(h, out_bytes)

    async def _fanout_gateway_slices(self, h, start_ns, resp, packed_bytes, extra_log_fields=None):
        split_layer = self.out_split["layer"]
        hidden_len = resp["hidden_length"]
        hidden_bytes = packed_bytes[:hidden_len]
        slices = resp["slices"]
        groups, sends, send_bytes = [], [], 0
        for sl in slices:
            expert = sl["expert"]
            rows = sl["indices"]
            z_bytes = packed_bytes[sl["offset"] : sl["offset"] + sl["length"]]
            groups.append(dict(expert=expert, indices=rows, weights=sl["weights"]))
            send_bytes += len(z_bytes)
            sends.append(send_frame(
                self.expert_writers[expert],
                dict(kind="moe_dispatch", id=h["id"], pos=h["pos"], layer=split_layer, expert=expert, indices=rows),
                z_bytes,
            ))
        send_bytes += len(hidden_bytes)
        sends.append(send_frame(
            self.join_writer,
            dict(kind="moe_residual", id=h["id"], pos=h["pos"], layer=split_layer, n=h["n"], groups=groups),
            hidden_bytes,
        ))
        dispatch_start = now()
        await asyncio.gather(*sends)
        ack, _ = await asyncio.wait_for(frame(self.join_reader), 120)
        if (ack.get("kind") != "moe_ack" or ack.get("id") != h["id"]
                or ack.get("pos") != h["pos"]
                or (ack.get("layer") is not None and ack.get("layer") != split_layer)):
            raise ValueError(f"invalid MoE ack: {ack}")
        end = now()
        fields = dict(
            id=h["id"], pos=h["pos"], n=h["n"], layer=split_layer,
            start_ns=start_ns, end_ns=end,
            counts={str(group["expert"]): len(group["indices"]) for group in groups},
            dispatch_ms=(dispatch_start - start_ns) / 1e6,
            ack_wait_ms=(end - dispatch_start) / 1e6,
            send_bytes=send_bytes, active_kv=resp["active_kv"],
            gpu_compute_ms=resp.get("dispatch_gpu_ms", resp["gpu_compute_ms"]),
            ipc_ms=resp["ipc_ms"], ipc_queue_ms=resp["ipc_queue_ms"],
        )
        if extra_log_fields:
            fields.update(extra_log_fields)
        self.log("moe_route", **fields)

    async def process_gateway(self, h, data):
        await self.ready.wait()
        start = now()
        req = {"op": "gateway_step", "node": self.node, "id": h["id"], "pos": h["pos"], "n": h["n"]}
        payload = b""
        if isinstance(data, list):
            req["tokens"] = data
        else:
            payload = data
        resp, packed_bytes = await self.ipc.call(req, payload)
        await self._fanout_gateway_slices(h, start, resp, packed_bytes)

    async def process_expert(self, h, data, _writer):
        start = now()
        count = len(h["indices"])
        split_layer = self.expert_split["layer"]
        resp, y_bytes = await self.ipc.call(
            {"op": "expert_step", "node": self.node, "count": count, "hidden": self.stage_meta["hidden_size"]},
            data,
        )
        end_compute = now()
        await send_frame(
            self.join_writer,
            dict(kind="moe_result", id=h["id"], pos=h["pos"], layer=split_layer, expert=h["expert"], indices=h["indices"]),
            y_bytes,
        )
        self.log(
            "expert_forward", id=h["id"], pos=h["pos"], layer=split_layer, expert=h["expert"],
            tokens=count, start_ns=start, end_ns=end_compute,
            compute_ms=resp["gpu_compute_ms"],
            gpu_compute_ms=resp["gpu_compute_ms"], ipc_ms=resp["ipc_ms"],
            ipc_queue_ms=resp["ipc_queue_ms"],
            recv_bytes=len(data), send_bytes=len(y_bytes),
        )

    def _maybe_ready(self, pending):
        if all(expert in pending["results"] and len(pending["results"][expert][0]) == count
               for expert, count in pending["expected"].items()):
            pending["event"].set()

    def accept_result(self, h, data):
        layer = h.get("layer", self.in_split["layer"])
        key, expert = (h["id"], h["pos"], layer), h["expert"]
        indices = h["indices"]
        pending = self.pending.get(key)
        if pending is None:
            if expert in self.results.setdefault(key, {}):
                raise ValueError("duplicate expert result")
            self.results[key][expert] = (indices, data)
            return
        expected = pending["expected"].get(expert)
        if expected is None or expected != len(indices):
            raise ValueError("unexpected expert result")
        if expert in pending["results"]:
            raise ValueError("duplicate expert result")
        pending["results"][expert] = (indices, data)
        pending["arrived"][expert] = now()
        self._maybe_ready(pending)

    async def accept_residual(self, h, data, wr):
        in_layer = h.get("layer", self.in_split["layer"])
        key = (h["id"], h["pos"], in_layer)
        if key in self.pending:
            raise ValueError("duplicate MoE residual")
        n = h["n"]
        groups = {int(group["expert"]): group for group in h["groups"]}
        expected = {expert: len(group["indices"]) for expert, group in groups.items()}
        pending = dict(
            id=h["id"], pos=h["pos"], layer=in_layer, n=n, hidden_bytes=data, groups=groups,
            expected=expected, results={}, arrived={}, start=now(),
            bytes_in=len(data), event=asyncio.Event(),
        )
        self.pending[key] = pending
        for expert, (indices, y_bytes) in self.results.pop(key, {}).items():
            expected_count = pending["expected"].get(expert)
            if expected_count is None or expected_count != len(indices):
                raise ValueError("unexpected buffered expert result")
            pending["results"][expert] = (indices, y_bytes)
            pending["arrived"][expert] = now()
        self._maybe_ready(pending)
        await asyncio.wait_for(pending["event"].wait(), 120)

        combine_start = now()
        chunks = [pending["hidden_bytes"]]
        offset = len(pending["hidden_bytes"])
        rpc_groups = []
        total_expert_bytes = 0
        for expert, (indices, y_bytes) in pending["results"].items():
            group = pending["groups"][expert]
            if list(indices) != group["indices"]:
                raise ValueError("expert indices differ from routing")
            rpc_groups.append({
                "expert": expert,
                "indices": list(indices),
                "weights": group["weights"],
                "offset": offset,
                "length": len(y_bytes),
            })
            chunks.append(y_bytes)
            offset += len(y_bytes)
            total_expert_bytes += len(y_bytes)
        rpc_payload = b"".join(chunks)

        resp, out_bytes = await self.ipc.call(
            {
                "op": "combine_and_join", "node": self.node,
                "id": h["id"], "pos": h["pos"], "n": n,
                "hidden_length": len(pending["hidden_bytes"]),
                "groups": rpc_groups,
            },
            rpc_payload,
        )
        combine_end = now()
        await send_frame(wr, dict(kind="moe_ack", id=key[0], pos=key[1], layer=in_layer), b"")
        self.log(
            "moe_combine", id=key[0], pos=key[1], n=n, layer=in_layer,
            start_ns=pending["start"], combine_start_ns=combine_start, combine_end_ns=combine_end,
            expected_counts={str(expert): count for expert, count in expected.items()},
            arrived_at={str(expert): stamp for expert, stamp in pending["arrived"].items()},
            wait_ms=(combine_start - pending["start"]) / 1e6,
            combine_ms=resp["combine_ms"],
            gpu_compute_ms=resp["combine_ms"],
            ipc_ms=resp["ipc_ms"], ipc_queue_ms=resp["ipc_queue_ms"],
            bytes_in=pending["bytes_in"] + total_expert_bytes,
        )
        self.pending.pop(key, None)

        mode = resp["mode"]
        if mode == "final_token":
            self.log(
                "forward", id=h["id"], pos=h["pos"], n=n, start_ns=combine_start, end_ns=combine_end,
                recv_bytes=0, send_bytes=0, active_kv=resp["active_kv"],
                gpu_compute_ms=resp["head_ms"], ipc_ms=0.0, ipc_queue_ms=0.0,
            )
            await self._token_queue.put(dict(kind="token", id=h["id"], token=resp["token"]))
        elif mode == "gateway_next":
            # Combine + next layer attention/gate ran in one local UDS RPC on this satellite;
            # now this satellite container transmits next layer's slices over OpenSN TCP.
            gw_start = combine_end - round(resp["dispatch_gpu_ms"] * 1e6)
            resp_next = dict(resp, ipc_ms=0.0, ipc_queue_ms=0.0)
            await self._fanout_gateway_slices(
                dict(kind="step", id=h["id"], pos=h["pos"], n=n), gw_start, resp_next, out_bytes
            )
        elif mode == "join_token":
            self.log(
                "forward", id=h["id"], pos=h["pos"], n=n, start_ns=combine_start, end_ns=combine_end,
                recv_bytes=0, send_bytes=0, active_kv=resp["active_kv"],
                gpu_compute_ms=resp["join_gpu_ms"], ipc_ms=0.0, ipc_queue_ms=0.0,
            )
            await self.send(dict(kind="token", id=h["id"], token=resp["token"]))
        elif mode == "join_hidden":
            self.log(
                "forward", id=h["id"], pos=h["pos"], n=n, start_ns=combine_start, end_ns=combine_end,
                recv_bytes=0, send_bytes=len(out_bytes), active_kv=resp["active_kv"],
                gpu_compute_ms=resp["join_gpu_ms"], ipc_ms=0.0, ipc_queue_ms=0.0,
            )
            await self.send(dict(kind="step", id=h["id"], pos=h["pos"], n=n), out_bytes)
        else:
            raise ValueError(f"Unknown combine_and_join mode {mode!r}")

    async def release_gateway(self, h):
        rid = h["id"]
        await self.ipc.call({"op": "release", "node": self.node, "id": rid})
        for key in [k for k in self.pending if k[0] == rid]:
            self.pending.pop(key, None)
        for key in [k for k in self.results if k[0] == rid]:
            self.results.pop(key, None)
        sends = [send_frame(writer, dict(kind="release", id=rid), b"")
                 for writer in self.expert_writers.values()]
        if self.rank < self.count:
            sends.append(send_frame(self.join_writer, dict(kind="release", id=rid), b""))
        await asyncio.gather(*sends)
        self.log("release", id=rid, memory_peak_bytes=read_cgroup_memory_peak())

    async def release_join(self, h):
        rid = h["id"]
        await self.ipc.call({"op": "release", "node": self.node, "id": rid})
        for key in [k for k in self.pending if k[0] == rid]:
            self.pending.pop(key, None)
        for key in [k for k in self.results if k[0] == rid]:
            self.results.pop(key, None)
        if self.rank < self.count:
            await self.send(h)
        self.log("release", id=rid, memory_peak_bytes=read_cgroup_memory_peak())

    async def peer_join(self, rd, wr):
        while True:
            h, data = await frame(rd)
            if h["kind"] == "moe_result":
                self.accept_result(h, data)
            elif h["kind"] == "moe_residual":
                await self.accept_residual(h, data, wr)
            elif h["kind"] == "release":
                if self.role == "gateway_join":
                    await self.release_gateway(h)
                else:
                    await self.release_join(h)
            elif self.is_ingress and h["kind"] == "token":
                await self.scheduler.reply_token(h)
            else:
                raise ValueError(h["kind"])

    async def _token_loop(self):
        while True:
            msg = await self._token_queue.get()
            await self.scheduler.reply_token(msg)

    async def peer(self, rd, wr):
        try:
            if self.role in ("join", "gateway_join"):
                await self.peer_join(rd, wr)
                return
            while True:
                h, data = await frame(rd)
                if h["kind"] == "release":
                    if self.role == "expert":
                        self.log("release", id=h["id"], memory_peak_bytes=read_cgroup_memory_peak())
                    elif self.role == "gateway":
                        await self.release_gateway(h)
                    else:
                        await self.ipc.call({"op": "release", "node": self.node, "id": h["id"]})
                        if self.rank < self.count:
                            await self.send(h)
                        self.log("release", id=h["id"], memory_peak_bytes=read_cgroup_memory_peak())
                elif self.role == "gateway" and h["kind"] == "step":
                    await self.process_gateway(h, data)
                elif self.role == "expert" and h["kind"] == "moe_dispatch":
                    await self.process_expert(h, data, wr)
                elif self.role == "pipeline" and h["kind"] == "step":
                    await self.process(h, data)
                elif self.is_ingress and h["kind"] == "token":
                    await self.scheduler.reply_token(h)
                else:
                    raise ValueError(h["kind"])
        except Exception as exc:
            self.log("peer_failure", error=repr(exc))
            import traceback
            traceback.print_exc()
            os._exit(1)
        finally:
            wr.close()

    async def serve(self):
        _assert_stdlib_only()
        info, _ = await self.ipc.call({"op": "info", "node": self.node})
        self.proxy_info = info
        self.stage_meta = info["stage"]
        if self.is_ingress:
            self.scheduler = ProxyScheduler(
                self.cfg, self.ipc, info["eos_ids"],
                self.stage_meta["max_position_embeddings"],
                self._ingress_process, self.release_from_ingress, self.log,
            )
        listener = await asyncio.start_server(self.peer, ip(self.node), PORT, limit=16 * 1024 * 1024)
        if self._token_queue is not None:
            asyncio.create_task(self._token_loop())
        if self.role == "pipeline":
            nxt = self.order[self.rank % self.count]
            self.outgoing = await self.connect(ip(nxt))
            peer = ip(nxt)
        elif self.role in ("gateway", "gateway_join"):
            nxt = self.out_split["join"]
            self.join_reader, self.join_writer = await self.connect_pair(ip(nxt))
            self.outgoing = self.join_writer
            for expert in self.out_split["experts"]:
                self.expert_writers[expert] = await self.connect(ip(expert))
            peer = ip(nxt)
        elif self.role == "expert":
            nxt = self.expert_split["join"]
            self.join_reader, self.join_writer = await self.connect_pair(ip(nxt))
            peer = ip(nxt)
        else:
            nxt = self.order[self.rank % self.count]
            self.outgoing = await self.connect(ip(nxt))
            peer = ip(nxt)
        self.ready.set()
        if self.is_ingress:
            path = self.state / "submit.sock"
            path.unlink(missing_ok=True)
            self.control = await asyncio.start_unix_server(self.scheduler.submit, str(path))
        _assert_stdlib_only()
        split_info = self.expert_split or self.out_split or self.in_split or {}
        self.log(
            "ready", rank=self.rank, role=self.role,
            execution_mode="shared_gpu_proxy", proxy_stdlib_only=True,
            layers=list(self.stage_meta["layers"]),
            layer=self.stage_meta["layer"],
            in_layer=self.in_split["layer"] if self.in_split else None,
            expert=self.stage_meta["expert"],
            gateway=split_info.get("gateway"),
            join=split_info.get("join"),
            gpu=f"shared_gpu_proxy:{info['gpu']}", peer=peer,
            torch=info["torch"], weight_bytes=0,
            resources=read_cgroup_resources(int(os.environ.get("SATLAB_CPU_THREADS", "1"))),
        )
        Path("/tmp/satellite.ready").write_text(str(os.getpid()))
        (self.state / "logs" / f"S{self.node}.ready").write_text(str(os.getpid()))
        async with listener:
            await listener.serve_forever()


if __name__ == "__main__":
    _assert_stdlib_only()
    asyncio.run(ProxyWorker(int(sys.argv[1]), Path("/state")).serve())
