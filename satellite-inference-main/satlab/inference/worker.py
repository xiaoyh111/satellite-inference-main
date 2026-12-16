"""One process per satellite. All interstage messages use IP sockets."""
import asyncio
import json
import os
from pathlib import Path
import socket
import sys
import time
from time import monotonic_ns as now
import torch
from satlab.observability.events import stage_event
from .stage import build_stage
from .scheduler import Scheduler
from .transport import PORT, frame, ip, send_frame


def read_cgroup_memory_peak():
    peak_file = Path("/sys/fs/cgroup/memory.peak")
    if peak_file.is_file():
        raw = peak_file.read_text().strip()
        if raw.isdigit():
            return int(raw)
    return None


def read_cgroup_resources(cpu_threads):
    """Read cgroup v2 CPU, memory, and cpuset limits visible inside the container."""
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


class Worker:
    def __init__(self, node, state):
        self.state = state
        self.node = node
        self.cfg = json.loads((state / "scenario.json").read_text())
        self.role = self.cfg.get("roles", {}).get(str(node), "pipeline")
        self.count = len(self.cfg["layers"])
        self.order = self.cfg.get("stage_order", self.cfg.get("pipeline_nodes", list(range(1, self.count+1))))
        self.rank = self.order.index(node)+1 if self.role != "expert" else None
        self.splits = _cfg_moe_splits(self.cfg)
        self.out_split = next((s for s in self.splits if s.get("gateway") == node), None)
        self.in_split = next((s for s in self.splits if s.get("join") == node), None)
        self.expert_split = next((s for s in self.splits if node in s.get("experts", [])), None)
        self.is_ingress = (self.rank == 1 and self.role != "expert")
        self.final_join = bool((self.cfg.get("moe") or {}).get("full_split") and self.is_ingress)
        self.stage = build_stage(self.role, self.rank or 0, node, self.cfg,
                                 Path(self.cfg['container_model_path']))
        self.scheduler = (
            Scheduler(
                self.cfg, self.stage, self._ingress_process, self.send, self.log,
                on_release=self.release_from_ingress,
            )
            if self.is_ingress else None
        )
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

    async def _ingress_process(self, h, data):
        if self.role in ("gateway", "gateway_join"):
            await self.process_gateway(h, data)
        else:
            await self.process(h, data)

    async def release_from_ingress(self, rid):
        self.stage.cache.pop(rid, None)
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

    async def connect_pair(self, host):
        deadline = time.monotonic()+600
        while True:
            try:
                reader, writer = await asyncio.open_connection(host, PORT, local_addr=(ip(self.node), 0))
                writer.get_extra_info("socket").setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return reader, writer
            except OSError:
                if time.monotonic() > deadline:
                    raise
                await asyncio.sleep(.3)

    async def connect(self, host):
        _, writer = await self.connect_pair(host)
        return writer

    async def process(self, h, data):
        start = now()
        result = await self.stage.step(h["id"], h["pos"], h["n"], data)
        self.log("forward", id=h["id"], pos=h["pos"], n=h["n"], start_ns=start, end_ns=now(),
                 recv_bytes=len(data) if isinstance(data, bytes) else 0,
                 send_bytes=len(result) if isinstance(result, bytes) else 0,
                 active_kv=len(self.stage.cache))
        if self.rank == self.count:
            await self.send(dict(kind="token", id=h["id"], token=result))
        else:
            await self.send(h, result)

    async def release_gateway(self, h):
        rid = h["id"]
        self.stage.cache.pop(rid, None)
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

    async def process_gateway(self, h, data):
        await self.ready.wait()
        start = now()
        split_layer = self.out_split["layer"]
        hidden, z, scores, indices = await self.stage.step(h["id"], h["pos"], h["n"], data)
        groups, sends, send_bytes = [], [], 0
        for expert_index, expert in enumerate(self.out_split["experts"]):
            mask = indices == expert_index
            if not bool(mask.any()):
                continue
            tokens, slots = torch.where(mask)
            rows = tokens.tolist()
            weights = scores[tokens, slots].float().tolist()
            groups.append(dict(expert=expert, indices=rows, weights=weights))
            payload = z[0, tokens].contiguous().view(torch.uint8).cpu().numpy().tobytes()
            send_bytes += len(payload)
            sends.append(send_frame(self.expert_writers[expert],
                                    dict(kind="moe_dispatch", id=h["id"], pos=h["pos"],
                                         layer=split_layer, expert=expert, indices=rows), payload))
        payload = hidden.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        send_bytes += len(payload)
        sends.append(send_frame(self.join_writer,
                                dict(kind="moe_residual", id=h["id"], pos=h["pos"],
                                     layer=split_layer, n=h["n"], groups=groups), payload))
        dispatch_start = now()
        await asyncio.gather(*sends)
        ack, _ = await asyncio.wait_for(frame(self.join_reader), 120)
        if (ack.get("kind") != "moe_ack" or ack.get("id") != h["id"]
                or ack.get("pos") != h["pos"]
                or (ack.get("layer") is not None and ack.get("layer") != split_layer)):
            raise ValueError(f"invalid MoE ack: {ack}")
        end = now()
        self.log("moe_route", id=h["id"], pos=h["pos"], n=h["n"], layer=split_layer,
                 start_ns=start, end_ns=end,
                 counts={str(group["expert"]): len(group["indices"]) for group in groups},
                 dispatch_ms=(dispatch_start-start)/1e6,
                 ack_wait_ms=(end-dispatch_start)/1e6, send_bytes=send_bytes,
                 active_kv=len(self.stage.cache))

    async def process_expert(self, h, data, _writer):
        start = now()
        count = len(h["indices"])
        split_layer = self.expert_split["layer"]
        y = self.stage.expert_step(data, count, self.stage.config.hidden_size)
        end_compute = now()
        await send_frame(self.join_writer,
                         dict(kind="moe_result", id=h["id"], pos=h["pos"],
                              layer=split_layer, expert=h["expert"], indices=h["indices"]), y)
        self.log("expert_forward", id=h["id"], pos=h["pos"], layer=split_layer, expert=h["expert"],
                 tokens=count, start_ns=start, end_ns=end_compute,
                 compute_ms=(end_compute-start)/1e6,
                 recv_bytes=len(data), send_bytes=len(y))

    def _maybe_ready(self, pending):
        if all(expert in pending["results"] and
               len(pending["results"][expert][0]) == count
               for expert, count in pending["expected"].items()):
            pending["event"].set()

    def accept_result(self, h, data):
        layer = h.get("layer", self.in_split["layer"])
        key, expert = (h["id"], h["pos"], layer), h["expert"]
        indices = h["indices"]
        y = torch.frombuffer(bytearray(data), dtype=self.stage.dtype)
        y = y.reshape(len(indices), self.stage.config.hidden_size).to("cuda")
        pending = self.pending.get(key)
        if pending is None:
            if expert in self.results.setdefault(key, {}):
                raise ValueError("duplicate expert result")
            self.results[key][expert] = (indices, y)
            return
        expected = pending["expected"].get(expert)
        if expected is None or expected != len(indices):
            raise ValueError("unexpected expert result")
        if expert in pending["results"]:
            raise ValueError("duplicate expert result")
        pending["results"][expert] = (indices, y)
        pending["arrived"][expert] = now()
        self._maybe_ready(pending)

    async def accept_residual(self, h, data, wr):
        in_layer = h.get("layer", self.in_split["layer"])
        key = (h["id"], h["pos"], in_layer)
        if key in self.pending:
            raise ValueError("duplicate MoE residual")
        n = h["n"]
        hidden = torch.frombuffer(bytearray(data), dtype=self.stage.dtype).reshape(
            1, n, self.stage.config.hidden_size).to("cuda")
        groups = {int(group["expert"]): group for group in h["groups"]}
        expected = {expert: len(group["indices"]) for expert, group in groups.items()}
        pending = dict(id=h["id"], pos=h["pos"], layer=in_layer, n=n, hidden=hidden, groups=groups,
                       expected=expected, results={}, arrived={}, start=now(),
                       bytes_in=len(data), event=asyncio.Event())
        self.pending[key] = pending
        for expert, (indices, y) in self.results.pop(key, {}).items():
            expected_count = pending["expected"].get(expert)
            if expected_count is None or expected_count != len(indices):
                raise ValueError("unexpected buffered expert result")
            pending["results"][expert] = (indices, y)
            pending["arrived"][expert] = now()
        self._maybe_ready(pending)
        await asyncio.wait_for(pending["event"].wait(), 120)
        combine_start = now()
        output = torch.zeros_like(pending["hidden"])
        for expert, (indices, y) in pending["results"].items():
            group = pending["groups"][expert]
            if list(indices) != group["indices"]:
                raise ValueError("expert indices differ from routing")
            weights = torch.tensor(group["weights"], dtype=y.dtype, device="cuda")
            rows = torch.tensor(indices, dtype=torch.long, device="cuda")
            output[0, rows] += y * weights[:, None]
        x = pending["hidden"] + output
        combine_end = now()
        combine_ms = (combine_end-combine_start)/1e6
        await send_frame(wr, dict(kind="moe_ack", id=key[0], pos=key[1], layer=in_layer), b"")
        self.log("moe_combine", id=key[0], pos=key[1], n=n, layer=in_layer,
                 start_ns=pending["start"], combine_start_ns=combine_start, combine_end_ns=combine_end,
                 expected_counts={str(expert): count for expert, count in expected.items()},
                 arrived_at={str(expert): stamp for expert, stamp in pending["arrived"].items()},
                 wait_ms=(combine_start-pending["start"])/1e6, combine_ms=combine_ms,
                 bytes_in=pending["bytes_in"] + sum(
                     value[1].numel()*value[1].element_size()
                     for value in pending["results"].values()))
        self.pending.pop(key, None)

        if self.role == "gateway_join":
            if self.final_join:
                head_start = now()
                token_id = self.stage.finalize_token(x)
                self.log("forward", id=h["id"], pos=h["pos"], n=n, start_ns=head_start, end_ns=now(),
                         recv_bytes=0, send_bytes=0, active_kv=len(self.stage.cache))
                await self._token_queue.put(dict(kind="token", id=h["id"], token=token_id))
            else:
                await self.process_gateway(dict(kind="step", id=h["id"], pos=h["pos"], n=n), x)
            return

        join_start = now()
        result = await self.stage.join_step(h["id"], h["pos"], n, x)
        self.log("forward", id=h["id"], pos=h["pos"], n=n, start_ns=join_start, end_ns=now(),
                 recv_bytes=0, send_bytes=len(result) if isinstance(result, bytes) else 0,
                 active_kv=len(self.stage.cache))
        if self.rank == self.count:
            await self.send(dict(kind="token", id=h["id"], token=result))
        else:
            await self.send(dict(kind="step", id=h["id"], pos=h["pos"], n=n), result)

    async def release_join(self, h):
        rid = h["id"]
        self.stage.cache.pop(rid, None)
        for key in [key for key in self.pending if key[0] == rid]:
            self.pending.pop(key, None)
        for key in [key for key in self.results if key[0] == rid]:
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
                        self.stage.cache.pop(h["id"], None)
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
            # A broken stream may have advanced KV. Fail the worker instead of replaying.
            import traceback
            traceback.print_exc()
            os._exit(1)
        finally:
            wr.close()

    async def serve(self):
        listener = await asyncio.start_server(self.peer, ip(self.node), PORT)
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
            path = self.state/"submit.sock"
            path.unlink(missing_ok=True)
            self.control = await asyncio.start_unix_server(self.scheduler.submit, str(path))
        layer = getattr(self.stage, "layer", None)
        if layer is not None:
            layer += 1  # ready events use the 1-based layer number from the plan
        split_info = self.expert_split or self.out_split or self.in_split or {}
        self.log("ready", rank=self.rank, role=self.role,
                 layers=list(self.stage.indices), layer=layer,
                 in_layer=self.in_split["layer"] if self.in_split else None,
                 expert=getattr(self.stage, "expert", None),
                 gateway=split_info.get("gateway"),
                 join=split_info.get("join"),
                 gpu=torch.cuda.get_device_name(), peer=peer,
                 torch=torch.__version__, weight_bytes=torch.cuda.memory_allocated(),
                 resources=read_cgroup_resources(int(os.environ.get("SATLAB_CPU_THREADS", "1"))))
        Path("/tmp/satellite.ready").write_text(str(os.getpid()))
        async with listener:
            await listener.serve_forever()


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("SATLAB_CPU_THREADS", "1")))
    asyncio.run(Worker(int(sys.argv[1]), Path("/state")).serve())
