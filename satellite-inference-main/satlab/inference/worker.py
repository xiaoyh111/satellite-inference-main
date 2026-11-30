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


class Worker:
    def __init__(self, node, state):
        self.state = state
        self.node = node
        self.cfg = json.loads((state / "scenario.json").read_text())
        self.count = len(self.cfg["layers"])
        self.order = self.cfg.get("stage_order", list(range(1, self.count+1)))
        self.rank = self.order.index(node)+1
        self.stage = build_stage(self.rank, self.cfg, Path(self.cfg['container_model_path']))
        self.scheduler = (Scheduler(self.cfg, self.stage, self.process, self.send, self.log)
                          if self.rank == 1 else None)
        self.outgoing = None
        self.ready = asyncio.Event()

    def log(self, event, **fields):
        stage_event(self.state, self.node, event, **fields)

    async def send(self, header, payload=b""):
        await self.ready.wait()
        await send_frame(self.outgoing, header, payload)

    async def process(self, h, data):
        start = now()
        result = self.stage.step(h["id"], h["pos"], h["n"], data)
        self.log("forward", id=h["id"], pos=h["pos"], n=h["n"], start_ns=start,
            recv_bytes=len(data) if isinstance(data, bytes) else 0,
            send_bytes=len(result) if isinstance(result,bytes) else 0, active_kv=len(self.stage.cache))
        if self.rank == self.count:
            await self.send(dict(kind="token",id=h["id"],token=result))
        else:
            await self.send(h, result)

    async def peer(self, rd, wr):
        try:
            while True:
                h, data = await frame(rd)
                if h["kind"] == "release":
                    self.stage.cache.pop(h["id"],None)
                    if self.rank < self.count:
                        await self.send(h)
                elif self.rank == 1 and h["kind"] == "token":
                    await self.scheduler.reply_token(h)
                elif self.rank != 1 and h["kind"] == "step":
                    await self.process(h,data)
                else:
                    raise ValueError(h["kind"])
        except Exception as exc:
            self.log("peer_failure",error=repr(exc))
            # A broken stream may have advanced KV. Fail the worker instead of replaying.
            import traceback
            traceback.print_exc()
            os._exit(1)
        finally:
            wr.close()

    async def serve(self):
        listener = await asyncio.start_server(self.peer,ip(self.node),PORT)
        nxt = self.order[self.rank % self.count]
        deadline = time.monotonic()+240
        while True:
            try:
                _, self.outgoing = await asyncio.open_connection(ip(nxt),PORT,local_addr=(ip(self.node),0))
                self.outgoing.get_extra_info("socket").setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                break
            except OSError:
                if time.monotonic()>deadline: raise
                await asyncio.sleep(.3)
        self.ready.set()
        if self.rank == 1:
            path = self.state/"submit.sock"
            path.unlink(missing_ok=True)
            self.control = await asyncio.start_unix_server(self.scheduler.submit,str(path))
        self.log("ready", rank=self.rank, layers=list(self.stage.indices), gpu=torch.cuda.get_device_name(), peer=ip(nxt),
            torch=torch.__version__, weight_bytes=torch.cuda.memory_allocated())
        Path("/tmp/satellite.ready").write_text(str(os.getpid()))
        async with listener:
            await listener.serve_forever()


if __name__ == "__main__":
    torch.set_num_threads(1)
    asyncio.run(Worker(int(sys.argv[1]), Path("/state")).serve())
