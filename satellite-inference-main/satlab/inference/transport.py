import json
import struct

PORT = 43106

def ip(rank):
    return f"10.251.{rank // 256}.{rank % 256}"

async def frame(reader):
    hsize, size = struct.unpack("!II", await reader.readexactly(8))
    if hsize > 65536 or size > 128*1024*1024:
        raise ValueError("frame exceeds limit")
    return json.loads(await reader.readexactly(hsize)), await reader.readexactly(size)

async def send_frame(stream, header, payload):
    encoded = json.dumps(header, separators=(",", ":")).encode()
    stream.write(struct.pack("!II", len(encoded), len(payload)) + encoded + payload)
    await stream.drain()
