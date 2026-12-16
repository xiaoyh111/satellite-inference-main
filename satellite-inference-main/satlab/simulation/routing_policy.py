"""Next hops shared by planning and the Linux FIB installer."""
from concurrent.futures import ThreadPoolExecutor
import heapq
import subprocess


def next_hops(src, active):
    costs, nearest = {src:0}, {}
    todo = [(0,src)]
    while todo:
        dist,node = heapq.heappop(todo)
        if dist != costs[node]: continue
        for edge,(delay,rate) in active.items():
            if node not in edge: continue
            other = edge[1-edge.index(node)]
            cost = dist+max(1,delay)
            if cost < costs.get(other,float("inf")):
                costs[other] = cost
                nearest[other] = other if node==src else nearest[node]
                heapq.heappush(todo,(cost,other))
    return nearest


def install_routes(names, active, subnet, bus, *, pids=None, use_nsenter=False):
    # Use one iproute2 batch per namespace; apply concurrently across containers for large constellations.
    batches = []
    for src in names:
        nearest = next_hops(src, active)
        lines = []
        for dest in names:
            if dest == src: continue
            if dest in nearest:
                via = nearest[dest]
                peer = subnet(tuple(sorted((src,via))), via)
                lines.append(f"route replace {bus(dest)}/32 via {peer} src {bus(src)}")
            else:
                lines.append(f"route replace unreachable {bus(dest)}/32")
        batches.append((src, names[src], "\n".join(lines) + "\n"))

    def _apply_one(item):
        src, container_name, payload = item
        if use_nsenter and pids and src in pids:
            cmd = ["nsenter", "-t", str(pids[src]), "-n", "ip", "-batch", "-"]
        else:
            cmd = ["docker", "exec", "-i", container_name, "ip", "-batch", "-"]
        subprocess.run(cmd, input=payload, text=True, check=True)

    if len(batches) <= 2:
        for item in batches:
            _apply_one(item)
    else:
        workers = min(16 if use_nsenter else 12, len(batches))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_apply_one, batches))
