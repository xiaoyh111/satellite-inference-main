"""Next hops shared by planning and the Linux FIB installer."""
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


def install_routes(names, active, subnet, bus):
    # Use one iproute2 batch per namespace; unreachable entries remove stale next hops.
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
        subprocess.run(["docker","exec","-i",names[src],"ip","-batch","-"],input="\n".join(lines)+"\n",text=True,check=True)
