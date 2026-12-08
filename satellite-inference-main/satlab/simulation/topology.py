import math
from satlab.resources.nodes import integer
from .orbits import EARTH_KM, C_KM_S

def endpoint_pair(values, n):
    if len(values) != 2:
        raise ValueError("Each link has two endpoints")
    a, b = sorted(integer(v, "satellite ID") for v in values)
    if a == b or b > n:
        raise ValueError(f"Invalid link S{a}–S{b} for {n} satellites")
    return a, b


def make_edges(cfg, n):
    kind = cfg.get("topology", "custom" if "edges" in cfg else "ring_chord")
    if kind == "custom":
        raw = cfg["edges"]
    elif kind in ("ring", "ring_chord"):
        if "edges" in cfg:
            raise ValueError("Use topology=custom with an explicit edges array")
        delay = cfg.get("delay_us", 2000)
        raw = [[i, i+1, delay] for i in range(1, n)]
        if n > 2:
            raw.append([1, n, cfg.get("return_delay_us", delay)])
        if kind == "ring_chord" and n >= 5:
            raw.append([2, n-1, delay])
    else:
        raise ValueError(f"Unknown topology {kind}")
    graph = {i:set() for i in range(1,n+1)}
    edges = []
    for a,b,delay in raw:
        a,b = endpoint_pair([a,b], n)
        if b in graph[a]:
            raise ValueError(f"Duplicate edge S{a}–S{b}")
        graph[a].add(b)
        graph[b].add(a)
        edges.append([a,b,integer(delay, "link delay in microseconds",0)])
    visited, pending = set(), [1]
    while pending:
        node = pending.pop()
        if node not in visited:
            visited.add(node)
            pending.extend(graph[node]-visited)
    if len(visited) != n:
        raise ValueError("Initial topology must connect every pipeline stage")
    if len(edges) > 16384:
        raise ValueError("Edge subnets exhaust the 10.250.0.0/16 address pool")
    return sorted(edges)
def geometry(a,b):
    delta = [y-x for x,y in zip(a,b)]
    squared = sum(x*x for x in delta)
    f = min(1,max(0,-sum(x*d for x,d in zip(a,delta))/squared)) if squared else 0
    return math.sqrt(squared),math.sqrt(sum((x+f*d)**2 for x,d in zip(a,delta)))>EARTH_KM

def from_positions(cfg, positions):
    switch = tuple(cfg["switch_link"])
    resolved_links = cfg.get("resolved_links", {})
    retained = set()
    for t,coords in positions:
        links = []
        for a,b,_ in cfg["edges"]:
            edge = (a,b)
            km,visible = geometry(coords[a-1],coords[b-1])
            limit = cfg["switch_acquire_km"] if edge==switch else cfg["acquire_km"]
            if visible and km <= limit + (cfg["hysteresis_km"] if edge in retained else 0):
                retained.add(edge)
                spec = resolved_links.get(f"{a}-{b}")
                if spec is not None:
                    rate = spec["link_mbps"]
                    one_way_ms = (spec["delay_ms"] if spec["delay_mode"] == "fixed"
                                  else 1000 * km / C_KM_S + spec["extra_delay_ms"])
                else:
                    rate = cfg["link_mbps"]
                    one_way_ms = 1000 * km / C_KM_S
                links.append(dict(nodes=edge, km=km, one_way_ms=one_way_ms, rate_mbps_each_direction=rate))
            else:
                retained.discard(edge)
        yield dict(t_s=t, links=links)
