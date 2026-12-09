import hashlib
import math
from satlab.resources.nodes import integer
from .orbits import EARTH_KM, C_KM_S, grid_to_sid, parse_constellation_grid

def endpoint_pair(values, n):
    if len(values) != 2:
        raise ValueError("Each link has two endpoints")
    a, b = sorted(integer(v, "satellite ID") for v in values)
    if a == b or b > n:
        raise ValueError(f"Invalid link S{a}–S{b} for {n} satellites")
    return a, b


def make_edges(cfg, n):
    default_kind = ("custom" if "edges" in cfg else
                    "cylindrical_grid" if "constellation_grid" in cfg else "ring_chord")
    kind = cfg.get("topology", default_kind)
    if kind == "custom":
        raw = cfg["edges"]
    elif kind == "cylindrical_grid":
        if "edges" in cfg:
            raise ValueError("Use topology=custom with an explicit edges array")
        if "constellation_grid" not in cfg:
            raise ValueError("topology=cylindrical_grid requires constellation_grid")
        spec = parse_constellation_grid(cfg["constellation_grid"])
        nx, ny = spec["planes"], spec["sats_per_plane"]
        if nx * ny != n:
            raise ValueError("constellation_grid planes * sats_per_plane differs from satellite_count")
        delay = cfg.get("delay_us", 2000)
        seen_pairs = set()
        raw = []
        for x in range(nx):
            for y in range(ny):
                u = grid_to_sid(x, y, ny)
                v = grid_to_sid(x, (y + 1) % ny, ny)
                pair = (u, v) if u < v else (v, u)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    raw.append([pair[0], pair[1], delay])
        for x in range(nx - 1):
            for y in range(ny):
                u = grid_to_sid(x, y, ny)
                v = grid_to_sid(x + 1, y, ny)
                pair = (u, v) if u < v else (v, u)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    raw.append([pair[0], pair[1], delay])
        if not spec["seam"] and nx >= 3:
            for y in range(ny):
                u = grid_to_sid(0, y, ny)
                v = grid_to_sid(nx - 1, y, ny)
                pair = (u, v) if u < v else (v, u)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    raw.append([pair[0], pair[1], delay])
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


def los_angular_rate(pos_a, vel_a, pos_b, vel_b):
    """Line-of-sight angular rate ||(r_b - r_a) x (v_b - v_a)|| / ||r_b - r_a||^2 in rad/s."""
    dx, dy, dz = pos_b[0] - pos_a[0], pos_b[1] - pos_a[1], pos_b[2] - pos_a[2]
    d2 = dx * dx + dy * dy + dz * dz
    if d2 <= 1e-18:
        return 0.0
    dvx, dvy, dvz = vel_b[0] - vel_a[0], vel_b[1] - vel_a[1], vel_b[2] - vel_a[2]
    cx = dy * dvz - dz * dvy
    cy = dz * dvx - dx * dvz
    cz = dx * dvy - dy * dvx
    return math.sqrt(cx * cx + cy * cy + cz * cz) / d2


def space_weather_alive(seed, t_s, a, b, survival_prob):
    """Deterministic Bernoulli survival draw derived from (seed, t_s, min(a,b), max(a,b))."""
    if survival_prob >= 1.0:
        return True
    if survival_prob <= 0.0:
        return False
    u, v = (a, b) if a < b else (b, a)
    digest = hashlib.blake2b(f"{seed}:{t_s}:{u}:{v}".encode("ascii"), digest_size=8).digest()
    sample = int.from_bytes(digest, "big") / 18446744073709551616.0
    return sample < survival_prob


def from_positions(cfg, positions):
    switch = tuple(cfg["switch_link"])
    resolved_links = cfg.get("resolved_links", {})
    max_rate = cfg.get("max_los_angular_rate_rad_s")
    if max_rate is None and cfg.get("max_los_angular_rate_deg_s") is not None:
        max_rate = math.radians(cfg["max_los_angular_rate_deg_s"])
    sw_prob = cfg.get("space_weather_survival_prob")
    sw_seed = cfg.get("space_weather_seed", 2026)
    retained = set()
    for item in positions:
        if len(item) == 3:
            t, coords, vels = item
        else:
            t, coords = item
            vels = None
        links = []
        for a,b,_ in cfg["edges"]:
            edge = (a,b)
            km,visible = geometry(coords[a-1],coords[b-1])
            limit = cfg["switch_acquire_km"] if edge==switch else cfg["acquire_km"]
            feasible = visible and km <= limit + (cfg["hysteresis_km"] if edge in retained else 0)
            if feasible and max_rate is not None:
                if vels is None:
                    raise ValueError("max_los_angular_rate_rad_s requires orbital velocity vectors")
                if los_angular_rate(coords[a-1], vels[a-1], coords[b-1], vels[b-1]) > max_rate:
                    feasible = False
            if feasible and sw_prob is not None:
                if not space_weather_alive(sw_seed, t, a, b, sw_prob):
                    feasible = False
            if feasible:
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
