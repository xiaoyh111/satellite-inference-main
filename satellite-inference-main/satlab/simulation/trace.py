import json
import math
from .orbits import position, state_vector, tle_positions, tle_states
from .topology import from_positions

def finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def external(cfg, source, duration):
    previous = None
    allowed = {(a,b) for a,b,_ in cfg["edges"]}
    with open(source["path"],encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            t = row["t_s"]
            if not finite(t) or (previous is None and t!=0) or (previous is not None and t<=previous):
                raise ValueError("Expected increasing t_s starting at 0")
            if t > duration:
                return
            previous = t
            if source["kind"] == "positions":
                coords = row["positions_km"]
                if len(coords)!=cfg["satellites"] or any(len(v)!=3 or not all(finite(x) for x in v) for v in coords):
                    raise ValueError(f"Expected one finite XYZ triple per satellite at t={t}")
                yield t,coords
            else:
                seen = set()
                for link in row["links"]:
                    pair = tuple(sorted(link["nodes"]))
                    delay,rate = link["one_way_ms"],link["rate_mbps_each_direction"]
                    if not all(type(i) is int for i in pair) or pair not in allowed or pair in seen or not finite(delay) or delay<0 or not finite(rate) or rate<=0:
                        raise ValueError(f"Invalid trace link at t={t}: {link}")
                    seen.add(pair)
                yield row
            if t==duration:
                return
    if previous is None or previous<duration:
        raise ValueError("Input ends before the requested window")


def _with_finite_diff_velocities(rows):
    items = list(rows)
    count = len(items)
    for idx, (t, coords) in enumerate(items):
        if count < 2:
            vels = [(0.0, 0.0, 0.0) for _ in coords]
        elif idx == 0:
            t1, c1 = items[1]
            dt = t1 - t
            vels = [tuple((b - a) / dt for a, b in zip(p0, p1)) for p0, p1 in zip(coords, c1)]
        elif idx == count - 1:
            t0, c0 = items[idx - 1]
            dt = t - t0
            vels = [tuple((b - a) / dt for a, b in zip(p0, p1)) for p0, p1 in zip(c0, coords)]
        else:
            t0, c0 = items[idx - 1]
            t1, c1 = items[idx + 1]
            dt = t1 - t0
            vels = [tuple((b - a) / dt for a, b in zip(p0, p1)) for p0, p1 in zip(c0, c1)]
        yield t, coords, vels


def snapshots(cfg, duration, step):
    if type(duration) is not int or duration<0 or type(step) is not int or type(step) is bool or step<1:
        raise ValueError("Expected nonnegative integer duration and positive integer step")
    need_vel = (cfg.get("max_los_angular_rate_rad_s") is not None
                or cfg.get("max_los_angular_rate_deg_s") is not None)
    source = cfg.get("orbit_source")
    if source and source['kind'] == 'tle':
        gen = (tle_states(source, cfg['satellites'], range(0, duration+1, step)) if need_vel
               else tle_positions(source, cfg['satellites'], range(0, duration+1, step)))
        yield from from_positions(cfg, gen)
        return
    if source:
        rows = external(cfg,source,duration)
        if source["kind"]=="link_trace":
            yield from rows
        else:
            yield from from_positions(cfg, _with_finite_diff_velocities(rows) if need_vel else rows)
        return
    times = range(0,duration+1,step)
    if need_vel:
        states = []
        for t in times:
            pairs = [state_vector(o, t) for o in cfg["orbit_elements"]]
            states.append((t, [p for p, _ in pairs], [v for _, v in pairs]))
        yield from from_positions(cfg, states)
        return
    positions = ((t,[position(o,t) for o in cfg["orbit_elements"]]) for t in times)
    yield from from_positions(cfg, positions)


def encode(row):
    return json.dumps(row, sort_keys=True, separators=(",",":"), allow_nan=False)+"\n"


def emit(cfg, duration, step):
    for row in snapshots(cfg,duration,step):
        print(encode(row),end="")
