import json
import math
from .orbits import position, tle_positions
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


def snapshots(cfg, duration, step):
    if type(duration) is not int or duration<0 or type(step) is not int or step<1:
        raise ValueError("Expected nonnegative integer duration and positive integer step")
    source = cfg.get("orbit_source")
    if source and source['kind'] == 'tle':
        yield from from_positions(cfg, tle_positions(source, cfg['satellites'], range(0, duration+1, step)))
        return
    if source:
        rows = external(cfg,source,duration)
        if source["kind"]=="link_trace":
            yield from rows
        else:
            yield from from_positions(cfg,rows)
        return
    times = range(0,duration+1,step)
    positions = ((t,[position(o,t) for o in cfg["orbit_elements"]]) for t in times)
    yield from from_positions(cfg, positions)


def encode(row):
    return json.dumps(row, sort_keys=True, separators=(",",":"), allow_nan=False)+"\n"


def emit(cfg, duration, step):
    for row in snapshots(cfg,duration,step):
        print(encode(row),end="")
