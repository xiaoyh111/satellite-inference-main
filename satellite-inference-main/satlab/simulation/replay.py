import json
import math
import time


def link_state(row):
    active = {}
    for link in row["links"]:
        edge = tuple(sorted(link["nodes"]))
        delay, rate = link["one_way_ms"], link["rate_mbps_each_direction"]
        if edge in active or not math.isfinite(delay) or not math.isfinite(rate) or delay < 0 or rate <= 0:
            raise ValueError(f"Invalid link entry at t={row['t_s']}: {link}")
        active[edge] = (round(delay*1000), rate)
    return active


def replay(controller, path, hold_ms=0, origin_ns=None, skip_initial=False):
    start = time.monotonic_ns() if origin_ns is None else origin_ns
    last = -1.
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            t = float(row["t_s"])
            if not math.isfinite(t) or t < 0 or t <= last:
                raise ValueError("Trace times must be finite, nonnegative and increasing")
            last = t
            if skip_initial and t == 0:
                continue
            active = link_state(row)
            planned = start + round(t*1e9)
            time.sleep(max(0, (planned-time.monotonic_ns())/1e9))
            controller.apply(active, hold_ms, planned)
