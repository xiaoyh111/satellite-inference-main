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


def replay(controller, path, hold_ms=0, origin_ns=None, skip_initial=False, loop=False, stop_event=None):
    start = time.monotonic_ns() if origin_ns is None else origin_ns
    rows = []
    last = -1.0
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            t = float(row["t_s"])
            if not math.isfinite(t) or t < 0 or t <= last:
                raise ValueError("Trace times must be finite, nonnegative and increasing")
            last = t
            rows.append((t, link_state(row)))
    if not rows:
        raise ValueError("Empty trace")

    def _sleep_until(target_ns):
        while True:
            if stop_event is not None and stop_event.is_set():
                return False
            remain = (target_ns - time.monotonic_ns()) / 1e9
            if remain <= 0:
                return True
            if stop_event is not None:
                if stop_event.wait(min(remain, 0.2)):
                    return False
            else:
                time.sleep(remain)

    if not loop:
        for idx, (t, active) in enumerate(rows):
            if skip_initial and t == 0:
                continue
            planned = start + round(t * 1e9)
            if not _sleep_until(planned):
                return
            controller.apply(active, hold_ms, planned)
        return

    # Cyclic replay over half-open equal-weight planning slots [t_0, ..., t_{M-2}] with period = t_{M-1}
    # so empirical snapshot time shares match _ip_fib_expected_decode_ms identically.
    if len(rows) == 1:
        if not skip_initial:
            controller.apply(rows[0][1], hold_ms, start, meta={"cycle": 0, "trace_index": 0})
        if stop_event is not None:
            stop_event.wait()
        return
    period_s = rows[-1][0]
    cycle_slots = rows[:-1] if period_s > 0 else rows
    cycle = 0
    while stop_event is None or not stop_event.is_set():
        for idx, (t, active) in enumerate(cycle_slots):
            if cycle == 0 and idx == 0 and skip_initial and t == 0:
                continue
            planned = start + round((cycle * period_s + t) * 1e9)
            if not _sleep_until(planned):
                return
            controller.apply(active, hold_ms, planned, meta={"cycle": cycle, "trace_index": idx})
        cycle += 1
