import fcntl
import json
from pathlib import Path
from statistics import mean
from .events import append_event


def latency(accepted, admitted, tokens):
    gaps = [(b-a)/1e6 for a,b in zip(tokens,tokens[1:])]
    return dict(queue_ms=(admitted-accepted)/1e6, ttft_ms=(tokens[0]-accepted)/1e6,
                token_intervals_ms=gaps, tpot_ms=mean(gaps) if gaps else None)


def record_responses(state, rows):
    with (state/"metrics.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = state/"responses.jsonl"
        for row in rows:
            append_event(path, row)
        with path.open() as stream:
            records = [json.loads(line) for line in stream]
        tpots = [r["tpot_ms"] for r in records if r["tpot_ms"] is not None]
        summary = dict(requests=len(records), mean_ttft_ms=mean(r["ttft_ms"] for r in records),
                       mean_request_tpot_ms=mean(tpots) if tpots else None)
        tmp = state/"metrics.json.tmp"
        tmp.write_text(json.dumps(summary, indent=2)+"\n")
        tmp.replace(state/"metrics.json")
