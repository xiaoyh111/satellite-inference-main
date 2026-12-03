import json
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from satlab.observability.verify import verify


def dump(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def main():
    root = Path(tempfile.mkdtemp(prefix="verify-moe-"))
    edges = [(1, 3), (1, 4), (2, 3), (2, 6), (3, 7), (4, 7), (4, 8),
             (5, 7), (5, 8), (5, 9), (6, 7), (6, 9)]
    stages = [
        {"rank": 1, "node": 1, "begin": 0, "end": 6, "next_node": 2, "role": "pipeline"},
        {"rank": 2, "node": 2, "begin": 6, "end": 13, "next_node": 3, "role": "pipeline"},
        {"rank": 3, "node": 3, "begin": 13, "end": 14, "next_node": 7, "role": "gateway"},
        {"rank": 4, "node": 7, "begin": 14, "end": 19, "next_node": 8, "role": "join"},
        {"rank": 5, "node": 8, "begin": 19, "end": 24, "next_node": 9, "role": "pipeline"},
        {"rank": 6, "node": 9, "begin": 24, "end": 28, "next_node": 1, "role": "pipeline"},
    ]
    moe = {"layer": 14, "gateway": 3, "experts": [4, 5, 6], "join": 7,
           "num_experts": 3, "top_k": 1}
    experts = [{"node": node, "expert": index, "layer": 14, "gateway": 3, "join": 7}
               for index, node in enumerate([4, 5, 6])]
    (root / "partition-plan.json").write_text(json.dumps(
        {"stage_order": [1, 2, 3, 7, 8, 9], "layers": [6, 7, 1, 5, 5, 4],
         "stages": stages, "moe": moe, "expert_stages": experts}))
    (root / "metrics.json").write_text(json.dumps({"requests": 1}))
    dump(root / "workload.jsonl", [{"prompt": "x"}])
    dump(root / "responses.jsonl", [{
        "request_id": "r1", "prompt": "x", "text": "ok", "token_ids": [1, 2],
        "prompt_tokens": 5, "finish_reason": "length",
        "accepted_ns": 1000, "admitted_ns": 1000, "token_ns": [2000, 3000],
        "queue_ms": 0.0, "ttft_ms": 0.001, "token_intervals_ms": [0.001], "tpot_ms": 0.001,
    }])
    events = []
    for node, layers, role, rank in [
        (1, list(range(0, 6)), "pipeline", 1),
        (2, list(range(6, 13)), "pipeline", 2),
        (3, [13], "gateway", 3),
        (7, list(range(14, 19)), "join", 4),
        (8, list(range(19, 24)), "pipeline", 5),
        (9, list(range(24, 28)), "pipeline", 6),
    ]:
        events.append({"event": "ready", "node": node, "layers": layers, "role": role, "rank": rank})
    for index, node in enumerate([4, 5, 6]):
        events.append({"event": "ready", "node": node, "layers": [], "role": "expert",
                       "rank": None, "layer": 14, "expert": index, "gateway": 3, "join": 7})
    for node in (1, 2, 8, 9):
        events += [{"event": "forward", "id": "r1", "node": node, "pos": pos,
                    "n": n, "start_ns": 1, "active_kv": 1}
                   for pos, n in ((0, 5), (5, 1))]
    events += [{"event": "forward", "id": "r1", "node": 7, "pos": 0, "n": 5,
                "start_ns": 2, "active_kv": 1},
               {"event": "forward", "id": "r1", "node": 7, "pos": 5, "n": 1,
                "start_ns": 3, "active_kv": 1}]
    events += [
        {"event": "moe_route", "id": "r1", "node": 3, "pos": 0, "n": 5, "counts": {"4": 2, "5": 2, "6": 1}},
        {"event": "moe_route", "id": "r1", "node": 3, "pos": 5, "n": 1, "counts": {"4": 1, "5": 0, "6": 0}},
        {"event": "moe_combine", "id": "r1", "node": 7, "pos": 0, "n": 5},
        {"event": "moe_combine", "id": "r1", "node": 7, "pos": 5, "n": 1},
        {"event": "expert_forward", "id": "r1", "node": 4, "expert": 4, "pos": 0, "tokens": 2},
        {"event": "expert_forward", "id": "r1", "node": 4, "expert": 4, "pos": 5, "tokens": 1},
        {"event": "expert_forward", "id": "r1", "node": 5, "expert": 5, "pos": 0, "tokens": 2},
        {"event": "expert_forward", "id": "r1", "node": 6, "expert": 6, "pos": 0, "tokens": 1},
    ]
    dump(root / "inference-events.jsonl", events)
    links = [{"nodes": [a, b], "one_way_ms": 1.0, "rate_mbps_each_direction": 100} for a, b in edges]
    dump(root / "topology-trace.jsonl", [{"t_s": 0, "links": links}])
    dump(root / "network-events.jsonl", [{"event": "routes",
                                          "links": [[a, b, 1000, 100] for a, b in edges]}])
    print(verify(root))


if __name__ == "__main__":
    main()
