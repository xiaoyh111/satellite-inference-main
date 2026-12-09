import json
import sys
from collections import Counter
from pathlib import Path


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


run = Path(sys.argv[1])
plan = json.loads((run / "partition-plan.json").read_text(encoding="utf-8"))
moe_plan = plan.get("moe") or {}
gw_node = moe_plan.get("gateway", 3)
jn_node = moe_plan.get("join", 7)
aj_edge = tuple(sorted((gw_node, jn_node)))

events = records(run / "inference-events.jsonl")
responses = records(run / "responses.jsonl")
routes = [event for event in events if event["event"] == "moe_route"]
combines = [event for event in events if event["event"] == "moe_combine"]
experts = [event for event in events if event["event"] == "expert_forward"]
print("run", run.name, "strategy", plan.get("strategy", "manual"),
      "responses", len(responses), "routes", len(routes),
      "combines", len(combines), "expert_forward", len(experts))
print("responses:")
for row in responses:
    print(" ", row["request_id"][:8], "prompt_tokens", row["prompt_tokens"],
          "tokens", len(row["token_ids"]), "ttft_ms", round(row["ttft_ms"], 1),
          "tpot_ms", None if row["tpot_ms"] is None else round(row["tpot_ms"], 1),
          "finish", row["finish_reason"])
token_loads = Counter()
for event in experts:
    token_loads[event["expert"]] += event["tokens"]
print("expert calls:", dict(sorted(Counter(event["expert"] for event in experts).items())))
print("expert tokens:", dict(sorted(token_loads.items())))
if routes:
    print("route dispatch_ms mean/max:",
          round(sum(event["dispatch_ms"] for event in routes) / len(routes), 2),
          round(max(event["dispatch_ms"] for event in routes), 2))
    print("route ack_wait_ms mean/max:",
          round(sum(event["ack_wait_ms"] for event in routes) / len(routes), 2),
          round(max(event["ack_wait_ms"] for event in routes), 2))
    decode_routes = [e for e in routes if e.get("pos", 0) > 0]
    if decode_routes:
        print("decode ack_wait_ms mean/median:",
              round(sum(e["ack_wait_ms"] for e in decode_routes) / len(decode_routes), 2),
              round(sorted(e["ack_wait_ms"] for e in decode_routes)[len(decode_routes) // 2], 2))
if combines:
    print("combine wait_ms mean/max:",
          round(sum(event["wait_ms"] for event in combines) / len(combines), 2),
          round(max(event["wait_ms"] for event in combines), 2))
    decode_combines = [e for e in combines if e.get("pos", 0) > 0]
    if decode_combines:
        print("decode combine wait_ms mean/median:",
              round(sum(e["wait_ms"] for e in decode_combines) / len(decode_combines), 2),
              round(sorted(e["wait_ms"] for e in decode_combines)[len(decode_combines) // 2], 2))
    print("combine combine_ms mean/max:",
          round(sum(event["combine_ms"] for event in combines) / len(combines), 2),
          round(max(event["combine_ms"] for event in combines), 2))
# long request
long_ids = [row["request_id"] for row in responses if len(row["token_ids"]) >= 100]
if long_ids:
    rid = long_ids[0]
    route_rows = [event for event in routes if event["id"] == rid]
    combine_rows = [event for event in combines if event["id"] == rid]
    print("long request", rid[:8], "routes", len(route_rows), "combines", len(combine_rows))
    print("  route ack_wait_ms last 4:", [round(event["ack_wait_ms"], 1) for event in route_rows[-4:]])
    print("  combine wait_ms last 4:", [round(event["wait_ms"], 1) for event in combine_rows[-4:]])
# route snapshots
network = records(run / "network-events.jsonl")
route_events = [event for event in network if event["event"] == "routes"]
if route_events:
    for index in (0, len(route_events) - 1):
        edges = {(a, b) for a, b, _, _ in route_events[index]["links"]}
        print("route snapshot", index, "edges", len(edges), f"GW({gw_node})-JN({jn_node})", aj_edge in edges)
