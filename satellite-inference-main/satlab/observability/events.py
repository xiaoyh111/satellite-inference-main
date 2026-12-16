import fcntl
import json
from pathlib import Path
from time import monotonic_ns


def append_event(path, record):
    with Path(path).open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()


def stage_event(state, node, event, **fields):
    record = dict(event=event, ns=monotonic_ns(), node=node, **fields)
    append_event(state / "inference-events.jsonl", record)
    append_event(state / "logs" / f"S{node}.jsonl", record)


def collect(controller, results):
    import subprocess
    from satlab.orchestration.deployment import status
    CFG, NODES, STATE = controller.cfg, controller.nodes, controller.state
    response=json.loads(results.read_text())
    if response.get("run",STATE.name)!=STATE.name:
        raise ValueError(f"Results belong to {response.get('run')}; active deployment is {STATE.name}")
    rows=response["results"]
    ids={r["request_id"] for r in rows}
    report={"config":CFG,"stages":{},"experts":{},"relays":[],"forward_events":[],
            "moe_routes":[],"moe_combines":[],"expert_events":[]}
    roles_cfg = CFG.get("roles", {})
    for n in NODES:
        if roles_cfg.get(str(n)) == "relay":
            report["relays"].append(f"S{n}")
            continue
        events=[json.loads(line) for line in ((STATE/"logs" if (STATE/"logs").is_dir() else STATE)/f"S{n}.jsonl").read_text().splitlines()]
        ready=next(event for event in reversed(events) if event["event"]=="ready")
        role=ready.get("role","pipeline")
        if role == "expert":
            seen=[event for event in events if event["event"]=="expert_forward" and event.get("id") in ids]
            report["experts"][f"S{n}"]=dict(ready=ready, tokens={rid:sum(e["tokens"] for e in seen if e["id"]==rid) for rid in ids},
                                             calls=len(seen), peak_tokens=max((e["tokens"] for e in seen),default=0))
            report["expert_events"].extend({**event, "node": n, "rank": ready.get("rank")} for event in seen)
            continue
        if role == "gateway":
            seen=[event for event in events if event["event"]=="moe_route" and event.get("id") in ids]
            if ids!={e["id"] for e in seen}:
                raise ValueError(f"Missing moe_route events in S{n} for this deployment")
            report["stages"][f"S{n}"]=dict(ready=ready, role=role,
                                            steps={rid:sum(e["id"]==rid for e in seen) for rid in ids},
                                            peak_resident_requests=max((e.get("active_kv",0) for e in seen),default=0))
            report["moe_routes"].extend({**event, "node": n, "rank": ready.get("rank")} for event in seen)
            continue
        if role == "gateway_join":
            routes=[event for event in events if event["event"]=="moe_route" and event.get("id") in ids]
            combines=[event for event in events if event["event"]=="moe_combine" and event.get("id") in ids]
            forwards=[event for event in events if event["event"]=="forward" and event.get("id") in ids]
            if ids!={e["id"] for e in routes} or ids!={e["id"] for e in combines}:
                raise ValueError(f"Missing gateway_join events in S{n} for this deployment")
            report["stages"][f"S{n}"]=dict(ready=ready, role=role,
                                            steps={rid:sum(e["id"]==rid for e in routes) for rid in ids},
                                            peak_resident_requests=max((e.get("active_kv",0) for e in routes),default=0))
            report["moe_routes"].extend({**event, "node": n, "rank": ready.get("rank")} for event in routes)
            report["moe_combines"].extend({**event, "node": n, "rank": ready.get("rank")} for event in combines)
            if forwards:
                report["forward_events"].extend({**event, "node": n, "rank": ready.get("rank")} for event in forwards)
            continue
        if role == "join":
            combines=[event for event in events if event["event"]=="moe_combine" and event.get("id") in ids]
            forwards=[event for event in events if event["event"]=="forward" and event.get("id") in ids]
            if ids!={e["id"] for e in combines} or ids!={e["id"] for e in forwards}:
                raise ValueError(f"Missing join events in S{n} for this deployment")
            report["stages"][f"S{n}"]=dict(ready=ready, role=role,
                                            steps={rid:sum(e["id"]==rid for e in combines) for rid in ids},
                                            peak_resident_requests=max((e.get("active_kv",0) for e in forwards),default=0))
            report["moe_combines"].extend({**event, "node": n, "rank": ready.get("rank")} for event in combines)
            report["forward_events"].extend({**event, "node": n, "rank": ready.get("rank")} for event in forwards)
            continue
        seen=[event for event in events if event["event"]=="forward" and event.get("id") in ids]
        if ids!={e["id"] for e in seen}:
            raise ValueError(f"Missing forward events in S{n} for this deployment")
        report["stages"][f"S{n}"]=dict(ready=ready, role=role,
                                        steps={rid:sum(e["id"]==rid for e in seen) for rid in ids},
                                        peak_resident_requests=max((e.get("active_kv",0) for e in seen),default=0))
        report["forward_events"].extend({**event, "node": n, "rank": ready.get("rank")} for event in seen)
    report["forward_events"].sort(key=lambda e:e["start_ns"])
    report["network"]=status(controller)
    report["gpu_snapshot"]=subprocess.check_output([("/usr/lib/wsl/lib/nvidia-smi" if Path("/usr/lib/wsl/lib/nvidia-smi").is_file() else "nvidia-smi"),"--query-gpu=name,driver_version,memory.total,memory.used","--format=csv"],text=True).strip()
    (results.parent/"evidence.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
