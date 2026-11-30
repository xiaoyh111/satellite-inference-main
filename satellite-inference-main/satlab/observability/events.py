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
    report={"config":CFG,"stages":{},"forward_events":[]}
    for n in NODES:
        events=[json.loads(line) for line in ((STATE/"logs" if (STATE/"logs").is_dir() else STATE)/f"S{n}.jsonl").read_text().splitlines()]
        ready=next(event for event in reversed(events) if event["event"]=="ready")
        seen=[event for event in events if event["event"]=="forward" and event.get("id") in ids]
        if ids!={e["id"] for e in seen}:
            raise ValueError(f"Missing request events in S{n} for this deployment")
        report["stages"][f"S{n}"]=dict(ready=ready,steps={rid:sum(e["id"]==rid for e in seen) for rid in ids},
                                        peak_resident_requests=max((e["active_kv"] for e in seen),default=0))
        report["forward_events"].extend({**event, "node": n, "rank": ready["rank"]} for event in seen)
    report["forward_events"].sort(key=lambda e:e["start_ns"])
    report["network"]=status(controller)
    report["gpu_snapshot"]=subprocess.check_output([("/usr/lib/wsl/lib/nvidia-smi" if Path("/usr/lib/wsl/lib/nvidia-smi").is_file() else "nvidia-smi"),"--query-gpu=name,driver_version,memory.total,memory.used","--format=csv"],text=True).strip()
    (results.parent/"evidence.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
