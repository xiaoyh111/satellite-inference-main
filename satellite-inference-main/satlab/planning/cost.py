import hashlib
import math
from pathlib import Path
import yaml
from satlab.simulation.trace import snapshots, encode
from satlab.simulation.routing_policy import next_hops
from satlab.resources.nodes import integer, number

def traffic(cfg, opt, pre_bytes, dec_bytes):
    """Time-weighted expected application transfers over the installed IP routes."""
    n=cfg["satellites"]
    pairs=[(a,b) for a in range(1,n+1) for b in range(1,n+1) if a!=b]
    times={pair:[0.,0.,0.,0.] for pair in pairs}  # prefill, decode, token reply, unavailable fraction
    horizon=integer(opt["window_s"],"window_s")
    step=integer(opt["step_s"],"step_s")
    penalty=opt.get("outage_penalty_ms")
    if penalty is not None: penalty=number(penalty,"outage_penalty_ms")
    digest=hashlib.sha256()
    samples=iter(snapshots(cfg,horizon,step))
    row=next(samples,None)
    if row is None or row["t_s"]!=0: raise ValueError("No initial contact snapshot")
    while row is not None:
        digest.update(encode(row).encode())
        following=next(samples,None)
        finish=following["t_s"] if following else horizon
        weight=(finish-row["t_s"])/horizon
        if weight:
            active={tuple(sorted(l["nodes"])):(round(1000*l["one_way_ms"]),l["rate_mbps_each_direction"]) for l in row["links"]}
            fib={node:next_hops(node,active) for node in range(1,n+1)}
            for src,dst in pairs:
                totals=times[src,dst]
                if dst not in fib[src]:
                    totals[3]+=weight
                    for k in range(3):
                        totals[k]+=weight*(math.inf if penalty is None else penalty)
                    continue
                delay,rate,node=0.,math.inf,src
                while node!=dst:
                    hop=fib[node][dst]
                    prop,bw=active[tuple(sorted((node,hop)))]
                    delay+=prop/1000
                    rate=min(bw,rate)
                    node=hop
                for k,size in enumerate((pre_bytes,dec_bytes,96)):
                    totals[k]+=weight*(delay+8*size/(1000*rate))
        row=following
    return times,digest.hexdigest()


def load_hardware(cfg,opt):
    content=Path(opt["profiles_file"]).read_bytes()
    profile=yaml.safe_load(content)
    n=cfg["satellites"]
    ids={str(i) for i in range(1,n+1)}
    overrides = {str(k): v for k, v in profile.get("nodes", {}).items()}
    if set(overrides)-ids or (not profile.get("defaults") and set(overrides)!=ids) or not isinstance(profile["source"],str) or not profile["source"].strip():
        raise ValueError("Performance profile needs a source and one row per satellite")
    prompt=integer(profile["prompt_tokens"],"profile prompt_tokens")
    context=integer(profile["decode_context_tokens"],"profile decode_context_tokens")
    if not prompt<=context<=cfg["max_context"]:
        raise ValueError("Reference decode context must be within the scenario token budget")
    devices={}
    nodes={}
    for sid in sorted(ids):
        node={**profile.get("defaults",{}),**overrides.get(sid,{})}
        required=("usable_mib","prefill_ms_per_layer","decode_ms_per_layer")
        endpoints=("embed_prefill_ms","embed_decode_ms","head_prefill_ms","head_decode_ms")
        unknown=node.keys()-set(required+endpoints)
        if unknown: raise ValueError(f"Unknown performance fields for S{sid}: {sorted(unknown)}")
        for key in required:
            node[key]=number(node[key],key,1e-12)
        for key in endpoints:
            node[key]=number(node.get(key,0),key)
        nodes[int(sid)]=node
        gpu=cfg["gpus"][int(sid)-1]
        devices[gpu]=devices.get(gpu,0)+node["usable_mib"]
    if "device_budget_mib" in profile:
        for gpu,allocated in devices.items():
            if allocated>number({str(k): v for k, v in profile["device_budget_mib"].items()}[gpu],"device budget",1e-12):
                raise ValueError(f"Logical memory allocations exceed the usable budget for device {gpu}")
    return nodes,prompt,context,profile["source"],hashlib.sha256(content).hexdigest()
