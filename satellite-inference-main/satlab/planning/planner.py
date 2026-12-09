from satlab.models.checkpoint import weight_sizes
from satlab.resources.nodes import integer
from .cost import traffic, load_hardware
from .plan import order_for
from .strategies.balanced import balanced_layers
from .strategies.manual import manual_layers
from .strategies.orbit_aware import solve_order
from .strategies.spacemoe import SPACEMOE_STRATEGIES, plan_pipeline_spacemoe


def initial_layers(layers, depth, count):
    if layers == "auto":
        return balanced_layers(depth, count)
    return manual_layers(layers, depth, count)


def choose(cfg, meta, opt, fixed_layers):
    if opt.get("strategy") in SPACEMOE_STRATEGIES:
        valid_sm = {"strategy", "profiles_file", "window_s", "step_s", "outage_penalty_ms", "placement_seed", "new_tokens", "objective"}
        if set(opt) - valid_sm:
            raise ValueError(f"Unknown partition fields: {sorted(set(opt) - valid_sm)}")
        return plan_pipeline_spacemoe(cfg, meta, opt, fixed_layers)
    valid={"objective","strategy","profiles_file","window_s","step_s","new_tokens","candidate_orders","outage_penalty_ms"}
    if set(opt)-valid: raise ValueError(f"Unknown partition fields: {sorted(set(opt)-valid)}")
    n=len(cfg["layers"])
    strategy=opt["strategy"]
    if strategy not in ("orbit_aware","profiled","evaluate"):
        raise ValueError("Choose partition strategy profiled or evaluate")
    objective=opt.get("objective","bottleneck")
    if objective not in ("bottleneck","serial_prefill","serial_decode"):
        raise ValueError(f"Unknown partition objective {objective}")
    nodes,prompt,context,source,profile_hash=load_hardware(cfg,opt)
    new=integer(opt["new_tokens"],"new_tokens")
    if max(prompt+new,context)>min(cfg["max_context"],meta["max_position_embeddings"]): raise ValueError("Planning workload exceeds max_context")
    bpe={"bfloat16":2,"float16":2,"float32":4}[cfg["dtype"]]
    hidden=meta["hidden_size"]
    hdim=meta.get("head_dim") or hidden//meta["num_attention_heads"]
    kv=2*meta["num_key_value_heads"]*hdim*bpe*cfg["max_context"]*cfg["max_active"]
    weights,embed,head=weight_sizes(cfg["model_path"],meta,bpe)
    prefix=[0]
    for w in weights: prefix.append(prefix[-1]+w+kv)
    costs,trace_hash=traffic(cfg,opt,prompt*hidden*bpe,hidden*bpe)
    base=cfg.get("stage_order",list(range(1,n+1)))
    if "candidate_orders" in opt and ("stage_order" in cfg or strategy=="evaluate"):
        raise ValueError("Use candidate_orders for a search or stage_order for a fixed order")
    if "candidate_orders" in opt:
        orders=opt["candidate_orders"]
    elif "stage_order" in cfg or strategy=="evaluate":
        orders=[base]
    else:
        greedy=[1]
        remaining=set(base[1:])
        while remaining:
            def transfer_key(node):
                pre,dec,_,_=costs[greedy[-1],node]
                return (pre+(new-1)*dec if new>1 else pre, node)
            node=min(remaining,key=transfer_key)
            greedy.append(node)
            remaining.remove(node)
        orders=[base,[1,*reversed(base[1:])],greedy]
    unique=[]
    for order in orders:
        order_for(order, list(range(1, n+1)))
        if order not in unique: unique.append(order)
    best=None
    for order in unique:
        result=solve_order(order, fixed_layers if strategy=="evaluate" else None, costs, (prefix,embed,head), nodes,new,objective)
        if result:
            score,rows=result
            key=score,sum(r["service_ms"] for r in rows)
            if best is None or key<best[0]: best=(key,rows)
    if best is None:
        raise ValueError("No candidate partition satisfies node memory and contact-window constraints")
    (score,_),rows=best
    return dict(strategy=strategy, stage_order=[r["node"] for r in rows],layers=[r["end"]-r["begin"] for r in rows],
                stages=rows,objective=objective,objective_score_ms=score, bottleneck_service_ms=max(r["service_ms"] for r in rows),
                serial_prefill_ms=sum(r["prefill_compute_ms"]+r["prefill_send_ms"] for r in rows),
                serial_decode_ms=sum(r["decode_compute_ms"]+r["decode_send_ms"] for r in rows),
                candidate_orders=unique, profile_source=source,
                prompt_tokens=prompt, reference_decode_context=context,new_tokens=new,profile_sha256=profile_hash,
                trace_sha256=trace_hash, activation_bytes={"prefill":prompt*hidden*bpe,"decode":hidden*bpe})
