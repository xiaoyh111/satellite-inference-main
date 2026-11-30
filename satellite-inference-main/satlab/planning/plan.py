def order_for(order,n):
    if not isinstance(order,list) or any(type(i)!=int for i in order) or len(order)!=n or set(order)!=set(range(1,n+1)) or order[0]!=1:
        raise ValueError("Stage order must be a permutation of S1..SN starting at the ingress S1")
    return order

def deployment_plan(cfg):
    order = cfg.get("stage_order", list(range(1, cfg["satellites"]+1)))
    start, stages = 0, []
    for index, (node, count) in enumerate(zip(order, cfg["layers"])):
        stages.append({"rank": index+1, "node": node, "begin": start, "end": start+count,
                       "next_node": order[(index+1) % len(order)]})
        start += count
    return cfg.get("partition_plan", {"stage_order": order, "layers": cfg["layers"], "stages": stages})
