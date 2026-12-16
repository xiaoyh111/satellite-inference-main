def order_for(order, nodes, *, require_s1=True):
    nodes = list(nodes)
    if (not isinstance(order, list) or any(type(item) is not int for item in order)
            or len(order) != len(nodes) or set(order) != set(nodes)
            or (require_s1 and order[0] != 1)):
        msg = ("Stage order must be a permutation of the pipeline satellites starting at the ingress S1"
               if require_s1 else "Stage order must be a permutation of the active pipeline satellites")
        raise ValueError(msg)
    return order


def deployment_plan(cfg):
    order = list(cfg.get("stage_order", cfg.get("pipeline_nodes", list(range(1, cfg["satellites"]+1)))))
    moe = cfg.get("moe")
    roles = cfg.get("roles") or {}
    start, stages = 0, []
    for index, (node, count) in enumerate(zip(order, cfg["layers"])):
        if str(node) in roles:
            role = roles[str(node)]
        else:
            role = ("gateway" if moe and node == moe.get("gateway") else
                    "join" if moe and node == moe.get("join") else "pipeline")
        stages.append({"rank": index+1, "node": node, "begin": start, "end": start+count,
                       "next_node": order[(index+1) % len(order)], "role": role})
        start += count
    expert_stages = []
    if moe:
        splits = moe.get("splits") or (
            [{"layer": moe["layer"], "gateway": moe["gateway"], "experts": moe["experts"], "join": moe["join"]}]
            if "experts" in moe else []
        )
        for split in splits:
            for index, node in enumerate(split["experts"]):
                expert_stages.append({"node": node, "expert": index, "layer": split["layer"],
                                      "gateway": split["gateway"], "join": split["join"]})
    plan = {"stage_order": order, "layers": cfg["layers"], "stages": stages,
            "moe": moe, "roles": cfg.get("roles"), "expert_stages": expert_stages}
    return cfg.get("partition_plan", plan)
