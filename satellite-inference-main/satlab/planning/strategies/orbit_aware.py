import math


def solve_order(order, fixed, costs, memory, nodes, new_tokens, objective):
    """Minimize the largest stage's expected service demand for one fixed order."""
    n=len(order)
    prefix,embed,head=memory
    depth=len(prefix)-1
    def stage(index, begin, end):
        node=order[index]
        target=order[(index+1)%n]
        first,last=index==0,index==n-1
        h=nodes[node]
        pre,dec,reply,unavailable=costs[node,target]
        if last: pre=dec=reply
        mib=(prefix[end]-prefix[begin]+(embed if first else 0)+(head if last else 0))/2**20
        count=end-begin
        p=count*h["prefill_ms_per_layer"]+(h["embed_prefill_ms"] if first else 0)+(h["head_prefill_ms"] if last else 0)
        d=count*h["decode_ms_per_layer"]+(h["embed_decode_ms"] if first else 0)+(h["head_decode_ms"] if last else 0)
        demand=p+pre+(new_tokens-1)*(d+dec) if new_tokens>1 else p+pre
        return dict(node=node, next_node=target, begin=begin, end=end, memory_mib=mib,
                    prefill_compute_ms=p,decode_compute_ms=d,prefill_send_ms=pre,decode_send_ms=dec,
                    unavailable_fraction=unavailable,service_ms=demand)
    def optimize(metric, cap=math.inf):
        states={0:0.}
        parents=[]
        for i,node in enumerate(order):
            nxt,back={},{}
            for begin,previous in states.items():
                ends=[begin+fixed[i]] if fixed else range(begin+1,depth-(n-i-1)+1)
                for end in ends:
                    if end>depth: continue
                    row=stage(i,begin,end)
                    if row["memory_mib"]>nodes[node]["usable_mib"] or row["service_ms"]>cap: continue
                    if metric=="bottleneck":
                        value=max(previous,row["service_ms"])
                    elif metric=="serial_prefill":
                        value=previous+row["prefill_compute_ms"]+row["prefill_send_ms"]
                    elif metric=="serial_decode":
                        value=previous+row["decode_compute_ms"]+row["decode_send_ms"]
                    else:
                        value=previous+row["service_ms"]
                    if value<nxt.get(end,math.inf):
                        nxt[end],back[end]=value,begin
            states=nxt
            parents.append(back)
        return states.get(depth),parents
    score,parents=optimize(objective)
    if score is None: return None
    if objective=="bottleneck":
        # Among allocations with the same optimal bottleneck, minimize the serial demand.
        _,parents=optimize("total",score)
    rows=[]
    end=depth
    for i in reversed(range(n)):
        begin=parents[i][end]
        rows.append(stage(i,begin,end))
        end=begin
    return score,list(reversed(rows))
