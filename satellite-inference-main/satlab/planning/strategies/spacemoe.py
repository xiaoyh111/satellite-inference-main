"""SpaceMoE two-level placement solver, ablation baselines, and exact O(I*K) PPSWOR surrogate evaluation."""
import heapq
import math
import random
from satlab.simulation.orbits import grid_to_sid, parse_constellation_grid, sid_to_grid

SPACEMOE_STRATEGIES = ("spacemoe", "rand_intra_cg", "rand_intra", "rand_place")


def elementary_symmetric_dp(weights, top_k):
    """Compute DP table E[m][k] = e_k(weights[0..m-1]) for 0 <= m <= I and 0 <= k <= K in O(I*K)."""
    count = len(weights)
    if top_k < 0 or top_k > count:
        raise ValueError(f"top_k={top_k} outside valid range 0..{count}")
    dp = [[0.0] * (top_k + 1) for _ in range(count + 1)]
    for m in range(count + 1):
        dp[m][0] = 1.0
    for m in range(1, count + 1):
        w = float(weights[m - 1])
        if w <= 0.0 or not math.isfinite(w):
            raise ValueError("PPSWOR importance weights must be positive finite numbers")
        limit = min(m, top_k)
        for k in range(1, limit + 1):
            dp[m][k] = dp[m - 1][k] + w * dp[m - 1][k - 1]
    return dp


def marginal_activation_probs(weights, top_k):
    """Compute Pi = Pr(i in S_hat) = 1 - e_K(w_-i) / e_K(w) under PPSWOR (Paper Eq. 14)."""
    count = len(weights)
    if not 1 <= top_k <= count:
        raise ValueError(f"top_k={top_k} must be within 1..{count}")
    if top_k == count:
        return [1.0] * count
    full_dp = elementary_symmetric_dp(weights, top_k)
    denom = full_dp[count][top_k]
    probs = []
    for omit in range(count):
        reduced = [w for idx, w in enumerate(weights) if idx != omit]
        num = elementary_symmetric_dp(reduced, top_k)[count - 1][top_k]
        probs.append(max(0.0, min(1.0, 1.0 - num / denom)))
    return probs


def fit_ppswor_weights(probs, top_k, iterations=40):
    """Fit positive PPSWOR weights whose marginal activation probabilities match empirical probs."""
    count = len(probs)
    if not 1 <= top_k <= count:
        raise ValueError(f"top_k={top_k} must be within 1..{count}")
    eps = 1e-6
    targets = [max(eps, min(1.0 - eps, float(p))) for p in probs]
    total_p = sum(targets)
    if total_p <= 0:
        raise ValueError("Activation probabilities must have a positive sum")
    # Rescale so sum(Pi) = K, the exact marginal sum identity for size-K subsets.
    scale = top_k / total_p
    targets = [min(1.0 - eps, p * scale) for p in targets]
    if top_k == 1:
        s = sum(targets)
        return [p / s for p in targets]
    weights = [p / (1.0 - p) for p in targets]
    s = sum(weights)
    weights = [w / s for w in weights]
    for _ in range(iterations):
        current = marginal_activation_probs(weights, top_k)
        updated = [max(1e-9, w * (t / max(1e-12, c))) for w, t, c in zip(weights, targets, current)]
        s = sum(updated)
        weights = [w / s for w in updated]
    return weights


def sample_ppswor_subset(weights, top_k, rng):
    """Exact O(I*K) zero-rejection sampler for Pr(S_hat = U) = prod_{i in U} w_i / e_K(w) (Paper Eq. 12)."""
    count = len(weights)
    dp = elementary_symmetric_dp(weights, top_k)
    need = top_k
    chosen = []
    for m in range(count, 0, -1):
        if need == 0:
            break
        if m == need:
            chosen.append(m - 1)
            need -= 1
            continue
        prob = (float(weights[m - 1]) * dp[m - 1][need - 1]) / dp[m][need]
        if rng.random() < prob:
            chosen.append(m - 1)
            need -= 1
    chosen.reverse()
    return chosen


def surrogate_layer_latency_dp(assigned_latencies, weights, top_k):
    """Exact surrogate layer computation latency tau_bar_c(X) via Lemma 1 & Lemma 2 (Paper Eq. 37 & 40).

    assigned_latencies[i] is the expected path latency tau_bar of the satellite hosting expert i.
    weights[i] is the PPSWOR importance weight omega_i of expert i.
    """
    count = len(assigned_latencies)
    if len(weights) != count or not 1 <= top_k <= count:
        raise ValueError("Mismatched expert latencies, weights, or top_k")
    paired = sorted(zip(assigned_latencies, weights), key=lambda item: item[0])
    sorted_taus = [float(t) for t, _ in paired]
    reordered_weights = [float(w) for _, w in paired]
    dp = elementary_symmetric_dp(reordered_weights, top_k)
    denom = dp[count][top_k]
    total = 0.0
    prev_tau = 0.0
    for s in range(1, count + 1):
        tau_s = sorted_taus[s - 1]
        delta_tau = tau_s - prev_tau
        cdf_lt_s = dp[s - 1][top_k] / denom
        total += (1.0 - cdf_lt_s) * delta_tau
        prev_tau = tau_s
    return total


def partition_ring_subnets(grid, num_subnets):
    """Decompose an Nx x Ny cylindrical mesh into num_subnets disjoint subnets along the ring direction (Eq. 17)."""
    spec = parse_constellation_grid(grid)
    nx, ny = spec["planes"], spec["sats_per_plane"]
    if num_subnets < 1 or ny < num_subnets:
        raise ValueError(f"sats_per_plane ({ny}) must be >= num_subnets ({num_subnets})")
    y_delta = ny // num_subnets
    subnets = []
    for idx in range(num_subnets):
        y_start = idx * y_delta
        y_end = (idx + 1) * y_delta
        nodes = [grid_to_sid(x, y, ny) for x in range(nx) for y in range(y_start, y_end)]
        subnets.append({
            "index": idx + 1,
            "y_range": (y_start, y_end - 1),
            "y_delta": y_delta,
            "nodes": sorted(nodes),
        })
    return subnets


def central_gateway_in_subnet(grid, subnet_idx, y_delta):
    """Closed-form central gateway coordinates phi_l* = (floor(Nx/2), (l-1)*y_delta + floor((y_delta-1)/2)) (Eq. 18)."""
    spec = parse_constellation_grid(grid)
    nx, ny = spec["planes"], spec["sats_per_plane"]
    cx = nx // 2
    cy = (subnet_idx - 1) * y_delta + (y_delta - 1) // 2
    return grid_to_sid(cx, cy, ny), (cx, cy)


def graph_medoid_gateway(candidates, pairwise_expected_ms):
    """Fallback central gateway for arbitrary non-grid topologies: minimize sum of expected distances to subnet peers."""
    best_node = None
    best_key = None
    for g in sorted(candidates):
        total = 0.0
        unreachable = 0
        for s in candidates:
            if s == g:
                continue
            d = pairwise_expected_ms.get((g, s), math.inf)
            if math.isfinite(d):
                total += d
            else:
                unreachable += 1
        key = (unreachable, total, g)
        if best_key is None or key < best_key:
            best_key = key
            best_node = g
    return best_node


def single_source_dijkstra_ms(src, n_nodes, adj):
    """Compute shortest-path latencies D_{src, v} (in ms) on a single time-slot undirected graph."""
    dist = [math.inf] * (n_nodes + 1)
    dist[src] = 0.0
    heap = [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist


def build_slot_adjacency(n_nodes, links, token_bytes):
    """Build per-slot adjacency list with single-hop latency T_hat = T_pr + T_tx (Paper Eq. 4-6)."""
    adj = [[] for _ in range(n_nodes + 1)]
    tx_bits = 8.0 * float(token_bytes)
    for row in links:
        a, b = row["nodes"]
        prop_ms = float(row["one_way_ms"])
        rate_mbps = float(row["rate_mbps_each_direction"])
        hop_ms = prop_ms + tx_bits / (1000.0 * rate_mbps)
        adj[a].append((b, hop_ms))
        adj[b].append((a, hop_ms))
    return adj


def solve_intra_layer_experts(
    candidate_sats,
    expected_path_ms,
    activation_probs,
    strategy="spacemoe",
    rng=None,
):
    """Assign I experts to candidate satellites in V_l^ex under Theorem 1 or random baseline.

    Returns dict with:
      - experts: list of length I where experts[i] is the satellite ID hosting expert i
      - ranked_candidates: sorted list of (expected_path_ms, sat_id)
      - expert_order_by_prob: expert indices sorted by descending activation probability
    """
    num_experts = len(activation_probs)
    if len(candidate_sats) < num_experts:
        raise ValueError(
            f"Candidate satellite count ({len(candidate_sats)}) is smaller than num_experts ({num_experts})"
        )
    ranked_sats = sorted(candidate_sats, key=lambda s: (expected_path_ms[s], s))
    expert_order = sorted(range(num_experts), key=lambda i: (-float(activation_probs[i]), i))

    if strategy == "spacemoe":
        chosen_sats = ranked_sats[:num_experts]
        mapping = [0] * num_experts
        for rank_idx, expert_idx in enumerate(expert_order):
            mapping[expert_idx] = chosen_sats[rank_idx]
    elif strategy in ("rand_intra_cg", "rand_intra", "rand_place"):
        if rng is None:
            rng = random.Random(42)
        pool = sorted(candidate_sats)
        chosen = rng.sample(pool, num_experts)
        mapping = list(chosen)
    else:
        raise ValueError(f"Unknown SpaceMoE placement strategy {strategy!r}")

    return {
        "experts": mapping,
        "ranked_candidates": [(expected_path_ms[s], s) for s in ranked_sats],
        "expert_order_by_prob": expert_order,
    }


def plan_full_constellation_spacemoe(
    grid,
    slot_snapshots,
    num_layers,
    num_experts,
    top_k,
    layer_activation_probs,
    *,
    strategy="spacemoe",
    token_bytes=8192,
    gateway_cmp_ms=11.0,
    expert_cmp_ms=13.4,
    node_expert_cmp_ms=None,
    outage_penalty_ms=500.0,
    placement_seed=42,
):
    """Solve two-level placement across all L MoE layers on a dynamic constellation (Paper Sec. IV & V)."""
    if strategy not in SPACEMOE_STRATEGIES:
        raise ValueError(f"strategy must be one of {SPACEMOE_STRATEGIES}")
    spec = parse_constellation_grid(grid)
    n_nodes = spec["planes"] * spec["sats_per_plane"]
    all_nodes = list(range(1, n_nodes + 1))
    rng = random.Random(placement_seed)

    # Step 1: Layer subnet decomposition & gateway selection
    if strategy == "rand_place":
        total_needed = num_layers * (1 + num_experts)
        if n_nodes < total_needed:
            raise ValueError(f"Constellation size {n_nodes} < required {total_needed} active modules")
        sampled = rng.sample(all_nodes, total_needed)
        gateways = sampled[:num_layers]
        expert_Fixed = [
            sampled[num_layers + l * num_experts : num_layers + (l + 1) * num_experts]
            for l in range(num_layers)
        ]
        subnets = [{"index": l + 1, "nodes": all_nodes} for l in range(num_layers)]
    else:
        subnets = partition_ring_subnets(spec, num_layers)
        for sub in subnets:
            if len(sub["nodes"]) < num_experts + 1:
                raise ValueError(
                    f"Subnet {sub['index']} has {len(sub['nodes'])} satellites, need >= {num_experts + 1}"
                )
        gateways = []
        expert_Fixed = None
        for sub in subnets:
            if strategy in ("spacemoe", "rand_intra_cg"):
                gw, _ = central_gateway_in_subnet(spec, sub["index"], sub["y_delta"])
            else:
                gw = rng.choice(sub["nodes"])
            gateways.append(gw)

    # Step 2: Precompute single-source shortest-path distances from every unique gateway across all slots
    unique_gws = sorted(set(gateways))
    slot_list = list(slot_snapshots)
    if not slot_list:
        raise ValueError("slot_snapshots cannot be empty")
    n_slots = len(slot_list)
    alpha = 1.0 / n_slots

    # gw_dist_slots[slot_idx][gw] -> dist array [0..n_nodes]
    gw_dist_slots = []
    for snap in slot_list:
        adj = build_slot_adjacency(n_nodes, snap["links"], token_bytes)
        per_gw = {gw: single_source_dijkstra_ms(gw, n_nodes, adj) for gw in unique_gws}
        gw_dist_slots.append(per_gw)

    # Step 3: Per-layer expected path latency & intra-layer expert placement
    layers_plan = []
    roles = {str(s): "relay" for s in all_nodes}
    for gw in gateways:
        roles[str(gw)] = "gateway"

    total_surrogate_ms = 0.0
    for l_idx in range(num_layers):
        gw_curr = gateways[l_idx]
        gw_next = gateways[(l_idx + 1) % num_layers]
        probs = layer_activation_probs[l_idx]
        if len(probs) != num_experts:
            raise ValueError(f"Layer {l_idx + 1} activation_probs length differs from num_experts={num_experts}")
        weights = fit_ppswor_weights(probs, top_k)

        if strategy == "rand_place":
            experts = expert_Fixed[l_idx]
            candidates = list(experts)
        else:
            candidates = [s for s in subnets[l_idx]["nodes"] if s != gw_curr]

        expected_path_ms = {}
        outage_frac = {}
        for s in candidates:
            cmp_ex = (node_expert_cmp_ms.get(s, expert_cmp_ms)
                      if isinstance(node_expert_cmp_ms, dict) else expert_cmp_ms)
            acc = 0.0
            outages = 0
            for slot_idx in range(n_slots):
                d1 = gw_dist_slots[slot_idx][gw_curr][s]
                d2 = gw_dist_slots[slot_idx][gw_next][s]
                if math.isfinite(d1) and math.isfinite(d2):
                    rou = d1 + d2
                else:
                    outages += 1
                    rou = outage_penalty_ms
                acc += alpha * (gateway_cmp_ms + cmp_ex + rou)
            expected_path_ms[s] = acc
            outage_frac[s] = outages / n_slots

        if strategy == "rand_place":
            chosen_experts = experts
            ranked_info = [(expected_path_ms[s], s) for s in sorted(candidates, key=lambda x: expected_path_ms[x])]
        else:
            solved = solve_intra_layer_experts(
                candidates, expected_path_ms, probs, strategy=strategy, rng=rng
            )
            chosen_experts = solved["experts"]
            ranked_info = solved["ranked_candidates"]

        for s in chosen_experts:
            roles[str(s)] = "expert"

        assigned_taus = [expected_path_ms[s] for s in chosen_experts]
        surrogate_ms = surrogate_layer_latency_dp(assigned_taus, weights, top_k)
        total_surrogate_ms += surrogate_ms
        layers_plan.append({
            "layer": l_idx + 1,
            "gateway": gw_curr,
            "next_gateway": gw_next,
            "experts": chosen_experts,
            "activation_probs": [round(float(p), 6) for p in probs],
            "assigned_expected_path_ms": [round(t, 4) for t in assigned_taus],
            "surrogate_layer_ms": round(surrogate_ms, 4),
            "candidate_count": len(candidates),
            "best_candidate_ms": round(ranked_info[0][0], 4),
            "worst_candidate_ms": round(ranked_info[-1][0], 4),
            "mean_outage_fraction": round(sum(outage_frac[s] for s in chosen_experts) / num_experts, 6),
        })

    return {
        "strategy": strategy,
        "satellites": n_nodes,
        "num_layers": num_layers,
        "num_experts": num_experts,
        "top_k": top_k,
        "gateways": gateways,
        "layers": layers_plan,
        "roles": roles,
        "total_surrogate_token_ms": round(total_surrogate_ms, 4),
        "_gw_dist_slots": gw_dist_slots,
    }


def evaluate_monte_carlo_e2e_ms(
    plan_result,
    *,
    gateway_cmp_ms=11.0,
    expert_cmp_ms=13.4,
    node_expert_cmp_ms=None,
    outage_penalty_ms=500.0,
    num_samples=400,
    sample_seed=2026,
    layer_weights=None,
):
    """Evaluate empirical E2E token-generation latency across sampled topology slots and PPSWOR top-K sets (Eq. 24-25)."""
    gw_dist_slots = plan_result["_gw_dist_slots"]
    n_slots = len(gw_dist_slots)
    num_layers = plan_result["num_layers"]
    top_k = plan_result["top_k"]
    layers_plan = plan_result["layers"]
    rng = random.Random(sample_seed)

    if layer_weights is None:
        layer_weights = [fit_ppswor_weights(lp["activation_probs"], top_k) for lp in layers_plan]

    per_layer_totals = [0.0] * num_layers
    per_layer_sq = [0.0] * num_layers
    token_latencies = []

    for _ in range(num_samples):
        slot_idx = rng.randrange(n_slots)
        slot_dists = gw_dist_slots[slot_idx]
        token_ms = 0.0
        for l_idx, lp in enumerate(layers_plan):
            gw_curr = lp["gateway"]
            gw_next = lp["next_gateway"]
            experts = lp["experts"]
            active_indices = sample_ppswor_subset(layer_weights[l_idx], top_k, rng)
            slowest = 0.0
            for exp_i in active_indices:
                sat = experts[exp_i]
                cmp_ex = (node_expert_cmp_ms.get(sat, expert_cmp_ms)
                          if isinstance(node_expert_cmp_ms, dict) else expert_cmp_ms)
                d1 = slot_dists[gw_curr][sat]
                d2 = slot_dists[gw_next][sat]
                rou = (d1 + d2) if (math.isfinite(d1) and math.isfinite(d2)) else outage_penalty_ms
                branch_ms = gateway_cmp_ms + cmp_ex + rou
                if branch_ms > slowest:
                    slowest = branch_ms
            per_layer_totals[l_idx] += slowest
            per_layer_sq[l_idx] += slowest * slowest
            token_ms += slowest
        token_latencies.append(token_ms)

    mean_e2e_ms = sum(token_latencies) / num_samples
    per_layer_mean_ms = [t / num_samples for t in per_layer_totals]
    per_layer_std_ms = [
        math.sqrt(max(0.0, sq / num_samples - m * m))
        for sq, m in zip(per_layer_sq, per_layer_mean_ms)
    ]
    return {
        "mean_e2e_token_ms": round(mean_e2e_ms, 4),
        "mean_e2e_token_s": round(mean_e2e_ms / 1000.0, 4),
        "per_layer_mean_ms": [round(x, 4) for x in per_layer_mean_ms],
        "per_layer_std_ms": [round(x, 4) for x in per_layer_std_ms],
        "samples": num_samples,
    }
