"""SpaceMoE two-level placement solver, ablation baselines, and exact O(I*K) PPSWOR surrogate evaluation."""
import hashlib
import heapq
import json
import math
import random
from pathlib import Path
from satlab.simulation.orbits import grid_to_sid, parse_constellation_grid, sid_to_grid
from satlab.simulation.routing_policy import next_hops
from satlab.simulation.trace import encode, snapshots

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


def parse_moe_split_layers(moe_cfg, total_layers):
    """Parse 1-based split layer list from moe.layer (legacy) or moe.layers (list or 'all')."""
    has_single = "layer" in moe_cfg and moe_cfg["layer"] is not None
    has_multi = "layers" in moe_cfg and moe_cfg["layers"] is not None
    if has_single and has_multi:
        raise ValueError("Specify either moe.layer or moe.layers, not both")
    if not has_single and not has_multi:
        raise ValueError("moe requires layer or layers")
    if has_single:
        layer = moe_cfg["layer"]
        if type(layer) is not int or not 1 <= layer <= total_layers:
            raise ValueError(f"moe.layer {layer!r} outside 1..{total_layers}")
        return [layer]
    raw_layers = moe_cfg["layers"]
    if raw_layers == "all":
        return list(range(1, total_layers + 1))
    if not isinstance(raw_layers, list) or not raw_layers:
        raise ValueError("moe.layers must be 'all' or a nonempty list of 1-based layer indices")
    parsed = []
    for item in raw_layers:
        if type(item) is not int or not 1 <= item <= total_layers:
            raise ValueError(f"moe.layers element {item!r} outside 1..{total_layers}")
        parsed.append(item)
    if len(set(parsed)) != len(parsed) or parsed != sorted(parsed):
        raise ValueError("moe.layers must be strictly increasing unique layer indices")
    return parsed


def load_layer_activation_probs(moe_cfg, split_layer, num_experts, top_k):
    """Resolve activation probabilities Pi for split_layer from inline list/dict, profile JSON, or uniform fallback."""
    if "activation_probs" in moe_cfg and moe_cfg["activation_probs"] is not None:
        raw_probs = moe_cfg["activation_probs"]
        if isinstance(raw_probs, dict):
            entry = raw_probs.get(str(split_layer), raw_probs.get(split_layer))
            if entry is None:
                raise ValueError(f"moe.activation_probs mapping missing layer {split_layer}")
            probs = [float(x) for x in entry]
            source = f"inline:moe.activation_probs[{split_layer}]"
        else:
            probs = [float(x) for x in raw_probs]
            source = "inline:moe.activation_probs"
        if len(probs) != num_experts or any(not math.isfinite(p) or p < 0 for p in probs) or sum(probs) <= 0:
            raise ValueError(f"moe.activation_probs must provide {num_experts} nonnegative numbers with positive sum")
        return probs, source, None
    profile_path = moe_cfg.get("activation_profile")
    if profile_path:
        p = Path(profile_path)
        if not p.is_file():
            raise ValueError(f"moe.activation_profile not found: {p}")
        raw = p.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        doc = json.loads(raw.decode("utf-8"))
        layers_map = doc.get("layers", {})
        entry = layers_map.get(str(split_layer))
        if not isinstance(entry, dict) or "probabilities" not in entry:
            raise ValueError(f"Activation profile {p} has no probabilities for layer {split_layer}")
        probs = [float(x) for x in entry["probabilities"]]
        if len(probs) != num_experts or sum(probs) <= 0:
            raise ValueError(f"Activation profile {p} layer {split_layer} expert count differs from {num_experts}")
        return probs, str(p), digest
    # Uniform fallback when neither profile nor inline probabilities are supplied
    return [top_k / num_experts] * num_experts, "uniform_default", None


def default_moe_stage_layers(total_layers, split_layer, stage_count=None):
    """Build contiguous pipeline stage layer counts with dedicated 1-layer gateway stage(s) at split layer(s)."""
    split_layers = [split_layer] if isinstance(split_layer, int) else list(split_layer)
    if not split_layers or any(not 1 <= l <= total_layers for l in split_layers):
        raise ValueError(f"split layers {split_layers} outside 1..{total_layers}")
    if split_layers == list(range(1, total_layers + 1)):
        if stage_count is not None and stage_count != total_layers:
            raise ValueError(f"Full-layer split requires stage_count={total_layers}, got {stage_count}")
        return [1] * total_layers
    if split_layers != list(range(split_layers[0], split_layers[0] + len(split_layers))):
        raise ValueError("Auto stage partition requires consecutive split layers; specify explicit layers list otherwise")
    first_split, last_split = split_layers[0], split_layers[-1]
    k_splits = len(split_layers)
    if last_split == total_layers:
        raise ValueError("Partial-layer split MoE requires last split layer < num_hidden_layers so a join stage follows")
    pre_total = first_split - 1
    post_total = total_layers - last_split
    if stage_count is None:
        pre_stages = 1 if pre_total > 0 else 0
        post_stages = 2 if (k_splits == 1 and post_total >= 2) else 1
        stage_count = pre_stages + k_splits + post_stages
    min_needed = (1 if pre_total > 0 else 0) + k_splits + 1
    if stage_count < min_needed:
        raise ValueError(f"stage_count={stage_count} is too small for split layers {split_layers} (need >= {min_needed})")
    remaining = stage_count - k_splits
    if pre_total == 0:
        pre_stages = 0
        post_stages = remaining
    else:
        pre_stages = max(1, min(pre_total, round(remaining * pre_total / (pre_total + post_total))))
        post_stages = remaining - pre_stages
        if post_stages < 1:
            post_stages = 1
            pre_stages = remaining - 1
        if post_stages > post_total:
            post_stages = post_total
            pre_stages = remaining - post_stages
    if pre_stages > pre_total or post_stages > post_total:
        raise ValueError(f"Cannot partition {total_layers} layers into {stage_count} stages around layers {split_layers}")

    def _split_even(total, parts):
        if parts == 0:
            return []
        base, extra = divmod(total, parts)
        return [base + (1 if i < extra else 0) for i in range(parts)]

    return _split_even(pre_total, pre_stages) + [1] * k_splits + _split_even(post_total, post_stages)


def find_gateway_stage_indices(layers, split_layers):
    """Locate the dedicated 1-layer stage index for each 1-based layer in split_layers."""
    total_layers = sum(layers)
    full_split = (list(split_layers) == list(range(1, total_layers + 1)))
    stage_by_single_layer = {}
    cursor = 0
    for idx, count in enumerate(layers):
        if count == 1:
            stage_by_single_layer[cursor + 1] = idx
        cursor += count
    indices = []
    for split_layer in split_layers:
        if split_layer not in stage_by_single_layer:
            raise ValueError(
                f"Layer partition {layers} must assign a dedicated 1-layer gateway stage at layer {split_layer}"
            )
        idx = stage_by_single_layer[split_layer]
        if not full_split and idx + 1 >= len(layers):
            raise ValueError(
                f"moe.join must immediately follow gateway stage at layer {split_layer} (cannot be the last stage unless full split)"
            )
        indices.append(idx)
    return indices


def find_gateway_stage_index(layers, split_layer):
    """Locate the unique 1-layer stage whose 1-based layer is split_layer."""
    return find_gateway_stage_indices(layers, [split_layer])[0]


def _ip_fib_expected_decode_ms(cfg, window_s, step_s, dec_bytes, outage_penalty_ms):
    """Compute time-weighted expected decode transfer latency over Linux IP FIB shortest paths."""
    n = cfg["satellites"]
    pairs = [(a, b) for a in range(1, n + 1) for b in range(1, n + 1) if a != b]
    expected = {pair: 0.0 for pair in pairs}
    unavailable = {pair: 0.0 for pair in pairs}
    digest = hashlib.sha256()
    samples = iter(snapshots(cfg, window_s, step_s))
    row = next(samples, None)
    if row is None or row["t_s"] != 0:
        raise ValueError("No initial contact snapshot")
    while row is not None:
        digest.update(encode(row).encode())
        following = next(samples, None)
        finish = following["t_s"] if following else window_s
        weight = (finish - row["t_s"]) / window_s if window_s > 0 else 1.0
        if weight > 0:
            active = {
                tuple(sorted(l["nodes"])): (round(1000 * l["one_way_ms"]), l["rate_mbps_each_direction"])
                for l in row["links"]
            }
            fib = {node: next_hops(node, active) for node in range(1, n + 1)}
            for src, dst in pairs:
                if dst not in fib[src]:
                    unavailable[src, dst] += weight
                    expected[src, dst] += weight * (
                        math.inf if outage_penalty_ms is None else float(outage_penalty_ms)
                    )
                    continue
                delay_ms = 0.0
                bottleneck_mbps = math.inf
                cur = src
                while cur != dst:
                    hop = fib[cur][dst]
                    prop_us, bw = active[tuple(sorted((cur, hop)))]
                    delay_ms += prop_us / 1000.0
                    if bw < bottleneck_mbps:
                        bottleneck_mbps = bw
                    cur = hop
                tx_ms = (8.0 * dec_bytes) / (1000.0 * bottleneck_mbps)
                expected[src, dst] += weight * (delay_ms + tx_ms)
        row = following
        if window_s == 0:
            break
    return expected, unavailable, digest.hexdigest()


def plan_pipeline_spacemoe(cfg, meta, opt, layers):
    """Solve SpaceMoE (or RandIntra-CG / RandIntra / RandPlace) placement for single-, multi-, or full-layer MoE."""
    strategy = opt["strategy"]
    if strategy not in SPACEMOE_STRATEGIES:
        raise ValueError(f"Expected one of {SPACEMOE_STRATEGIES}, got {strategy!r}")
    moe_raw = cfg["moe"]
    total_layers = int(meta["num_hidden_layers"])
    split_layers = (
        list(moe_raw["layers"])
        if isinstance(moe_raw.get("layers"), list)
        else parse_moe_split_layers(moe_raw, total_layers)
    )
    full_split = (split_layers == list(range(1, total_layers + 1)))
    num_experts = int(meta.get("num_experts") or meta.get("num_local_experts"))
    top_k = int(meta.get("num_experts_per_tok", 1))
    n_nodes = cfg["satellites"]
    stage_count = len(layers)
    total_experts_needed = len(split_layers) * num_experts
    if stage_count + total_experts_needed > n_nodes:
        raise ValueError(
            f"Constellation has {n_nodes} satellites, need >= {stage_count + total_experts_needed} "
            f"({stage_count} pipeline stages + {len(split_layers)}x{num_experts} experts)"
        )

    gw_indices = find_gateway_stage_indices(layers, split_layers)
    gw_index_set = set(gw_indices)

    layer_probs_map = {}
    layer_sources_map = {}
    prob_sha256 = None
    for split_layer in split_layers:
        probs, prob_source, sha = load_layer_activation_probs(moe_raw, split_layer, num_experts, top_k)
        layer_probs_map[split_layer] = probs
        layer_sources_map[split_layer] = prob_source
        if sha is not None:
            prob_sha256 = sha

    window_s = int(opt.get("window_s", cfg["trace_window_s"]))
    step_s = int(opt.get("step_s", cfg["trace_step_s"]))
    penalty = opt.get("outage_penalty_ms", 500.0)
    if penalty is not None:
        penalty = float(penalty)
    seed = int(opt.get("placement_seed", 42))
    rng = random.Random(seed)

    bpe = {"bfloat16": 2, "float16": 2, "float32": 4}[cfg["dtype"]]
    dec_bytes = int(meta["hidden_size"]) * bpe
    expected_xfer, unavailable, trace_sha256 = _ip_fib_expected_decode_ms(
        cfg, window_s, step_s, dec_bytes, penalty
    )

    # Optional per-node expert compute latency from node_profiles.yaml if provided
    node_expert_ms = {}
    profile_sha256 = None
    if opt.get("profiles_file"):
        from satlab.planning.cost import load_hardware
        hw_nodes, _, _, _, profile_sha256 = load_hardware(cfg, opt)
        for sid, h in hw_nodes.items():
            node_expert_ms[sid] = 0.5 * float(h["decode_ms_per_layer"])

    grid = cfg.get("constellation_grid")
    all_nodes = list(range(1, n_nodes + 1))
    subnets = None
    rand_place_experts = {}

    if strategy == "rand_place":
        if "stage_order" in moe_raw or "gateway" in moe_raw:
            raise ValueError("rand_place assigns stages and experts randomly; omit manual gateway/stage_order")
        sampled = rng.sample(all_nodes, stage_count + total_experts_needed)
        stage_order = list(sampled[:stage_count])
        cursor = stage_count
        for split_layer in split_layers:
            rand_place_experts[split_layer] = list(sampled[cursor : cursor + num_experts])
            cursor += num_experts
    elif grid is not None:
        subnets = partition_ring_subnets(grid, stage_count)
        stage_order = []
        for sub in subnets:
            if strategy in ("spacemoe", "rand_intra_cg"):
                center_sid, _ = central_gateway_in_subnet(grid, sub["index"], sub["y_delta"])
                stage_order.append(center_sid)
            else:
                stage_order.append(rng.choice(sub["nodes"]))
    else:
        if "stage_order" in cfg and cfg["stage_order"]:
            stage_order = list(cfg["stage_order"])
        else:
            medoid = graph_medoid_gateway(all_nodes, expected_xfer)
            remaining = [s for s in all_nodes if s != medoid]
            first_gw_idx = gw_indices[0]
            stage_order = remaining[:first_gw_idx] + [medoid] + remaining[first_gw_idx : stage_count - 1]
        if len(stage_order) != stage_count or len(set(stage_order)) != stage_count:
            raise ValueError("Invalid stage_order length for MoE planning")
        if strategy == "rand_intra":
            stage_order = rng.sample(list(all_nodes), stage_count)

    used_nodes = set(stage_order)
    splits_resolved = []
    expert_stages = []
    per_split_metrics = []
    total_surrogate_ms = 0.0

    for split_layer, gw_idx in zip(split_layers, gw_indices):
        join_idx = (gw_idx + 1) % stage_count
        gateway = stage_order[gw_idx]
        join = stage_order[join_idx]
        probs = layer_probs_map[split_layer]
        prob_source = layer_sources_map[split_layer]

        if strategy == "rand_place":
            chosen_experts = rand_place_experts[split_layer]
            candidates = list(chosen_experts)
        elif subnets is not None:
            candidates = [s for s in subnets[gw_idx]["nodes"] if s not in used_nodes]
            if len(candidates) < num_experts:
                extra = [s for s in subnets[join_idx]["nodes"] if s not in used_nodes and s not in candidates]
                candidates.extend(extra)
            if len(candidates) < num_experts:
                extra_all = [s for s in all_nodes if s not in used_nodes and s not in candidates]
                candidates.extend(extra_all)
        else:
            candidates = [s for s in all_nodes if s not in used_nodes]

        gateway_cmp_ms = node_expert_ms.get(gateway, 0.0) if node_expert_ms else 0.0
        expected_path_ms = {}
        for s in candidates:
            cmp_ms = gateway_cmp_ms + node_expert_ms.get(s, 0.0)
            expected_path_ms[s] = expected_xfer[gateway, s] + cmp_ms + expected_xfer[s, join]

        if strategy != "rand_place":
            solved = solve_intra_layer_experts(
                candidates, expected_path_ms, probs, strategy=strategy, rng=rng
            )
            chosen_experts = solved["experts"]
            ranked_candidates = solved["ranked_candidates"]
            expert_order = solved["expert_order_by_prob"]
        else:
            ranked_candidates = [(expected_path_ms[s], s) for s in sorted(candidates, key=lambda x: expected_path_ms[x])]
            expert_order = sorted(range(num_experts), key=lambda i: (-float(probs[i]), i))

        used_nodes.update(chosen_experts)

        weights = fit_ppswor_weights(probs, top_k)
        assigned_taus = [expected_path_ms[s] for s in chosen_experts]
        surrogate_layer_ms = surrogate_layer_latency_dp(assigned_taus, weights, top_k)
        total_surrogate_ms += surrogate_layer_ms

        splits_resolved.append({
            "layer": split_layer,
            "gateway": gateway,
            "experts": chosen_experts,
            "join": join,
            "activation_probs": [round(float(p), 6) for p in probs],
            "activation_source": prob_source,
            "surrogate_layer_ms": round(surrogate_layer_ms, 4),
        })
        per_split_metrics.append({
            "layer": split_layer,
            "gateway": gateway,
            "join": join,
            "surrogate_layer_ms": round(surrogate_layer_ms, 4),
            "expert_order_by_prob": expert_order,
            "candidate_pool_size": len(candidates),
            "ranked_candidates_ms": [
                {"node": sat, "expected_path_ms": round(ms, 4)}
                for ms, sat in ranked_candidates[: min(16, len(ranked_candidates))]
            ],
        })
        for exp_idx, sat in enumerate(chosen_experts):
            expert_stages.append({
                "node": sat,
                "expert": exp_idx,
                "layer": split_layer,
                "gateway": gateway,
                "join": join,
                "activation_prob": round(float(probs[exp_idx]), 6),
                "expected_path_ms": round(expected_path_ms[sat], 4),
                "gw_to_expert_ms": round(expected_xfer[gateway, sat], 4),
                "expert_to_join_ms": round(expected_xfer[sat, join], 4),
                "unavailable_fraction": round(
                    max(unavailable[gateway, sat], unavailable[sat, join]), 6
                ),
            })

    # Sum expected inter-stage decode ring latency outside split-layer gateway->join hops
    backbone_decode_ms = 0.0
    for idx, src in enumerate(stage_order):
        if idx in gw_index_set:
            continue
        dst = stage_order[(idx + 1) % stage_count]
        backbone_decode_ms += expected_xfer[src, dst]

    roles = {str(s): "relay" for s in all_nodes}
    stage_roles_by_idx = []
    for idx, node in enumerate(stage_order):
        is_gw = idx in gw_index_set
        prev_idx = (idx - 1) if idx > 0 else (stage_count - 1 if full_split else None)
        is_jn = (prev_idx is not None and prev_idx in gw_index_set)
        if is_gw and is_jn:
            role = "gateway_join"
        elif is_gw:
            role = "gateway"
        elif is_jn:
            role = "join"
        else:
            role = "pipeline"
        roles[str(node)] = role
        stage_roles_by_idx.append(role)
    for row in expert_stages:
        roles[str(row["node"])] = "expert"

    moe_resolved = {
        "layers": list(split_layers),
        "full_split": full_split,
        "num_experts": num_experts,
        "top_k": top_k,
        "splits": splits_resolved,
    }
    if len(splits_resolved) == 1:
        s0 = splits_resolved[0]
        moe_resolved.update(
            layer=s0["layer"],
            gateway=s0["gateway"],
            experts=list(s0["experts"]),
            join=s0["join"],
            activation_probs=list(s0["activation_probs"]),
            activation_source=s0["activation_source"],
        )
    if moe_raw.get("activation_profile"):
        moe_resolved["activation_profile"] = moe_raw["activation_profile"]

    start = 0
    stages = []
    for idx, (node, count, role) in enumerate(zip(stage_order, layers, stage_roles_by_idx)):
        nxt = stage_order[(idx + 1) % stage_count]
        stages.append({
            "rank": idx + 1,
            "node": node,
            "begin": start,
            "end": start + count,
            "next_node": nxt,
            "role": role,
            "decode_send_ms": round(expected_xfer[node, nxt], 4),
            "unavailable_fraction": round(unavailable[node, nxt], 6),
        })
        start += count

    sm_metrics = {
        "surrogate_moe_layer_ms": round(total_surrogate_ms, 4),
        "surrogate_split_layers_total_ms": round(total_surrogate_ms, 4),
        "backbone_ring_decode_ms": round(backbone_decode_ms, 4),
        "estimated_token_route_ms": round(total_surrogate_ms + backbone_decode_ms, 4),
        "per_split_layer_metrics": per_split_metrics,
    }
    if len(per_split_metrics) == 1:
        sm_metrics.update(
            expert_order_by_prob=per_split_metrics[0]["expert_order_by_prob"],
            candidate_pool_size=per_split_metrics[0]["candidate_pool_size"],
            ranked_candidates_ms=per_split_metrics[0]["ranked_candidates_ms"],
        )

    active_count = stage_count + total_experts_needed
    plan = {
        "strategy": strategy,
        "placement_seed": seed,
        "stage_order": stage_order,
        "layers": list(layers),
        "stages": stages,
        "moe": moe_resolved,
        "roles": roles,
        "expert_stages": expert_stages,
        "active_satellites": active_count,
        "relay_satellites": n_nodes - active_count,
        "spacemoe_metrics": sm_metrics,
        "trace_sha256": trace_sha256,
    }
    if profile_sha256 is not None:
        plan["profile_sha256"] = profile_sha256
    if prob_sha256 is not None:
        plan["activation_profile_sha256"] = prob_sha256
    return plan
