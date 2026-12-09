"""Offline mathematical unit tests for SpaceMoE Lemma 1, Lemma 2, Theorem 1, PPSWOR sampling, and ablation hierarchy."""
import itertools
import math
import random
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from satlab.planning.strategies.spacemoe import (
    central_gateway_in_subnet,
    elementary_symmetric_dp,
    fit_ppswor_weights,
    marginal_activation_probs,
    partition_ring_subnets,
    sample_ppswor_subset,
    solve_intra_layer_experts,
    surrogate_layer_latency_dp,
)
from tools.eval_spacemoe_constellation import run_ablation_point


def brute_force_surrogate_latency(assigned_latencies, weights, top_k):
    """Direct brute-force expectation over all C(I, K) subsets (Paper Eq. 12 & Eq. 33)."""
    count = len(weights)
    subsets = list(itertools.combinations(range(count), top_k))
    denom = sum(math.prod(weights[i] for i in sub) for sub in subsets)
    expected = 0.0
    for sub in subsets:
        prob = math.prod(weights[i] for i in sub) / denom
        slowest = max(assigned_latencies[i] for i in sub)
        expected += prob * slowest
    return expected


def test_dp_vs_bruteforce_and_theorem1_global_optimality():
    # Test across multiple (I, K) combinations by exhausting all I! permutations.
    cases = [
        ([0.55, 0.25, 0.12, 0.08], [4.2, 9.5, 2.1, 7.3, 12.0, 6.0], 1),
        ([8.0, 3.5, 1.8, 0.9, 0.4], [15.0, 4.0, 9.2, 6.1, 2.8, 21.0, 11.4], 2),
        ([5.0, 12.0, 1.0, 3.2, 7.5, 0.6], [8.1, 3.3, 14.2, 5.0, 6.7, 2.5, 19.8], 3),
    ]
    for weights, candidate_latencies, top_k in cases:
        num_experts = len(weights)
        probs = marginal_activation_probs(weights, top_k)
        # Verify strict monotonicity: omega_i > omega_j <=> P_i > P_j
        for i in range(num_experts):
            for j in range(num_experts):
                if weights[i] > weights[j]:
                    assert probs[i] > probs[j]
        # Verify sum of marginal probabilities equals top_k
        assert abs(sum(probs) - top_k) < 1e-10

        # Verify weight fitting round-trip
        fitted = fit_ppswor_weights(probs, top_k)
        fitted_probs = marginal_activation_probs(fitted, top_k)
        for p_true, p_hat in zip(probs, fitted_probs):
            assert abs(p_true - p_hat) < 1e-4

        candidate_sats = list(range(1, len(candidate_latencies) + 1))
        expected_map = {sat: candidate_latencies[sat - 1] for sat in candidate_sats}
        solved = solve_intra_layer_experts(candidate_sats, expected_map, probs, strategy="spacemoe")
        opt_taus = [expected_map[s] for s in solved["experts"]]
        opt_cost_dp = surrogate_layer_latency_dp(opt_taus, weights, top_k)
        opt_cost_bf = brute_force_surrogate_latency(opt_taus, weights, top_k)
        assert abs(opt_cost_dp - opt_cost_bf) < 1e-11

        # Exhaust all P(Ve, I) or top-I I! permutations and verify Theorem 1 achieves the exact global minimum.
        top_i_sats = sorted(candidate_sats, key=lambda s: expected_map[s])[:num_experts]
        best_bf = math.inf
        for perm in itertools.permutations(top_i_sats):
            taus = [expected_map[s] for s in perm]
            c_dp = surrogate_layer_latency_dp(taus, weights, top_k)
            c_bf = brute_force_surrogate_latency(taus, weights, top_k)
            assert abs(c_dp - c_bf) < 1e-11
            if c_bf < best_bf:
                best_bf = c_bf
        assert abs(opt_cost_dp - best_bf) < 1e-11


def test_ppswor_exact_sampler():
    weights = [10.0, 4.0, 2.0, 1.0, 0.5]
    top_k = 2
    probs = marginal_activation_probs(weights, top_k)
    rng = random.Random(12345)
    n_trials = 20000
    counts = [0] * len(weights)
    for _ in range(n_trials):
        sub = sample_ppswor_subset(weights, top_k, rng)
        assert len(sub) == top_k and len(set(sub)) == top_k
        for idx in sub:
            counts[idx] += 1
    for i, p_true in enumerate(probs):
        assert abs(counts[i] / n_trials - p_true) < 0.015


def test_ring_subnets_and_ablation_order():
    grid = {"planes": 5, "sats_per_plane": 8, "seam": True}
    subs = partition_ring_subnets(grid, 4)
    assert len(subs) == 4
    for idx, sub in enumerate(subs, start=1):
        assert len(sub["nodes"]) == 10
        gw, (cx, cy) = central_gateway_in_subnet(grid, idx, sub["y_delta"])
        assert cx == 2 and cy == (idx - 1) * 2
        assert gw in sub["nodes"]

    # Fast scaled ablation check (9x16=144 sats, 8 layers, 4 experts, Top-2, 12 slots)
    res = run_ablation_point(
        label="unit_test_144",
        planes=9,
        sats_per_plane=16,
        phasing=4,
        num_slots=12,
        num_layers=8,
        num_experts=4,
        top_k=2,
        mc_samples=200,
    )
    st = res["strategies"]
    assert st["rand_place"]["mc_e2e_s"] > st["rand_intra"]["mc_e2e_s"]
    assert st["rand_intra"]["mc_e2e_s"] > st["rand_intra_cg"]["mc_e2e_s"]
    assert st["rand_intra_cg"]["mc_e2e_s"] > st["spacemoe"]["mc_e2e_s"]


if __name__ == "__main__":
    test_dp_vs_bruteforce_and_theorem1_global_optimality()
    test_ppswor_exact_sampler()
    test_ring_subnets_and_ablation_order()
    print("OK: SpaceMoE Lemma 1, Lemma 2, Theorem 1, PPSWOR sampler, and ablation hierarchy verified")
