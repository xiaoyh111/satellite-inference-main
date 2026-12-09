"""Reproduce SpaceMoE (arXiv:2605.00515v2) large-scale constellation ablation and parameter-sweep experiments."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from satlab.planning.strategies.spacemoe import (
    SPACEMOE_STRATEGIES,
    evaluate_monte_carlo_e2e_ms,
    marginal_activation_probs,
    plan_full_constellation_spacemoe,
)
from satlab.simulation.orbits import EARTH_KM, MU, make_orbits
from satlab.simulation.topology import make_edges
from satlab.simulation.trace import snapshots


def orbital_period_s(altitude_km):
    r = EARTH_KM + altitude_km
    return round(2.0 * math.pi * math.sqrt(r**3 / MU))


def zipf_activation_probs(num_layers, num_experts, top_k, alpha=1.35):
    """Generate heterogeneous expert activation probabilities per layer under a Zipf importance profile."""
    base_weights = [1.0 / ((i + 1) ** alpha) for i in range(num_experts)]
    base_probs = marginal_activation_probs(base_weights, top_k)
    layers = []
    for l_idx in range(num_layers):
        # Deterministically permute expert popularity indices per layer so expert IDs are not pre-sorted.
        shift = (l_idx * 3 + 1) % num_experts
        layers.append([base_probs[(i + shift) % num_experts] for i in range(num_experts)])
    return layers, [
        [base_weights[(i + (l_idx * 3 + 1) % num_experts) % num_experts] for i in range(num_experts)]
        for l_idx in range(num_layers)
    ]


def build_constellation_snapshots(
    *,
    planes=33,
    sats_per_plane=32,
    phasing=13,
    altitude_km=550.0,
    inclination_deg=87.0,
    num_slots=200,
    max_los_deg_s=0.12,
    survival_prob=0.95,
    link_mbps=100000.0,
    seed=2026,
):
    grid = {
        "planes": planes,
        "sats_per_plane": sats_per_plane,
        "phasing": phasing,
        "altitude_km": altitude_km,
        "inclination_deg": inclination_deg,
        "raan_span_deg": 360.0,
        "seam": True,
    }
    n_nodes = planes * sats_per_plane
    period = orbital_period_s(altitude_km)
    step = max(1, period // max(1, num_slots))
    duration = step * max(0, num_slots - 1)
    # At higher altitudes (up to 20,000 km in Fig. 7a), chord distance scales with (R_E + H).
    max_chord_km = 2.5 * (EARTH_KM + altitude_km)
    cfg = {
        "satellites": n_nodes,
        "constellation_grid": grid,
        "orbit_elements": make_orbits({"constellation_grid": grid}, n_nodes),
        "edges": make_edges({"constellation_grid": grid, "topology": "cylindrical_grid"}, n_nodes),
        "switch_link": [1, 2],
        "link_mbps": link_mbps,
        "acquire_km": max_chord_km,
        "switch_acquire_km": max_chord_km,
        "hysteresis_km": 0.0,
        "max_los_angular_rate_deg_s": max_los_deg_s,
        "space_weather_survival_prob": survival_prob,
        "space_weather_seed": seed,
    }
    slot_list = list(snapshots(cfg, duration, step))[:num_slots]
    return grid, slot_list


def run_ablation_point(
    *,
    label="default_1056",
    planes=33,
    sats_per_plane=32,
    phasing=13,
    altitude_km=550.0,
    inclination_deg=87.0,
    num_slots=200,
    max_los_deg_s=0.12,
    survival_prob=0.95,
    num_layers=32,
    num_experts=8,
    top_k=2,
    zipf_alpha=1.35,
    gateway_cmp_ms=11.0,
    expert_cmp_ms=13.4,
    outage_penalty_ms=250.0,
    mc_samples=400,
    seed=2026,
):
    grid, slot_list = build_constellation_snapshots(
        planes=planes,
        sats_per_plane=sats_per_plane,
        phasing=phasing,
        altitude_km=altitude_km,
        inclination_deg=inclination_deg,
        num_slots=num_slots,
        max_los_deg_s=max_los_deg_s,
        survival_prob=survival_prob,
        seed=seed,
    )
    layer_probs, layer_weights = zipf_activation_probs(num_layers, num_experts, top_k, alpha=zipf_alpha)
    results = {}
    for strategy in ("rand_place", "rand_intra", "rand_intra_cg", "spacemoe"):
        plan = plan_full_constellation_spacemoe(
            grid,
            slot_list,
            num_layers,
            num_experts,
            top_k,
            layer_probs,
            strategy=strategy,
            gateway_cmp_ms=gateway_cmp_ms,
            expert_cmp_ms=expert_cmp_ms,
            outage_penalty_ms=outage_penalty_ms,
            placement_seed=42,
        )
        mc = evaluate_monte_carlo_e2e_ms(
            plan,
            gateway_cmp_ms=gateway_cmp_ms,
            expert_cmp_ms=expert_cmp_ms,
            outage_penalty_ms=outage_penalty_ms,
            num_samples=mc_samples,
            sample_seed=seed,
            layer_weights=layer_weights,
        )
        results[strategy] = {
            "surrogate_e2e_s": round(plan["total_surrogate_token_ms"] / 1000.0, 4),
            "mc_e2e_s": mc["mean_e2e_token_s"],
            "mc_e2e_ms": mc["mean_e2e_token_ms"],
            "per_layer_mean_ms": mc["per_layer_mean_ms"],
            "per_layer_std_ms": mc["per_layer_std_ms"],
        }
    speedup_vs_rand = round(results["rand_place"]["mc_e2e_s"] / max(1e-9, results["spacemoe"]["mc_e2e_s"]), 2)
    speedup_vs_cg = round(results["rand_intra_cg"]["mc_e2e_s"] / max(1e-9, results["spacemoe"]["mc_e2e_s"]), 2)
    return {
        "label": label,
        "constellation": f"{planes * sats_per_plane}/{planes}/{phasing}",
        "altitude_km": altitude_km,
        "survival_prob": survival_prob,
        "max_los_deg_s": max_los_deg_s,
        "slots": len(slot_list),
        "strategies": results,
        "speedup_vs_rand_place": speedup_vs_rand,
        "speedup_vs_rand_intra_cg": speedup_vs_cg,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, default=200, help="number of orbital time slots (default 200)")
    parser.add_argument("--samples", type=int, default=400, help="Monte-Carlo token samples (default 400)")
    parser.add_argument("--zipf-alpha", type=float, default=1.35, help="Zipf skewness of expert weights")
    parser.add_argument(
        "--sweep",
        choices=("none", "altitude", "constellation", "weather", "angular_rate", "all"),
        default="none",
        help="optional network parameter sweep matching Paper Fig. 7",
    )
    parser.add_argument("--json-out", type=Path, help="save structured JSON results")
    parser.add_argument("--csv-out", type=Path, help="save flat CSV summary table")
    args = parser.parse_args()

    records = []
    base = run_ablation_point(
        label="paper_default_1056",
        num_slots=args.slots,
        mc_samples=args.samples,
        zipf_alpha=args.zipf_alpha,
    )
    records.append(base)

    sweeps = (
        ("altitude", "constellation", "weather", "angular_rate")
        if args.sweep == "all"
        else (() if args.sweep == "none" else (args.sweep,))
    )
    for kind in sweeps:
        if kind == "altitude":
            for alt in (550.0, 2000.0, 6000.0, 12000.0):
                records.append(run_ablation_point(
                    label=f"altitude_{int(alt)}km",
                    altitude_km=alt,
                    num_slots=min(args.slots, 60),
                    mc_samples=args.samples,
                    zipf_alpha=args.zipf_alpha,
                ))
        elif kind == "constellation":
            # Paper Fig. 7b sizes (all with sats_per_plane=32 >= L=32): 9x32=288, 17x32=544, 33x32=1056, 65x32=2080
            for planes, phasing in ((9, 4), (17, 7), (33, 13), (65, 27)):
                records.append(run_ablation_point(
                    label=f"size_{planes * 32}_{planes}_{phasing}",
                    planes=planes,
                    sats_per_plane=32,
                    phasing=phasing,
                    num_slots=min(args.slots, 60),
                    mc_samples=args.samples,
                    zipf_alpha=args.zipf_alpha,
                ))
        elif kind == "weather":
            for prob in (0.75, 0.85, 0.95, 1.00):
                records.append(run_ablation_point(
                    label=f"weather_{int(round(prob * 100))}pct",
                    survival_prob=prob,
                    num_slots=min(args.slots, 60),
                    mc_samples=args.samples,
                    zipf_alpha=args.zipf_alpha,
                ))
        elif kind == "angular_rate":
            for deg_s in (0.04, 0.08, 0.12, 0.16):
                records.append(run_ablation_point(
                    label=f"los_{deg_s:.2f}deg_s",
                    max_los_deg_s=deg_s,
                    num_slots=min(args.slots, 60),
                    mc_samples=args.samples,
                    zipf_alpha=args.zipf_alpha,
                ))

    for row in records:
        st = row["strategies"]
        print(
            f"[{row['label']:24s}] const={row['constellation']:10s} H={row['altitude_km']:7.1f}km "
            f"Psw={row['survival_prob']:.2f} LoS={row['max_los_deg_s']:.2f}deg/s | "
            f"RandPlace={st['rand_place']['mc_e2e_s']:.3f}s  "
            f"RandIntra={st['rand_intra']['mc_e2e_s']:.3f}s  "
            f"RandIntra-CG={st['rand_intra_cg']['mc_e2e_s']:.3f}s  "
            f"SpaceMoE={st['spacemoe']['mc_e2e_s']:.3f}s (surr={st['spacemoe']['surrogate_e2e_s']:.3f}s) | "
            f"gain={row['speedup_vs_rand_place']:.2f}x vs RandPlace, {row['speedup_vs_rand_intra_cg']:.2f}x vs CG"
        )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    if args.csv_out:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_out.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow([
                "label", "constellation", "altitude_km", "survival_prob", "max_los_deg_s", "slots",
                "rand_place_s", "rand_intra_s", "rand_intra_cg_s", "spacemoe_s", "spacemoe_surrogate_s",
                "speedup_vs_rand_place", "speedup_vs_rand_intra_cg",
            ])
            for row in records:
                st = row["strategies"]
                writer.writerow([
                    row["label"], row["constellation"], row["altitude_km"], row["survival_prob"],
                    row["max_los_deg_s"], row["slots"],
                    st["rand_place"]["mc_e2e_s"], st["rand_intra"]["mc_e2e_s"],
                    st["rand_intra_cg"]["mc_e2e_s"], st["spacemoe"]["mc_e2e_s"],
                    st["spacemoe"]["surrogate_e2e_s"],
                    row["speedup_vs_rand_place"], row["speedup_vs_rand_intra_cg"],
                ])


if __name__ == "__main__":
    main()
