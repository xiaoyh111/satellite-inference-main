"""Offline unit tests for polar cylindrical constellations, PAT LoS angular rate, and space-weather outages."""
import hashlib
import math
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from satlab.simulation.orbits import (
    EARTH_KM,
    MU,
    grid_to_sid,
    make_cylindrical_orbits,
    make_orbits,
    parse_constellation_grid,
    position,
    sid_to_grid,
    state_vector,
)
from satlab.simulation.topology import los_angular_rate, make_edges, space_weather_alive
from satlab.simulation.trace import encode, snapshots


def test_grid_coordinates_and_edges():
    spec = parse_constellation_grid({"planes": 6, "sats_per_plane": 8, "phasing": 2, "seam": True})
    n = spec["planes"] * spec["sats_per_plane"]
    assert n == 48
    for x in range(6):
        for y in range(8):
            sid = grid_to_sid(x, y, 8)
            assert 1 <= sid <= 48
            assert sid_to_grid(sid, 8) == (x, y)

    cfg = {"constellation_grid": spec, "topology": "cylindrical_grid"}
    edges = make_edges(cfg, n)
    # Cylindrical mesh: Nx * Ny intra-orbit ring edges + (Nx - 1) * Ny inter-orbit edges
    assert len(edges) == 6 * 8 + 5 * 8 == 88
    adj = {i: set() for i in range(1, n + 1)}
    for a, b, _ in edges:
        adj[a].add(b)
        adj[b].add(a)
    for x in range(6):
        for y in range(8):
            sid = grid_to_sid(x, y, 8)
            # Boundary planes adjacent to the counter-rotating seam have degree 3; interior planes have degree 4.
            expected_deg = 3 if x in (0, 5) else 4
            assert len(adj[sid]) == expected_deg
            # Ensure no cross-seam edge connects plane 0 and plane 5.
            if x == 0:
                for peer in adj[sid]:
                    px, _ = sid_to_grid(peer, 8)
                    assert px in (0, 1)

    # Torus (seam=False) adds Ny cross-boundary edges so every node has degree 4.
    torus_spec = parse_constellation_grid({"planes": 6, "sats_per_plane": 8, "seam": False})
    torus_edges = make_edges({"constellation_grid": torus_spec, "topology": "cylindrical_grid"}, 48)
    assert len(torus_edges) == 96


def test_state_vector_and_los_angular_rate():
    elem = [550.0, 87.0, 25.0, 40.0]
    dt = 1e-3
    r0, v0 = state_vector(elem, 100.0)
    assert r0 == position(elem, 100.0)
    r_prev = position(elem, 100.0 - dt)
    r_next = position(elem, 100.0 + dt)
    fd_vel = [(b - a) / (2 * dt) for a, b in zip(r_prev, r_next)]
    for analytic, numeric in zip(v0, fd_vel):
        assert abs(analytic - numeric) < 1e-7
    expected_speed = math.sqrt(MU / (EARTH_KM + 550.0))
    actual_speed = math.sqrt(sum(c * c for c in v0))
    assert abs(actual_speed - expected_speed) < 1e-9

    # Paper 33x32 polar Walker constellation (T/P/F = 1056/33/13, H=550 km, inc=87 deg, Fig. 7d deg/s range [0.04, 0.16]):
    paper_grid = {
        "planes": 33,
        "sats_per_plane": 32,
        "phasing": 13,
        "altitude_km": 550.0,
        "inclination_deg": 87.0,
        "raan_span_deg": 360.0,
        "seam": True,
    }
    orbits = make_cylindrical_orbits(paper_grid)
    assert len(orbits) == 1056
    cfg_base = {
        "satellites": 1056,
        "constellation_grid": paper_grid,
        "orbit_elements": make_orbits({"constellation_grid": paper_grid}, 1056),
        "edges": make_edges({"constellation_grid": paper_grid, "topology": "cylindrical_grid"}, 1056),
        "switch_link": [1, 2],
        "link_mbps": 100000.0,
        "acquire_km": 6000.0,
        "switch_acquire_km": 6000.0,
        "hysteresis_km": 0.0,
    }
    # Without PAT or space-weather limits, all 33*32 + 32*32 = 2080 edges are visible at H=550 km.
    snap_ideal = next(snapshots(cfg_base, 0, 1))
    assert len(snap_ideal["links"]) == 33 * 32 + 32 * 32 == 2080

    # With PAT threshold 0.08 deg/s (and 0.12 deg/s, Fig. 7d), polar-region inter-orbit links drop while intra-orbit links survive.
    cfg_pat_12 = {**cfg_base, "max_los_angular_rate_deg_s": 0.12}
    cfg_pat_08 = {**cfg_base, "max_los_angular_rate_deg_s": 0.08}
    snap_pat_12 = next(snapshots(cfg_pat_12, 0, 1))
    snap_pat_08 = next(snapshots(cfg_pat_08, 0, 1))
    assert 1500 < len(snap_pat_08["links"]) < len(snap_pat_12["links"]) < 2080


def test_deterministic_space_weather_and_trace_hash():
    grid = {"planes": 6, "sats_per_plane": 8, "phasing": 1, "altitude_km": 550.0, "inclination_deg": 87.0, "seam": True}
    cfg = {
        "satellites": 48,
        "constellation_grid": grid,
        "orbit_elements": make_orbits({"constellation_grid": grid}, 48),
        "edges": make_edges({"constellation_grid": grid, "topology": "cylindrical_grid"}, 48),
        "switch_link": [1, 2],
        "link_mbps": 1000.0,
        "acquire_km": 6000.0,
        "switch_acquire_km": 6000.0,
        "hysteresis_km": 50.0,
        "max_los_angular_rate_rad_s": 0.12,
        "space_weather_survival_prob": 0.90,
        "space_weather_seed": 2026,
    }
    digest_a = hashlib.sha256("".join(encode(r) for r in snapshots(cfg, 300, 15)).encode()).hexdigest()
    digest_b = hashlib.sha256("".join(encode(r) for r in snapshots(cfg, 300, 15)).encode()).hexdigest()
    assert digest_a == digest_b

    cfg_diff_seed = {**cfg, "space_weather_seed": 2027}
    digest_c = hashlib.sha256("".join(encode(r) for r in snapshots(cfg_diff_seed, 300, 15)).encode()).hexdigest()
    assert digest_c != digest_a

    # Empirical survival rate over 5000 draws should stay close to 0.95.
    draws = [space_weather_alive(42, t, 1, 2, 0.95) for t in range(5000)]
    rate = sum(draws) / len(draws)
    assert 0.935 < rate < 0.965


if __name__ == "__main__":
    test_grid_coordinates_and_edges()
    test_state_vector_and_los_angular_rate()
    test_deterministic_space_weather_and_trace_hash()
    print("OK: cylindrical constellation topology, PAT angular rate, and space-weather tests passed")
