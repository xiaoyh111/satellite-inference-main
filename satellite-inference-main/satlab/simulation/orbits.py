import math
from datetime import datetime, timedelta
from pathlib import Path
from satlab.resources.nodes import integer, number


def grid_to_sid(x, y, ny):
    return x * ny + y + 1


def sid_to_grid(sid, ny):
    return divmod(sid - 1, ny)


def parse_constellation_grid(raw):
    if not isinstance(raw, dict):
        raise ValueError("constellation_grid must be a mapping")
    allowed = {
        "planes", "sats_per_plane", "phasing", "altitude_km",
        "inclination_deg", "raan_span_deg", "raan_offset_deg",
        "phase_offset_deg", "seam",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown constellation_grid fields: {sorted(unknown)}")
    planes = integer(raw.get("planes"), "constellation_grid.planes", 1)
    sats_per_plane = integer(raw.get("sats_per_plane"), "constellation_grid.sats_per_plane", 2)
    seam = raw.get("seam", True)
    if type(seam) is not bool:
        raise ValueError("constellation_grid.seam must be a boolean")
    phasing = float(number(raw.get("phasing", 0), "constellation_grid.phasing", 0.0))
    altitude_km = float(number(raw.get("altitude_km", 550.0), "constellation_grid.altitude_km", 1e-6))
    inclination_deg = float(number(raw.get("inclination_deg", 87.0), "constellation_grid.inclination_deg", 0.0))
    if inclination_deg > 180.0:
        raise ValueError("constellation_grid.inclination_deg must be <= 180")
    default_span = 180.0 if seam else 360.0
    raan_span_deg = float(number(raw.get("raan_span_deg", default_span), "constellation_grid.raan_span_deg", 1e-6))
    if raan_span_deg > 360.0:
        raise ValueError("constellation_grid.raan_span_deg must be <= 360")
    raan_offset = raw.get("raan_offset_deg", 0.0)
    phase_offset = raw.get("phase_offset_deg", 0.0)
    if type(raan_offset) not in (int, float) or not math.isfinite(raan_offset):
        raise ValueError("Invalid constellation_grid.raan_offset_deg")
    if type(phase_offset) not in (int, float) or not math.isfinite(phase_offset):
        raise ValueError("Invalid constellation_grid.phase_offset_deg")
    return {
        "planes": planes,
        "sats_per_plane": sats_per_plane,
        "phasing": phasing,
        "altitude_km": altitude_km,
        "inclination_deg": inclination_deg,
        "raan_span_deg": raan_span_deg,
        "raan_offset_deg": float(raan_offset),
        "phase_offset_deg": float(phase_offset),
        "seam": seam,
    }


def make_cylindrical_orbits(grid):
    spec = parse_constellation_grid(grid)
    nx, ny = spec["planes"], spec["sats_per_plane"]
    total = nx * ny
    elements = []
    for x in range(nx):
        raan = (spec["raan_offset_deg"] + spec["raan_span_deg"] * x / nx) % 360.0
        for y in range(ny):
            phase = (
                spec["phase_offset_deg"]
                + 360.0 * y / ny
                + 360.0 * spec["phasing"] * x / total
            ) % 360.0
            elements.append([spec["altitude_km"], spec["inclination_deg"], raan, phase])
    return elements


def make_orbits(cfg, n):
    grid = cfg.get("constellation_grid")
    elements = cfg.get("orbit_elements","auto")
    if grid is not None:
        if elements != "auto":
            raise ValueError("Choose orbit_elements or constellation_grid")
        elements = make_cylindrical_orbits(grid)
    elif elements == "auto":
        first = (n+1)//2
        elements = [[550,53,0,5*i] for i in range(first)]
        elements += [[550,53,12,5*i] for i in reversed(range(n-first))]
    if len(elements) != n:
        raise ValueError("Provide one circular orbit per satellite or use auto")
    for orbit in elements:
        if len(orbit)!=4 or not all(type(v) in (int,float) and math.isfinite(v) for v in orbit) or orbit[0]<=0:
            raise ValueError("Each orbit needs [positive altitude, inclination, RAAN, phase]")
    return elements
EARTH_KM, MU, C_KM_S = 6371.0, 398600.4418, 299792.458
def position(elements,t):
    alt,inc,raan,phase = elements
    inc,raan,phase = map(math.radians,(inc,raan,phase))
    r = EARTH_KM+alt
    u = phase + t*math.sqrt(MU/r**3)
    x,y = r*math.cos(u),r*math.sin(u)
    return (x*math.cos(raan)-y*math.cos(inc)*math.sin(raan),
            x*math.sin(raan)+y*math.cos(inc)*math.cos(raan),y*math.sin(inc))


def state_vector(elements, t):
    alt, inc, raan, phase = elements
    inc, raan, phase = map(math.radians, (inc, raan, phase))
    r = EARTH_KM + alt
    omega = math.sqrt(MU / r**3)
    u = phase + t * omega
    cos_u, sin_u = math.cos(u), math.sin(u)
    cos_i, sin_i = math.cos(inc), math.sin(inc)
    cos_o, sin_o = math.cos(raan), math.sin(raan)
    x, y = r * cos_u, r * sin_u
    vx, vy = -r * omega * sin_u, r * omega * cos_u
    pos = (
        x * cos_o - y * cos_i * sin_o,
        x * sin_o + y * cos_i * cos_o,
        y * sin_i,
    )
    vel = (
        vx * cos_o - vy * cos_i * sin_o,
        vx * sin_o + vy * cos_i * cos_o,
        vy * sin_i,
    )
    return pos, vel

def tle_positions(source, count, times):
    from sgp4.api import Satrec, jday, SGP4_ERRORS

    lines = [line.strip() for line in Path(source["path"]).read_text().splitlines() if line.strip()]
    satellites = []
    i = 0
    while i < len(lines):
        if not lines[i].startswith("1 "):
            i += 1  # optional satellite name
        if i+1 >= len(lines) or not lines[i].startswith("1 ") or not lines[i+1].startswith("2 "):
            raise ValueError("Expected TLE line 1 and line 2 in satellite ID order")
        satellites.append(Satrec.twoline2rv(lines[i], lines[i+1]))
        i += 2
    if len(satellites) != count:
        raise ValueError("TLE count differs from satellite_count")
    epoch = datetime.fromisoformat(source["epoch_utc"].replace("Z", "+00:00"))
    for t in times:
        date = epoch + timedelta(seconds=t)
        jd, frac = jday(date.year, date.month, date.day, date.hour, date.minute,
                        date.second + date.microsecond / 1e6)
        coords = []
        for satellite in satellites:
            error, xyz, _ = satellite.sgp4(jd, frac)
            if error:
                raise ValueError(f"TLE propagation at {date}: {SGP4_ERRORS[error]}")
            coords.append(xyz)
        yield t, coords


def tle_states(source, count, times):
    from sgp4.api import Satrec, jday, SGP4_ERRORS

    lines = [line.strip() for line in Path(source["path"]).read_text().splitlines() if line.strip()]
    satellites = []
    i = 0
    while i < len(lines):
        if not lines[i].startswith("1 "):
            i += 1
        if i+1 >= len(lines) or not lines[i].startswith("1 ") or not lines[i+1].startswith("2 "):
            raise ValueError("Expected TLE line 1 and line 2 in satellite ID order")
        satellites.append(Satrec.twoline2rv(lines[i], lines[i+1]))
        i += 2
    if len(satellites) != count:
        raise ValueError("TLE count differs from satellite_count")
    epoch = datetime.fromisoformat(source["epoch_utc"].replace("Z", "+00:00"))
    for t in times:
        date = epoch + timedelta(seconds=t)
        jd, frac = jday(date.year, date.month, date.day, date.hour, date.minute,
                        date.second + date.microsecond / 1e6)
        coords, vels = [], []
        for satellite in satellites:
            error, xyz, vxyz = satellite.sgp4(jd, frac)
            if error:
                raise ValueError(f"TLE propagation at {date}: {SGP4_ERRORS[error]}")
            coords.append(xyz)
            vels.append(vxyz)
        yield t, coords, vels
