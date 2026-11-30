import math
from datetime import datetime, timedelta
from pathlib import Path

def make_orbits(cfg, n):
    elements = cfg.get("orbit_elements","auto")
    if elements == "auto":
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
