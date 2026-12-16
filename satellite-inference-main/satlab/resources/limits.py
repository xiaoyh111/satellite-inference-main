"""Parse and validate per-satellite CPU, memory, and network link resource limits."""
import math
import os
import re
import sys
from pathlib import Path
from satlab.resources.nodes import integer, number

CPU_PERIOD_US = 5000
MIN_NANO_CPU = 200_000_000
MIN_MEMORY_BYTES = 64 * 1024 * 1024
MIN_LINK_MBPS = 0.5
MAX_LINK_MBPS = 10000.0
MAX_DELAY_MS = 4_000_000.0
RESOURCE_POLICIES = ("allow", "warn", "forbid")

_NUMBER_RE = re.compile(r"^([1-9][0-9]*)([KMGTkmgt]?)$")
_DEC_SCALE = {"": 1, "k": 10**3, "m": 10**6, "g": 10**9, "t": 10**12}
_BIN_SCALE = {"": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}
_NODE_FIELDS = {"nano_cpu", "memory_byte", "cpuset", "cpu_threads", "link_mbps", "extra_delay_ms"}
_ROLE_NAMES = {"pipeline", "gateway", "gateway_join", "join", "expert", "relay"}
_LINK_FIELDS = {"link_mbps", "extra_delay_ms", "delay_ms"}


def _parse_scaled(text, scales, name):
    if not isinstance(text, str):
        raise ValueError(f"{name} must be a non-empty string")
    match = _NUMBER_RE.match(text)
    if not match:
        raise ValueError(f"Invalid {name} {text!r}; expected [1-9][0-9]*[KMGTkmgt]?")
    return int(match.group(1)) * scales[match.group(2).lower()]


def parse_dec_number(text, name="nano_cpu"):
    """Parse an OpenSN decimal resource string (e.g. '1G' -> 1_000_000_000)."""
    return _parse_scaled(text, _DEC_SCALE, name)


def parse_bin_number(text, name="memory_byte"):
    """Parse an OpenSN binary resource string (e.g. '4G' -> 4 * 2**30)."""
    return _parse_scaled(text, _BIN_SCALE, name)


def cpu_quota_for(nano_cpu):
    """Match OpenSN's CreateContainer CPUQuota formula for CPUPeriodUs=5000."""
    return max(1001, nano_cpu * CPU_PERIOD_US // 1_000_000_000 + 1)


def parse_cpuset_ids(text):
    """Parse a Linux cpuset string like '0-1,4' into sorted unique core IDs."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Invalid cpuset expression {text!r}")
    ids = []
    seen = set()
    for part in text.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"Empty segment in cpuset expression {text!r}")
        if "-" in token:
            pieces = token.split("-")
            if len(pieces) != 2 or not pieces[0].isdigit() or not pieces[1].isdigit():
                raise ValueError(f"Invalid range {token!r} in cpuset {text!r}")
            start, end = int(pieces[0]), int(pieces[1])
            if start < 0 or end < start:
                raise ValueError(f"Invalid range {token!r} in cpuset {text!r}")
            cores = range(start, end + 1)
        else:
            if not token.isdigit():
                raise ValueError(f"Invalid core ID {token!r} in cpuset {text!r}")
            cores = (int(token),)
        for core in cores:
            if core in seen:
                raise ValueError(f"Duplicate core {core} in cpuset {text!r}")
            seen.add(core)
            ids.append(core)
    return sorted(ids)


def parse_cpuset(value):
    """Validate and normalize a satellite cpuset setting ('auto', 'unpinned', or Linux list)."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"cpuset must be 'auto', 'unpinned', or a core list, got {value!r}")
    text = value.strip()
    if text in ("auto", "unpinned"):
        return text
    parse_cpuset_ids(text)
    return text


def _canonical_node_id(raw, n):
    if type(raw) is int:
        sid = raw
    elif isinstance(raw, str) and raw.isdigit():
        sid = int(raw)
    else:
        raise ValueError(f"Invalid satellite ID {raw!r} in node_limits")
    if not 1 <= sid <= n:
        raise ValueError(f"node_limits satellite ID {sid} out of range 1..{n}")
    return str(sid)


def resolve_satellite_limits(cfg, n, roles=None):
    """Resolve per-satellite CPU, memory, thread, and default network limits."""
    defaults = cfg["container_limits"]
    default_nano_str = defaults["nano_cpu"]
    default_mem_str = defaults["memory_byte"]
    default_nano = parse_dec_number(default_nano_str, "container_limits.nano_cpu")
    default_mem = parse_bin_number(default_mem_str, "container_limits.memory_byte")
    if default_nano < MIN_NANO_CPU:
        raise ValueError(f"container_limits.nano_cpu must be >= {MIN_NANO_CPU}")
    if default_mem < MIN_MEMORY_BYTES:
        raise ValueError(f"container_limits.memory_byte must be >= {MIN_MEMORY_BYTES}")

    relay_cfg = cfg.get("relay_limits", {"nano_cpu": "200M", "memory_byte": "128M", "cpuset": "unpinned"})
    if not isinstance(relay_cfg, dict) or (set(relay_cfg) - {"nano_cpu", "memory_byte", "cpuset"}):
        raise ValueError("relay_limits accepts nano_cpu, memory_byte, and cpuset")
    relay_nano_str = relay_cfg.get("nano_cpu", "200M")
    relay_mem_str = relay_cfg.get("memory_byte", "128M")
    relay_cpuset_str = parse_cpuset(relay_cfg.get("cpuset", "unpinned"))
    if parse_dec_number(relay_nano_str, "relay_limits.nano_cpu") < MIN_NANO_CPU:
        raise ValueError(f"relay_limits.nano_cpu must be >= {MIN_NANO_CPU}")
    if parse_bin_number(relay_mem_str, "relay_limits.memory_byte") < MIN_MEMORY_BYTES:
        raise ValueError(f"relay_limits.memory_byte must be >= {MIN_MEMORY_BYTES}")

    use_proxy_defaults = (cfg.get("execution_mode") == "shared_gpu_proxy")
    proxy_cfg = cfg.get("proxy_limits", {"nano_cpu": "200M", "memory_byte": "128M", "cpuset": "unpinned"})
    if not isinstance(proxy_cfg, dict) or (set(proxy_cfg) - {"nano_cpu", "memory_byte", "cpuset"}):
        raise ValueError("proxy_limits accepts nano_cpu, memory_byte, and cpuset")
    proxy_nano_str = proxy_cfg.get("nano_cpu", "200M")
    proxy_mem_str = proxy_cfg.get("memory_byte", "128M")
    proxy_cpuset_str = parse_cpuset(proxy_cfg.get("cpuset", "unpinned"))
    if parse_dec_number(proxy_nano_str, "proxy_limits.nano_cpu") < MIN_NANO_CPU:
        raise ValueError(f"proxy_limits.nano_cpu must be >= {MIN_NANO_CPU}")
    if parse_bin_number(proxy_mem_str, "proxy_limits.memory_byte") < MIN_MEMORY_BYTES:
        raise ValueError(f"proxy_limits.memory_byte must be >= {MIN_MEMORY_BYTES}")

    default_mbps = float(number(cfg["link_mbps"], "link_mbps", MIN_LINK_MBPS))
    if default_mbps > MAX_LINK_MBPS:
        raise ValueError(f"link_mbps must be <= {MAX_LINK_MBPS}")

    raw_roles = cfg.get("role_limits")
    role_overrides = {}
    if raw_roles is not None:
        if not isinstance(raw_roles, dict):
            raise ValueError("role_limits must be a mapping keyed by satellite role")
        for role_name, spec in raw_roles.items():
            if role_name not in _ROLE_NAMES:
                raise ValueError(f"Unknown role {role_name!r} in role_limits; expected one of {sorted(_ROLE_NAMES)}")
            if not isinstance(spec, dict):
                raise ValueError(f"role_limits[{role_name}] must be a mapping")
            unknown = set(spec) - _NODE_FIELDS
            if unknown:
                raise ValueError(f"Unknown role_limits fields for {role_name}: {sorted(unknown)}")
            role_overrides[role_name] = spec

    raw_nodes = cfg.get("node_limits")
    overrides = {}
    if raw_nodes is not None:
        if not isinstance(raw_nodes, dict):
            raise ValueError("node_limits must be a mapping keyed by satellite ID")
        for raw_key, spec in raw_nodes.items():
            sid = _canonical_node_id(raw_key, n)
            if sid in overrides:
                raise ValueError(f"Duplicate satellite ID S{sid} in node_limits")
            if not isinstance(spec, dict):
                raise ValueError(f"node_limits[{sid}] must be a mapping")
            unknown = set(spec) - _NODE_FIELDS
            if unknown:
                raise ValueError(f"Unknown node_limits fields for S{sid}: {sorted(unknown)}")
            overrides[sid] = spec

    resolved = {}
    for sid_int in range(1, n + 1):
        sid = str(sid_int)
        role = roles.get(sid, "pipeline") if isinstance(roles, dict) else "pipeline"
        is_relay = role == "relay"
        role_spec = role_overrides.get(role, {})
        spec = dict(role_spec)
        spec.update(overrides.get(sid, {}))
        base_nano = relay_nano_str if is_relay else (proxy_nano_str if use_proxy_defaults else default_nano_str)
        base_mem = relay_mem_str if is_relay else (proxy_mem_str if use_proxy_defaults else default_mem_str)
        base_cpuset = relay_cpuset_str if is_relay else (proxy_cpuset_str if use_proxy_defaults else "auto")
        nano_str = spec.get("nano_cpu", base_nano)
        nano_int = parse_dec_number(nano_str, f"node_limits[{sid}].nano_cpu")
        if nano_int < MIN_NANO_CPU:
            raise ValueError(f"node_limits[{sid}].nano_cpu must be >= {MIN_NANO_CPU}")
        mem_str = spec.get("memory_byte", base_mem)
        mem_int = parse_bin_number(mem_str, f"node_limits[{sid}].memory_byte")
        if mem_int < MIN_MEMORY_BYTES:
            raise ValueError(f"node_limits[{sid}].memory_byte must be >= {MIN_MEMORY_BYTES}")
        cpuset = parse_cpuset(spec.get("cpuset", base_cpuset))
        if "cpu_threads" in spec:
            threads = integer(spec["cpu_threads"], f"node_limits[{sid}].cpu_threads", 1)
        else:
            threads = max(1, nano_int // 1_000_000_000)
        mbps = float(number(spec.get("link_mbps", default_mbps), f"node_limits[{sid}].link_mbps", MIN_LINK_MBPS))
        if mbps > MAX_LINK_MBPS:
            raise ValueError(f"node_limits[{sid}].link_mbps must be <= {MAX_LINK_MBPS}")
        extra_delay = float(number(spec.get("extra_delay_ms", 0.0), f"node_limits[{sid}].extra_delay_ms", 0.0))
        if extra_delay >= MAX_DELAY_MS:
            raise ValueError(f"node_limits[{sid}].extra_delay_ms must be < {MAX_DELAY_MS}")
        resolved[sid] = {
            "nano_cpu": nano_str,
            "nano_cpu_int": nano_int,
            "cpu_period_us": CPU_PERIOD_US,
            "cpu_quota_us": cpu_quota_for(nano_int),
            "memory_byte": mem_str,
            "memory_byte_int": mem_int,
            "cpuset": cpuset,
            "cpu_threads": threads,
            "link_mbps": mbps,
            "extra_delay_ms": extra_delay,
        }
    return resolved


def _parse_edge_key(raw_key):
    if not isinstance(raw_key, str) or "-" not in raw_key:
        raise ValueError(f"Invalid link_limits key {raw_key!r}; expected 'A-B'")
    parts = raw_key.split("-")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"Invalid link_limits key {raw_key!r}; expected 'A-B'")
    a, b = int(parts[0]), int(parts[1])
    if a == b or a < 1 or b < 1:
        raise ValueError(f"Invalid link_limits endpoints in {raw_key!r}")
    return (a, b) if a < b else (b, a)


def resolve_link_limits(cfg, edges, satellite_limits):
    """Resolve per-edge bandwidth and latency specs from link_limits and node defaults."""
    edge_map = {(a, b): delay_us for a, b, delay_us in edges}
    raw_links = cfg.get("link_limits")
    overrides = {}
    if raw_links is not None:
        if not isinstance(raw_links, dict):
            raise ValueError("link_limits must be a mapping keyed by 'A-B'")
        for raw_key, spec in raw_links.items():
            pair = _parse_edge_key(raw_key)
            if pair not in edge_map:
                raise ValueError(f"link_limits edge {pair[0]}-{pair[1]} is not in configured edges")
            if pair in overrides:
                raise ValueError(f"Duplicate edge {pair[0]}-{pair[1]} in link_limits")
            if not isinstance(spec, dict):
                raise ValueError(f"link_limits[{raw_key}] must be a mapping")
            unknown = set(spec) - _LINK_FIELDS
            if unknown:
                raise ValueError(f"Unknown link_limits fields for {raw_key}: {sorted(unknown)}")
            if "delay_ms" in spec and "extra_delay_ms" in spec:
                raise ValueError(f"link_limits[{raw_key}] cannot set both delay_ms and extra_delay_ms")
            overrides[pair] = spec

    resolved = {}
    for a, b, base_init_delay_us in edges:
        pair = (a, b)
        spec = overrides.get(pair, {})
        na = satellite_limits[str(a)]
        nb = satellite_limits[str(b)]
        default_mbps = min(na["link_mbps"], nb["link_mbps"])
        mbps = float(number(spec.get("link_mbps", default_mbps), f"link_limits[{a}-{b}].link_mbps", MIN_LINK_MBPS))
        if mbps > MAX_LINK_MBPS:
            raise ValueError(f"link_limits[{a}-{b}].link_mbps must be <= {MAX_LINK_MBPS}")
        if "delay_ms" in spec:
            delay_mode = "fixed"
            delay_ms = float(number(spec["delay_ms"], f"link_limits[{a}-{b}].delay_ms", 0.0))
            if delay_ms >= MAX_DELAY_MS:
                raise ValueError(f"link_limits[{a}-{b}].delay_ms must be < {MAX_DELAY_MS}")
            extra_delay_ms = 0.0
            init_delay_us = round(delay_ms * 1000)
        else:
            delay_mode = "orbital"
            delay_ms = None
            default_extra = na["extra_delay_ms"] + nb["extra_delay_ms"]
            extra_delay_ms = float(number(spec.get("extra_delay_ms", default_extra),
                                          f"link_limits[{a}-{b}].extra_delay_ms", 0.0))
            if extra_delay_ms >= MAX_DELAY_MS:
                raise ValueError(f"link_limits[{a}-{b}].extra_delay_ms must be < {MAX_DELAY_MS}")
            init_delay_us = base_init_delay_us + round(extra_delay_ms * 1000)
        resolved[f"{a}-{b}"] = {
            "nodes": [a, b],
            "link_mbps": mbps,
            "delay_mode": delay_mode,
            "extra_delay_ms": extra_delay_ms,
            "delay_ms": delay_ms,
            "init_delay_us": init_delay_us,
        }
    return resolved


def allocate_cpusets(satellite_limits, host_cpus):
    """Assign concrete Linux cpuset strings for S1..SN on a host with host_cpus cores."""
    host_cpus = integer(host_cpus, "host_cpus", 1)
    allocated = {}
    cursor = 0
    for sid_int in sorted(int(k) for k in satellite_limits):
        sid = str(sid_int)
        entry = satellite_limits[sid]
        setting = entry["cpuset"]
        sat_name = f"S{sid}"
        if setting == "unpinned":
            allocated[sat_name] = ("", True)
        elif setting == "auto":
            need = min(host_cpus, max(1, math.ceil(entry["nano_cpu_int"] / 1_000_000_000)))
            cores = [(cursor + offset) % host_cpus for offset in range(need)]
            cursor = (cursor + need) % host_cpus
            allocated[sat_name] = (",".join(str(c) for c in cores), True)
        else:
            ids = parse_cpuset_ids(setting)
            if any(core >= host_cpus for core in ids):
                raise ValueError(f"{sat_name} cpuset {setting!r} exceeds host CPU range 0..{host_cpus - 1}")
            allocated[sat_name] = (setting, True)
    return allocated


def host_memory_bytes():
    """Return total host RAM in bytes from /proc/meminfo, or None on non-Linux hosts."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    for line in meminfo.read_text().splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
    return None


def check_host_capacity(satellite_limits, policy="warn", host_cpus=None, host_mem_bytes=None):
    """Validate per-satellite bounds and enforce resource_policy on aggregate oversubscription."""
    if policy not in RESOURCE_POLICIES:
        raise ValueError(f"Unknown resource_policy {policy!r}")
    if host_cpus is None:
        host_cpus = os.cpu_count() or 1
    if host_mem_bytes is None:
        host_mem_bytes = host_memory_bytes()

    total_nano = 0
    total_mem = 0
    for sid_int in sorted(int(k) for k in satellite_limits):
        sid = str(sid_int)
        entry = satellite_limits[sid]
        nano = entry["nano_cpu_int"]
        mem = entry["memory_byte_int"]
        total_nano += nano
        total_mem += mem
        if nano > host_cpus * 1_000_000_000:
            raise ValueError(f"S{sid} nano_cpu ({nano / 1e9:.2f} cores) exceeds host {host_cpus} CPUs")
        if host_mem_bytes is not None and mem > host_mem_bytes:
            raise ValueError(
                f"S{sid} memory_byte ({mem / (1 << 30):.2f} GiB) exceeds host "
                f"{host_mem_bytes / (1 << 30):.2f} GiB"
            )
        if entry["cpuset"] not in ("auto", "unpinned"):
            ids = parse_cpuset_ids(entry["cpuset"])
            if any(core >= host_cpus for core in ids):
                raise ValueError(f"S{sid} cpuset {entry['cpuset']!r} exceeds host CPU range 0..{host_cpus - 1}")

    total_cores = total_nano / 1_000_000_000
    cpu_over = total_cores > host_cpus
    mem_over = host_mem_bytes is not None and total_mem > host_mem_bytes
    if cpu_over or mem_over:
        reasons = []
        if cpu_over:
            reasons.append(f"CPU {total_cores:.2f} > {host_cpus} host cores")
        if mem_over:
            reasons.append(
                f"memory {total_mem / (1 << 30):.2f} GiB > {host_mem_bytes / (1 << 30):.2f} GiB"
            )
        message = "Aggregate satellite limits exceed host capacity: " + "; ".join(reasons)
        if policy == "forbid":
            raise ValueError(message)
        if policy == "warn":
            print(f"WARNING: {message}", file=sys.stderr)

    return {
        "host_cpus": host_cpus,
        "host_mem_bytes": host_mem_bytes,
        "total_cpu_cores": total_cores,
        "total_memory_bytes": total_mem,
        "cpu_oversubscribed": cpu_over,
        "memory_oversubscribed": mem_over,
    }
