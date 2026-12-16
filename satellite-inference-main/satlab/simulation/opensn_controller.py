"""Manage the pinned OpenSN instance and virtual links on one host."""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen
from satlab.config import ROOT
from satlab.observability.events import append_event
from .routing_policy import install_routes


def run(*args, check=True):
    cmd = subprocess.run(list(map(str,args)),capture_output=True,text=True)
    if check and cmd.returncode:
        raise RuntimeError(f"{args}: {cmd.stderr.strip()} {cmd.stdout.strip()}")
    return cmd.stdout.strip() if not cmd.returncode else None

def api(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request("http://127.0.0.1:18080/api/"+path,data=data,headers={"Content-Type":"application/json"}),timeout=20) as stream:
        res = json.load(stream)
    if res["code"] != 0:
        raise RuntimeError(res)
    return res.get("data")

def wait(func, what, timeout=180, interval=.25):
    end = time.monotonic()+timeout
    while time.monotonic()<end:
        if func(): return
        time.sleep(interval)
    raise TimeoutError(what)

def bus(n): return f"10.251.{n // 256}.{n % 256}"

def bridge_filter(dev, remove=False):
    # Bridge netfilter is distribution dependent; allow forwarding only within this vlink.
    if run("iptables","-w","-S","DOCKER-USER",check=False) is None: return
    for a,b in [(0,1),(1,0)]:
        spec = ["DOCKER-USER","-m","physdev","--physdev-is-bridged","--physdev-in",f"{dev}-{a}","--physdev-out",f"{dev}-{b}","-j","ACCEPT"]
        exists = run("iptables","-w","-C",*spec,check=False) is not None
        if remove and exists: run("iptables","-w","-D",*spec)
        if not remove and not exists: run("iptables","-w","-I",*spec)

def sdk_class():
    sdk_root = ROOT / "third_party/opensn/TopoConfigurators"
    if str(sdk_root) not in sys.path:
        sys.path.insert(0, str(sdk_root))
    from opensn.operator.emulator_operator import EmulatorOperator
    return EmulatorOperator


def matches_shape(output, delay_us, rate_mbps):
    # tc formats time and rates for human display, using SI prefixes.
    delay = re.search(r"\bdelay ([\d.]+)(us|ms|s)\b", output)
    rate = re.search(r"\brate ([\d.]+)([KMG]?)bit\b", output, re.I)
    if "qdisc netem" not in output or "qdisc tbf" not in output or not delay or not rate:
        return False
    latency = float(delay[1]) * {"us": 1, "ms": 1000, "s": 1e6}[delay[2]]
    speed = float(rate[1]) * {"": 1, "K": 1e3, "M": 1e6, "G": 1e9}[rate[2].upper()]
    return abs(latency - delay_us) <= max(3, delay_us*.005) and abs(speed-rate_mbps*1e6) <= max(8, speed*.005)


def parse_all_qdiscs(output):
    """Group full `tc qdisc show` output by interface name for O(1) batch kernel verification."""
    grouped = {}
    for line in output.splitlines():
        m = re.search(r"\bdev (\S+)", line)
        if m:
            grouped.setdefault(m.group(1), []).append(line)
    return {dev: "\n".join(lines) for dev, lines in grouped.items()}


class OpenSNController:
    def __init__(self, cfg, state):
        self.cfg = cfg
        self.state = state
        self.nodes = list(range(1, cfg["satellites"]+1))
        self.edges = {(a,b): us for a,b,us in cfg["edges"]}
        self.link_specs = cfg.get("resolved_links", {})
        self.edge_index = {edge: i for i,edge in enumerate(sorted(self.edges))}
        self.operator = None
        self._cached_inventory = None
        self._cached_pids = None

    def edge_defaults(self, edge):
        spec = self.link_specs.get(f"{edge[0]}-{edge[1]}")
        if spec is not None:
            return spec["init_delay_us"], spec["link_mbps"]
        return self.edges[edge], self.cfg["link_mbps"]

    def close(self):
        if self.operator is not None:
            self.operator.close()
            self.operator = None

    def set_edge(self, row, old, new, force=False):
        if old == new and not force:
            return
        if self.operator is None:
            self.operator = sdk_class()("127.0.0.1", 18080)
        dev = row["link_id"]
        # A disconnect preserves the last shape. The SDK replaces the complete map.
        delay, rate = new or old or (0, self.cfg['link_mbps'])
        bandwidth = round(rate*1e6/8)  # pinned netlink Tbf.Rate is bytes/second
        if not 1 <= bandwidth <= 2**32-1 or not 0 <= delay < 2**32-1:
            raise ValueError("Link parameters exceed the data plane's integer range")
        params = dict(connect=int(new is not None), delay=delay, bandwidth=bandwidth, loss=0)
        submitted = time.monotonic_ns()
        self.operator.put_link_parameter(row["node_index"], dev, params)
        observed = {}
        def effective():
            observed["up"] = "UP" in json.loads(run("ip","-j","link","show",dev))[0]["flags"]
            if observed["up"] != bool(new):
                return False
            if new is None:
                return True
            observed["qdiscs"] = [run("tc","qdisc","show","dev", dev+s) for s in ("-0","-1")]
            return all(matches_shape(output, delay, rate) for output in observed["qdiscs"])
        try:
            wait(effective, f"OpenSN data plane did not apply {params} to {dev}", timeout=10, interval=.01)
        finally:
            append_event(self.state/"network-events.jsonl", dict(event="link_parameters", link=dev,
                parameters=params, submitted_ns=submitted, observed_ns=time.monotonic_ns(),
                effective=sys.exc_info()[0] is None, kernel=observed))

    def set_edges_batch(self, items, force=False):
        """Concurrently submit changed link parameters via OpenSN async SDK and verify all kernels in batch."""
        pending = []
        for row, old, new in items:
            if old == new and not force:
                continue
            dev = row["link_id"]
            delay, rate = new or old or (0, self.cfg["link_mbps"])
            bandwidth = round(rate * 1e6 / 8)
            if not 1 <= bandwidth <= 2**32 - 1 or not 0 <= delay < 2**32 - 1:
                raise ValueError("Link parameters exceed the data plane's integer range")
            params = dict(connect=int(new is not None), delay=delay, bandwidth=bandwidth, loss=0)
            pending.append({
                "row": row, "dev": dev, "new": new, "delay": delay, "rate": rate,
                "params": params, "submitted_ns": None, "observed_ns": None, "kernel": {},
            })
        if not pending:
            return
        if self.operator is None:
            self.operator = sdk_class()("127.0.0.1", 18080)
        submitted_ns = time.monotonic_ns()
        futures = []
        for item in pending:
            item["submitted_ns"] = submitted_ns
            futures.append((item, self.operator.put_link_parameter_async(
                item["row"]["node_index"], item["dev"], item["params"]
            )))
        for _, fut in futures:
            fut.result()

        remaining = list(pending)
        deadline = time.monotonic() + 15.0
        while remaining:
            link_rows = json.loads(run("ip", "-j", "link", "show"))
            up_map = {entry["ifname"]: ("UP" in entry.get("flags", [])) for entry in link_rows}
            need_qdisc = any(item["new"] is not None for item in remaining)
            qdisc_map = parse_all_qdiscs(run("tc", "qdisc", "show")) if need_qdisc else {}
            still_waiting = []
            stamp = time.monotonic_ns()
            for item in remaining:
                dev = item["dev"]
                is_up = up_map.get(dev, False)
                obs = {"up": is_up}
                ok = (is_up == bool(item["new"]))
                if ok and item["new"] is not None:
                    q0 = qdisc_map.get(dev + "-0", "")
                    q1 = qdisc_map.get(dev + "-1", "")
                    obs["qdiscs"] = [q0, q1]
                    ok = matches_shape(q0, item["delay"], item["rate"]) and matches_shape(q1, item["delay"], item["rate"])
                item["kernel"] = obs
                if ok:
                    item["observed_ns"] = stamp
                else:
                    still_waiting.append(item)
            remaining = still_waiting
            if not remaining:
                break
            if time.monotonic() >= deadline:
                for item in pending:
                    append_event(self.state / "network-events.jsonl", dict(
                        event="link_parameters", link=item["dev"], parameters=item["params"],
                        submitted_ns=item["submitted_ns"], observed_ns=item["observed_ns"] or time.monotonic_ns(),
                        effective=item["observed_ns"] is not None, kernel=item["kernel"],
                    ))
                failed = [f"{it['dev']}({it['params']})" for it in remaining[:6]]
                raise TimeoutError(f"OpenSN data plane batch update timed out on {len(remaining)} link(s): {failed}")
            time.sleep(0.01)

        with (self.state / "network-events.jsonl").open("a", encoding="utf-8") as stream:
            for item in pending:
                stream.write(json.dumps(dict(
                    event="link_parameters", link=item["dev"], parameters=item["params"],
                    submitted_ns=item["submitted_ns"], observed_ns=item["observed_ns"],
                    effective=True, kernel=item["kernel"],
                )) + "\n")

    def _container_pids(self, names):
        if self._cached_pids is not None and set(self._cached_pids) == set(names):
            return self._cached_pids
        by_cname = {cname: sid for sid, cname in names.items()}
        out = run("docker", "inspect", "-f", "{{.Name}} {{.State.Pid}}", *names.values())
        pids = {}
        for line in out.splitlines():
            parts = line.strip().split()
            if len(parts) == 2 and parts[1].isdigit():
                cname = parts[0].lstrip("/")
                if cname in by_cname:
                    pids[by_cname[cname]] = int(parts[1])
        self._cached_pids = pids if len(pids) == len(names) else None
        return self._cached_pids

    def topology_spec(self):
        return dict(instances=[dict(type="satellite",extra={"sat":f"S{i}"},device_need={}) for i in self.nodes],
                links=[dict(type="vlink",end_indexes=[a-1,b-1],address_infos=[{},{}],init_parameter={"connect":1},extra={}) for a,b in self.edges])

    def inventory(self):
        rows = api("instance/") or []
        if len(rows)!=len(self.nodes) or any(r["type"]!="satellite" for r in rows):
            raise RuntimeError("Private OpenSN instance list differs from project topology")
        names = {int(r["extra"]["sat"][1:]):r["type"]+"_"+r["instance_id"] for r in rows}
        byid = {r["instance_id"]:int(r["extra"]["sat"][1:]) for r in rows}
        links = {tuple(sorted(byid[i] for i in r["connect_instance"])):r for r in api("link/")}
        if set(names)!=set(self.nodes) or set(links)!=set(self.edges):
            raise RuntimeError("OpenSN topology differs from config")
        return names,links

    def subnet(self, edge, node):
        offset = 4 * self.edge_index[edge] + edge.index(node) + 1
        return f"10.250.{offset//256}.{offset%256}"

    def has_instances(self):
        return bool(api('instance/'))

    def initial(self):
        if not self.has_instances():
            api("emulation/update",{"satellite":{"image":self.cfg["image"],"container_envs":{},"resource_limit":self.cfg["container_limits"]}})
            api("emulation/topology", self.topology_spec())
        names,links = self.inventory()
        wait(lambda: all(run("docker","inspect","-f","{{.Id}}",n,check=False) for n in names.values()),"OpenSN container creation", timeout=300)
        if not all(run("docker","inspect","-f","{{.State.Running}}",n)=="true" for n in names.values()):
            api("emulation/start",{})
        def _init_node(item):
            n, name = item
            wait(lambda: run("docker","inspect","-f","{{.State.Running}}",name)=="true",name+" start")
            run("docker","exec",name,"sh","-c",
                f"ip addr replace {bus(n)}/32 dev lo && sysctl -qw net.ipv4.ip_forward=1 net.ipv4.conf.all.rp_filter=0 net.ipv4.conf.default.rp_filter=0")

        with ThreadPoolExecutor(max_workers=min(12, max(1, len(names)))) as pool:
            list(pool.map(_init_node, list(names.items())))

        def _init_edge_end(args):
            edge, n, dev = args
            wait(lambda:run("docker","exec",names[n],"ip","link","show",dev,check=False),f"S{n}/{dev}")
            run("docker","exec",names[n],"sh","-c",
                f"ip link set {dev} up && ip addr replace {self.subnet(edge,n)}/30 dev {dev} && sysctl -qw net.ipv4.conf.{dev}.rp_filter=0")

        edge_tasks = [(edge, n, row["link_id"]) for edge, row in links.items() for n in edge]
        if edge_tasks:
            with ThreadPoolExecutor(max_workers=min(12, len(edge_tasks))) as pool:
                list(pool.map(_init_edge_end, edge_tasks))
        for row in links.values():
            bridge_filter(row["link_id"])
        active = {e: self.edge_defaults(e) for e in self.edges}
        mode = self.cfg.get("network_apply_mode", "serial")
        if mode == "concurrent":
            self.set_edges_batch([(links[e], None, v) for e, v in active.items()])
            pids = self._container_pids(names)
            install_routes(names, active, self.subnet, bus, pids=pids, use_nsenter=bool(pids))
            self._cached_inventory = (names, links)
        else:
            for e,v in active.items(): self.set_edge(links[e],None,v)
            install_routes(names, active, self.subnet, bus)
        self.save_active(active)
        return names

    def save_active(self, active):
        path = self.state/"links.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps([[*e,*v] for e,v in active.items()]))
        tmp.replace(path)

    def current(self):
        return {(a,b):(d,r) for a,b,d,r in json.loads((self.state/"links.json").read_text())}

    def apply(self, active, hold_ms, planned_ns=None, meta=None):
        old = self.current()
        if not set(active)<=set(self.edges) or any(d<0 or r<=0 for d,r in active.values()):
            raise ValueError("invalid trace edge, delay or rate")
        mode = self.cfg.get("network_apply_mode", "serial")
        if mode == "concurrent" and self._cached_inventory is not None:
            names, links = self._cached_inventory
        else:
            names, links = self.inventory()
            if mode == "concurrent":
                self._cached_inventory = (names, links)
        start = time.monotonic_ns()
        marker = self.state / "network-update.pending"
        interrupted = marker.exists()
        marker.touch()
        if mode == "concurrent":
            self.set_edges_batch([(row, old.get(edge), active.get(edge)) for edge, row in links.items()], force=interrupted)
        else:
            for edge, row in links.items():
                self.set_edge(row, old.get(edge), active.get(edge), force=interrupted)
        carrier = time.monotonic_ns()
        if set(old)!=set(active) and hold_ms: time.sleep(hold_ms/1000)
        if mode == "concurrent":
            pids = self._container_pids(names)
            install_routes(names, active, self.subnet, bus, pids=pids, use_nsenter=bool(pids))
        else:
            install_routes(names, active, self.subnet, bus)
        finish = time.monotonic_ns()
        self.save_active(active)
        marker.unlink()
        rec = dict(event='routes', network_apply_mode=mode, planned_ns=planned_ns, start_ns=start, links_applied_ns=carrier, routes_installed_ns=finish, links=[[a,b,*v] for (a,b),v in active.items()])
        if isinstance(meta, dict):
            rec.update(meta)
        with (self.state/"network-events.jsonl").open("a") as f:
            print(json.dumps(rec),file=f)

    def stop_deployment(self):
        # Also reclaim a deployment interrupted between container creation and worker startup.
        if run("systemctl","is-active","opensn-satlab-daemon",check=False)=="active":
            rows = api("instance/") or []
            if any(r["type"]!="satellite" for r in rows):
                raise RuntimeError("Unrelated nodes present on private OpenSN API")
            names=[r["type"]+"_"+r["instance_id"] for r in rows]
            links=api("link/") or []
            for row in links: bridge_filter(row["link_id"],remove=True)
            if rows or links:
                running = [n for n in names if run("docker","inspect","-f","{{.State.Running}}",n,check=False)=="true"]
                if running:
                    run("docker","kill",*running,check=False)
                api("emulation/stop",{})
                wait(lambda:all(run("docker","inspect","-f","{{.State.Running}}",n,check=False)!="true" for n in names),"stop containers")
                wait(lambda:all(not Path("/sys/class/net",r["link_id"]+"-0").exists() for r in links),"detach veth")
                api("emulation/reset",{})
                wait(lambda:all(run("docker","inspect",n,check=False) is None for n in names),"remove containers")
        for unit in ("opensn-satlab-daemon","opensn-satlab-etcd"):
            if run("systemctl","is-active",unit,check=False)=="active":
                run("systemctl","stop",unit)
        # WSL or Docker may have stopped outside satctl before OpenSN could reset.
        ids = run("docker","ps","-aq","--filter","name=^/satellite_").split()
        for cid in ids:
            info=json.loads(run("docker","inspect",cid))[0]
            if any(m["Destination"]=="/state" and m["Source"]==str(self.state) for m in info["Mounts"]):
                run("docker","rm","-f",cid)
        (self.state/"submit.sock").unlink(missing_ok=True)
        (self.state/"gpu-proxy.sock").unlink(missing_ok=True)
