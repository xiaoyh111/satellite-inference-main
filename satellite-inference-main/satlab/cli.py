"""Plan and run satellite inference experiments."""
import argparse
import json
from pathlib import Path
import subprocess
import os
import sys
from satlab.config import load_profile, resolve
from satlab.orchestration.experiment import execute


def options(parser):
    parser.add_argument("--config",type=Path,required=True,help="experiment YAML or legacy JSON")
    parser.add_argument("--satellites",type=int,metavar="N",help="override satellite count")
    parser.add_argument("--gpu-pool",nargs="+",metavar="DEVICE",help="assign these GPU selectors round robin")


def parse():
    parser=argparse.ArgumentParser(prog="satctl",description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for cmd in ("configure","plan","up","run","orbit"):
        p=sub.add_parser(cmd)
        options(p)
        if cmd in ("plan","up","run"):
            p.add_argument(
                "--strategy",
                choices=("manual","balanced","evaluate","profiled","orbit_aware","spacemoe","rand_intra_cg","rand_intra","rand_place"),
                help="override the research partition strategy",
            )
            p.add_argument(
                "--network-apply-mode",
                choices=("serial","concurrent"),
                help="override dynamic link/route refresh mode (serial or concurrent)",
            )
        if cmd=="configure": p.add_argument("--out",required=True,type=Path)
        if cmd=="orbit":
            p.add_argument("--duration",type=int,default=1800)
            p.add_argument("--step",type=int,default=5)
            p.add_argument("--elements",type=Path,help="override circular orbit elements with a JSON list")
    sub.add_parser("verify", help="verify a finished run offline").add_argument("run_dir", type=Path)
    for cmd in ("down","status"):
        sub.add_parser(cmd)
    for cmd in ("cut","restore"):
        edge=sub.add_parser(cmd)
        edge.add_argument("--link",nargs=2,type=int,metavar=("A","B"))
        edge.add_argument("--hold-ms",type=int,default=200 if cmd=="cut" else 0)
    replay=sub.add_parser("replay")
    replay.add_argument("trace",type=Path,nargs="?")
    replay.add_argument("--planned",action="store_true",help="replay the exact archived planning window")
    replay.add_argument("--hold-ms",type=int,default=0)
    gen=sub.add_parser("generate")
    gen.add_argument("prompts",nargs="+")
    gen.add_argument("--tokens",type=int,default=20)
    gen.add_argument("--out",type=Path)
    sub.add_parser("evidence").add_argument("results",type=Path)
    return parser.parse_args()


def json_text(data):
    return json.dumps(data,ensure_ascii=False,indent=2)+"\n"


def read_scenario(args):
    path=args.config.expanduser().resolve()
    raw=load_profile(path)
    if args.satellites is not None:
        raw["satellites"]=args.satellites
    if args.gpu_pool is not None:
        raw.pop("gpus",None)
        raw["gpu_pool"]=args.gpu_pool
    if getattr(args,"strategy",None):
        raw.setdefault("partition", {})
        raw["partition"]["strategy"]=args.strategy
        if args.strategy=="evaluate": raw["partition"].pop("candidate_orders",None)
    if getattr(args,"network_apply_mode",None):
        raw["network_apply_mode"]=args.network_apply_mode
    if getattr(args,"elements",None):
        raw["orbit_elements"]=json.loads(args.elements.read_text())
    return raw,resolve(raw,path.parent,plan=args.command!="orbit")

def main():
    args = parse()
    if args.command == "verify":
        from satlab.observability.verify import verify
        print(json_text(verify(args.run_dir)), end="")
        return
    cfg = None
    if args.command in ("configure","plan","up","run","orbit"):
        raw, cfg = read_scenario(args)
        if args.command == "plan":
            print(json_text(cfg), end="")
            return
        if args.command == "configure":
            profile = {"extends":os.path.relpath(args.config.resolve(), args.out.parent.resolve())}
            if args.satellites is not None: profile["satellite_count"] = args.satellites
            if args.gpu_pool is not None: profile["gpu_pool"] = args.gpu_pool
            args.out.parent.mkdir(parents=True,exist_ok=True)
            with args.out.open("x") as stream: stream.write(json_text(profile))
            return
        if args.command == "orbit":
            from satlab.simulation.trace import emit
            emit(cfg,args.duration,args.step)
            return
    result = execute(args,cfg)
    if result is not None: print(json_text(result), end="")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, ImportError, subprocess.CalledProcessError, RuntimeError) as exc:
        sys.exit(f"satctl: {exc}")
