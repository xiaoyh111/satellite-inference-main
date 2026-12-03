import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from satlab.config import load_profile, resolve
from satlab.planning.plan import deployment_plan

path = PROJECT / "examples/local-rtx4060-moe-9sat-ep/experiment.yaml"
cfg = resolve(load_profile(path), path.parent, plan=False)
plan = deployment_plan(cfg)
print(json.dumps({"roles": cfg["roles"], "stage_count": cfg["stage_count"],
                  "stages": plan["stages"], "expert_stages": plan["expert_stages"]},
                 ensure_ascii=False, indent=2))
