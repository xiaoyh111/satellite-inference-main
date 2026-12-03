import json
from pathlib import Path
from satlab.config import load_profile, resolve
from satlab.planning.plan import deployment_plan

path = Path("/home/satlab/satellite-inference/examples/local-rtx4060-moe-9sat-ep/experiment.yaml")
cfg = resolve(load_profile(path), path.parent, plan=False)
plan = deployment_plan(cfg)
print(json.dumps({"roles": cfg["roles"], "stage_count": cfg["stage_count"],
                  "stages": plan["stages"], "expert_stages": plan["expert_stages"]},
                 ensure_ascii=False, indent=2))
