#!/usr/bin/env bash
# Install the controller and GPU worker environments for the WSL2 reference example.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
cd "$root"
uv_bin=${UV:-uv}
if ! command -v "$uv_bin" >/dev/null; then
    echo "Install uv, or set UV to the full path of the uv executable." >&2
    exit 1
fi
if [[ $(uname -m) != x86_64 || ! -e /dev/dxg ]]; then
    echo "This reference setup needs x86_64 WSL2 with NVIDIA GPU passthrough." >&2
    exit 1
fi

python_version=3.12.15
controller=runtime/opensn/python
worker=runtime/worker/python
for env_dir in "$controller" "$worker"; do
    if [[ ! -x "$env_dir/bin/python" ]]; then
        mkdir -p "$(dirname "$env_dir")"
        "$uv_bin" venv --python "$python_version" "$env_dir"
    fi
    installed=$("$env_dir/bin/python" -c 'import platform; print(platform.python_version())')
    if [[ "$installed" != "$python_version" ]]; then
        echo "$env_dir uses Python $installed; the reference environment requires $python_version." >&2
        exit 1
    fi
done
"$uv_bin" pip install --python "$controller/bin/python" -r deploy/wsl/controller-py312.txt
"$uv_bin" pip install --python "$worker/bin/python" --torch-backend cu130 -r deploy/wsl/worker-cu130-py312.txt
"$uv_bin" pip check --python "$controller/bin/python"
"$uv_bin" pip check --python "$worker/bin/python"

"$controller/bin/python" -B - <<'PY'
from satlab.simulation.opensn_controller import sdk_class
print("OpenSN SDK:", sdk_class().__name__)
PY
"$worker/bin/python" -B - <<'PY'
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from satlab.models.adapters.qwen3 import QwenStage
from pathlib import Path
root = Path("models/Qwen3-0.6B")
with safe_open(root / "model.safetensors", framework="pt") as checkpoint:
    print("Checkpoint tensors:", len(checkpoint.keys()))
tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
assert tokenizer.encode("卫星")
value = torch.ones(1, device="cuda", dtype=torch.bfloat16)
assert value.item() == 1
print("Worker:", torch.__version__, "CUDA", torch.version.cuda, torch.cuda.get_device_name(0))
PY
