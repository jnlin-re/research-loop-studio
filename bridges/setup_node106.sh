#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$HOME/autoresearch-wam/bridges" "$HOME/autoresearch-wam/outputs" "$HOME/embodied-chip-bench" "$HOME/.cache/huggingface"
touch "$HOME/.gpu0_experiment.lock"
cd "$HOME/autoresearch-wam"
uv venv --python 3.10 .venv --allow-existing
uv pip install --python .venv/bin/python --index-url https://mirrors.aliyun.com/pypi/simple/ torch numpy einops safetensors huggingface_hub
flock "$HOME/.gpu0_experiment.lock" env CUDA_VISIBLE_DEVICES=0 .venv/bin/python -c "import torch; print('PYTORCH_READY:', torch.__version__, 'CUDA:', torch.version.cuda, 'COUNT:', torch.cuda.device_count(), 'NAME:', torch.cuda.get_device_name(0))"
