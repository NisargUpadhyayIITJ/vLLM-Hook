#!/usr/bin/env bash
# Environment, the J++ lens code and the data. Usage: ./setup.sh [model]...      Run it again for further models.
# The PyTorch build follows the CUDA version of the driver (top right in nvidia-smi) and the card:
#   driver below CUDA 12.6   PyTorch 2.5.1, CUDA 12.1 build (tested on V100 with driver 530)
#   V100, P100, TITAN, GTX   PyTorch 2.13.0, CUDA 12.6 build, because later builds dropped these cards
#   other cards, CUDA 12     PyTorch 2.13.0, CUDA 12.9 build
#   newer driver             PyTorch 2.13.0, default build
# TORCH=<version> TORCH_INDEX=https://download.pytorch.org/whl/<cuda version> picks by hand. NO_DOWNLOAD=1 skips the data.
set -e
cd "$(dirname "$0")"
command -v uv > /dev/null || { echo "uv is missing: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
[ -d venv ] || uv venv --python 3.12 venv
read -r major minor < <(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9]*\)\.\([0-9]*\).*/\1 \2/p'; echo "0 0")
url=https://download.pytorch.org/whl
if [ -n "$TORCH_INDEX" ]; then TORCH=${TORCH:-2.13.0}
elif [ "$major" -lt 12 ] || { [ "$major" = 12 ] && [ "$minor" -lt 6 ]; }; then TORCH=2.5.1 TORCH_INDEX=$url/cu121
elif nvidia-smi --query-gpu=name --format=csv,noheader | grep -qE "V100|P100|P40|TITAN|GTX"; then TORCH=2.13.0 TORCH_INDEX=$url/cu126
elif [ "$major" = 12 ]; then TORCH=2.13.0 TORCH_INDEX=$url/cu129
else TORCH=2.13.0; fi
uv pip install --python venv/bin/python ${TORCH_INDEX:+--index-url "$TORCH_INDEX"} "torch==$TORCH"
echo "torch==$TORCH" > venv/torch.txt  # keeps the next line from replacing it
uv pip install --python venv/bin/python -r requirements.txt -c venv/torch.txt
lens=../third_party/jpp_lens
[ -d $lens ] || git clone https://github.com/safety-research/jpp_lens $lens
git -C $lens checkout -q d7efc0de372e20589e899188c0cfe8434acc63ec
venv/bin/python -c "import torch; x = torch.ones(8, 8).cuda(); (x @ x).sum().item(); print('GPUs visible to PyTorch:', torch.cuda.device_count())" ||
  { echo "PyTorch cannot use the GPU. Delete lens_texts/venv and set TORCH_INDEX to a build for your driver (see nvidia-smi)."; exit 1; }
[ -n "$NO_DOWNLOAD" ] || venv/bin/python download.py "$@"
