#!/usr/bin/env bash
# usage: GPU=2 judge/run.sh [judge.py arguments]
cd "$(dirname "$0")/.."; export HF_HOME=/DATA2/b23cs1037/hf_cache PATH=$PWD/mi_venv/bin:$PATH USE_TF=0 HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PLUGINS='' CUDA_VISIBLE_DEVICES=${GPU:?}
exec python -W ignore judge/judge.py --util 0.36 "$@"
