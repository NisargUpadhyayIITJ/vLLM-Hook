#!/usr/bin/env bash
# Rerun Mistral with correct prompts, judge all models, print the tables.
cd "$(dirname "$0")"
export HF_HOME=/DATA2/b23cs1037/hf_cache PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PLUGINS='' CUDA_VISIBLE_DEVICES=${GPU:-2}
GPU=$CUDA_VISIBLE_DEVICES ./run.sh mistral-7b-it-v0.3
[ -f out/mistral-7b-it-v0.3.parquet ] || exit 1
python judge.py > logs/judge.log 2>&1 && python -W ignore analyse.py > results.txt && echo ALL DONE
