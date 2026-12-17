#!/usr/bin/env bash
# Labels on one GPU, then the follow-up queues (probe and Attention Tracker) on GPUs 1 and 2.
cd "$(dirname "$0")"; export HF_HOME=/DATA2/b23cs1037/hf_cache HF_HUB_OFFLINE=1 USE_TF=0 PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PLUGINS='' CUDA_VISIBLE_DEVICES=${GPU:-3}
mkdir labels/.lock
python -W ignore label.py qwen2.5-1.5b-it gemma-3-4b-it llama-3.1-8b-it mistral-7b-it-v0.3 domyn-edge-sft > logs/label.log 2>&1 || { echo "$(date '+%H:%M') FAILED labels"; exit 1; }
echo "$(date '+%H:%M') labels done"
GPU=1 nohup ./finish.sh qwen2.5-1.5b-it gemma-3-4b-it llama-3.1-8b-it > logs/finish_gpu1.log 2>&1 &
GPU=2 nohup ./finish.sh domyn-edge-sft mistral-7b-it-v0.3 > logs/finish_gpu2.log 2>&1 &
