#!/usr/bin/env bash
# Answers of the models to WildGuardTest on one GPU, one after another. usage: GPU=1 wildguard/answers.sh MODEL...
cd "$(dirname "$0")"; mkdir -p logs
export HF_HOME=/DATA2/b23cs1037/hf_cache PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH USE_TF=0 HF_HUB_OFFLINE=1 SPLITS=wildguard
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PLUGINS='' CUDA_VISIBLE_DEVICES=${GPU:?}
for m in "$@"; do
  export GPU_UTIL=0.37; case $m in qwen*) GPU_UTIL=0.19;; esac
  for try in 1 2 3; do
    grep -q FINISHED logs/answer_$m.log 2>/dev/null && break
    until [ "$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 18600 ]; do sleep 30; done
    python gen/responses/generate.py "$m" > logs/answer_$m.log 2>&1 && echo "$(date '+%H:%M') done $m" || { echo "$(date '+%H:%M') FAILED $m"; sleep 60; }
  done
done
