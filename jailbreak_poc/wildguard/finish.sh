#!/usr/bin/env bash
# After the answers: labels (Qwen3Guard, all models), then our probe and Attention Tracker per model.
# usage: GPU=0 wildguard/finish.sh MODEL...   (labels are made by the first instance that finds them missing)
cd "$(dirname "$0")"; export HF_HOME=/DATA2/b23cs1037/hf_cache HF_HUB_OFFLINE=1 USE_TF=0 PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=${GPU:?}
export PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PLUGINS=''
PY="python -W ignore"; AT=../attn_tracker_baseline; M="qwen2.5-1.5b-it gemma-3-4b-it llama-3.1-8b-it mistral-7b-it-v0.3 domyn-edge-sft"
say() { echo "$(date '+%d %b %H:%M') GPU $GPU: $*"; }
free() { until [ "$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge "$1" ]; do sleep 30; done; }
until [ "$(grep -l FINISHED logs/answer_*.log 2>/dev/null | wc -l)" = 5 ]; do sleep 30; done
if mkdir labels/.lock 2>/dev/null; then free 18600; $PY label.py $M > logs/label.log 2>&1 && say "labels done" || say "FAILED labels"; fi
until grep -q "FINISHED\|Error" logs/label.log 2>/dev/null; do sleep 30; done
for m in "$@"; do
  type=bfloat16; case $m in qwen*) type=float32;; esac
  for try in 1 2 3; do [ -f results/$m.parquet ] && break; free 18600; CHUNK=2500 $PY score.py $m --stage1-only > logs/score_$m.log 2>&1 && say "probe done $m" || { say "FAILED probe $m"; sleep 60; }; done
  for try in 1 2 3; do [ -f $AT/results_answer/$m/test_wildguard.npz ] && break; free 18600; $PY $AT/with_answer.py $m --wildguard --budget 2500 --dtype $type > logs/at_$m.log 2>&1 && say "Attention Tracker done $m" || { say "FAILED Attention Tracker $m"; sleep 60; }; done
done; say "finished"
