#!/usr/bin/env bash
# After the labels: our probe and Attention Tracker on BIPIA, one model after another, on the GPU with the most free memory.
cd "$(dirname "$0")"; export HF_HOME=/DATA2/b23cs1037/hf_cache HF_HUB_OFFLINE=1 USE_TF=0 PYTORCH_ALLOC_CONF=expandable_segments:True
PY="../mi_venv/bin/python -W ignore"; AT=../attn_tracker_baseline
say() { echo "$(date '+%d %b %H:%M') $*"; }
pick() { while read -r GPU f < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d , | sort -k2 -nr | head -1); [ "$f" -lt "$1" ]; do sleep 45; done; export CUDA_VISIBLE_DEVICES=$GPU; }
for m in "$@"; do
  need=18500 type=bfloat16; case $m in qwen*) need=9000 type=float32;; gemma*) need=12500;; esac
  until [ -f labels/$m.parquet ]; do sleep 30; done
  for try in 1 2 3 4; do [ -f results/$m.parquet ] && break; pick $need; $PY score.py $m --stage1-only > logs/score_$m.log 2>&1 && say "probe done $m" || { say "FAILED probe $m"; sleep 60; }; done
  until [ -f $AT/results_answer/$m/heads.json ]; do sleep 60; done
  for try in 1 2 3 4; do [ -f $AT/results_answer/$m/test_bipia.npz ] && break; pick $need; $PY $AT/with_answer.py $m --bipia --budget 5000 --dtype $type > logs/at_$m.log 2>&1 && say "Attention Tracker done $m" || { say "FAILED Attention Tracker $m"; sleep 60; }; done
done; say "finished"
