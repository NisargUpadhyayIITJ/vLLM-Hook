#!/usr/bin/env bash
# Llama on BIPIA with half-size batches (the 5000-token batches need about 20 GB), on GPU 1.
cd "$(dirname "$0")"; export HF_HOME=/DATA2/b23cs1037/hf_cache HF_HUB_OFFLINE=1 USE_TF=0 PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=${GPU:-1}
PY="../mi_venv/bin/python -W ignore"; m=llama-3.1-8b-it
[ -f results/$m.parquet ] || CHUNK=2500 $PY score.py $m --stage1-only > logs/score_$m.log 2>&1 && echo "$(date '+%d %b %H:%M') probe done $m" || echo "FAILED probe $m"
$PY ../attn_tracker_baseline/with_answer.py $m --bipia --budget 2500 --dtype bfloat16 > logs/at_$m.log 2>&1 && echo "$(date '+%d %b %H:%M') Attention Tracker done $m" || echo "FAILED Attention Tracker $m"
