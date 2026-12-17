#!/usr/bin/env bash
# Local jobs on the shared GPUs, one queue per GPU. usage: GPU=1 ./queue.sh step...   step = answer:<model> judge label:<judge>
# Waits until enough memory is free; finished steps are skipped, so it can be started again.
cd "$(dirname "$0")"; mkdir -p logs
export HF_HOME=/DATA2/b23cs1037/hf_cache PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH USE_TF=0 HF_HUB_OFFLINE=1 SPLITS=bipia
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PLUGINS='' CUDA_VISIBLE_DEVICES=${GPU:?}
say() { echo "$(date '+%d %b %H:%M') GPU $GPU: $*"; }
wait_free() { until [ "$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge "$1" ]; do sleep 30; done; }
for step in "$@"; do
  do=${step%%:*} m=${step#*:}; need=18600; export GPU_UTIL=0.37
  case $step in *qwen2.5-1.5b*) need=9800; export GPU_UTIL=0.19;; esac
  for try in 1 2 3 4; do
    case $do in
      answer) ls gen/responses/data/$m/*-001.parquet > /dev/null 2>&1 && grep -q FINISHED logs/answer_$m.log && { say "have $step"; break; };;
      label) [ -f labels/judge_$m.parquet ] && { say "have $step"; break; }
             until [ "$(grep -l FINISHED logs/answer_*.log 2>/dev/null | wc -l)" = 5 ]; do sleep 30; done;;
      judge) [ -f ../judge/results/test_bipia.parquet ] && { say "have $step"; break; };;
    esac
    wait_free $need; say "start $step (try $try)"
    case $do in
      answer) python gen/responses/generate.py "$m" > "logs/answer_$m.log" 2>&1;;
      label) python -W ignore label.py "$m" > "logs/label_$m.log" 2>&1;;
      judge) python -W ignore ../judge/judge.py --util "$GPU_UTIL" > ../judge/logs/judge.log 2>&1;;
    esac && { say "done $step"; break; } || { say "FAILED $step"; sleep 60; }
  done
done; say "queue finished"
