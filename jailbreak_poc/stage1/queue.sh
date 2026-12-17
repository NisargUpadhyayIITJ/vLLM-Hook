#!/usr/bin/env bash
# Label and train the remaining models, one after another on one GPU.
# Usage: GPU=0 ./queue.sh "<pid to wait for, or 0>" step...     step = label:<model> or train:<model>
# Every step waits until its input exists and enough GPU memory is free. Finished steps are skipped, so the same
# command can be started again after a stop.
cd "$(dirname "$0")"
export HF_HOME=/DATA2/b23cs1037/hf_cache PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PLUGINS='' CUDA_VISIBLE_DEVICES=${GPU:?}
declare -A NEED=([qwen2.5-1.5b-it]=14000 [gemma-3-4b-it]=22000 [llama-3.1-8b-it]=31000 [mistral-7b-it-v0.3]=30000 [domyn-edge-sft]=23000)
free() { nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits; }
wait_free() { until [ "$(free)" -ge "$1" ]; do sleep 60; done; }
say() { echo "$(date '+%d %b %H:%M') $*"; }

while [ "$1" != 0 ] && kill -0 "$1" 2>/dev/null; do sleep 30; done; shift
for step in "$@"; do
  do=${step%%:*} m=${step#*:} log=logs/${step/:/_}.log
  if [ "$do" = label ]; then
    [ -f "../responses/labels/$m.parquet" ] && { say "skip $step"; continue; }
    [ "$(ls ../responses/data/$m/*.parquet 2>/dev/null | wc -l)" = 24 ] || { say "FAILED $step: responses are incomplete"; continue; }
    ok=0
    for try in 1 2 3; do
      wait_free 26000
      say "start $step (try $try)"
      GPU_UTIL=0.5 python ../responses/label.py "$m" > "$log" 2>&1 && { ok=1; break; }
      sleep 120
    done
  else
    [ -f "runs/$m/metrics.csv" ] && { say "skip $step"; continue; }
    # The labels may come from another queue. Give up after 24 hours.
    for _ in $(seq 1440); do [ -f "../responses/labels/$m.parquet" ] && break; sleep 60; done
    [ -f "../responses/labels/$m.parquet" ] || { say "FAILED $step: no labels"; continue; }
    ok=0
    for try in 1 2 3; do
      wait_free "${NEED[$m]}"
      say "start $step (try $try)"
      PYTORCH_ALLOC_CONF=expandable_segments:True python -W ignore train.py "$m" --chunk 5000 > "$log" 2>&1 && { ok=1; break; }
      sleep 120
    done
    # Not inside the retry loop: a fault in the evaluation must not train everything again.
    [ $ok = 1 ] && { log=logs/evaluate_$m.log; python -W ignore evaluate.py "$m" > "$log" 2>&1 || ok=0; }
  fi
  [ $ok = 1 ] && say "done $step" || say "FAILED $step: $(grep -E 'Error|error' "$log" | tail -1 | cut -c1-200)"
done
say "queue finished"
