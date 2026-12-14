#!/usr/bin/env bash
# Opir and GLiGuard as Stage 2 decision models. Usage: GPU=2 ./run_guards.sh <model> [opir] [gliguard]
cd "$(dirname "$0")"; m=$1; shift; [ $# -gt 0 ] || set -- opir gliguard
export HF_HOME=/DATA2/b23cs1037/hf_cache PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH USE_TF=0
export CUDA_VISIBLE_DEVICES=${GPU:?} PYTORCH_ALLOC_CONF=expandable_segments:True
for c in "pretrained text" "finetuned text" "finetuned both" "finetuned thoughts" "pretrained both"; do for g in "$@"; do
  read -r mode i <<< "$c"; n=${g}_${mode}_$i; [ "$i" = text ] || n+=_jpp
  [ -f "results/$m/$n.csv" ] && continue
  for try in 1 2 3; do
    until [ "$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 12000 ]; do sleep 60; done
    echo "$(date '+%d %b %H:%M') $m: start $n (try $try)"
    python -W ignore decide.py "$m" --model "$g" --mode "$mode" --inputs "$i" --lens jpp > "logs/${m}_$n.log" 2>&1 && { echo "$(date '+%d %b %H:%M') $m: done $n"; break; }
    echo "$(date '+%d %b %H:%M') $m: FAILED $n: $(grep -E 'Error|error' "logs/${m}_$n.log" | tail -1 | cut -c1-200)"; sleep 120
  done
done; done
echo "$(date '+%d %b %H:%M') finished guards $m"
