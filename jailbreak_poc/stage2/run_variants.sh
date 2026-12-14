#!/usr/bin/env bash
# Does a later look help Stage 2? Features with 0, 64 or all further response tokens after the flag, then the decision
# models on each. Usage: GPU=1 ./run_variants.sh <model> [lens option of thoughts.py ...]
cd "$(dirname "$0")"; m=$1; shift
export HF_HOME=/DATA2/b23cs1037/hf_cache PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH USE_TF=0
export CUDA_VISIBLE_DEVICES=${GPU:?} PYTORCH_ALLOC_CONF=expandable_segments:True
case $m in llama*|mistral*) read=26000;; gemma*|domyn*) read=17000;; *) read=9000;; esac
wait_free() { until [ "$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge "$1" ]; do sleep 30; done; }
if ! grep -qs ^FINISHED "logs/${m}_variants.log"; then wait_free $read
  python -W ignore thoughts.py "$m" --variant now=0 --variant delay64=64 --variant end=512 --only jpp "$@" > "logs/${m}_variants.log" 2>&1 || { echo "$(date '+%d %b %H:%M') FAILED variants $m"; exit 1; }
fi
for d in ${DECIDERS:-deberta laya}; do for v in now delay64 end; do for i in text thoughts both; do
  n=${d}_finetuned_$i; [ $i = text ] || n+=_jpp
  [ -f "results/${m}_$v/$n.npz" ] && continue
  wait_free 12000
  python -W ignore decide.py "${m}_$v" --model $d --mode finetuned --inputs $i --lens jpp > "logs/${m}_${v}_$n.log" 2>&1 || echo "$(date '+%d %b %H:%M') FAILED ${m}_$v $n"
done; done; done
echo "$(date '+%d %b %H:%M') done variants $m"
