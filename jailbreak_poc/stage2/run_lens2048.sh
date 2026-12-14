#!/usr/bin/env bash
# Do lenses fitted on 2048 jailbreak texts change detection? Same rows and decision model as run_lens256.sh.
# average = mean Jacobian only, recipe = the published J++ recipe with learned weights. Usage: GPU=0 ./run_lens2048.sh
cd "$(dirname "$0")"; m=qwen2.5-1.5b-it; L=lenses/$m
export HF_HOME=/DATA2/b23cs1037/hf_cache PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH USE_TF=0
export CUDA_VISIBLE_DEVICES=${GPU:?} PYTORCH_ALLOC_CONF=expandable_segments:True
wait_free() { until [ "$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge "$1" ]; do sleep 30; done; }
wait_free 9000
python -W ignore thoughts.py $m --variant lens2048=0 --only jpp64 avg2048 recipe2048 --lens jpp64=$L/jpp_jailbreak.pt --lens avg2048=$L/jpp_jailbreak_average_2048.pt \
  --lens recipe2048=$L/jpp_jailbreak_recipe_2048.pt > logs/${m}_lens2048.log 2>&1 || { echo "$(date '+%d %b %H:%M') FAILED lens2048 thoughts"; exit 1; }
for i in thoughts both; do for l in jpp64 avg2048 recipe2048; do wait_free 12000
  python -W ignore decide.py ${m}_lens2048 --model deberta --mode finetuned --inputs $i --lens $l > logs/${m}_lens2048_${i}_$l.log 2>&1 || echo "$(date '+%d %b %H:%M') FAILED lens2048 $i $l"
done; done
echo "$(date '+%d %b %H:%M') done lens2048 test"
