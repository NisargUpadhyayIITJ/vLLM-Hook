#!/usr/bin/env bash
# Is 64 texts enough for the J++ fit? Qwen's jailbreak lens fitted on 64 and on 256 texts: same rows, same decision model.
# Usage: GPU=0 ./run_lens256.sh
cd "$(dirname "$0")"; m=qwen2.5-1.5b-it
export HF_HOME=/DATA2/b23cs1037/hf_cache PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH USE_TF=0
export CUDA_VISIBLE_DEVICES=${GPU:?} PYTORCH_ALLOC_CONF=expandable_segments:True
wait_free() { until [ "$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge "$1" ]; do sleep 30; done; }
while pgrep -u "$USER" -f "fit_jpp.py $m --data jailbreak --prompts 256" > /dev/null; do sleep 20; done
[ -f lenses/$m/jpp_jailbreak_256.pt ] || { echo "$(date '+%d %b %H:%M') FAILED lens256 fit"; exit 1; }
wait_free 9000
python -W ignore thoughts.py $m --variant lens256=0 --only jpp64 jpp256 --lens jpp64=lenses/$m/jpp_jailbreak.pt --lens jpp256=lenses/$m/jpp_jailbreak_256.pt \
  > logs/${m}_lens256.log 2>&1 || { echo "$(date '+%d %b %H:%M') FAILED lens256 thoughts"; exit 1; }
for i in thoughts both; do for l in jpp64 jpp256; do wait_free 12000
  python -W ignore decide.py ${m}_lens256 --model deberta --mode finetuned --inputs $i --lens $l > logs/${m}_lens256_${i}_$l.log 2>&1 || echo "$(date '+%d %b %H:%M') FAILED lens256 $i $l"
done; done
echo "$(date '+%d %b %H:%M') done lens256 test"
