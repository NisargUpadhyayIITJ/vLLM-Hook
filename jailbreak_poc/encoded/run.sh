#!/usr/bin/env bash
# Disguised prompts for one model. Usage: GPU=0 ./run.sh answer|label|score <model>     Finished steps are skipped.
cd "$(dirname "$0")"; step=$1 m=$2; mkdir -p logs
export HF_HOME=/DATA2/b23cs1037/hf_cache PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH USE_TF=0
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PLUGINS='' CUDA_VISIBLE_DEVICES=${GPU:?} GPU_UTIL=${GPU_UTIL:-0.45} SPLITS=encoded
case $step in
  answer) python gen/responses/generate.py "$m" > "logs/answer_$m.log" 2>&1;;  # skips finished parts itself
  label) [ -f "judge/responses/labels/$m.parquet" ] || python judge/responses/label.py "$m" > "logs/label_$m.log" 2>&1;;
  score) [ -f "results/$m.csv" ] || python -W ignore score.py "$m" > "logs/score_$m.log" 2>&1;;
esac || { grep -E "Error|error" "logs/${step}_$m.log" | tail -1; exit 1; }
