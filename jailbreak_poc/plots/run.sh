#!/usr/bin/env bash
# Tracing (GPU), then every figure and the viewer. Usage: GPU=0 ./run.sh <model>      Without GPU only the figures are redrawn.
cd "$(dirname "$0")"; m=$1; mkdir -p logs
export HF_HOME=/DATA2/b23cs1037/hf_cache USE_TF=0 PYTORCH_ALLOC_CONF=expandable_segments:True
PY=../mi_venv/bin/python
if [ -n "$GPU" ] && [ ! -f "data/$m.pt" ]; then
  for b in 6000 3000 1500; do CUDA_VISIBLE_DEVICES=$GPU $PY -W ignore trace_model.py "$m" --budget $b > "logs/trace_$m.log" 2>&1 && break; sleep 60; done
fi
export CUDA_VISIBLE_DEVICES=
flock logs/lock bash -c "$PY -W ignore make_plots.py $m all > logs/plots_$m.log 2>&1; $PY make_viewer.py >> logs/plots_$m.log 2>&1 && PLAYWRIGHT_BROWSERS_PATH=$PWD/venv/browsers venv/bin/python shots.py >> logs/plots_$m.log 2>&1"
grep -E "Error|error" "logs/plots_$m.log" | tail -2
[ -f "data/$m.pt" ]
