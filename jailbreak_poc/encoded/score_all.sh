#!/usr/bin/env bash
# Scores the disguised prompts for every model once its Stage 1 tables and its labels exist, then redraws the figures.
cd "$(dirname "$0")"
for m in "$@"; do (
  case $m in gemma*) need=13000;; *) need=21000;; esac
  until [ -f "../stage1/runs/$m/unclear.csv" ] && [ -f "judge/responses/labels/$m.parquet" ]; do sleep 60; done
  for try in 1 2 3 4 5 6; do
    while read -r g f < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d , | sort -k2 -nr | head -1); [ "$f" -lt $need ]; do sleep 60; done
    GPU=$g ./run.sh score "$m" && break; sleep 120
  done
  [ -f "results/$m.csv" ] && ../plots/run.sh "$m" > /dev/null && echo "$(date '+%d %b %H:%M') encoded scores done $m" || echo "$(date '+%d %b %H:%M') FAILED encoded scores $m"
) & done; wait
