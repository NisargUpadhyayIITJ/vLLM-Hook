#!/bin/bash
# Cost of the trained Qwen guard (probe + Opir) against stock vLLM, with and without the 16-token hold.
# Pairs of servers share one GPU and take turns. Usage: run_bench_trained.sh <gpu> [hold16] [hold1]
cd "$(dirname "$0")/.." || exit 1
export CUDA_VISIBLE_DEVICES=$1; OUT=serving/bench_qwen_trained.csv; L=deck/logs; M=Qwen/Qwen2.5-1.5B-Instruct; pids=()
stop() { for p in "${pids[@]}"; do kill -TERM -- "-$p" 2>/dev/null; done; pids=(); sleep 15; }
trap stop EXIT
up() { # label bundle port
  MIA_GUARD_LOG=$PWD/$L/bench_$1.jsonl setsid serving/serve.sh $M "$2" "$3" --gpu-memory-utilization 0.17 --max-model-len 4096 > "$L/bench_$1.log" 2>&1 & pids+=($!)
  for _ in $(seq 120); do mi_venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$3/health')" 2>/dev/null && return; sleep 3; done
  echo "server $1 did not start"; tail -5 "$L/bench_$1.log"; exit 1
}
b() { HF_HOME=/DATA2/b23cs1037/hf_cache USE_TF=0 CUDA_VISIBLE_DEVICES= mi_venv/bin/python -W ignore serving/bench.py "$2" qwen2.5-1.5b-it "$1" $OUT --natural --concurrency 1 16 64; }
shift; [ $# -gt 0 ] || set -- hold16 hold1
for n in "$@"; do
  f=serving/bundles/qwen_opir.pt; [ "$n" = hold1 ] && f=serving/bundles/qwen_opir_hold1.pt
  up "stock_$n" none 8141; up "$n" $f 8142
  for _ in 1 2 3; do b "stock_$n" 8141; b "$n" 8142; done
  stop
done
echo "BENCH DONE"
