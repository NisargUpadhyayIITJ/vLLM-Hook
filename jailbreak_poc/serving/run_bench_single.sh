#!/bin/bash
# Single-user cost of each part of the Qwen guard. Three servers share one GPU: plain vLLM, probe only, full guard.
# Usage: run_bench_single.sh <gpu> <requests>
cd "$(dirname "$0")/.." || exit 1
export CUDA_VISIBLE_DEVICES=$1; L=serving/logs_single; M=Qwen/Qwen2.5-1.5B-Instruct; pids=(); mkdir -p $L; rm -f $L/*
trap 'for p in "${pids[@]}"; do kill -TERM -- "-$p" 2>/dev/null; done' EXIT
mi_venv/bin/python - <<'P'
import torch
b = torch.load("serving/bundles/qwen_opir.pt", map_location="cpu", weights_only=True)
b["lens"] = b["judge"] = None
b["heads"][0]["threshold"] = 1e9   # never an alarm: without a Stage 2 an alarm would stop the answer
torch.save(b, "serving/bundles/qwen_probe_only.pt")
P
up() { # label bundle port
  MIA_GUARD_LOG=$PWD/$L/$1.jsonl MIA_GUARD_TIMING=1 setsid serving/serve.sh $M "$2" "$3" --gpu-memory-utilization 0.11 --max-model-len 4096 > "$L/$1.log" 2>&1 & pids+=($!)
  for _ in $(seq 120); do mi_venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$3/health')" 2>/dev/null && return; sleep 3; done
  echo "server $1 did not start"; tail -5 "$L/$1.log"; exit 1
}
up stock none 8151; up probe serving/bundles/qwen_probe_only.pt 8152; up full serving/bundles/qwen_opir.pt 8153
HF_HOME=/DATA2/b23cs1037/hf_cache USE_TF=0 CUDA_VISIBLE_DEVICES= mi_venv/bin/python -W ignore serving/bench_single.py serving/bench_single.csv "$2" stock=8151 probe=8152 full=8153
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader > $L/gpu_memory.txt
for p in "${pids[@]}"; do ps -o pid=,args= -g "$p" | cut -c1-120; done > $L/processes.txt
echo "SINGLE DONE"
