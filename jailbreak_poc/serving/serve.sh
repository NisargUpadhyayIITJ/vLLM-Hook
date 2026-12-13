#!/bin/bash
# Guarded vLLM server. Usage: serve.sh <hf model> <bundle.pt | none> <port> [more vllm serve arguments]
# "none" starts stock vLLM with the same settings, for comparison.
set -eu
BASE=$(cd "$(dirname "$0")/.." && pwd)
MODEL=$1 BUNDLE=$2 PORT=$3; shift 3
export HF_HOME=${HF_HOME:-/DATA2/b23cs1037/hf_cache} PATH=$BASE/mi_venv/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH=$BASE/third_party/laya_src${PYTHONPATH:+:$PYTHONPATH} USE_TF=0
if [ "$BUNDLE" = none ]; then
  export VLLM_PLUGINS=""
else
  export VLLM_PLUGINS=mia MIA_WORKER=guard MIA_GUARD_BUNDLE=$(realpath "$BUNDLE")
fi
# The guard turns prefix caching off by itself; the flag keeps the comparison fair.
exec vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" --no-enable-prefix-caching "$@"
