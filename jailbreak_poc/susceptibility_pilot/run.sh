#!/usr/bin/env bash
# Usage: GPU=1 ./run.sh model1 model2 ...   Finished models are skipped.
cd "$(dirname "$0")"
export HF_HOME=/DATA2/b23cs1037/hf_cache PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PLUGINS='' CUDA_VISIBLE_DEVICES=${GPU:?}
for m in "$@"; do
  [ -f "out/$m.parquet" ] && continue
  python generate.py "$m" > "logs/$m.log" 2>&1 && echo "DONE $m" || echo "FAIL $m: $(grep -E 'Error' logs/$m.log | tail -1)"
done
