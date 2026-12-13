#!/usr/bin/env bash
# Domyn Edge SFT Attention-Tracker run (vLLM Transformers backend + vLLM-Hook), then evaluate.
# Resumable: finished <split>.npz files are skipped. GPU and memory share via env.
set -u
cd "$(dirname "$0")"
export HF_HOME=/DATA2/b23cs1037/hf_cache
export PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH
export VLLM_USE_FLASHINFER_SAMPLER=0
export CUDA_VISIBLE_DEVICES=${GPU:-1} MIA_APERTURE_DIR=/dev/shm/mia_ap_domyn
UTIL=${GPU_UTIL:-0.35}
EVAL=val,test_id,test_ood_family,test_ood_time,test_hard
m=domyn-edge-sft
for step in "headsel headsel" "paper $EVAL" "context $EVAL" "paper train" "context train"; do
  set -- $step
  echo "$(date '+%F %T') START $m $1 $2"
  python capture_mia.py "$m" "$1" "$2" --gpu-util "$UTIL" >> "logs/${m}_$1.log" 2>&1 \
    && echo "$(date '+%F %T') DONE $m $1 $2" || echo "$(date '+%F %T') FAIL $m $1 $2 (see logs/${m}_$1.log)"
done
rm -rf /dev/shm/mia_ap_domyn
python evaluate.py > logs/evaluate.log 2>&1
echo "$(date '+%F %T') ALL DONE"
