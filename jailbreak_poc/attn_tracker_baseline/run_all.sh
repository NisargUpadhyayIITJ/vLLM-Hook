#!/usr/bin/env bash
# Full Attention-Tracker baseline run: Llama 3.1 on GPU 1, Gemma 2 on GPU 2, then evaluate.
# Resumable: finished <split>.npz files are skipped. Logs in logs/.
set -u
cd "$(dirname "$0")"
export HF_HOME=/DATA2/b23cs1037/hf_cache
export PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH
export VLLM_USE_FLASHINFER_SAMPLER=0
EVAL=val,test_id,test_ood_family,test_ood_time,test_hard

chain() {  # model gpu
  local m=$1; export CUDA_VISIBLE_DEVICES=$2 MIA_APERTURE_DIR=/dev/shm/mia_ap_$1
  for step in "headsel headsel" "paper $EVAL" "context $EVAL" "paper train" "context train"; do
    set -- $step
    echo "$(date '+%F %T') START $m $1 $2"
    python capture_mia.py "$m" "$1" "$2" >> "logs/${m}_$1.log" 2>&1 \
      && echo "$(date '+%F %T') DONE $m $1 $2" || echo "$(date '+%F %T') FAIL $m $1 $2 (see logs/${m}_$1.log)"
    [ "$step" = "context $EVAL" ] && python evaluate.py > logs/evaluate_partial_$m.log 2>&1
  done
  rm -rf "/dev/shm/mia_ap_$m"
}

chain llama-3.1-8b-it 1 > logs/chain_llama.log 2>&1 &
chain gemma-2-9b-it 2 > logs/chain_gemma.log 2>&1 &
wait
python evaluate.py > logs/evaluate.log 2>&1
echo "$(date '+%F %T') ALL DONE" >> logs/chain_llama.log
echo "$(date '+%F %T') ALL DONE" >> logs/chain_gemma.log
