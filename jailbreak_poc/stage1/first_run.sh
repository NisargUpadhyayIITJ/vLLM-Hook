#!/usr/bin/env bash
# Wait for the GPU 1 generation queue, label Qwen2.5-1.5B and Llama, then train Stage 1 on Qwen2.5-1.5B.
cd "$(dirname "$0")"
export HF_HOME=/DATA2/b23cs1037/hf_cache PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PLUGINS='' CUDA_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True
while kill -0 "$1" 2>/dev/null; do sleep 30; done
for m in qwen2.5-1.5b-it llama-3.1-8b-it; do
  [ "$(ls ../responses/data/$m/*.parquet | wc -l)" = 24 ] || { echo "$m generation is incomplete"; exit 1; }
done
PYTORCH_ALLOC_CONF= python ../responses/label.py qwen2.5-1.5b-it llama-3.1-8b-it > logs/label_a.log 2>&1 || { echo "labelling failed"; tail -3 logs/label_a.log; exit 1; }
echo "labels done $(date)"
python train.py qwen2.5-1.5b-it > logs/train_qwen2.5-1.5b-it.log 2>&1 || { echo "training failed"; tail -3 logs/train_qwen2.5-1.5b-it.log; exit 1; }
python -W ignore evaluate.py qwen2.5-1.5b-it
