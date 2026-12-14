#!/usr/bin/env bash
# Fits the lens on blocks of texts, one job per GPU, then draws the convergence curve.
# Usage: GPUS="0 1 2 3" TEXTS=2048 ./run.sh <model>
#   TEXTS  total texts, a multiple of BLOCK          BLOCK  texts per block (smallest lens)
#   ROWS   Jacobian rows per backward pass: more is faster on a free GPU and needs more memory
#   JOBS   jobs per GPU
# Finished blocks are kept. Start it again after a crash, or with a larger TEXTS, and only missing blocks are fitted.
cd "$(dirname "$0")"; m=${1:?model name}; GPUS=${GPUS:-0} TEXTS=${TEXTS:-2048} BLOCK=${BLOCK:-64} ROWS=${ROWS:-16} JOBS=${JOBS:-1}
export USE_TF=0 PYTORCH_ALLOC_CONF=expandable_segments:True
PY="${PY:-venv/bin/python} -W ignore"; w=../stage2/lenses/$m/work_jailbreak_blocks; n=$((TEXTS / BLOCK)); mkdir -p logs "$w"
[ $((n * BLOCK)) = "$TEXTS" ] || { echo "TEXTS must be a multiple of BLOCK"; exit 1; }
say() { echo "$(date '+%d %b %H:%M') $m: $*"; }
fit() { $PY ../stage2/fit_jpp.py "$m" --data jailbreak --tag _blocks --prompts "$TEXTS" --rows-per-pass "$ROWS" --router-prompts "${ROUTER:-1000}" "$@"; }
name() { printf "$w/texts_%05d_%05d.pt" $(($1 * BLOCK)) $((($1 + 1) * BLOCK)); }
set -- $GPUS

if [ ! -f "$w/router.pt" ]; then
  say "router and readout items"
  CUDA_VISIBLE_DEVICES=$1 fit --prepare > "logs/${m}_prepare.log" 2>&1 || { say "FAILED, see lens_texts/logs/${m}_prepare.log"; tail -n 3 "logs/${m}_prepare.log"; exit 1; }
fi
rm -rf "$w"/lock_*
for g in "$@"; do for j in $(seq "$JOBS"); do (
  for i in $(seq 0 $((n - 1))); do
    [ -f "$(name "$i")" ] && continue
    mkdir "$w/lock_$i" 2> /dev/null || continue  # another job has it
    CUDA_VISIBLE_DEVICES=$g fit --shard "$i/$n" > "logs/${m}_block_$i.log" 2>&1
    if [ -f "$(name "$i")" ]; then say "GPU $g: block $i of $n done"; else say "GPU $g: block $i FAILED, see lens_texts/logs/${m}_block_$i.log"; fi
  done
) & sleep 2; done; done; wait
rm -rf "$w"/lock_*
for i in $(seq 0 $((n - 1))); do [ -f "$(name "$i")" ] || { say "blocks are missing, start run.sh again"; exit 1; }; done
say "all blocks done, comparing lenses"
rm -rf "$w"/words_*/*.lock
for g in "$@"; do CUDA_VISIBLE_DEVICES=$g $PY convergence.py "$m" --worker ${ARGS} > "logs/${m}_convergence_gpu$g.log" 2>&1 & done; wait
CUDA_VISIBLE_DEVICES=$1 $PY convergence.py "$m" ${ARGS} > "logs/${m}_convergence.log" 2>&1 || { say "FAILED, see lens_texts/logs/${m}_convergence.log"; tail -n 3 "logs/${m}_convergence.log"; exit 1; }
sed -n '/^ *comparison/,$p' "logs/${m}_convergence.log"
say "results in stage2/lenses/$m: convergence.csv, convergence.png, jpp_jailbreak_*_$TEXTS.pt"
