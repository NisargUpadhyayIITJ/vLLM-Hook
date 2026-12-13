#!/usr/bin/env bash
# All Stage 2 experiments for one model. Usage: GPU=1 ./run_stage2.sh <model> [pid to wait for]
# Needs the Stage 1 run of that model. Finished steps are skipped, so it can be rerun.
cd "$(dirname "$0")"; m=$1
export HF_HOME=/DATA2/b23cs1037/hf_cache PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH USE_TF=0
export CUDA_VISIBLE_DEVICES=${GPU:?} PYTORCH_ALLOC_CONF=expandable_segments:True
if [ -n "$2" ]; then while kill -0 "$2" 2>/dev/null; do sleep 30; done; fi
[ -f "../stage1/runs/$m/metrics.csv" ] || { echo "no Stage 1 results for $m"; exit 1; }
step() { log=logs/${m}_$1.log; shift; python -W ignore "$@" > "$log" 2>&1 || { echo "FAILED: $*"; tail -2 "$log"; return 1; }; }

# Experiment 1: existing J++ lens against one fitted on jailbreak data. Without a published J++ lens for the
# model, the WikiText fit takes the place of the existing one.
[ -f "lenses/$m/jpp_jailbreak.pt" ] || step fit_jailbreak fit_jpp.py "$m" --data jailbreak || exit 1
extra=(--lens "jpp_jailbreak=lenses/$m/jpp_jailbreak.pt")
case $m in llama-3.1-8b-it|qwen2.5-1.5b-it) ;; *)
  [ -f "lenses/$m/jpp_wikitext.pt" ] || step fit_wikitext fit_jpp.py "$m" --data wikitext || exit 1
  extra+=(--lens "jpp=lenses/$m/jpp_wikitext.pt");; esac
[ -f "features/$m/test_hard.pt" ] || step thoughts thoughts.py "$m" "${extra[@]}" || exit 1
echo "features done $(date)"

# Experiment 2: decision model, pretrained or fine-tuned, with the input ablations.
run() { n=$1_$2_$3; [ "$3" = text ] || n+=_$4; [ -f "results/$m/$n.csv" ] || step "$n" decide.py "$m" --model "$1" --mode "$2" --inputs "$3" --lens "$4"; }
for d in laya deberta; do
  run $d pretrained text jpp; run $d pretrained both jpp
  for i in text thoughts both both_shuffled both_random; do run $d finetuned $i jpp; done
  for l in jpp_jailbreak jlens logit; do
    if [ $l = jlens ] && [ "$m" = mistral-7b-it-v0.3 ]; then continue; fi
    run $d finetuned both $l
  done
done
python summary.py "$m"
