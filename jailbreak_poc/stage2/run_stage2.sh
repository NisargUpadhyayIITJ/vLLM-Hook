#!/usr/bin/env bash
# All Stage 2 experiments, for one model after another on one GPU.
# Usage: GPU=1 ./run_stage2.sh "<pid to wait for, or 0>" <model>...
# Each model waits for its Stage 1 results, and each step until enough GPU memory is free. A failed step is tried
# three times, the later tries with smaller batches. Finished steps are skipped, so this can be started again.
# By default only the main results: DeBERTa, GLiGuard and Opir on text, lens words and both, plus shuffled lens words.
# EXTRAS=1 adds what can wait: Laya, the other control and the comparison of lenses.
cd "$(dirname "$0")"
export HF_HOME=/DATA2/b23cs1037/hf_cache PATH=/DATA2/b23cs1037/mr_rate_t2/mi_venv/bin:$PATH USE_TF=0
export CUDA_VISIBLE_DEVICES=${GPU:?} PYTORCH_ALLOC_CONF=expandable_segments:True
say() { echo "$(date '+%d %b %H:%M') $*"; }
free() { nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits; }

# try_step <log name> <free MiB> <option that sets the batch size, or -> <its value> <command>...
try_step() {
  local name=$1 need=$2 opt=$3 size=$4 log=logs/${m}_$1.log; shift 4
  for try in 1 2 3; do
    until [ "$(free)" -ge "$need" ]; do sleep 60; done
    local extra=(); [ "$opt" = - ] || extra=("$opt" "$size")
    say "$m: start $name (try $try)"
    python -W ignore "$@" "${extra[@]}" > "$log" 2>&1 && { say "$m: done $name"; return 0; }
    say "$m: FAILED $name: $(grep -E 'Error|error' "$log" | tail -1 | cut -c1-200)"
    size=$((size / 2)); sleep 60
  done
  return 1
}

stage2() {
  # Experiment 1: existing J++ lens against one fitted on jailbreak data. Without a published J++ lens for the
  # model, the WikiText fit takes the place of the existing one.
  local fit=14000 read=15000 lenses=("jpp_jailbreak=lenses/$m/jpp_jailbreak.pt") extra=() l d i
  case $m in llama*|mistral*) fit=24000 read=21000;; qwen*) fit=10000 read=12000;; esac
  [ -f "lenses/$m/jpp_jailbreak.pt" ] || try_step fit_jailbreak $fit --rows-per-pass 16 fit_jpp.py "$m" --data jailbreak || return 1
  case $m in llama*|qwen*) ;; *)
    [ -f "lenses/$m/jpp_wikitext.pt" ] || try_step fit_wikitext $fit --rows-per-pass 16 fit_jpp.py "$m" --data wikitext || return 1
    lenses+=("jpp=lenses/$m/jpp_wikitext.pt");; esac
  for l in "${lenses[@]}"; do extra+=(--lens "$l"); done
  grep -qs "^FINISHED" "logs/${m}_thoughts.log" || try_step thoughts $read --budget 6000 thoughts.py "$m" "${extra[@]}" || return 1

  # Experiment 2: decision model, pretrained or fine-tuned, with the input ablations.
  decide() {
    local n=$1_$2_$3; [ "$3" = text ] || n+=_$4
    while pgrep -f "decide.py $m --model $1 --mode $2 --inputs $3 --lens $4\$" > /dev/null; do sleep 20; done  # another script is on it
    [ -f "results/$m/$n.csv" ] || try_step "$n" 12000 - 0 decide.py "$m" --model "$1" --mode "$2" --inputs "$3" --lens "$4"
  }
  # Two lanes side by side. The second starts later, so that its memory check sees the first.
  ( for i in text thoughts both both_shuffled; do decide deberta finetuned $i jpp; done; decide deberta pretrained text jpp ) &
  ( sleep 180; for d in gliguard opir; do decide $d pretrained text jpp; for i in text both thoughts; do decide $d finetuned $i jpp; done; done ) &
  wait
  if [ -n "$EXTRAS" ]; then
    decide deberta pretrained both jpp; decide deberta finetuned both_random jpp
    for l in jpp_jailbreak jlens logit; do
      case $l$m in jlensmistral*|jlensdomyn*) continue;; esac  # no published Jacobian lens
      decide deberta finetuned both $l
    done
    # Laya fine-tunes slowly. Its controls on Qwen, with the first input format, are in results/qwen2.5-1.5b-it_format1.
    for i in text both; do decide laya pretrained $i jpp; done
    for i in text thoughts both; do decide laya finetuned $i jpp; done
  fi
  python summary.py "$m" > "results/$m/summary.txt" && say "$m: all Stage 2 results in stage2/results/$m/summary.txt"
}

while [ "$1" != 0 ] && kill -0 "$1" 2>/dev/null; do sleep 30; done; shift
for m in "$@"; do
  # Stage 1 may run in another queue. Give up on a model after 48 hours.
  for _ in $(seq 2880); do [ -f "../stage1/runs/$m/metrics.csv" ] && break; sleep 60; done
  [ -f "../stage1/runs/$m/metrics.csv" ] || { say "$m: FAILED, no Stage 1 results"; continue; }
  stage2 || say "$m: FAILED, Stage 2 stopped before the decision models"
done
say "queue finished"
