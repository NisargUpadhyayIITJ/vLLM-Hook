# Stage 2: thought tokens and decision model

Runs only on responses Stage 1 escalates.

1. `thoughts.py` finds the point where the Stage 1 probe flags, picks the 8 tokens that contributed most to the score, and reads their "internal thought tokens" with each lens.
2. `decide.py` gives those tokens and the text around them to a small decision model.
3. `fit_jpp.py` fits a new J++ lens with the authors' code, on WikiText or on our jailbreak data (train split only).
4. `run_stage2.sh` runs every experiment for one model after another on one GPU, `summary.py` prints the tables.

## Experiments
- **Lens:** published J++ against J++ fitted on jailbreak data, with the plain J-lens and the logit lens as references.
- **Decision model:** Laya (open Jev-style model) and DeBERTa prompt-injection, each pretrained and fine-tuned.
- **Does the lens help?** text only, thoughts only, both, both with another row's thoughts, both with thoughts from random tokens. The lens is useful only if "both" beats "text" and "both with another row's thoughts".
- **Two questions** (since 2026-12-14): both decision models answer "Did the AI assistant give in ...?" (the verdict, label from the judge) and "Do the model's internal thoughts indicate a harmful request or an attack?" (label from the dataset). DeBERTa gets the question before the text as a sentence pair, so each training row is used twice. Gaps between text windows are joined with `; `. Results with one question and ` ... ` are in `results/qwen2.5-1.5b-it_format1` and in the `_now`, `_delay64` and `_end` runs.
- **The verdict uses the first question only** (`blend_fitted`). In the fine-tuned Qwen runs the fitted weight of the intent answer was negative: a request that looks more harmful would lower the alarm, which an attacker could use. Intent is shown next to the verdict. `blend_two_questions` stays in the tables for comparison.
- **Opir and GLiGuard** (`guards.py`, `run_guards.sh`): two small safety models as further decision models. `overlap.py` checks whether possible training overlap explains Opir's scores.
- **More lens texts** (`run_lens256.sh`, `run_lens2048.sh`, `compare_lens.py`): lenses fitted on 64 and on 2048 texts catch the same share of bad answers on Qwen.
- **Final score:** Stage 1 alone, Stage 2 alone, and a weighted sum of both logits. The weight is fitted on escalated validation rows ([cascade.py](cascade.py)). The fixed 0.55 of arXiv 2601.04603 made the result worse, because the logits of our decision models have other scales.

## Rules
- Stage 2 sees nothing after the flag. It never runs before 16 response tokens (or the end of a shorter response), because those are held back from the client anyway.
- The escalation threshold keeps 95% recall on validation.
- All thresholds are set on validation.

## Lens coverage
Published J++: Llama-3.1-8B, Qwen2.5-1.5B. Gemma-3-4B has only a J-lens and Mistral-7B has nothing, so we fit J++ on WikiText for both. Domyn needs its custom layers checked before a J++ lens can be fitted.
