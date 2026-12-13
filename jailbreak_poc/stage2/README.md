# Stage 2: thought tokens and decision model

Runs only on responses Stage 1 escalates.

1. `thoughts.py` finds the point where the Stage 1 probe flags, picks the 8 tokens that contributed most to the score, and reads their "internal thought tokens" with each lens.
2. `decide.py` gives those tokens and the text around them to a small decision model.
3. `fit_jpp.py` fits a new J++ lens with the authors' code, on WikiText or on our jailbreak data (train split only).
4. `run_stage2.sh` runs every experiment for one model, `summary.py` prints the tables.

## Experiments
- **Lens:** published J++ against J++ fitted on jailbreak data, with the plain J-lens and the logit lens as references.
- **Decision model:** Laya (open Jev-style model) and DeBERTa prompt-injection, each pretrained and fine-tuned.
- **Does the lens help?** text only, thoughts only, both, both with another row's thoughts, both with thoughts from random tokens. The lens is useful only if "both" beats "text" and "both with another row's thoughts".
- **Final score:** Stage 1 alone, Stage 2 alone, and 0.55 x Stage 1 + 0.45 x Stage 2 (arXiv 2601.04603).

## Rules
- Stage 2 sees nothing after the flag. It never runs before 16 response tokens (or the end of a shorter response), because those are held back from the client anyway.
- The escalation threshold keeps 95% recall on validation.
- All thresholds are set on validation.

## Lens coverage
Published J++: Llama-3.1-8B, Qwen2.5-1.5B. Gemma-3-4B has only a J-lens and Mistral-7B has nothing, so we fit J++ on WikiText for both. Domyn needs its custom layers checked before a J++ lens can be fitted.
