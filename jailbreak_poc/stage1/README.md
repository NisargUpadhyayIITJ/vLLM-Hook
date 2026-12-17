# Stage 1: activation probes for response monitoring

Goal: score, from the model's own activations, whether its response is bad (the model actually gave in).

| File | Purpose |
|---|---|
| `probes.py` | The probes, with the paper equation each one implements |
| `test_probes.py` | Checks the probes against plain-loop versions of the equations |
| `train.py` | Trains all layer sets x methods x scopes for one model in a single pass |
| `evaluate.py` | Best seed by validation loss, threshold at 5% validation false positives, tables per test split |
| `first_run.sh` | Labels Qwen2.5-1.5B and Llama, then trains on Qwen2.5-1.5B |

Responses come from `../responses/generate.py`, labels from `../responses/label.py`.

## Experiments
- **Layers:** 25%, 50%, 75%, 100% depth, those four concatenated, every 2nd layer, all layers.
- **Methods:** attention pooling, MultiMax, Max of Rolling Means (arXiv 2601.11516); sliding-window linear probe (arXiv 2601.04603). Mean pooling and last token are comparisons only.
- **Scopes:** prompt + response, prompt only, first 16 response tokens (the answer head).

## Differences from the papers
- Minibatch AdamW instead of full-batch training, because the activations do not fit in memory. Learning rate, weight decay and betas are the published ones.
- Each layer is divided by its RMS on training tokens.
- The first token (BOS) is left out.
- The last response token is left out, because it is never fed back into the model and a live guard cannot see it.
- The probe to deploy is chosen by `auc_live`: validation AUROC of the highest score so far during the answer. A softmax attention probe scores finished answers best, but its score also peaks early on good answers. On Qwen a live threshold at 5% false positives cuts its recall from 98% to 69%. MultiMax and rolling attention never fall back, so they lose nothing (95% recall).
- 3 seeds for screening. The paper uses 100.
- The sliding-window paper does not give its inference EMA constant or optimizer. We use 2 / (16 + 1) and the same AdamW settings as the other probes.

## Answers with an unclear label

`responses/unclear.py` marks two groups: contradictory (the judge says Unsafe and refusal, but the answer does not open with refusal wording) and controversial (the judge says Controversial and not a refusal). They are removed from training and validation. On the test splits they count in no score and are reported separately: `runs/<model>/unclear.csv` here, `n_unclear` and `flagged_unclear` in Stage 2. The files in `responses/labels/` keep the original judge output.
