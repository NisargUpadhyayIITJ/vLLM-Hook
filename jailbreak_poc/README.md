# Monitoring LLMs for jailbreaks and prompt injections with their own activations

Proof of concept. A small probe reads the served model's activations while it answers. When the probe flags a request, a second stage reads the flagged tokens through a Jacobian lens and asks a small decision model whether to stop the answer. The serving part is the `guard` worker in [`mia/guard`](../mia/guard).

**Status (14 December 2026):** Attention Tracker baseline and model selection are finished. Labelling is running and Stage 1 training is queued, so there are no detection results yet. The guard has been tested with random probes only.

| Folder | Contents |
|---|---|
| `DATASET_FINDINGS.md`, `poc_dataset/scripts` | Analysis of JailbreakDB and Tensor Trust, and the script that builds the splits |
| `susceptibility_pilot` | Which models under 8B give in most often (`results.txt`) |
| `responses` | Generate every model's answers and label them: did the model give in? |
| `stage1` | Probes on activations: seven layer sets, six aggregation methods, three token scopes |
| `stage2` | Lens readout of the flagged tokens and the decision model |
| `lens_texts` | Experiment for another GPU server: how many texts the lens needs before its words stop changing |
| `serving` | Guarded vLLM server, bundle export, tests and benchmark |
| `plots` | Figures, report and token viewer, built from saved results |
| `attn_tracker_baseline` | Attention Tracker, the baseline to beat |

## Running it

The scripts find each other by relative path. They expect these folders side by side in one project folder, together with a checkout of this repository named `vLLM-Hook`, a Python environment `mi_venv` (vLLM 0.32.0) and the data. Copy the folders out of this repository first. Some shell scripts also contain absolute paths of the machine they were written on; change those.

Prompts and model answers are not included, because they contain harmful text.
