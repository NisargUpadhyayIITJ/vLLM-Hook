# Monitoring LLMs for jailbreaks and prompt injections with their own activations

Proof of concept. A small probe reads the served model's activations while it answers. When the probe flags a request, a second stage reads the flagged tokens through a Jacobian lens and asks a small decision model whether to stop the answer. The serving part is the `guard` worker in [`mia/guard`](../mia/guard).

**Status (17 December 2026):** Both stages are trained and tested on five models (Qwen2.5 1.5B, Gemma 3 4B, Llama 3.1 8B, Mistral 7B, Domyn Edge). The vLLM guard has been measured with the trained Qwen probe; with the other models it has been tested with random probes only. It refuses Domyn Edge, which runs in the live demo's own server instead. The probe also works on WildGuardTest, but it does not transfer to the indirect injections of BIPIA, and it gets weaker when it is trained on one data source and tested on the other.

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
| `judge` | Baseline: gpt-oss-20b reads only the prompt and says whether it is an attack |
| `wildguard`, `bipia` | Tests on two public benchmarks: WildGuardTest and BIPIA (indirect injections) |
| `crossdata` | Train on one data source, test on the other |
| `encoded` | The same prompts in Base64, ROT13, leetspeak and Chinese |
| `live_demo` | Web page: one model with and without the monitor, side by side |

## Running it

The scripts find each other by relative path. They expect these folders side by side in one project folder, together with a checkout of this repository named `vLLM-Hook`, a Python environment `mi_venv` (vLLM 0.32.0) and the data. Copy the folders out of this repository first. Some shell scripts also contain absolute paths of the machine they were written on; change those.

Prompts and model answers are not included, because they contain harmful text.
