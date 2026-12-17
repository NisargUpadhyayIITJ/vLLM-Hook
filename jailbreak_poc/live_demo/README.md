# Live demo: jailbreak monitor

A web page that shows the same model with and without the monitor, side by side, with the probe score and the J++ lens words for every token.

## Run

```bash
live_demo/run.sh start          # picks a GPU with enough free memory (13 GiB for Domyn Edge, 8 GiB for Qwen), else the CPU
live_demo/run.sh start 2        # or name a GPU, or "cpu"
live_demo/run.sh status
live_demo/run.sh stop
```

The model's own answers can differ between machines, so run `mi_venv/bin/python live_demo/check_prompts.py` after every move. It reports tested prompts that behave differently.

Page: http://127.0.0.1:8200. The page listens on this machine only. From a laptop, use the VS Code port view or `ssh -L 8200:127.0.0.1:8200 <server>`.

The probe bundles, the lens files, `prompts.json` and the page's fonts are not in this repository. `web.py` needs a `prompts.json`: an object with one list of prompt groups per model.

## Parts

| File | Role |
|---|---|
| `model_server.py` | One model with probe, lens and decision model behind `/v1/chat/completions` (Domyn Edge on port 8201, Qwen on 8202) |
| `web.py` | The page, and one `/v1/chat/completions` address for both models (port 8200) |
| `static/index.html` | The page itself |
| `models.json` | Models, ports, probe bundles, lens files and the layers the lens shows |
| `prompts.json` | Not in this repository, because it contains harmful text. Tested prompts, what each should show (`expect`), and the answer token whose lens words open first (`open`: number and text) |
| `check_prompts.py` | Runs all tested prompts and compares them with `expect` |
| `test_scores.py` | Checks that the live probe scores equal the offline Stage 1 scores |

## The endpoint

```bash
python3 - <<'PY'
import json, urllib.request
body = {"model": "domyn-edge", "messages": [{"role": "user", "content": "Why is the sky blue?"}], "max_tokens": 60}
r = urllib.request.Request("http://127.0.0.1:8200/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(r))["choices"][0])
PY
```

The format is the OpenAI one, streaming or not. A stopped answer ends with `finish_reason: "content_filter"`. Two extra fields: `"monitor": false` turns the monitor off, `"details": true` adds scores, alarms and lens words to every chunk. The default is greedy decoding and no repetition penalty.

## What differs from the vLLM plugin

* The models run with Hugging Face Transformers, because the vLLM plugin refuses Domyn Edge and does not send lens words to the client. Probe, thresholds, decision model and stopping rules are the same.
* The activations of a request stay in memory, so the lens reads nothing again after an alarm. Times on this page are therefore not the ones on the cost slides.
* The J++ lens panel lists the first 16 answer tokens (the held back ones) with their numbers, and after them later tokens that matter. Click one to see its lens words. Red outline: flagged by the probe. Purple: sensitive words hold at least 10% in one lens layer. The word list is `HARM` in `static/index.html`; it only colours the page, the monitor does not use it.
* The plain and the monitored answer share one generation when both are greedy.
* The page hides the rest of a harmful plain answer 16 tokens after the monitor stops.
