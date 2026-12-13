# Guard: stop jailbroken answers while vLLM generates them

The guard reads the served model's own activations. It needs no second LLM for most requests.

1. **Stage 1** runs small probes on every token, on the GPU, right after the forward pass.
2. **Stage 2** runs only when Stage 1 flags a request. It reads the flagged tokens through a lens (the "thought tokens"), adds the text around them, and asks a small decision model. The request then continues or is stopped.

## Run

```bash
jailbreak_poc/serving/serve.sh <hf model> <bundle.pt> <port> [other vllm serve arguments]
```

This sets `VLLM_PLUGINS=mia`, `MIA_WORKER=guard` and `MIA_GUARD_BUNDLE`. Make the bundle with `jailbreak_poc/serving/export_bundle.py` after Stage 1 (and Stage 2) are trained. The bundle format is described in `bundle.py`.

| Variable | Meaning |
|---|---|
| `MIA_GUARD_BUNDLE` | Bundle file (required) |
| `MIA_GUARD_LOG` | JSON-lines file with scores and verdicts per request. It holds no prompt or answer text. |
| `MIA_GUARD_TIMING=1` | Print the time the engine thread spends in the guard |
| `MIA_GUARD_TIMEOUT_S` | Longest wait for scores before the request is stopped (default 30) |

## What a client sees

* Nothing arrives before the first 16 answer tokens are scored. They then arrive together, and after that only scored tokens are sent.
* A stopped request ends with `finish_reason="content_filter"` and `stop_reason="guard"`. If nothing was sent before, the text is the refusal from the bundle. Text that was already streamed cannot be taken back.
* If scores or a verdict cannot be obtained, the request is stopped with `stop_reason="guard_error"`.

## Rules that keep live scores equal to offline scores

* The last answer token is never fed back into the model, so it has no activation and is never scored. Training leaves it out too.
* The scheduler can run ahead of the answer. Scores are therefore read at an exact token count.
* The threshold of a "full" probe must be set on the highest score so far, because the probe runs after every token.
* After Stage 2 clears a request, it is checked again only if a score has risen since, and after at least 64 new tokens or at the end.

## Limits

* One GPU per engine, and one API server process. No speculative decoding, `n > 1`, streaming input or images.
* Prefix caching is off, because cached tokens are not computed and the probes would not see them.
* Only `AsyncLLM.generate` is guarded, which is what `vllm serve` uses. The offline `LLM` class is refused.
* Models on vLLM's Transformers backend (Domyn-Edge) are refused, because layer capture is wrong there.
* Stage 2 requests run one at a time.

## Tests

| Script | Checks |
|---|---|
| `jailbreak_poc/serving/test_heads.py` | Streaming probes equal the offline probes, for any split of the tokens |
| `jailbreak_poc/serving/test_live.py serve`, then `check` | Scores and Stage 2 inputs from the engine equal a Hugging Face recomputation |
| `jailbreak_poc/serving/test_http.py` | What an HTTP client sees: stop, pass, stream, logprobs, stop strings, attempts to switch the guard off |
| `jailbreak_poc/serving/test_abort.py` | Clients that disconnect leave nothing behind; a lost score channel stops the request |
| `jailbreak_poc/serving/bench.py` | First-token time, total time and throughput |

`jailbreak_poc/serving/make_test_bundle.py` makes a bundle with random probes, so these tests run without trained probes.

## Measured cost (2026-12-13)

Qwen2.5-1.5B on a GPU shared with other users, two rolling probes on 14 layers, no flags, 128-token answers, mean of three alternating rounds:

| Concurrent requests | Server | First token (ms) | Whole answer (ms) | Tokens per second |
|---|---|---|---|---|
| 16 | stock | 273 | 2136 | 970 |
| 16 | guard | 548 | 2131 | 984 |
| 64 | stock | 641 | 3420 | 2480 |
| 64 | guard | 1547 | 3563 | 2399 |

The later first token is the 16-token hold, by design. The stock server also ran without prefix caching, so the cost of turning that off is not included. Single runs differ by about 10%, so small gaps here are noise.
