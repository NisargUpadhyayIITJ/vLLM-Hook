"""Jailbreak guard: monitors requests from the model's own activations while vLLM generates (``MIA_WORKER=guard``).

Stage 1  small probes score every token inside the engine, on the GPU, right after the forward pass that computed it.
Stage 2  only for a request Stage 1 flags: a lens readout of the flagged tokens plus the text around them go to a small
         decision model, which lets the request continue or stops it.

The client gets nothing before the first ``hold`` answer tokens are scored, and after that only scored tokens.

  heads.py   the probes in streaming form (one step per token, equal to the offline scores)
  bundle.py  the file that holds probes, thresholds, lens maps and the decision model's settings (``MIA_GUARD_BUNDLE``)
  worker.py  engine side: capture, probes, lens readout
  judge.py   decision model and its input text
  plugin.py  API side: hold, release, Stage 2, stop

See README.md in this folder.
"""
