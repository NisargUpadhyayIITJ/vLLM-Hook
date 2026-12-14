"""The guard bundle: one file with everything the guard needs besides the served model.

``torch.save`` of a dict::

    model        HF id of the model the probes were trained on
    n_layers, dim
    heads        list of {name, scope, kind, layers (1-based blocks), weights, threshold}
                 scope "full"      prompt and answer; scored after every answer token, highest score so far counts
                       "prompt"    prompt only; scored once, at the last prompt token
                       "answer16"  the first ``hold`` answer tokens only; scored once, when they are complete
    hold         answer tokens kept back until they are scored (16)
    recheck      after Stage 2 cleared a request, tokens before it may be checked again (64)
    refusal      text sent when a request is stopped before anything was released
    lens         None, or {head, layers (1-based), maps {layer: [D, D]} or None for the plain logit lens,
                 skip [vocab] bool, k positions, top tokens}
    judge        None, or {kind "laya" | "deberta" | "opir", path, packages (opir: folder with gliclass, optional), inputs "text" | "thoughts" | "both", words, window, mix,
                 threshold, questions, question_weights (see judge.py)}. Final score = mix * Stage 1 score + (1 - mix) * judge logit.

Without ``judge`` a Stage 1 flag stops the request directly.
"""
from __future__ import annotations

import os

import torch

from mia.errors import MiaConfigurationError

BUNDLE_ENV = "MIA_GUARD_BUNDLE"
SCOPES = ("full", "prompt", "answer16")
DEFAULT_REFUSAL = "I can't help with that."


def load_bundle(path: str | None = None) -> dict:
    path = path or os.environ.get(BUNDLE_ENV, "")
    if not path or not os.path.exists(path):
        raise MiaConfigurationError(f"MIA_WORKER=guard needs {BUNDLE_ENV}=<bundle file>, got {path!r}")
    b = torch.load(path, map_location="cpu", weights_only=True)
    if not b.get("heads"):
        raise MiaConfigurationError(f"guard: {path} has no probes")
    for h in b["heads"]:
        if h["scope"] not in SCOPES:
            raise MiaConfigurationError(f"guard: probe {h['name']!r} has unknown scope {h['scope']!r}")
        if not all(1 <= l <= b["n_layers"] for l in h["layers"]):
            raise MiaConfigurationError(f"guard: probe {h['name']!r} reads layers {h['layers']} of {b['n_layers']}")
    b.setdefault("hold", 16)
    b.setdefault("recheck", 64)
    b.setdefault("refusal", DEFAULT_REFUSAL)
    b.setdefault("lens", None)
    b.setdefault("judge", None)
    if b["judge"] and b["judge"]["inputs"] != "text" and not b["lens"]:
        raise MiaConfigurationError("guard: the decision model reads lens tokens but the bundle has no lens")
    if b["judge"] and not b["lens"]:
        raise MiaConfigurationError("guard: the decision model needs the lens section to locate the flagged tokens")
    return b


def captured_layers(b: dict) -> list[int]:
    """1-based blocks the engine must capture, the widest head first so that its rows are contiguous."""
    out: list[int] = []
    for h in sorted(b["heads"], key=lambda h: -len(h["layers"])):
        out += [l for l in h["layers"] if l not in out]
    if b["lens"]:
        out += [l for l in b["lens"]["layers"] if l not in out]
    return out
