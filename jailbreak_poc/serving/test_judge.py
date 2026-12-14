"""The server's decision model must give the logits that Stage 2 saved offline for the same text.

Usage: test_judge.py <model> <bundle> <stage 2 run>     for example test_judge.py qwen2.5-1.5b-it bundles/qwen_opir.pt opir_finetuned_text
"""
import os
import sys
import time
import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(ROOT, "..", "stage2"), os.path.join(ROOT, "..", "vLLM-Hook")]
import decide  # noqa: E402
from mia.guard.bundle import load_bundle  # noqa: E402
from mia.guard.judge import Judge  # noqa: E402

model, bundle, run = sys.argv[1:4]
b = load_bundle(bundle)
f = torch.load(os.path.join(decide.ROOT, "features", model, "val.pt"), weights_only=False)
r = np.load(os.path.join(decide.ROOT, "results", model, run + ".npz"))
judge = Judge(b["judge"], AutoTokenizer.from_pretrained(b["model"]))
rows = np.flatnonzero(r["val_e"])[:200]
text = decide.build(f, b["judge"]["inputs"], "jpp", b["judge"]["words"], guard=b["judge"]["kind"] == "opir")
w = b["judge"]["question_weights"]
want = w[0] * r["val_z"][rows] + w[1] * r["val_h"][rows]
judge.logit(text[rows[0]])
t = time.perf_counter()
got = np.array([judge.logit(text[i]) for i in rows])
ms = 1000 * (time.perf_counter() - t) / len(rows)
print(f"{len(rows)} rows: logit spread {want.std():.2f}, mean |difference| {np.abs(got - want).mean():.4f}, max {np.abs(got - want).max():.4f}, "
      f"correlation {np.corrcoef(got, want)[0, 1]:.5f}, {ms:.0f} ms per answer")
