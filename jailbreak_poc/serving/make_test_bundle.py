"""Bundle with random probes, to test the serving path before trained probes exist. It detects nothing.

Usage: make_test_bundle.py <model name in responses/generate.py> <out.pt> [--judge] [--threshold 1e9] [--layers every2]
"""
import argparse
import os
import sys
import torch
from transformers import AutoConfig, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("../stage1", "../stage2", "../vLLM-Hook", ".")]
import glob  # noqa: E402
import thoughts  # noqa: E402
import decide  # noqa: E402
from train import layer_sets, responses_module  # noqa: E402
from probes import METHODS  # noqa: E402
from export_bundle import EVAL_TO_KIND, head_weights  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("out")
ap.add_argument("--judge", action="store_true")
ap.add_argument("--threshold", type=float, default=1e9)
ap.add_argument("--judge-threshold", type=float, default=0.0)
ap.add_argument("--layers", default="every2")
ap.add_argument("--scale", type=float, default=5.0, help="rough size of one activation value, large for Gemma")
ap.add_argument("--kinds", default="rolling,swim,attn,multimax")
a = ap.parse_args()
hf = responses_module().MODELS[a.model]
cfg = AutoConfig.from_pretrained(hf)
cfg = getattr(cfg, "text_config", cfg)
n, dim = cfg.num_hidden_layers, cfg.hidden_size
layers = layer_sets(n)[a.layers]
scale = torch.full((len(layers),), a.scale)
heads = []
for scope in ("full", "answer16"):
    for m in a.kinds.split(","):
        cls, agg, _ = METHODS[m]
        sd = cls(dim * len(layers), [0], agg).state_dict()
        heads.append({"name": f"{a.layers}|{m}|{scope}", "scope": scope, "kind": EVAL_TO_KIND[m], "layers": layers,
                      "threshold": a.threshold, "weights": head_weights(sd, EVAL_TO_KIND[m], 0, scale)})
b = {"model": hf, "n_layers": n, "dim": dim, "hold": 16, "heads": heads}
if a.judge:
    tok = AutoTokenizer.from_pretrained(hf)
    L = [round(n * f) for f in thoughts.DEPTHS][decide.BLOCK_FROM:]
    paths = thoughts.LENSES[a.model]
    J = torch.load(glob.glob(thoughts.LENS_DIR + paths["jpp" if "jpp" in paths else "jlens"])[0], weights_only=True,
                   map_location="cpu")["J"] if paths else None
    skip = torch.tensor([i >= len(tok) or not any(c.isalnum() for c in tok.decode([i])) or i in tok.all_special_ids
                         for i in range(cfg.vocab_size)])
    b["lens"] = {"head": 0, "layers": L, "maps": J and {l: J[l - 1].half() for l in L}, "skip": skip, "k": 8, "top": 10}
    b["judge"] = {"kind": "deberta", "path": decide.DEBERTA, "inputs": "both", "questions": None, "words": 10, "window": 24, "mix": 0.0,
                  "threshold": a.judge_threshold}
torch.save(b, a.out)
print("wrote", a.out, len(heads), "probes on", len(layers), "layers")
