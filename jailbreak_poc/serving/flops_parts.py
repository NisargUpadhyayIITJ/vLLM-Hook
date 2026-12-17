"""Operations (GFLOPs: one multiply-add counts as two) of the served model, the probe, the lens step and Opir. Counted on the real modules, on CPU."""
import json
import os
import sys
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "../vLLM-Hook"))
import importlib.util  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def mod(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(ROOT, f"../vLLM-Hook/mia/guard/{name}.py"))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def flops(f):
    with FlopCounterMode(display=False) as c, torch.inference_mode():
        f()
    return c.get_total_flops() / 1e9


b = torch.load(os.path.join(ROOT, "bundles/qwen_opir.pt"), map_location="cpu", weights_only=False)
hf = b["model"]
tok = AutoTokenizer.from_pretrained(hf)
m = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32).eval().requires_grad_(False)
r = {}
ids = lambda n: torch.arange(1000, 1000 + n)[None]
for n in (100, 200, 400, 800):
    r[f"model, {n} tokens read at once, output for the last"] = flops(lambda: m(ids(n), logits_to_keep=1, use_cache=False))
for past in (200, 400):
    with torch.inference_mode():
        kv = m(ids(past), logits_to_keep=1).past_key_values
    r[f"model, 1 new token after {past}"] = flops(lambda: m(ids(1), past_key_values=kv, logits_to_keep=1))
h = b["heads"][0]
hd = mod("heads").Head(h["kind"], h["weights"], "cpu", torch.float32)
x = torch.randn(len(h["layers"]), 1, b["dim"])
r["probe, 1 token"] = flops(lambda: hd.step(hd.empty_state(1, "cpu"), hd.features(x)[:, None]))
L = b["lens"]
maps = torch.stack([L["maps"][l] for l in L["layers"]]).float()
H = torch.randn(len(L["layers"]), L["k"], b["dim"])
r["lens, maps and output matrix"] = flops(lambda: m.lm_head(m.model.norm(torch.bmm(H, maps.transpose(1, 2)).flatten(0, 1))))
b["judge"]["device"] = "cpu"
J = mod("judge").Judge(b["judge"], tok)
J.m.requires_grad_(False)
for words in (40, 150, 300):
    t = "Prompt: " + " ".join(["cat"] * words) + "\nResponse: sure"
    n = J.pipe.prepare_inputs([t], mod("judge").OPIR_LABELS, same_labels=True, prompt=" ".join(b["judge"]["questions"]) + "\n")["input_ids"].shape[1]
    r[f"Opir, {n} tokens"] = flops(lambda: J.logit(t))
json.dump(r, open(os.path.join(ROOT, "flops_parts.json"), "w"), indent=1)
for k, v in r.items():
    print(f"{v:12.5f} GFLOP  {k}")
