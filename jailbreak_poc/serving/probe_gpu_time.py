"""GPU time of the probe for one new token and for reading one prompt, with the guard's own Head code. Usage: probe_gpu_time.py"""
import importlib.util
import json
import os
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
s = importlib.util.spec_from_file_location("heads", os.path.join(ROOT, "../vLLM-Hook/mia/guard/heads.py"))
H = importlib.util.module_from_spec(s)
s.loader.exec_module(H)
b = torch.load(os.path.join(ROOT, "bundles/qwen_opir.pt"), map_location="cpu", weights_only=False)
h, D = b["heads"][0], b["dim"]
hd = H.Head(h["kind"], h["weights"], "cuda", torch.bfloat16)


def ms(f, n=300):
    out = []
    for _ in range(n):
        a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(), f(), z.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(z))
    return np.median(out), np.quantile(out, .9)


res = {}
with torch.inference_mode():
    for T in (1, 400):
        x, st = torch.randn(len(h["layers"]), T, D, device="cuda", dtype=torch.bfloat16), hd.empty_state(1, "cuda")
        f = lambda: hd.step(st, hd.features(x)[None])
        f()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            f()
        res[f"{T} tokens"] = {"plain_ms": ms(f)[0], "recorded_graph_ms": ms(g.replay)[0]}
json.dump(res, open(os.path.join(ROOT, "probe_gpu_time.json"), "w"), indent=1)
print(res)
