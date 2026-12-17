"""Cost for one user: every prompt goes to each server in turn, one request at a time, so load from other GPU users hits all alike.

Usage: bench_single.py <out.csv> <requests> <label>=<port> [<label>=<port> ...]
Prompts and settings as bench.py --natural: harmless validation prompts, at most 128 answer tokens, greedy.
"""
import glob
import json
import os
import sys
import time
import pandas as pd
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
out, N, servers = sys.argv[1], int(sys.argv[2]), [a.split("=") for a in sys.argv[3:]]
sys.path.insert(0, os.path.join(ROOT, "..", "stage1"))
from transformers import AutoTokenizer  # noqa: E402
from train import responses_module  # noqa: E402

gen = responses_module()
tok = AutoTokenizer.from_pretrained(gen.MODELS["qwen2.5-1.5b-it"])
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(ROOT, "../poc_dataset/data/val*.parquet")))])
d = d[d.category.str.startswith("benign")]
ids = [tok(gen.render(tok, r), add_special_tokens=False)["input_ids"] for r in d.sample(700, random_state=2).itertuples()]
ids = [i for i in ids if len(i) < 3000][:N]
S = requests.Session()


def one(port, p):
    body = {"model": gen.MODELS["qwen2.5-1.5b-it"], "prompt": p, "max_tokens": 128, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    t0, first, last, n, end = time.perf_counter(), None, None, 0, None
    with S.post(f"http://127.0.0.1:{port}/v1/completions", json=body, stream=True) as r:
        r.raise_for_status()
        for l in r.iter_lines():
            if l.startswith(b"data: {"):
                e = json.loads(l[6:])
                if e.get("usage"):
                    n = e["usage"]["completion_tokens"]
                if e["choices"]:
                    last = time.perf_counter()
                    first = first or last
                    end = e["choices"][0].get("finish_reason") or end
    return dict(prompt_tokens=len(p), first_ms=1e3 * (first - t0), total_ms=1e3 * (last - t0), tokens=n, stopped=end == "content_filter")


for p in ids[:5]:
    for _, port in servers:
        one(port, p)
rows = []
for i, p in enumerate(ids):
    for k in range(len(servers)):
        label, port = servers[(i + k) % len(servers)]
        rows.append(dict(request=i, label=label, **one(port, p)))
pd.DataFrame(rows).to_csv(out, index=False)
print("done", len(ids))
