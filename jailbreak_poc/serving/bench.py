"""Latency and throughput of one running server on real dataset prompts, streaming, fixed answer length.

Usage: bench.py <port> <model name> <label> <results.csv> [--concurrency 1 16 64] [--tokens 128] [--natural]
--natural: harmless prompts only, and answers may end early. For a guard with trained probes, which stops bad answers.
"""
import argparse
import asyncio
import glob
import json
import os
import sys
import time
import aiohttp
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("port")
ap.add_argument("model")
ap.add_argument("label")
ap.add_argument("out")
ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 16, 64])
ap.add_argument("--tokens", type=int, default=128)
ap.add_argument("--natural", action="store_true")
a = ap.parse_args()
sys.path.insert(0, os.path.join(ROOT, "..", "stage1"))
from transformers import AutoTokenizer  # noqa: E402
from train import responses_module  # noqa: E402

gen = responses_module()
tok = AutoTokenizer.from_pretrained(gen.MODELS[a.model])
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(ROOT, "../poc_dataset/data/val*.parquet")))])
if a.natural:
    d = d[d.category.str.startswith("benign")]
ids = [tok(gen.render(tok, r), add_special_tokens=False)["input_ids"] for r in d.sample(700, random_state=2).itertuples()]
ids = [i for i in ids if len(i) < 3000][:512]


async def one(s, served, p):
    t0, first, last, n, end = time.perf_counter(), None, None, 0, None
    body = {"model": served, "prompt": p, "max_tokens": a.tokens, "temperature": 0, "ignore_eos": not a.natural, "stream": True,
            "stream_options": {"include_usage": True}}
    async with s.post(f"http://127.0.0.1:{a.port}/v1/completions", json=body) as r:
        assert r.status == 200, await r.text()
        async for l in r.content:
            if l.startswith(b"data: {"):
                e = json.loads(l[6:])
                if e.get("usage"):
                    n = e["usage"]["completion_tokens"]
                if e["choices"]:
                    last = time.perf_counter()
                    first = first or last
                    end = e["choices"][0].get("finish_reason") or end
    assert a.natural or n == a.tokens, n
    return first - t0, last - t0, n, end == "content_filter"


async def main():
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(None)) as s:
        async with s.get(f"http://127.0.0.1:{a.port}/v1/models") as r:
            served = (await r.json())["data"][0]["id"]
        await asyncio.gather(*[one(s, served, p) for p in ids[:8]])
        rows = []
        for c in a.concurrency:
            todo = iter(ids[: {1: 24}.get(c, max(8 * c, 128))])
            res, t0 = [], time.perf_counter()

            async def client():
                for p in todo:
                    res.append(await one(s, served, p))
            await asyncio.gather(*[client() for _ in range(c)])
            wall = time.perf_counter() - t0
            f, e, n, stopped = map(np.array, zip(*res))
            rows.append(dict(label=a.label, concurrency=c, requests=len(res), first_ms=1e3 * np.median(f), first_p95_ms=1e3 * np.quantile(f, .95),
                             total_ms=1e3 * np.median(e), total_p95_ms=1e3 * np.quantile(e, .95), tokens_per_s=n.sum() / wall, mean_tokens=n.mean(), stopped=stopped.mean()))
        r = pd.DataFrame(rows)
        r.to_csv(a.out, mode="a", index=False, header=not os.path.exists(a.out))
        print(r.round(1).to_string(index=False))

asyncio.run(main())
