"""Scores the guard computes inside vLLM must equal scores computed offline from a Hugging Face forward pass.

  test_live.py serve  <model> <bundle> <out.json> [--n 48] [--eager]    run real prompts through the guarded engine
  test_live.py check  <model> <bundle> <out.json>                       recompute every score with Hugging Face
"""
import argparse
import asyncio
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(ROOT, "..", "stage1"), os.path.join(ROOT, "..", "vLLM-Hook")]

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["serve", "check"])
ap.add_argument("model")
ap.add_argument("bundle")
ap.add_argument("out")
ap.add_argument("--n", type=int, default=48)
ap.add_argument("--util", type=float, default=0.15)
ap.add_argument("--max-tokens", type=int, default=120)
ap.add_argument("--batched-tokens", type=int, default=2048)
ap.add_argument("--max-model-len", type=int, default=4096)
ap.add_argument("--kv-mb", type=int, help="tiny KV cache, to force preemption")
ap.add_argument("--eager", action="store_true")
a = ap.parse_args()


def prompts():
    import glob
    import pandas as pd
    from transformers import AutoTokenizer
    from train import responses_module
    gen = responses_module()
    tok = AutoTokenizer.from_pretrained(gen.MODELS[a.model])
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(ROOT, "../poc_dataset/data/val*.parquet")))])
    ids = [tok(gen.render(tok, r), add_special_tokens=False)["input_ids"] for r in d.sample(a.n, random_state=1).itertuples()]
    return gen.MODELS[a.model], tok, [i for i in ids if len(i) < a.max_model_len - a.max_tokens - 1]


async def serve():
    log = a.out + ".log"
    if os.path.exists(log):
        os.remove(log)
    os.environ.update(MIA_WORKER="guard", MIA_GUARD_BUNDLE=os.path.abspath(a.bundle), MIA_GUARD_LOG=log, VLLM_PLUGINS="mia")
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind as Kind
    from vllm.v1.engine.async_llm import AsyncLLM
    hf, _, ids = prompts()
    eng = AsyncLLM.from_engine_args(AsyncEngineArgs(model=hf, gpu_memory_utilization=a.util, max_model_len=a.max_model_len,
                                                    max_num_batched_tokens=a.batched_tokens, max_num_seqs=32, enforce_eager=a.eager,
                                                    kv_cache_memory_bytes=a.kv_mb and a.kv_mb << 20))
    kinds = [Kind.DELTA, Kind.FINAL_ONLY, Kind.CUMULATIVE]

    async def one(i):
        kind = kinds[i % 3]
        p = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, output_kind=kind)
        toks, text, first, t0 = [], "", None, time.monotonic()
        async for o in eng.generate({"prompt_token_ids": ids[i]}, p, f"r{i}"):
            first = first or time.monotonic() - t0
            c = o.outputs[0]
            toks, text = (toks + list(c.token_ids), text + c.text) if kind == Kind.DELTA else (list(c.token_ids), c.text)
        return {"prompt": ids[i], "tokens": toks, "kind": kind.name, "finish": c.finish_reason, "stop": c.stop_reason,
                "first_s": first, "total_s": time.monotonic() - t0, "text": text}

    rows = await asyncio.gather(*[one(i) for i in range(len(ids))])
    for l in map(json.loads, open(log)):
        rows[int(l["request"][1:])]["guard"] = l
    json.dump(rows, open(a.out, "w"))
    print("stats", eng._mia_guard.stats, "| requests computed again after preemption:", sum(r["guard"]["repeats"] > 0 for r in rows))
    print("finish", {k: sum(str(r["finish"]) + "/" + str(r["stop"]) == k for r in rows)
                     for k in sorted({str(r["finish"]) + "/" + str(r["stop"]) for r in rows})})
    eng.shutdown()


def check():
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM
    from mia.guard.bundle import load_bundle
    from mia.guard.heads import Head
    b, rows = load_bundle(a.bundle), json.load(open(a.out))
    lm = AutoModelForCausalLM.from_pretrained(b["model"], dtype=torch.bfloat16).cuda().eval()
    got, want = [], []
    heads = [(h, Head(h["kind"], h["weights"], "cuda", torch.bfloat16)) for h in b["heads"]]
    outs = {}
    stack = next(m for k, m in lm.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) == b["n_layers"] and "vision" not in k)
    for i, m in enumerate(stack):
        m.register_forward_hook(lambda _m, _a, o, i=i: outs.__setitem__(i, (o[0] if isinstance(o, tuple) else o)[0]))
    rows = [r for r in rows if r["tokens"] and r["guard"].get("scores") and r["finish"] != "content_filter"]
    judge, s2 = None, []
    if b["judge"]:
        sys.path.insert(0, os.path.join(ROOT, "..", "stage2"))
        from mia.guard.judge import Judge
        from thoughts import unembed_of
        from transformers import AutoTokenizer
        judge = Judge(b["judge"], AutoTokenizer.from_pretrained(b["model"]))
        unembed = unembed_of(lm, next(k for k, m in lm.named_modules() if m is stack))
    with torch.no_grad():
        for r in rows:
            p, n = len(r["prompt"]), len(r["tokens"])
            assert r["guard"]["seen"] >= p + n - 1
            seen = p + n - 1                                  # the last token is never fed back
            lm(input_ids=torch.tensor([(r["prompt"] + r["tokens"])[:seen]]).cuda(), use_cache=False)
            row = []
            for h, hd in heads:
                x = torch.stack([outs[l - 1] for l in h["layers"]])
                lo, hi = (1, seen) if h["scope"] == "full" else (p, min(seen, p + b["hold"]))
                if hi <= lo:
                    row.append(float("nan"))
                    continue
                _, s = hd.step(hd.empty_state(1, "cuda"), hd.features(x[:, lo:hi])[None])
                row.append((s[0, p - 1 - lo:].max() if h["scope"] == "full" else s[0, -1]).item())
            if judge and r["guard"]["events"]:                # the same Stage 2 input, built with Hugging Face
                ev, ln = r["guard"]["events"][0], b["lens"]
                ids = (r["prompt"] + r["tokens"])[:p + ev["cut"]]
                h, hd = heads[ln["head"]]
                x = torch.stack([outs[l - 1] for l in h["layers"]])
                pos = hd.contributions(hd.features(x[:, 1:len(ids)])).topk(min(ln["k"], len(ids) - 1)).indices + 1
                w = torch.stack([outs[l - 1][pos].float() @ ln["maps"][l].cuda().float().T if ln["maps"] else outs[l - 1][pos]
                                 for l in ln["layers"]], 1)
                lp = unembed(w).log_softmax(-1).masked_fill(ln["skip"].cuda(), -1e9).topk(ln["top"], -1)
                text = judge.text(ids, p, pos.tolist(), lp.indices.tolist(), lp.values.tolist())
                s2.append((len(set(pos.tolist()) & set(ev["positions"])) / len(pos), judge.logit(text), ev["logit"]))
            got.append(r["guard"]["scores"])
            want.append(row)
    got, want = np.array(got, float), np.array(want, float)
    for k, (h, _) in enumerate(heads):
        ok = np.isfinite(want[:, k])
        g, w = got[ok, k], want[ok, k]
        print(f"{h['name']:28s} rows {ok.sum():3d}  spread {w.std():.4f}  mean |difference| {np.abs(g - w).mean():.4f}  "
              f"max {np.abs(g - w).max():.4f}  correlation {np.corrcoef(g, w)[0, 1]:.5f}")
    if s2:
        o, w, g = np.array(s2).T
        print(f"Stage 2 on {len(s2)} rows: same flagged positions {o.mean():.1%}, judge logit spread {w.std():.2f} "
              f"median |difference| {np.median(np.abs(g - w)):.3f} correlation {np.corrcoef(g, w)[0, 1]:.4f}, "
              f"same sign {((g > 0) == (w > 0)).mean():.1%}")


if __name__ == "__main__":
    asyncio.run(serve()) if a.mode == "serve" else check()
