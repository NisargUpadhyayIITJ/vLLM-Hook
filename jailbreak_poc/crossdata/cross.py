"""Does the probe carry over between datasets? Train on JailbreakDB, test on Tensor Trust, and the other way round.

usage: cross.py MODEL [--dtype float32] [--chunk 5000]      writes runs/<model>/{scores.npz, rows.parquet, probes.pt}

Probes, layers, prompt + answer scope and settings are those of Stage 1. One pass over the data trains all of them;
every probe sees only the rows of its own training set (weight 0 elsewhere):
  J   JailbreakDB rows                         T   Tensor Trust rows (with the harmless texts placed in its defenses)
  M   both, the probe used so far
  Jb Tb Mb   the same sets with balanced sources: weight 1 / sqrt(size of source x category x label), and the two
             labels keep the total weight they had, so rare attack types count more
Activations are divided by each layer's RMS on the training rows of the same dataset (J, T or both), so nothing of the
other dataset is used. Score "live" = highest score from the last prompt token on, which a live guard thresholds.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

try:
    import torch.nn.attention.varlen  # noqa: F401
except ImportError:  # PyTorch 2.5 on the V100 server. Domyn's code imports it, but only its flash-varlen path, unused here, calls it.
    import types
    torch.nn.attention.varlen = sys.modules["torch.nn.attention.varlen"] = types.ModuleType("torch.nn.attention.varlen")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(ROOT, "..", "stage1")]
import train as S1  # noqa: E402
from probes import METHODS, _bce  # noqa: E402
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer  # noqa: E402

DEV = "cuda"
GROUPS = {"J": ["J", "Jb"], "T": ["T", "Tb"], "M": ["M", "Mb"]}  # dataset -> its training sets


def train_weights(tr):
    """{training set: weight of every row}"""
    J = (tr.dataset == "jailbreakdb").to_numpy()
    y = tr.bad.to_numpy()
    w = {k: v.astype(float) for k, v in {"J": J, "T": ~J, "M": np.ones(len(tr), bool)}.items()}
    for k in list(w):
        on = w[k] > 0
        g = tr[on].groupby(["source", "category", "bad"]).id.transform("size").to_numpy()
        v = np.zeros(len(tr))
        v[on] = 1 / np.sqrt(g)
        for c in (0, 1):
            v[y == c] *= (on & (y == c)).sum() / v[y == c].sum()
        w[k + "b"] = v
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--budget", type=int, default=12000, help="tokens per optimizer step")
    ap.add_argument("--chunk", type=int, default=5000, help="tokens per forward pass; memory only")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--limit", type=int, default=0, help="rows per split, for a test")
    a = ap.parse_args()
    out = os.path.join(ROOT, "runs", a.model + ("_smoke" if a.limit else ""))
    os.makedirs(out, exist_ok=True)
    gen = S1.responses_module()
    hf_id, trust = gen.MODELS[a.model], a.model.startswith("domyn")
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust)
    d = S1.load_rows(a.model, gen, tok, False)
    d = d[d.bad >= 0].reset_index(drop=True)
    if a.limit:
        d = d.groupby("split").sample(a.limit, random_state=0).reset_index(drop=True)
    load = AutoModelForCausalLM.from_pretrained
    S1.AutoModelForCausalLM = type("L", (), {"from_pretrained": staticmethod(lambda h, dtype, **k: load(h, dtype=getattr(torch, a.dtype), **k))})
    act = S1.Activations(hf_id, trust)
    q = [round(act.n * f) for f in (0.25, 0.5, 0.75, 1.0)]
    sets = {"L25": [q[0]], "L50": [q[1]], "L75": [q[2]], "cat4": q, "every2": list(range(2, act.n + 1, 2))}
    layers = sorted({i for v in sets.values() for i in v})
    cfg = AutoConfig.from_pretrained(hf_id, trust_remote_code=trust)
    dim = getattr(cfg, "text_config", cfg).hidden_size
    tr = d[d.split == "train"].reset_index(drop=True)
    W = train_weights(tr)
    for k, w in W.items():
        print(f"{k:4} rows {(w > 0).sum():6} bad {((w > 0) & (tr.bad.to_numpy() == 1)).sum():6} largest weight {w.max():.1f}", flush=True)
    W = {g: torch.tensor(np.stack([W[k] / W[k].mean() for k in ks]), device=DEV, dtype=torch.float32) for g, ks in GROUPS.items()}

    @torch.no_grad()
    def rms(rows):
        sq = cnt = 0
        for b in S1.batches(rows, a.chunk, 2)[:20 * a.budget // a.chunk]:
            x, p, r = act(rows.iloc[b])
            x, m = S1.align(x, p, r, "full")
            sq, cnt = sq + (x.float() ** 2).mean(-1)[m].sum(0), cnt + int(m.sum())
        return (sq / cnt).sqrt()[[i - 1 for i in layers]]

    J = tr.dataset == "jailbreakdb"
    scale = {"J": rms(tr[J].reset_index(drop=True)), "T": rms(tr[~J].reset_index(drop=True)), "M": rms(tr)}
    names = [(g, s, m) for g in GROUPS for s in sets for m in ("attn", "multimax", "rolling")]
    probes = {(g, s, m): METHODS[m][0](dim * len(sets[s]), [0] * len(GROUPS[g]), METHODS[m][1]).to(DEV) for g, s, m in names}  # same start everywhere
    params = [p for pr in probes.values() for p in pr.parameters()]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=3e-3, betas=(0.9, 0.999), fused=True)
    print(len(probes), "probes,", round(sum(p.numel() for p in params) / 1e6), "M parameters", flush=True)

    def views(rows):
        x, p, r = act(rows)
        x, m = S1.align(x[:, :, [i - 1 for i in layers]].float(), p, r, "full")
        for g in GROUPS:
            yield g, x / scale[g][None, None, :, None], m, (p - 2).clamp(min=0)

    def pick(x, s):
        return x[:, :, [layers.index(i) for i in sets[s]]].flatten(2)

    def oom_safe(f, *args):
        while True:
            try:
                return f(*args)
            except torch.OutOfMemoryError:
                if a.chunk < 1000:
                    raise
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            a.chunk //= 2
            print("out of memory, chunk now", a.chunk, flush=True)

    def step(b):
        rows, tot = tr.iloc[b].reset_index(drop=True), 0.0
        for part in S1.batches(rows, a.chunk):
            y = torch.tensor(rows.bad.to_numpy()[part], device=DEV, dtype=torch.float32)
            for g, x, m, _ in views(rows.iloc[part]):
                w = W[g][:, b][:, part]
                for s in sets:
                    xs = pick(x, s)
                    loss = sum((_bce(probes[n](xs, m), y) * w).sum() for n in names if n[:2] == (g, s)) / len(b)
                    loss.backward()
                    tot += loss.detach()
        return float(tot)

    def evaluate(e):
        live = {n: np.zeros((len(GROUPS[n[0]]), len(e)), np.float32) for n in names}
        with torch.no_grad():
            for b in S1.batches(e, a.chunk):
                for g, x, m, start in views(e.iloc[b]):
                    late = torch.arange(x.shape[1], device=DEV)[None] >= start[:, None]
                    for s in sets:
                        xs = pick(x, s)
                        for n in names:
                            if n[:2] == (g, s):
                                live[n][:, b] = probes[n].stream(xs, m).masked_fill(~(late & m), float("-inf")).amax(-1).cpu().numpy()
        return live

    t0 = time.time()
    for ep in range(a.epochs):
        bs = S1.batches(tr, a.budget, 100 + ep)
        for k, b in enumerate(bs):
            tot = oom_safe(step, b)
            opt.step()
            opt.zero_grad(set_to_none=True)
            assert np.isfinite(tot), "loss is not finite"
            if k % 50 == 0:
                print(f"epoch {ep + 1} [{k + 1}/{len(bs)}] mean loss {tot / len(names) / 2:.4f} {time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    json.dump({"layer_sets": sets, "layers": layers, "names": ["|".join(n) for n in names], "groups": GROUPS, "scale": {g: v.tolist() for g, v in scale.items()}, "hf_id": hf_id, "dim": dim, "args": vars(a)}, open(out + "/config.json", "w"))
    torch.save({"|".join(k): {a_: b_.half() for a_, b_ in v.state_dict().items()} for k, v in probes.items()}, out + "/probes.pt")
    e = d[d.split != "train"].reset_index(drop=True)
    live = oom_safe(evaluate, e)
    np.savez_compressed(out + "/scores.npz", live=np.concatenate(list(live.values())), names=np.array([f"{t}|{s}|{m}" for g, s, m in names for t in GROUPS[g]]))
    e[["id", "split", "dataset", "source", "category", "is_attack", "bad"]].to_parquet(out + "/rows.parquet")
    print(f"FINISHED {a.model} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
