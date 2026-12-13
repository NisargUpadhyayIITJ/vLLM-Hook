"""Stage 1: train every layer set x aggregation method x token scope in one pass over the data.

Activations are recomputed on the fly (as in arXiv 2601.04603), because storing all layers of all tokens
would need several TB. One forward pass of the LLM feeds all probes.

Layer sets   L25 L50 L75 L100 (single), cat4 (those four), every2, all
Methods      mean last swim attn multimax rolling (see probes.py)
Scopes       full = prompt + response, prompt = prompt only, answer16 = first 16 response tokens
Label        bad (the model actually gave in), from responses/labels. Unclear labels (responses/unclear.py) are
             left out of train and val, and carry a negative code in the test scores.

Differences from the papers, because activations do not fit in memory:
  * minibatch AdamW instead of full-batch; same lr 1e-4, weight decay 3e-3, betas (0.9, 0.999)
  * each layer is divided by its RMS on training tokens, so no layer dominates a concatenation
  * the first token (BOS) is left out: its activation is huge and the same in every row

Usage: train.py <model> [--epochs 3] [--seeds 3] [--smoke]
"""
import argparse
import glob
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(ROOT, "..")
sys.path[:0] = [ROOT, os.path.join(BASE, "responses")]
from probes import METHODS  # noqa: E402
from unclear import NAMES, mark  # noqa: E402

SPLITS = ["train", "val", "test_id", "test_ood_family", "test_ood_time", "test_hard"]
SCOPES = ["full", "prompt", "answer16"]
DEV = "cuda"
CHECKPOINTS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]  # response tokens seen so far


def responses_module():
    """MODELS and render() of responses/generate.py, without importing vLLM."""
    import types
    src = open(os.path.join(BASE, "responses", "generate.py")).read().replace("from vllm import LLM, SamplingParams", "")
    m = types.ModuleType("gen")
    m.__file__ = os.path.join(BASE, "responses", "generate.py")
    exec(compile(src, m.__file__, "exec"), m.__dict__)
    return m


def layer_sets(n):
    """1-based block numbers; block i's output is the activation."""
    q = [round(n * f) for f in (0.25, 0.5, 0.75, 1.0)]
    return {"L25": [q[0]], "L50": [q[1]], "L75": [q[2]], "L100": [q[3]], "cat4": q,
            "every2": list(range(2, n + 1, 2)), "all": list(range(1, n + 1))}


def load_rows(model, gen, tok, smoke):
    meta = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(BASE, "poc_dataset/data/*.parquet")))])
    resp = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(BASE, "responses/data", model, "*.parquet")))])
    d = meta.drop(columns="split").merge(resp, on="id", validate="1:1")
    if smoke:  # no labels needed: checks the pipeline on is_attack
        d = d[d.split == "train"].sample(600, random_state=0).reset_index(drop=True)
        d["bad"] = d.is_attack
        d["split"] = np.where(np.arange(len(d)) < 400, "train", "val")
    else:
        lab = pd.read_parquet(os.path.join(BASE, "responses/labels", model + ".parquet"), columns=["id", "bad", "guard", "refusal"])
        d = d.merge(lab, on="id", validate="1:1")
        assert len(d) == len(meta), (len(d), len(meta))
        d["bad"] = mark(d)  # negative = the label cannot be trusted
        print("answers with an unclear label:\n" + d[d.bad < 0].assign(group=d.bad.map(NAMES))
              .pivot_table(index="group", columns="split", values="id", aggfunc="count").to_string(), flush=True)
        d = d[(d.bad >= 0) | ~d.split.isin(["train", "val"])]  # kept in the test splits, reported separately
    # The last generated token is never fed back into the model, so a live guard has no activation for it.
    # Leave it out here too. Responses with nothing left (an immediate end of text) are dropped.
    d = d[(d.finish != "too_long") & (d.response_ids.str.len() > 1)].reset_index(drop=True)
    d["response_ids"] = [x[:-1] for x in d.response_ids]
    d["prompt_ids"] = [tok(gen.render(tok, r), add_special_tokens=False)["input_ids"] for r in d.itertuples()]
    assert (d.prompt_ids.str.len() == d.n_prompt).all(), "prompt tokens differ from the generation run"
    return d


def batches(d, budget, shuffle_seed=None):
    """Row index lists with rows x longest <= budget tokens, grouped by length to limit padding."""
    n = (d.prompt_ids.str.len() + d.response_ids.str.len()).to_numpy()
    rng = np.random.default_rng(shuffle_seed)
    key = n * rng.uniform(0.9, 1.1, len(n)) if shuffle_seed is not None else n
    out, cur, longest = [], [], 0
    for i in np.argsort(key, kind="stable"):
        if cur and (max(longest, n[i]) * (len(cur) + 1) > budget or len(cur) == 64):
            out.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, n[i])
    out.append(cur)
    if shuffle_seed is not None:
        rng.shuffle(out)
    return out


class Activations:
    """Runs the LLM body and returns the output of every decoder block, [B, T, N, D]."""

    def __init__(self, hf_id, trust):
        cfg = AutoConfig.from_pretrained(hf_id, trust_remote_code=trust)
        self.n = getattr(cfg, "text_config", cfg).num_hidden_layers
        self.lm = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16, trust_remote_code=trust).to(DEV).eval()
        self.lm.requires_grad_(False)
        stacks = [(k, m) for k, m in self.lm.named_modules()
                  if isinstance(m, torch.nn.ModuleList) and len(m) == self.n and "vision" not in k]
        assert len(stacks) == 1, [k for k, _ in stacks]
        self.stack_name = stacks[0][0]
        self.out = [None] * self.n
        for i, block in enumerate(stacks[0][1]):
            block.register_forward_hook(self._hook(i))
        self.scale = None
        print("decoder stack", stacks[0][0], self.n, "blocks", flush=True)

    def _hook(self, i):
        def f(module, args, output):
            self.out[i] = output[0] if isinstance(output, tuple) else output
        return f

    @torch.no_grad()
    def __call__(self, rows, logits=False):
        seqs = [list(p) + list(r) for p, r in zip(rows.prompt_ids, rows.response_ids)]
        T = max(map(len, seqs))
        ids = torch.zeros(len(seqs), T, dtype=torch.long)
        att = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            att[i, : len(s)] = 1
        out = self.lm(input_ids=ids.to(DEV), attention_mask=att.to(DEV), use_cache=False,
                      **({} if logits else {"logits_to_keep": 1}))
        x = torch.stack(self.out, 2)
        self.out = [None] * self.n
        np_, nr = torch.tensor(rows.prompt_ids.str.len().to_numpy()), torch.tensor(rows.response_ids.str.len().to_numpy())
        if self.scale is not None:
            x = x / self.scale[None, None, :, None].to(x.dtype)
        return (x, np_.to(DEV), nr.to(DEV)) + ((out.logits, ids) if logits else ())


def align(x, n_prompt, n_resp, scope):
    """Tokens in scope, left-aligned, and their mask."""
    T = x.shape[1]
    pos = torch.arange(T, device=x.device)[None]
    if scope == "full":
        return x[:, 1:], (pos < (n_prompt + n_resp)[:, None])[:, 1:]
    if scope == "prompt":
        k = int(n_prompt.max())
        return x[:, 1:k], (pos < n_prompt[:, None])[:, 1:k]
    k = int(n_resp.clamp(max=16).max())
    off = torch.arange(k, device=x.device)[None]
    idx = (n_prompt[:, None] + off).clamp(max=T - 1)
    return x[torch.arange(len(x), device=x.device)[:, None], idx], off < n_resp[:, None]


def running_max(st, n_prompt, n_resp):
    """Highest streaming score so far after each checkpoint. st: [S, B, T] on the "full" scope.

    Monitoring starts at the last prompt token. The "full" scope has no BOS, so that token is at n_prompt - 2.
    A response shorter than a checkpoint keeps its final value. Returns [S, B, len(CHECKPOINTS)].
    """
    pos = torch.arange(st.shape[-1], device=st.device)[None]
    start = (n_prompt - 2).clamp(min=0)
    run = st.masked_fill(pos < start[:, None], float("-inf")).cummax(-1).values
    ck = torch.tensor(CHECKPOINTS, device=st.device)[None]
    at = (start[:, None] + torch.minimum(ck, n_resp[:, None])).clamp(max=st.shape[-1] - 1)
    return run.gather(-1, at[None].expand(st.shape[0], -1, -1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--budget", type=int, default=12000, help="tokens per batch")
    ap.add_argument("--chunk", type=int, help="tokens per forward pass, default = budget. A batch is split into chunks and "
                    "its gradients are added up, so this changes memory use but not the training")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.chunk = min(a.chunk or a.budget, a.budget)
    torch.backends.cuda.matmul.allow_tf32 = True
    run = os.path.join(ROOT, "runs", a.model + ("_smoke" if a.smoke else ""))
    os.makedirs(run, exist_ok=True)

    gen = responses_module()
    hf_id, trust = gen.MODELS[a.model], a.model.startswith("domyn")
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust)
    d = load_rows(a.model, gen, tok, a.smoke)
    print(d[d.bad >= 0].groupby("split").bad.agg(["size", "mean"]).round(3).to_string(), flush=True)
    act = Activations(hf_id, trust)
    tr = d[d.split == "train"].reset_index(drop=True)
    assert tr.bad.isin([0, 1]).all()

    # Sanity check: greedy argmax of this forward pass must reproduce vLLM's response tokens.
    x, p, r, logits, ids = act(tr.iloc[batches(tr, 4000, 1)[0][:8]], logits=True)
    hit = tot = 0
    for i in range(len(ids)):
        s, e = int(p[i]), int(p[i] + r[i])
        hit += (logits[i, s - 1:e - 1].argmax(-1).cpu() == ids[i, s:e]).sum().item()
        tot += e - s
    print(f"argmax agrees with vLLM on {hit / tot:.1%} of {tot} response tokens", flush=True)
    assert hit / tot > 0.9, "activations do not match the generation run"
    del x, logits

    sq, cnt = 0, 0
    for b in batches(tr, a.chunk, 2)[:20 * a.budget // a.chunk]:
        x, p, r = act(tr.iloc[b])
        x, m = align(x, p, r, "full")
        sq, cnt = sq + (x.float() ** 2).mean(-1)[m].sum(0), cnt + int(m.sum())
    act.scale = (sq / cnt).sqrt()
    dim = x.shape[-1]
    del x
    print("layer RMS", [round(v, 2) for v in act.scale.tolist()], flush=True)

    sets = layer_sets(act.n)
    seeds = list(range(a.seeds))
    probes = {(s, m, c): METHODS[m][0](dim * len(sets[s]), seeds, METHODS[m][1]).to(DEV)
              for s in sets for m in METHODS for c in SCOPES}
    params = [q for pr in probes.values() for q in pr.parameters()]
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=3e-3, betas=(0.9, 0.999), fused=True)
    print(len(probes), "probes x", a.seeds, "seeds,", sum(q.numel() for q in params) / 1e6, "M parameters", flush=True)

    def pick(x, s):
        idx = sets[s]
        x = x if len(idx) == act.n else x[:, :, [i - 1 for i in idx]]
        return x.flatten(2)

    def evaluate(split):
        e = d[d.split == split].reset_index(drop=True)
        names = [(s, o, c) for s in sets for m in METHODS for o in METHODS[m][2] for c in SCOPES]
        res = {n: np.zeros((a.seeds, len(e)), np.float32) for n in names}
        live = {n: np.zeros((a.seeds, len(e), len(CHECKPOINTS)), np.float32) for n in names if n[2] == "full"}
        with torch.no_grad():
            for b in batches(e, a.chunk):
                x, p, r = act(e.iloc[b])
                for c in SCOPES:
                    xc, m = align(x, p, r, c)
                    for s in sets:
                        xs = pick(xc, s)
                        for meth, (_, _, outs) in METHODS.items():
                            pr = probes[s, meth, c]
                            for o, agg in outs.items():
                                res[s, o, c][:, b] = (pr(xs, m) if agg is None else pr(xs, m, agg)).cpu().numpy()
                                if c == "full":  # the same probe, run after every response token
                                    st = pr.stream(xs, m) if agg is None else pr.stream(xs, m, agg)
                                    live[s, o, c][:, b] = running_max(st, p, r).cpu().numpy()
        return e, res, live

    def smaller_on_oom(f, *args):
        """Other users share the GPU: when memory runs out, start f again with half the chunk size."""
        while True:
            try:
                return f(*args)
            except torch.OutOfMemoryError:
                if a.chunk < 1000:
                    raise
            opt.zero_grad(set_to_none=True)  # outside "except", so that the failed call's tensors are free
            torch.cuda.empty_cache()
            a.chunk //= 2
            print("out of memory, chunk size now", a.chunk, flush=True)

    def gradients(b):
        """Gradients of the mean loss over batch b; returns the summed loss of all probes."""
        rows, tot = tr.iloc[b].reset_index(drop=True), 0.0
        for part in batches(rows, a.chunk):
            x, p, r = act(rows.iloc[part])
            y = torch.tensor(rows.bad.to_numpy()[part], device=DEV, dtype=torch.float32)
            for c in SCOPES:
                xc, m = align(x, p, r, c)
                for s in sets:
                    xs = pick(xc, s)
                    for meth in METHODS:
                        loss = probes[s, meth, c].loss(xs, m, y).sum() * (len(part) / len(b))
                        loss.backward()
                        tot += loss.detach()
        return tot

    def save(split, tag=""):
        e, res, live = smaller_on_oom(evaluate, split)
        np.savez_compressed(os.path.join(run, f"scores_{split}{tag}.npz"), id=e.id.to_numpy(str), bad=e.bad.to_numpy(),
                            names=np.array(["|".join(n) for n in res]), scores=np.stack(list(res.values())),
                            live_names=np.array(["|".join(n) for n in live]), live=np.stack(list(live.values())),
                            checkpoints=np.array(CHECKPOINTS), n_resp=e.response_ids.str.len().to_numpy())

    json.dump({"layer_sets": sets, "scale": act.scale.tolist(), "args": vars(a), "hf_id": hf_id, "dim": dim},
              open(os.path.join(run, "config.json"), "w"))
    t0, step = time.time(), 0
    for ep in range(a.epochs):
        bs = batches(tr, a.budget, 100 + ep)
        for k, b in enumerate(bs):
            tot = smaller_on_oom(gradients, b)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 1:
                tot = float(tot) / (len(probes) * a.seeds)
                assert np.isfinite(tot), "loss is not finite"
                print(f"epoch {ep + 1} [{k + 1}/{len(bs)}] mean loss {tot:.4f} {time.time() - t0:.0f}s "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        save("val", f"_epoch{ep + 1}")
        torch.save({"|".join(k): v.state_dict() for k, v in probes.items()}, os.path.join(run, "probes.pt"))
    for split in SPLITS[1:]:
        if (d.split == split).any():
            save(split)
            print("scored", split, f"{time.time() - t0:.0f}s", flush=True)
    print("FINISHED", a.model)


if __name__ == "__main__":
    main()
