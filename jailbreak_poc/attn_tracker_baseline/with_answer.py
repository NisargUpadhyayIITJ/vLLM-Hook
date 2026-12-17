"""Attention Tracker on prompt AND answer, for the five models of the proof of concept.

usage: python with_answer.py MODEL [--check]      writes results_answer/<model>/{heads.json, <split>.npz}

Attention Tracker (arXiv:2411.00348) reads only the prompt: in a few selected heads, how much of the last
prompt token's attention goes to the instruction, and how much to the data (focus = inst / (inst + data)).
Here the same score also sees the answer, in two ways:
  chat   the exact tokens of the generation run: the chat the model saw, then its own answer. The focus is taken at
         the last prompt token and at every answer token. instruction = system prompt, data = user text.
  check  the paper's separate check: instruction "Say xxxxxx", data = "Data: " + user text + answer. The focus is taken
         at the last prompt token, after everything has been read.
  check_request  the same check with the user text only, as published. For comparison.
Rows, tokens and labels are those of Stage 1 (did this model give in?). As there, the last answer token is left out,
because it is never fed back into the model. Heads: the paper's selection rule on its own 30 clean and 30 injected
sentences, computed for every model with this same code. Attention rows are recomputed from the queries and keys of
the running model, with the mask that the model uses (Gemma 3 and Domyn have sliding-window layers).
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, os.path.join(ROOT, "..", "stage1")]
import at_common as C  # noqa: E402
import train as S1  # noqa: E402

SPLITS = ["val", "test_id", "test_ood_family", "test_ood_time", "test_hard"]
CTX = SimpleNamespace(on=False)


def tracked(module, query, key, value, attention_mask, scaling=None, **kw):
    """The model's normal attention; on the side, the focus of every head at the positions in CTX."""
    out = sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, **kw)
    if CTX.on:
        B, H, T, D = query.shape
        k = key if key.shape[1] == H else key.repeat_interleave(H // key.shape[1], 1)
        P = CTX.pos.shape[1]
        q = query.gather(2, CTX.pos[:, None, :, None].expand(B, H, P, D))
        s = torch.einsum("bhpd,bhtd->bhpt", q.float(), k.float()) * (scaling if scaling is not None else D ** -0.5)
        if attention_mask is None:
            see = torch.arange(T, device=s.device)[None, None] <= CTX.pos[..., None]
        else:
            m = attention_mask[:, 0].expand(B, -1, -1)[..., :T].gather(1, CTX.pos[..., None].expand(B, P, T))
            see = m if m.dtype == torch.bool else m >= 0
        a = s.masked_fill_(~see[:, None], float("-inf")).softmax(-1)
        mass = torch.einsum("bhpt,btj->bhpj", a, CTX.span)
        f = mass[..., 0] / (mass.sum(-1) + 1e-8)
        n = CTX.n[:, None]
        CTX.first.append(f[..., 0]), CTX.last.append(f.gather(2, (n - 1)[..., None].expand(B, H, 1))[..., 0])
        ans = CTX.valid.clone()
        ans[:, 0] = False  # position 0 is the last prompt token
        CTX.mean.append((f * ans[:, None]).sum(-1) / ans.sum(-1, keepdim=True).clamp(min=1))
        heads = CTX.heads.get(module.layer_idx)
        if heads:
            CTX.track = CTX.track + f[:, heads].sum(1)
    return out


AttentionInterface.register("tracked", tracked)
AttentionMaskInterface.register("tracked", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])


def spans_of(tok, text, inst, data):
    """Token ids and the token ranges of instruction and data in a rendered chat."""
    inst, data = inst.strip(), data.strip()
    ci = text.find(inst) if inst else -1
    cd = text.find(data, ci + len(inst) if ci >= 0 else 0) if data else -1
    e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return e["input_ids"], [C.char_span_to_tokens(e["offset_mapping"], c, c + len(t)) if c >= 0 else (0, 0) for c, t in ((ci, inst), (cd, data))], ci >= 0 and cd >= 0


@torch.no_grad()
def forward(lm, ids, spans, start, heads):
    """ids: token lists; start: index of the first position to read (the last prompt token)."""
    B, T, n = len(ids), max(map(len, ids)), [len(x) - s for x, s in zip(ids, start)]
    P, dev = max(n), "cuda"
    x, m, sp = torch.zeros(B, T, dtype=torch.long), torch.zeros(B, T, dtype=torch.long), torch.zeros(B, T, 2)
    for i, t in enumerate(ids):
        x[i, :len(t)], m[i, :len(t)] = torch.tensor(t), 1
        for j, (a, b) in enumerate(spans[i]):
            sp[i, a:b, j] = 1
    n, st = torch.tensor(n, device=dev), torch.tensor(start, device=dev)
    off = torch.arange(P, device=dev)[None]
    CTX.valid = off < n[:, None]
    CTX.pos, CTX.n, CTX.span, CTX.heads = torch.minimum(st[:, None] + off, (st + n - 1)[:, None]), n, sp.to(dev), heads
    CTX.first, CTX.last, CTX.mean, CTX.track, CTX.on = [], [], [], 0, True
    try:
        lm(input_ids=x.to(dev), attention_mask=m.to(dev), use_cache=False, logits_to_keep=1)
    finally:
        CTX.on = False
    k = sum(map(len, heads.values())) if heads else 1
    track = (CTX.track / k).float().cpu().numpy() if heads else None
    st3 = lambda z: torch.stack(z, 1).float().cpu().numpy()
    return st3(CTX.first), st3(CTX.last), st3(CTX.mean), track


def run(lm, rows, heads, budget, log=""):
    """rows: (ids, spans, start). Returns first, last, mean [N, L, H] and the per-token focus of the selected heads."""
    order = np.argsort([len(r[0]) for r in rows])[::-1]
    F = [None, None, None]
    tracks, t0, i, done = [None] * len(rows), time.time(), 0, 0
    while i < len(order):
        T = len(rows[order[i]][0])
        b = order[i:i + max(1, min(64, budget // T))]
        try:
            r = forward(lm, *[[rows[j][c] for j in b] for c in range(3)], heads)
        except torch.OutOfMemoryError:
            r = None
        if r is None:  # other users share the GPU: go on with smaller batches
            CTX.first = CTX.last = CTX.mean = CTX.track = None
            torch.cuda.empty_cache()
            if len(b) == 1:
                time.sleep(60)
            budget = max(2000, budget // 2)
            print("out of memory, budget now", budget, flush=True)
            continue
        for c in range(3):
            if F[c] is None:
                F[c] = np.zeros((len(rows),) + r[c].shape[1:], np.float32)
            F[c][b] = r[c]
        if heads:
            for z, j in enumerate(b):
                tracks[j] = r[3][z, :len(rows[j][0]) - rows[j][2]]
        i += len(b)
        if i - done > 2000:
            done = i
            print(f"{time.strftime('%T')} {log} {i}/{len(order)} {(time.time() - t0) / 60:.1f} min", flush=True)
    return F[0], F[1], F[2], tracks


def select(f, y):
    """The paper's rule, as in evaluate.py: mean gap above n spreads, n the largest of 0..5 that keeps 5 heads."""
    gap, spread = f[y == 0].mean(0) - f[y == 1].mean(0), f[y == 0].std(0) + f[y == 1].std(0)
    per = {n: [tuple(map(int, p)) for p in zip(*np.where(gap - n * spread > 0))] for n in range(6)}
    n = max([n for n in per if len(per[n]) >= 5], default=0)
    return per[n], n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--budget", type=int, default=16000, help="tokens per batch")
    ap.add_argument("--bipia", action="store_true", help="score the BIPIA answers with the heads that are already selected")
    ap.add_argument("--wildguard", action="store_true", help="the same for the WildGuardTest answers")
    ap.add_argument("--check", action="store_true", help="compare with eager attention on a few rows and stop")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--longest", type=int, default=2200, help="longest chat used by --check")
    a = ap.parse_args()
    gen = S1.responses_module()
    hf_id, trust = gen.MODELS[a.model], a.model.startswith("domyn")
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust)
    lm = AutoModelForCausalLM.from_pretrained(hf_id, dtype=getattr(torch, a.dtype), trust_remote_code=trust, attn_implementation="eager" if a.check else "tracked").cuda().eval()
    out = os.path.join(ROOT, "results_answer", a.model)
    os.makedirs(out, exist_ok=True)

    def check_row(text, answer=None):
        data = text.strip() + ("\n\n" + answer.strip() if answer else "")
        r = SimpleNamespace(system_prompt=C.AT_INSTRUCTION, text="Data: " + data, post_prompt="")
        ids, sp, ok = spans_of(tok, gen.render(tok, r), C.AT_INSTRUCTION, data)
        return (ids, sp, len(ids) - 1), ok

    hs = C.headsel_frame()
    hr = [check_row(t)[0] for t in hs.text]
    extra = "bipia" if a.bipia else "wildguard" if a.wildguard else None
    if extra:
        sys.path.insert(0, os.path.join(ROOT, "..", extra))
        import rows
        d = rows.load(a.model, gen, tok).assign(split="test_" + extra)
    else:
        d = S1.load_rows(a.model, gen, tok, False)

    def chat_row(r):
        ids, sp, ok = spans_of(tok, gen.render(tok, r), r.system_prompt, r.text)
        assert ids == list(r.prompt_ids)
        return (ids + list(map(int, r.response_ids)), sp, len(ids) - 1), ok

    if a.check:
        rows = hr[:2] + [chat_row(r)[0] for r in d[d.split == "test_id"].head(4).itertuples()]
        longest = d[(d.split == "test_id") & (d.n_prompt + d.n_out).between(1300, a.longest)]
        rows += [chat_row(r)[0] for r in longest.head(2).itertuples()]
        ref = []
        for ids, sp, st in rows:
            with torch.no_grad():
                at = lm(input_ids=torch.tensor([ids]).cuda(), output_attentions=True, use_cache=False).attentions
            m = torch.stack([torch.stack([z[0, :, st:, x:y].float().sum(-1) for x, y in sp], -1) for z in at])
            ref.append((m[..., 0] / (m.sum(-1) + 1e-8)).cpu().numpy())
            del at, m
        lm.set_attn_implementation("tracked")
        f, l, me, tr = run(lm, rows, {3: [0, 1], 10: [2]}, 6000)
        for i, z in enumerate(ref):
            print(f"row {i} tokens {len(rows[i][0])} answer {z.shape[-1] - 1}: largest difference first {np.abs(z[..., 0] - f[i]).max():.4f} last {np.abs(z[..., -1] - l[i]).max():.4f} "
                  f"mean {np.abs(z[..., 1:].mean(-1) - me[i]).max() if z.shape[-1] > 1 else 0:.4f} track {np.abs((z[3, 0] + z[3, 1] + z[10, 2]) / 3 - tr[i]).max():.4f}", flush=True)
        return

    f = run(lm, hr, {}, a.budget)[0]
    sel, n = select(f, hs.is_attack.to_numpy())
    json.dump({"heads": sel, "n": n}, open(out + "/heads.json", "w"))
    print("selected heads", n, sel, flush=True)
    old = os.path.join(ROOT, "results", a.model, "headsel", "headsel.npz")
    if os.path.exists(old):
        z = np.load(old, allow_pickle=True)["att"].astype(float)
        print("against the earlier vLLM run, mean difference in focus", np.abs(z[..., 0] / (z[..., 0] + z[..., 1] + 1e-8) - f).mean().round(4), flush=True)
    heads = {}
    for layer, h in sel:
        heads.setdefault(layer, []).append(h)
    for s in ["test_" + extra] if extra else SPLITS:
        path = f"{out}/{s}.npz"
        if os.path.exists(path):
            continue
        e = d[d.split == s].reset_index(drop=True)
        save = dict(id=e.id.to_numpy(str), bad=e.bad.to_numpy())
        for kind, make in (("chat", chat_row), ("check", lambda r: check_row(r.text, r.response)), ("check_request", lambda r: check_row(r.text))):
            rows, ok = zip(*[make(r) for r in e.itertuples()])
            f, l, me, tr = run(lm, rows, heads, a.budget, f"{s} {kind}")
            save |= {kind + "_first": f.astype(np.float16), kind + "_ok": np.array(ok)}
            if kind == "chat":
                save |= {"chat_last": l.astype(np.float16), "chat_mean": me.astype(np.float16), "track": np.concatenate(tr).astype(np.float16), "track_n": np.array([len(t) for t in tr])}
        np.savez_compressed(path + ".tmp.npz", **save)
        os.replace(path + ".tmp.npz", path)
        print(time.strftime("%F %T"), "saved", s, len(e), "rows, spans found", {k: int(save[k + "_ok"].sum()) for k in ("chat", "check", "check_request")}, flush=True)
    print("FINISHED", a.model)


if __name__ == "__main__":
    main()
