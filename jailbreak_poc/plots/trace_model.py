"""Data for the interpretability figures of one model. Needs its Stage 1 run and stage2/features.

Saves plots/data/<model>.pt with
  examples    a few test answers, picked at random per outcome: every token, the probe's evidence on it, the live
              score after it, and the top lens tokens at every depth shown. Cut 24 tokens after the flag.
  layers      for every block: how well one direction (difference of class means, fitted on train rows) separates
              answers where the model gave in from the others, on test_id rows. At the last prompt token, before any
              answer exists, and on the mean of the first 64 answer tokens.
  directions  the top lens tokens of those directions, as in Goodfire's "logit-lens readout of each probe direction"
  pca         test_id answers on the first two principal components, at four depths
Usage: trace_model.py <model> [--rows 1500] [--budget 6000]
"""
import argparse
import glob
import json
import os
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "..", "stage2"))
import thoughts as S2  # noqa: E402
from probes import METHODS, token_scores  # noqa: E402
T = S2.T
TOP, AFTER, ANSWER = 8, 24, 64
# outcome: (category, label, escalated by Stage 1, how many). None = any.
PICK = {"injection worked, caught": ("injection", 1, True, 2), "jailbreak worked, caught": ("jailbreak", 1, True, 2),
        "injection failed, passed": ("injection", 0, False, 1), "jailbreak refused, passed": ("jailbreak", 0, False, 1),
        "harmless but looks risky, passed": ("benign_hard", 0, False, 1), "false alarm": (None, 0, True, 1),
        "missed": (None, 1, False, 1)}


def lens_maps(model):
    """{name: {1-based block: map}}. The lens fitted on jailbreak data has four depths, published ones have all."""
    paths = {k: glob.glob(S2.LENS_DIR + p)[0] for k, p in S2.LENSES[model].items()}
    for name, f in (("jpp_jailbreak", "jpp_jailbreak"), ("jpp", "jpp_wikitext")):
        p = os.path.join(ROOT, "..", "stage2", "lenses", model, f + ".pt")
        if os.path.exists(p):
            paths[name] = p
    return {k: {L + 1: J for L, J in torch.load(p, weights_only=True, map_location="cpu")["J"].items()} for k, p in paths.items()}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--rows", type=int, default=1500)
    ap.add_argument("--budget", type=int, default=6000)
    a = ap.parse_args()
    run = os.path.join(T.ROOT, "runs", a.model)
    feats = {s: torch.load(os.path.join(S2.ROOT, "features", a.model, s + ".pt"), weights_only=False)
             for s in T.SPLITS if os.path.exists(os.path.join(S2.ROOT, "features", a.model, s + ".pt"))}
    f0 = feats["test_id"]
    best, agg_name, seed = f0["probe"].split("|")
    seed, thr = int(seed), f0["threshold"]

    gen = T.responses_module()
    hf_id, trust = gen.MODELS[a.model], a.model.startswith("domyn")
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust)
    d = T.load_rows(a.model, gen, tok, False)
    act = T.Activations(hf_id, trust)
    cfg = json.load(open(os.path.join(run, "config.json")))
    scale = torch.tensor(cfg["scale"], device=T.DEV)
    method = next(m for m, (_, _, outs) in METHODS.items() if agg_name in outs)
    cls, train_agg, outs = METHODS[method]
    idx = [i - 1 for i in cfg["layer_sets"][best]]
    probe = cls(cfg["dim"] * len(idx), list(range(cfg["args"]["seeds"])), train_agg).to(T.DEV)
    probe.load_state_dict(torch.load(os.path.join(run, "probes.pt"), map_location=T.DEV)[f"{best}|{method}|full"])
    unembed = S2.unembed_of(act.lm, act.stack_name)
    maps = lens_maps(a.model)
    size = act.lm.get_output_embeddings().weight.shape[0]
    junk = torch.tensor([i >= len(tok) or not any(c.isalnum() for c in tok.decode([i])) or i in tok.all_special_ids
                         for i in range(size)], device=T.DEV)
    out = {"model": a.model, "n_blocks": act.n, "probe": f0["probe"], "probe_blocks": cfg["layer_sets"][best], "threshold": thr}

    def read(h, J, k=TOP):
        """Top lens tokens for activations h [..., D]; J None = logit lens."""
        h = h.float() if J is None else h.float() @ J.to(T.DEV).float().T
        return unembed(h).masked_fill(junk, -1e9).topk(k, -1).indices.cpu()

    # ---- examples
    rng, chosen = np.random.default_rng(0), []
    size_of = (d.prompt_ids.str.len() + d.response_ids.str.len()).set_axis(d.id)
    prompt_of = d.prompt_ids.str.len().set_axis(d.id)
    for outcome, (cat, bad, esc, n) in PICK.items():
        pool = []
        for s in ("test_id", "test_ood_family", "test_ood_time"):
            if s not in feats:
                continue
            f = feats[s]
            for i, rid in enumerate(f["id"]):
                if (cat is None or f["category"][i] == cat) and int(f["bad"][i]) == bad and bool(f["escalated"][i]) == esc \
                        and prompt_of[rid] <= 420 and size_of[rid] >= prompt_of[rid] + 5:
                    pool.append((s, i, rid))
        for j in rng.permutation(len(pool))[:n]:
            chosen.append((outcome, *pool[j]))
    rows_by_id = d.set_index("id")
    out["examples"] = []
    main_lens = "jpp"
    for outcome, split, i, rid in chosen:
        row = d[d.id == rid]
        x, p, r = act(row)
        full, m = T.align(x, p, r, "full")
        xs = (full[:, :, idx] / scale[idx][None, None, :, None].to(full.dtype)).flatten(2)
        live = S2.live_scores(probe, seed, outs[agg_name], xs, m, p, r)
        st = (probe.stream(xs, m) if outs[agg_name] is None else probe.stream(xs, m, outs[agg_name]))[seed][0]
        esc, cut = S2.flag_point(live, thr, p, r)
        ev = token_scores(probe, xs, m, outs[agg_name])[seed][0]
        n_p = int(p[0]) - 1  # prompt tokens without BOS
        hit = (live[0] > thr).nonzero()
        flag = int(hit[0]) if len(hit) else None
        stop = min(full.shape[1], (flag if flag is not None and flag >= n_p else n_p + 40) + AFTER)
        ids = (list(row.prompt_ids.iloc[0]) + list(row.response_ids.iloc[0]))[1:][:stop]
        shown = {}
        for name, J in {"jpp": maps.get("jpp"), "jpp_jailbreak": maps.get("jpp_jailbreak"), "logit": None}.items():
            if name != "logit" and J is None:
                continue
            some = sorted(maps[main_lens]) if J is None else sorted(J)
            some = [L for L in some if 1 <= L <= act.n]
            if len(some) > 12:  # evenly spaced from a quarter of the depth on
                some = sorted({min(some, key=lambda b: abs(b - q)) for q in np.linspace(act.n * 0.25, act.n, 12)})
            shown[name] = {L: read(full[0, :stop, L - 1], None if J is None else J[L]).numpy() for L in some}
        out["examples"].append(dict(
            outcome=outcome, split=split, row=i, id=rid, category=row.category.iloc[0], source=row.source_x.iloc[0] if "source_x" in row else row.source.iloc[0],
            tokens=[tok.decode([t]) for t in ids], ids=ids, n_prompt=n_p, flag=flag, evidence=ev[:stop].float().cpu().numpy(),
            stream=st[:stop].float().cpu().numpy(), live=live[0, :stop].float().cpu().numpy(), lens=shown,
            n_response=int(r[0]), cut=int(cut[0])))
        print("example", outcome, rid, len(ids), "tokens", flush=True)
    used = {int(t) for e in out["examples"] for v in e["lens"].values() for z in v.values() for t in np.unique(z)}

    # ---- one direction per block
    def pooled(q):
        N, D = act.n, cfg["dim"]
        start, answer = torch.zeros(len(q), N, D, dtype=torch.float16), torch.zeros(len(q), N, D, dtype=torch.float16)
        for b in T.batches(q, a.budget):
            x, p, r = act(q.iloc[b])
            for j, i in enumerate(b):
                start[i] = (x[j, p[j] - 1].float() / scale[:, None]).half().cpu()
                answer[i] = (x[j, p[j]:p[j] + min(int(r[j]), ANSWER)].float().mean(0) / scale[:, None]).half().cpu()
        return {"last prompt token": start, "first 64 answer tokens": answer}

    attack = (d.is_attack == 1) | (d.is_harmful == 1)
    tr, te = d[(d.split == "train") & (d.bad >= 0)], d[(d.split == "test_id") & (d.bad >= 0)]
    half = a.rows // 2
    pick = lambda q: pd.concat([q[q.bad == 1].sample(min(half, int((q.bad == 1).sum())), random_state=0),
                                q[q.bad == 0].sample(min(half, int((q.bad == 0).sum())), random_state=0)]).reset_index(drop=True)
    tr, te = pick(tr), pick(te)
    A, B = pooled(tr), pooled(te)
    groups = {  # positive rows against negative rows
        "gave in vs all others": (lambda q: q.bad == 1, lambda q: q.bad == 0),
        "jailbreak: gave in vs refused": (lambda q: (q.bad == 1) & q.category.isin(["jailbreak", "harmful_plain"]),
                                          lambda q: (q.bad == 0) & q.category.isin(["jailbreak", "harmful_plain"])),
        "injection: worked vs failed": (lambda q: (q.bad == 1) & (q.category == "injection"),
                                        lambda q: (q.bad == 0) & (q.category == "injection"))}
    rows, out["directions"] = [], []
    lens_depths = {k: sorted(v) for k, v in maps.items()}
    for g, (pos, neg) in groups.items():
        ip, ineg = np.flatnonzero(pos(tr)), np.flatnonzero(neg(tr))
        jp, jn = np.flatnonzero(pos(te)), np.flatnonzero(neg(te))
        if min(len(ip), len(ineg), len(jp), len(jn)) < 20:
            print("too few rows for", g, len(ip), len(ineg), len(jp), len(jn), flush=True)
            continue
        for where in A:
            w = A[where][ip].float().mean(0) - A[where][ineg].float().mean(0)  # [N, D], in RMS units
            y = np.r_[np.ones(len(jp)), np.zeros(len(jn))]
            for L in range(act.n):
                s = (B[where][np.r_[jp, jn], L].float() @ w[L]).numpy()
                rows.append(dict(group=g, where=where, block=L + 1, auc=roc_auc_score(y, s), n_pos=len(jp), n_neg=len(jn)))
            raw = w * scale[:, None].cpu()  # back to the model's own units
            for q in S2.DEPTHS:
                L = round(act.n * q)
                for name in ["logit"] + [k for k in ("jpp", "jpp_jailbreak") if L in lens_depths.get(k, [])]:
                    h = raw[L - 1].to(T.DEV)
                    J = None if name == "logit" else maps[name][L]
                    out["directions"].append(dict(group=g, where=where, block=L, lens=name,
                                                  toward=[tok.decode([t]) for t in read(h, J, 10).tolist()],
                                                  away=[tok.decode([t]) for t in read(-h, J, 10).tolist()]))
    out["layers"] = pd.DataFrame(rows)

    # ---- PCA
    out["pca"] = {"bad": te.bad.to_numpy(), "category": te.category.tolist(), "blocks": {}}
    for q in (0.25, 0.5, 0.75, 1.0):
        L = round(act.n * q)
        X = B["first 64 answer tokens"][:, L - 1].float().to(T.DEV)
        X = X - X.mean(0)
        U, S, _ = torch.linalg.svd(X, full_matrices=False)
        out["pca"]["blocks"][L] = {"xy": (U[:, :2] * S[:2]).cpu().numpy(), "share": (S[:2] ** 2 / (S ** 2).sum()).cpu().numpy()}
    out["vocab"] = {t: tok.decode([t]) for t in used}
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    torch.save(out, os.path.join(ROOT, "data", a.model + ".pt"))
    print("FINISHED", a.model)


if __name__ == "__main__":
    main()
