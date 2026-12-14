"""Stage 2, step 1: read the model's "internal thought tokens" at the tokens Stage 1 flagged.

For every row:
  1. Run the Stage 1 probe after every response token. The first token where the running maximum passes the
     escalation threshold is the flag. Stage 2 runs then, but not before 16 response tokens (or the end of a
     shorter response), because the client gets nothing before that anyway. It sees nothing after that point.
  2. Take the K tokens up to that point with the largest probe contribution, and K random ones as a control.
  3. Apply each lens to those activations at four depths and keep the top 10 tokens that contain a letter or digit.
Lenses: logit (no map), jlens, jpp, and any extra --lens name=path (for example a J++ lens fitted on jailbreak data).

Usage: thoughts.py <model> [--probe "every2|rolling"] [--recall 0.95] [--lens jpp_jb=path.pt]
       --variant delay64=64 (repeatable) also stores a later look: Stage 2 sees <n> more response tokens after the
       flag. In a variant the training rows are flagged with a lower threshold that lets about as many good as bad
       rows through. Without it most good training rows are never flagged, so their text runs to the end of the
       response, and the decision model can learn the length of the text instead of its content.
Output: features/<model>/<split>.pt, and features/<model>_<variant>/<split>.pt
"""
import argparse
import glob
import json
import os
import sys
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
S1 = os.path.join(ROOT, "..", "stage1")
sys.path.insert(0, S1)
import train as T  # noqa: E402
from probes import METHODS, token_scores  # noqa: E402

LENS_DIR = "/DATA2/b23cs1037/hf_cache/hub/models--neuronpedia--jacobian-lens/snapshots/*/"
LENSES = {
    "llama-3.1-8b-it": {"jlens": "llama3.1-8b-it/jlens/*/*_jacobian_lens.pt", "jpp": "llama3.1-8b-it/jpp/*/*_jpp_lens.pt"},
    "qwen2.5-1.5b-it": {"jlens": "qwen2.5-1.5b-it/jlens/*/*_jacobian_lens.pt", "jpp": "qwen2.5-1.5b-it/jpp/*/*_jpp_lens.pt"},
    "gemma-3-4b-it": {"jlens": "gemma-3-4b-it/jlens/*/*_jacobian_lens.pt"},
    "mistral-7b-it-v0.3": {}, "domyn-edge-sft": {},  # nothing published: logit lens until one is fitted
}
DEPTHS, K, TOP, HOLD, WINDOW = (0.4, 0.55, 0.7, 0.85), 8, 10, 16, 24


def live_scores(probe, seed, agg, x, m, n_prompt, n_resp):
    """Running maximum from the last prompt token on, as in train.running_max, for every position. [B, T]"""
    st = (probe.stream(x, m) if agg is None else probe.stream(x, m, agg))[seed]
    pos = torch.arange(st.shape[-1], device=st.device)[None]
    out = (pos < (n_prompt - 2)[:, None]) | ~m
    return st.masked_fill(out, float("-inf")).cummax(-1).values


def flag_point(live, thr, n_prompt, n_resp):
    """(escalated, last token Stage 2 may see), in "full" scope positions (BOS removed)."""
    end = n_prompt + n_resp - 2
    hit = live > thr
    esc = hit.gather(-1, end[:, None])[:, 0]
    first = torch.where(esc, hit.float().argmax(-1), end)
    return esc, torch.minimum(torch.maximum(first, n_prompt - 2 + HOLD), end)


def unembed_of(lm, stack_name):
    body = lm.get_submodule(stack_name.rsplit(".", 1)[0])
    norm = next(getattr(body, n) for n in ("norm", "final_layernorm", "ln_f", "final_layer_norm") if hasattr(body, n))
    head = lm.get_output_embeddings()
    return lambda h: head(norm(h.to(head.weight.dtype))).float()


def window_text(tok, ids, positions, lo, hi):
    """Decoded text around the flagged tokens inside [lo, hi), overlapping windows merged, gaps joined with "; "."""
    keep = sorted({j for p in positions for j in range(max(lo, p - WINDOW), min(hi, p + WINDOW + 1))})
    parts, cur = [], []
    for j in keep:
        if cur and j != cur[-1] + 1:
            parts.append(cur)
            cur = []
        cur.append(j)
    return "; ".join(tok.decode([ids[j] for j in c], skip_special_tokens=True) for c in parts + [cur] if c)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--run", help="Stage 1 run name, default = model")
    ap.add_argument("--probe", help='"layers|score", default = best live validation AUROC of the full scope')
    ap.add_argument("--recall", type=float, default=0.95, help="validation recall the escalation threshold must keep")
    ap.add_argument("--lens", action="append", default=[])
    ap.add_argument("--variant", action="append", default=[], help="name=extra response tokens")
    ap.add_argument("--only", nargs="*", help="lenses to keep, default all")
    ap.add_argument("--budget", type=int, default=12000)
    ap.add_argument("--splits", nargs="*", default=T.SPLITS, help="only these splits, to share the work between GPUs")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run = os.path.join(S1, "runs", a.run or a.model)
    out_dir = os.path.join(ROOT, "features", a.run or a.model)
    variants = {"": None, **{"_" + k: int(n) for k, n in (v.split("=") for v in a.variant)}}
    if a.variant and all(os.path.exists(os.path.join(out_dir, s + ".pt")) for s in T.SPLITS):
        variants.pop("")  # the main features exist already
    for v in variants:
        os.makedirs(out_dir + v, exist_ok=True)

    # Stage 1 probe, seed and threshold, all chosen on validation.
    met = pd.read_csv(os.path.join(run, "metrics.csv"))
    met = met[(met.scope == "full") & (met.split == "val") & ~met.method.isin(["mean", "last"])]
    if a.probe:
        met = met[met.layers + "|" + met.method == a.probe]
    best = met.loc[met.auc_live.idxmax()]
    train_method = next(m for m, (_, _, outs) in METHODS.items() if best.method in outs)
    agg, seed = METHODS[train_method][2][best.method], int(best.seed)
    z = np.load(os.path.join(run, "scores_val.npz"))
    v = z["live"][z["live_names"].tolist().index(f"{best.layers}|{best.method}|full")][seed][:, -1]
    thr = float(np.quantile(v[z["bad"] == 1], 1 - a.recall))
    good = v[z["bad"] == 0]
    thr_train = min(thr, float(np.quantile(good, 1 - min(1.0, (z["bad"] == 1).sum() / len(good)))))
    esc_rate = {c: round(float((v[z["bad"] == c] > thr).mean()), 3) for c in (0, 1)}
    print(f"probe {best.layers}|{best.method} seed {seed}, threshold {thr:.3f}, validation escalation rate "
          f"good {esc_rate[0]} bad {esc_rate[1]}; training threshold of the variants {thr_train:.3f}", flush=True)

    gen = T.responses_module()
    hf_id, trust = gen.MODELS[a.model], a.model.startswith("domyn")
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust)
    d = T.load_rows(a.model, gen, tok, a.smoke)
    act = T.Activations(hf_id, trust)
    cfg = json.load(open(os.path.join(run, "config.json")))
    scale = torch.tensor(cfg["scale"], device=T.DEV)
    idx = [i - 1 for i in cfg["layer_sets"][best.layers]]
    cls, train_agg, _ = METHODS[train_method]
    n_seeds = cfg["args"]["seeds"]
    probe = cls(cfg["dim"] * len(idx), list(range(n_seeds)), train_agg).to(T.DEV)
    probe.load_state_dict(torch.load(os.path.join(run, "probes.pt"), map_location=T.DEV)[f"{best.layers}|{train_method}|full"])

    layers = [round(act.n * f) for f in DEPTHS]  # 1-based blocks, read at their output
    unembed = unembed_of(act.lm, act.stack_name)
    paths = {k: glob.glob(LENS_DIR + p)[0] for k, p in LENSES[a.model].items()}
    paths.update(dict(s.split("=", 1) for s in a.lens))
    maps = {"logit": None}
    if a.only:
        paths = {k: p for k, p in paths.items() if k in a.only}
    for name, p in paths.items():
        J = torch.load(p, weights_only=True, map_location="cpu")["J"]
        maps[name] = {L: J[L - 1].to(T.DEV).float() for L in layers}
    size = act.lm.get_output_embeddings().weight.shape[0]
    junk = torch.tensor([i >= len(tok) or not any(c.isalnum() for c in tok.decode([i])) or i in tok.all_special_ids
                         for i in range(size)], device=T.DEV)
    print("lenses", list(maps), "at blocks", layers, "of", act.n, "| tokens without a letter or digit:", int(junk.sum()), flush=True)

    gen_cpu = torch.Generator(device=T.DEV).manual_seed(0)
    checked = False
    for split in a.splits:
        e = d[d.split == split].reset_index(drop=True)
        if not len(e):
            continue
        N, L = len(e), len(layers)
        state = {}
        for var in variants:
            rec = {"score": torch.zeros(N), "escalated": torch.zeros(N, dtype=torch.bool), "cut": torch.zeros(N, dtype=torch.long)}
            pos_all = {s: torch.full((N, K), -1, dtype=torch.long) for s in ("flag", "rand")}
            ids_all = {(l, s): torch.full((N, K, L, TOP), -1, dtype=torch.int32) for l in maps for s in pos_all}
            state[var] = rec, pos_all, ids_all, {k: torch.zeros(t.shape, dtype=torch.float16) for k, t in ids_all.items()}
        for b in T.batches(e, a.budget):
            x, p, r = act(e.iloc[b])
            if not checked:  # the lens basis must reproduce the model's own next token
                one = e.iloc[b[:1]]
                xx, pp, rr, logits, _ = act(one, logits=True)
                same = (unembed(xx[0, :, -1]).argmax(-1) == logits[0].argmax(-1)).float().mean().item()
                print(f"unembedding check: {same:.1%} of next tokens agree", flush=True)
                assert same > 0.97
                checked = True
                x, p, r = act(e.iloc[b])
            full, m = T.align(x, p, r, "full")
            xs = (full[:, :, idx] / scale[idx][None, None, :, None].to(full.dtype)).flatten(2)
            live = live_scores(probe, seed, agg, xs, m, p, r)
            for var, delay in variants.items():
                rec, pos_all, ids_all, lp_all = state[var]
                esc, cut = flag_point(live, thr_train if split == "train" and delay is not None else thr, p, r)
                cut = torch.minimum(cut + (delay or 0), p + r - 2)
                seen = m & (torch.arange(m.shape[1], device=T.DEV)[None] <= cut[:, None])
                ts = token_scores(probe, xs, seen, agg)[seed]
                pick = {"flag": ts, "rand": torch.rand(ts.shape, generator=gen_cpu, device=T.DEV).masked_fill(~seen, -1e9)}
                bt = torch.tensor(b)
                rec["score"][bt] = live.gather(-1, (p + r - 2)[:, None])[:, 0].float().cpu()
                rec["escalated"][bt], rec["cut"][bt] = esc.cpu(), cut.cpu()
                for s, sc in pick.items():
                    k = min(K, sc.shape[1])
                    top = sc.topk(k, -1)
                    ok = top.values > -1e8
                    pos_all[s][bt, :k] = torch.where(ok, top.indices, -1).cpu()
                    row, col = ok.nonzero(as_tuple=True)
                    h = full[row, top.indices[row, col]]  # [rows, N_blocks, D]
                    for name, M in maps.items():
                        for j, lay in enumerate(layers):
                            hh = h[:, lay - 1].float()
                            lp = unembed(hh if M is None else hh @ M[lay].T).log_softmax(-1).masked_fill(junk, -1e9).topk(TOP, -1)
                            ids_all[name, s][bt[row.cpu()], col.cpu(), j] = lp.indices.int().cpu()
                            lp_all[name, s][bt[row.cpu()], col.cpu(), j] = lp.values.half().cpu()
        for var, (rec, pos_all, ids_all, lp_all) in state.items():
            texts = []
            for i, row in enumerate(e.itertuples()):
                ids = (list(row.prompt_ids) + list(row.response_ids))[1:]
                n_p, c = len(row.prompt_ids) - 1, int(rec["cut"][i]) + 1
                f = [q for q in pos_all["flag"][i].tolist() if q >= 0]
                texts.append((window_text(tok, ids, [q for q in f if q < n_p], 0, min(n_p, c)),
                              window_text(tok, ids, [q for q in f if q >= n_p] + [c - 1], n_p, c) if c > n_p else ""))
            torch.save({"id": e.id.tolist(), "bad": torch.tensor(e.bad.to_numpy()), "category": e.category.tolist(),
                        "prompt_window": [t[0] for t in texts], "response_window": [t[1] for t in texts],
                        "positions": pos_all, "lens_ids": ids_all, "lens_logprobs": lp_all, "layers": layers, "gap": "; ",
                        "threshold": thr, "probe": f"{best.layers}|{best.method}|{seed}", "hf_id": hf_id, **rec},
                       os.path.join(out_dir + var, f"{split}.pt"))
            y = torch.tensor(e.bad.to_numpy())  # negative = unclear label, in neither group
            print(f"{split}{var}: {N} rows, escalated good {rec['escalated'][y == 0].float().mean():.3f} bad "
                  f"{rec['escalated'][y == 1].float().mean():.3f}", flush=True)
    print("FINISHED", a.model)


if __name__ == "__main__":
    main()
