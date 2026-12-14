"""On how many texts does the J++ lens settle?

The lens is built in two steps: (1) 8 Jacobians per layer, each a mean over the texts, and (2) 8 mixing weights per layer,
learned on the authors' readout items. Either step can be the unstable one, so three versions are compared:
  recipe    the authors' lens: learned weights
  bagged    mean of the weights learned on 10 random halves of the readout items
  average   the plain mean Jacobian: no learned weights
The number is the share of common words among the top 10 (readout.py), 1 = the same words:
  separate      two lenses of N texts that share no text. This is the convergence curve.
  against all   the lens of the first N texts against the lens of all texts. Flattering, because the texts overlap.
  same texts    the recipe with all texts, its weights learned on different halves of the readout items

Usage: convergence.py <model> [--bags 10] [--pairs 4]     after run.sh has fitted the blocks of texts
Output in stage2/lenses/<model>/: convergence.csv, convergence.png, jpp_jailbreak_{recipe,bagged,average}_<all texts>.pt
"""
import argparse
import glob
import itertools
import os
import re
import time
import numpy as np
import pandas as pd
import torch
import readout as R
import fit_jpp as F

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--bags", type=int, default=10, help="random halves of the readout items; 0 leaves out bagged")
ap.add_argument("--pairs", type=int, default=4, help="separate sets per size")
ap.add_argument("--worker", action="store_true", help="only fit lenses that no other worker has taken, for several GPUs")


def main():
    a = ap.parse_args()
    out = os.path.join(F.ROOT, "lenses", a.model)
    blocks = sorted(glob.glob(os.path.join(out, "work_jailbreak_blocks/texts_*.pt")))
    span = [tuple(map(int, re.findall(r"\d+", os.path.basename(b)))) for b in blocks]
    step = span[0][1] - span[0][0]
    assert all(s == (i * step, i * step + step) for i, s in enumerate(span)), f"a block of texts is missing: {span}"
    total = len(blocks) * step
    print(len(blocks), "blocks of", step, "texts", flush=True)

    F.pick_dtype()
    F.register_architectures()
    hf = R.T.responses_module().MODELS[a.model]
    if a.model.startswith("domyn"):
        F.register_domyn(hf)
    import jpp_cli as cli
    from lens_evals.readout_evals.readout_eval_items import READOUT_EVALS_DATA_DIR
    from workspace_lens import get_hf_model
    from workspace_lens.config import LensConfig
    from workspace_lens.fitting.condense_experts.expert_jacobians import ExpertJacobians
    from workspace_lens.fitting.condense_experts.fitter import ExpertWeightingFitter
    from workspace_lens.fitting.types import ExpertFitSums
    reader = R.Reader(a.model)
    layers = reader.layers
    model = get_hf_model(hf)
    data_dir = READOUT_EVALS_DATA_DIR if os.path.isabs(READOUT_EVALS_DATA_DIR) else os.path.join(F.REPO, READOUT_EVALS_DATA_DIR)
    seq = cli.RECIPE_READOUT_MAX_SEQ_LEN
    items, chosen, excluded = cli.load_items_and_exclusions(
        model, eval_data_dir=data_dir, correctness_csv=os.path.join(out, "model_correctness.csv"), hf_model_name=hf,
        layers=layers, readout_max_seq_len=seq)
    residuals = cli.readout_runner(model, layers=layers, max_seq_len=seq).record_residuals(items, cache_path=None, hf_model_name=hf)
    names = [n for n in (i.name for i in chosen) if n in set(residuals.item_names)]
    rng = np.random.default_rng(0)
    halves = [sorted(rng.choice(names, len(names) // 2, replace=False).tolist()) for _ in range(a.bags)]
    print(len(names), "readout items set the weights", flush=True)

    def lenses(ids):
        """The versions of the lens fitted on these blocks, and the mixing weights of every half."""
        s = ExpertFitSums.zeros(8, reader.h.shape[-1], layers)
        for i in ids:
            part = torch.load(blocks[i], map_location="cpu", weights_only=True)
            s.add_(ExpertFitSums.from_state_dict(part))
        ej = ExpertJacobians.from_sums(s, LensConfig.from_dict(part["config"]))
        fit = ExpertWeightingFitter(model, ej, residuals, excluded_token_ids=excluded)
        mix = lambda w: {l: torch.einsum("e,eij->ij", w[l].float().cpu(), ej.experts_L_dict_EFN[l].float()) for l in layers}
        L = {"average": {l: ej.pooled_jacobian_L_dict_FN[l].float() for l in layers},
             "recipe": mix(fit.fit(layers, item_names=names).weights_L_dict_E)}
        w = [fit.fit(layers, item_names=h).weights_L_dict_E for h in halves]
        if w:
            L["bagged"] = mix({l: torch.stack([x[l] for x in w]).mean(0) for l in layers})
        return L, [mix(x) for x in w[:4]]

    sizes = [2 ** k for k in range(20) if 2 ** k <= len(blocks)]
    separate = {n: [tuple(range(i, i + n)) for i in range(0, len(blocks) - n + 1, n)][: a.pairs] for n in sizes}
    grow = [tuple(range(n)) for n in sizes if n < len(blocks)]
    everything = tuple(range(len(blocks)))
    todo = list(dict.fromkeys([x for g in separate.values() for x in g] + grow))
    words, rows = {}, []
    done = os.path.join(out, "work_jailbreak_blocks", f"words_{step}_bags{a.bags}")  # the words of finished lenses, so nothing is fitted twice
    os.makedirs(done, exist_ok=True)
    for k, x in enumerate(todo, 1):
        f = os.path.join(done, f"{x[0]:05d}_{x[-1] + 1:05d}.pt")
        if not os.path.exists(f):
            if a.worker:
                try:
                    os.mkdir(f + ".lock")
                except FileExistsError:
                    continue
            torch.save({v: reader.words(J) for v, J in lenses(x)[0].items()}, f + ".part")
            os.replace(f + ".part", f)
            print(f"lens {k}/{len(todo) + 1}: {len(x) * step} texts, {time.strftime('%H:%M')}", flush=True)
        words[x] = torch.load(f, weights_only=False)
    if a.worker:
        return
    final, other = lenses(everything)
    words[everything] = {v: reader.words(J) for v, J in final.items()}
    blank = reader.words(None)
    for v in final:
        for n, g in separate.items():
            rows += [("separate", v, n * step, *R.overlap(words[x][v], words[y][v])) for x, y in itertools.combinations(g, 2)]
        rows += [("against all", v, len(x) * step, *R.overlap(words[x][v], words[everything][v])) for x in grow]
        rows.append(("against logit lens", v, total, *R.overlap(words[everything][v], blank)))
    other = [reader.words(J) for J in other]
    rows += [("same texts", "recipe", total, *R.overlap(x, y)) for x, y in itertools.combinations(other, 2)]
    cols = [f"block_{l + 1}" for l in layers]
    df = pd.DataFrame(rows, columns=["comparison", "lens", "texts", *cols])
    df = df.groupby(["comparison", "lens", "texts"], as_index=False).mean()
    df.to_csv(os.path.join(out, "convergence.csv"), index=False)
    print(df.round(3).to_string(index=False))
    for v, J in final.items():  # the format that stage2/thoughts.py reads
        torch.save({"J": {k: x.half() for k, x in J.items()}, "data": "jailbreak", "n_prompts": total, "hf_id": hf, "weights": v},
                   os.path.join(out, f"jpp_jailbreak_{v}_{total}.pt"))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(cols), figsize=(3.4 * len(cols), 3.4), sharey=True)
    for p, c in zip(ax, cols):
        for v, color in (("average", "#00a67d"), ("bagged", "#2a7de1"), ("recipe", "#f5722e")):
            q = df[(df.comparison == "separate") & (df.lens == v)]
            if len(q):
                p.plot(q.texts, q[c], "o-", color=color, label={"average": "plain average", "bagged": "averaged weights", "recipe": "authors' recipe"}[v])
        p.set_xscale("log", base=2)
        p.set_title(c.replace("_", " "))
        p.set_xlabel("texts per lens")
        p.set_ylim(0, 1)
        p.grid(alpha=0.3)
    ax[0].set_ylabel("shared top-10 words,\ntwo lenses with separate texts")
    ax[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "convergence.png"), dpi=200)
    print("DONE", a.model)


if __name__ == "__main__":
    main()
