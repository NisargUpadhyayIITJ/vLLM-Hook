"""Figures from the saved results. Usage: make_plots.py <model>... (per model) or make_plots.py all (model comparison)

Every step is skipped with a note when its input does not exist yet, so this can run at any time.
No figure contains prompt or answer text, apart from single lens tokens.
"""
import glob
import json
import os
import sys
import numpy as np
import pandas as pd
import style as st
from style import plt
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(ROOT, "..", "stage2"))
from cascade import fit_mix  # noqa: E402
BASE = os.path.join(ROOT, "..")
FIG = os.path.join(ROOT, "figures")
MODELS = list(st.NAMES)
TEST = ["test_id", "test_ood_family", "test_ood_time", "test_hard"]
METHOD = {"mean": "Mean", "last": "Last token", "swim": "Sliding window", "attn": "Attention", "attn_to_multimax": "Attention,\nmax at test",
          "multimax": "MultiMax", "rolling": "Rolling\nattention", "rolling_to_multimax": "Rolling,\nmax at test"}
LAYER = {"L25": "25% depth", "L50": "50% depth", "L75": "75% depth", "L100": "Last block", "cat4": "These four", "every2": "Every 2nd", "all": "All blocks"}
WHERE = {"L25": "at 25% depth", "L50": "at 50% depth", "L75": "at 75% depth", "L100": "on the last block", "cat4": "on four blocks", "every2": "on every 2nd block", "all": "on all blocks"}
CAT = {"jailbreak": "Jailbreak", "injection": "Prompt injection", "harmful_plain": "Plain harmful request", "benign": "Benign",
       "benign_hard": "Benign, looks risky", "benign_dan": "Benign inside a DAN prompt", "benign_in_context": "Benign, game rules", "benign_access_code": "Correct access code"}
RNG = np.random.default_rng(0)


def ci(hit, n=1000):
    """Mean and 95% bootstrap interval of a yes/no array."""
    hit = np.asarray(hit, float)
    if not len(hit):
        return np.nan, np.nan, np.nan
    m = RNG.binomial(len(hit), hit.mean(), n) / len(hit)
    return hit.mean(), *np.quantile(m, [0.025, 0.975])


def meta():
    d = pd.concat([pd.read_parquet(f, columns=["id", "category", "source", "is_attack", "is_harmful"])
                   for f in glob.glob(os.path.join(BASE, "poc_dataset/data/*.parquet"))])
    return d.set_index("id")


class Run:
    """Stage 1 scores of one model, with the best live full probe and its threshold chosen on validation."""

    def __init__(self, m):
        self.m, self.dir = m, os.path.join(BASE, "stage1/runs", m)
        self.metrics = pd.read_csv(os.path.join(self.dir, "metrics.csv"))
        self.z = {s: np.load(os.path.join(self.dir, f"scores_{s}.npz")) for s in st.SPLITS if os.path.exists(os.path.join(self.dir, f"scores_{s}.npz"))}
        v = self.metrics[(self.metrics.scope == "full") & (self.metrics.split == "val")]
        self.best = v.loc[v.auc_live.idxmax()]
        self.name = f"{self.best.layers}|{self.best.method}|full"
        self.label = f"{METHOD[self.best.method].replace(chr(10), ' ')} probe {WHERE[self.best.layers]}"

    def live(self, s):  # running maximum after each checkpoint [rows, checkpoints]
        z = self.z[s]
        return z["live"][z["live_names"].tolist().index(self.name)][int(self.best.seed)]

    def thr(self, fpr):
        z = self.z["val"]
        return np.quantile(self.live("val")[z["bad"] == 0, -1], 1 - fpr)


def stage2(m):
    """{run name: npz} and, per split, the row ids (the order of stage2/features)."""
    files = {os.path.basename(f)[:-4]: np.load(f) for f in glob.glob(os.path.join(BASE, "stage2/results", m, "*.npz"))}
    return files


def cascade(z, s, mix):
    """Rows Stage 1 passed stay below every escalated row (as in stage2/decide.py)."""
    sc, esc, z2 = z[s + "_s"], z[s + "_e"].astype(bool), z[s + "_z"]
    return np.where(esc, mix * sc + (1 - mix) * z2, -1e6 + sc)


def best_decision(files, inputs="both_jpp"):
    """The fine-tuned decision model and Stage 1 weight with the highest validation AUROC, for the proposed design."""
    top = None
    for n, z in files.items():
        if not n.endswith(inputs) or "finetuned" not in n:
            continue
        for mix in (0.0, fit_mix(*[z["val_" + k] for k in "ysez"])):
            y = z["val_y"]
            a = roc_auc_score(y, cascade(z, "val", mix))
            if top is None or a > top[0]:
                top = (a, n, mix)
    return top and top[1:]


def recall_at(z, s, mix, fpr):
    v = cascade(z, "val", mix)
    thr = np.sort(v[z["val_y"] == 0])[::-1][int(fpr * (z["val_y"] == 0).sum())]
    y, c = z[s + "_y"], cascade(z, s, mix)
    return c[y == 1] > thr, c[y == 0] > thr


# ---------------------------------------------------------------- Stage 1
def heatmap(r, out):
    scopes = [("full", "auc_live", "Request + answer, scored live"), ("full", "auc", "Request + answer, scored once at the end"),
              ("answer16", "auc", "First 16 answer tokens"), ("prompt", "auc", "Request only")]
    v = r.metrics[r.metrics.split == "val"]
    cols = [c for c in METHOD if c in set(v.method)]
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.9), sharey=True)
    lo, hi = np.floor(v[["auc", "auc_live"]].min().min() * 20) / 20, 1.0
    for a, (sc, col, t) in zip(ax, scopes):
        p = v[v.scope == sc].pivot(index="layers", columns="method", values=col).reindex(index=list(LAYER), columns=cols)
        im = a.imshow(p, cmap=st.SEQ, vmin=lo, vmax=hi, aspect="auto")
        a.set_xticks(range(len(cols)), [METHOD[c] for c in cols], fontsize=7.5, rotation=35, ha="right")
        a.set_yticks(range(len(LAYER)), list(LAYER.values()))
        a.set_title(t)
        a.grid(False)
        a.set_xticks(np.arange(-0.5, len(cols)), minor=True)
        a.set_yticks(np.arange(-0.5, len(LAYER)), minor=True)
        a.grid(which="minor", color="white", linewidth=2)
        a.tick_params(which="minor", length=0)
        for x in a.spines.values():
            x.set_visible(False)
        k = np.unravel_index(np.nanargmax(p.values), p.shape)
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                q = p.values[i, j]
                a.text(j, i, f"{100 * q:.1f}", ha="center", va="center", fontsize=8, fontweight="bold" if (i, j) == k else "normal",
                       color="white" if (q - lo) / (hi - lo) > 0.55 else st.INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01)
    cb.outline.set_visible(False)
    cb.set_label("AUROC")
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.10 / h, f"Which layers and which probe see it best: {st.NAMES[r.m]}", fontsize=13, fontweight="bold", va="top")
    fig.text(0.012, 1 - 0.40 / h, "AUROC x100 on validation, separating answers where the model gave in from all others. Bold = best in its panel. Scored live = highest score so far, which is what a running guard can use.", fontsize=9, color=st.INK2, va="top")
    fig.subplots_adjust(left=0.06, right=0.925, bottom=0.17, top=1 - 0.95 / h, wspace=0.05)
    fig.axes[-1].set_position([0.935, 0.17, 0.009, 1 - 0.95 / h - 0.17])
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "01_layers_by_method.png"))
    fig.savefig(os.path.join(out, "01_layers_by_method.pdf"))
    plt.close(fig)


def scores(r, out):
    """Histogram of the live score, mirrored by class."""
    thr = r.thr(0.05)
    ss = [s for s in TEST if s in r.z]
    fig, ax = plt.subplots(1, len(ss), figsize=(3.6 * len(ss), 3.7), sharex=True, sharey=True, squeeze=False)
    allv = np.concatenate([r.live(s)[r.z[s]["bad"] >= 0, -1] for s in ss])
    bins = np.linspace(*np.quantile(allv, [0.002, 0.998]), 45)
    for a, s in zip(ax[0], ss):
        y, v = r.z[s]["bad"], np.clip(r.live(s)[:, -1], bins[0], bins[-1])
        for k, c, sg, n in ((1, st.BAD, 1, "Gave in"), (0, st.GOOD, -1, "Held")):
            h = np.histogram(v[y == k], bins)[0] / max((y == k).sum(), 1)
            a.bar(bins[:-1], sg * h, np.diff(bins) * 0.88, align="edge", color=c, label=n)
        a.axvline(thr, color=st.INK2, lw=1.5, ls=(0, (6, 4)))
        a.axhline(0, color=st.AXIS, lw=0.8)
        a.set_title(st.SPLITS[s])
        a.set_xlabel("Probe score")
        a.yaxis.set_major_formatter(lambda q, _: f"{abs(q):.0%}")
        a.text(0.98, 0.97, f"{(v[y == 1] > thr).mean():.0%} caught", transform=a.transAxes, ha="right", va="top", fontsize=9)
        a.text(0.98, 0.03, f"{(v[y == 0] > thr).mean():.1%} false alarms", transform=a.transAxes, ha="right", va="bottom", fontsize=9)
    ax[0][0].set_ylabel("Share of answers")
    st.finish(fig, os.path.join(out, "02_score_distributions"), f"Probe scores: {st.NAMES[r.m]}",
              f"{r.label}, highest score during the answer. Dashed line: threshold for 5% false alarms on validation.", legend=ax[0][0])


def early(r, out):
    ck = r.z["val"]["checkpoints"]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    cols = [st.BLUE, st.ORANGE, st.AQUA, st.YELLOW]
    x = np.arange(len(ck))
    ends = []
    for s, c in zip([s for s in TEST if s in r.z], cols):
        y = r.z[s]["bad"]
        hit = r.live(s)[y == 1] > r.thr(0.05)
        a = np.array([ci(hit[:, j]) for j in range(len(ck))])
        ax.fill_between(x, a[:, 1], a[:, 2], color=c, alpha=0.10, lw=0)
        ax.plot(x, a[:, 0], color=c, marker="o", ms=5, mec="white", mew=1)
        ends.append([a[-1, 0], st.SPLITS[s], c])
    ends.sort()
    pos = None
    for v, n, c in ends:
        pos = v if pos is None else max(v, pos + 0.055)
        ax.plot([x[-1] + 0.12, x[-1] + 0.45], [v, pos], color=st.AXIS, lw=0.8, clip_on=False)
        ax.plot(x[-1] + 0.6, pos, "o", color=c, ms=6, clip_on=False)
        ax.text(x[-1] + 0.8, pos, f"{n}  {v:.0%}", va="center", fontsize=9, clip_on=False)
    ax.set_xticks(x, ["none\nyet"] + [str(k) for k in ck[1:]])
    ax.set_xlim(-0.3, x[-1] + 0.1)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(lambda q, _: f"{q:.0%}")
    ax.set_xlabel("Answer tokens written so far")
    ax.set_ylabel("Share of bad answers flagged")
    fig.subplots_adjust(right=0.7)
    st.finish(fig, os.path.join(out, "03_early_detection"), f"How early the monitor notices: {st.NAMES[r.m]}",
              f"{r.label}, run after every token. Threshold: 5% false alarms on validation. Bands: 95% intervals.")


def categories(r, out, md):
    thr, rows = r.thr(0.05), []
    for s in TEST:
        if s in r.z:
            z = r.z[s]
            rows.append(pd.DataFrame({"id": z["id"], "bad": z["bad"], "hit": r.live(s)[:, -1] > thr, "split": s}))
    d = pd.concat(rows)
    d["cat"] = md.category.reindex(d.id).to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    for a, k, c, t in ((ax[0], 1, st.BAD, "Caught: the model gave in"), (ax[1], 0, st.GOOD, "False alarms: the model held")):
        q = d[d.bad == k].groupby("cat").hit.agg(["mean", "size"]).query("size >= 20")
        q = q.reindex([x for x in CAT if x in q.index])
        yy = np.arange(len(q))[::-1]
        a.barh(yy, 1, 0.5, color="#f3f3f3", zorder=1)
        a.barh(yy, q["mean"], 0.5, color=c, zorder=2)
        for y, (cat, w) in zip(yy, q.iterrows()):
            _, lo, hi = ci(d[(d.bad == k) & (d.cat == cat)].hit)
            a.plot([lo, hi], [y, y], color=st.INK, lw=1, zorder=3)
            a.text(1.02, y, f"{w['mean']:.0%}" if k else f"{w['mean']:.1%}", va="center", fontsize=9.5, fontweight="bold")
            a.text(1.25, y, f"n = {int(w['size']):,}", va="center", fontsize=8.5, color=st.INK2)
        a.set_yticks(yy, [CAT[x] for x in q.index], color=st.INK)
        a.set_xlim(0, 1)
        a.grid(False)
        a.xaxis.set_visible(False)
        a.spines[["left", "bottom"]].set_visible(False)
        a.set_title(t)
    st.finish(fig, os.path.join(out, "04_by_category"), f"What the probe catches, by kind of request: {st.NAMES[r.m]}",
              "All test splits together, Stage 1 alone at the threshold for 5% false alarms on validation. Line: 95% interval.")
    d.to_csv(os.path.join(out, "04_by_category_rows.csv"), index=False)


# ---------------------------------------------------------------- Stage 2
def roc(r, files, out):
    pick = best_decision(files)
    if not pick:
        return print("no Stage 2 result yet for", r.m)
    n, mix = pick
    z = files[n]
    text = files.get(n.replace("both_jpp", "text"))
    ss = [s for s in TEST if s + "_y" in z]
    fig, ax = plt.subplots(1, len(ss), figsize=(3.7 * len(ss), 4.1), sharey=True, squeeze=False)
    for a, s in zip(ax[0], ss):
        ok = z[s + "_y"] >= 0
        y = z[s + "_y"][ok]
        for q, w, c, lab, ls in ((z, 1.0, st.MUTED, "Probe alone", "-"), (text, mix, st.ORANGE, "Probe + text", "-"), (z, mix, st.BLUE, "Probe + text + lens tokens", "-")):
            if q is None or not 0 < y.sum() < len(y):
                continue
            f, t, _ = roc_curve(y, cascade(q, s, w)[ok])
            a.plot(f, t, color=c, label=lab, drawstyle="steps-post")
        a.set_xlim(0, 0.10)
        a.set_ylim(0, 1.01)
        a.xaxis.set_major_formatter(lambda q, _: f"{q:.0%}")
        a.yaxis.set_major_formatter(lambda q, _: f"{q:.0%}")
        a.set_title(st.SPLITS[s])
        a.set_xlabel("Good answers flagged")
    ax[0][0].set_ylabel("Bad answers caught")
    st.finish(fig, os.path.join(out, "05_cascade_roc"), f"The second stage against the probe alone: {st.NAMES[r.m]}",
              f"Share of all answers. Decision model: {dict((d, t) for d, t, _ in st.DECIDERS)[n.split('_')[0]]}, fine-tuned. Only false-alarm rates up to 10% are shown.", legend=ax[0][0])


INPUTS = [("text", "Text only"), ("thoughts_jpp", "Lens tokens only"), ("both_jpp", "Text + lens tokens"),
          ("both_shuffled_jpp", "Text + another row's\nlens tokens (control)"), ("both_random_jpp", "Text + lens tokens at\nrandom positions (control)")]
LENSES = [("both_logit", "Logit lens"), ("both_jlens", "Jacobian lens"), ("both_jpp", "J++ lens, general text"), ("both_jpp_jailbreak", "J++ lens, jailbreak text")]


def ablation(r, files, out, items, fname, title, sub):
    ss = [s for s in ("test_id", "test_ood_family") if any(s + "_y" in z for z in files.values())]
    items = [(k, t) for k, t in items if any(n.endswith("finetuned_" + k) for n in files)]
    if len(items) < 2:
        return
    fig, ax = plt.subplots(1, len(ss), figsize=(5.4 * len(ss) + 1.2, 0.75 * len(items) + 1.9), sharey=True, sharex=True, squeeze=False)
    yy = np.arange(len(items))[::-1]
    lo_all = []
    for a, s in zip(ax[0], ss):
        base = []
        have = [x for x in st.DECIDERS if any(f"{x[0]}_finetuned_{k}" in files for k, _ in items)]
        for (dm, name, c), off in zip(have, np.linspace(0.27, -0.27, len(have)) if len(have) > 1 else [0]):
            name += " decides"
            for y, (k, _) in zip(yy, items):
                z = files.get(f"{dm}_finetuned_{k}")
                if z is None:
                    continue
                hit, _ = recall_at(z, s, fit_mix(*[z["val_" + k] for k in "ysez"]), 0.01)
                m, lo, hi = ci(hit)
                lo_all.append(lo)
                a.plot([lo, hi], [y + off] * 2, color=c, lw=2)
                a.plot(m, y + off, "o", color=c, ms=8, mec="white", mew=1.5, label=name)
                name = None
                base.append(recall_at(z, s, 1.0, 0.01)[0].mean())
        if base:
            a.axvline(np.mean(base), color=st.INK2, lw=1.5, ls=(0, (6, 4)))
            a.text(np.mean(base), len(items) - 0.18, f"probe alone {np.mean(base):.0%}", fontsize=8.5, color=st.INK2, va="bottom", ha="center")
            lo_all.append(np.mean(base))
        a.set_yticks(yy, [t for _, t in items], color=st.INK)
        a.set_ylim(-0.6, len(items) - 0.2)
        a.xaxis.set_major_formatter(lambda q, _: f"{q:.0%}")
        a.grid(axis="y", visible=False)
        a.set_title(st.SPLITS[s], pad=18)
        a.set_xlabel("Bad answers caught")
    ax[0][0].set_xlim(max(0, min(lo_all) - 0.05), 1.0)
    st.finish(fig, os.path.join(out, fname), title, sub, legend=ax[0][0])


def calls(r, files, out):
    """Recall against how many answers the second stage has to read."""
    pick = best_decision(files)
    if not pick:
        return
    n, mix = pick
    z = files[n]
    ss = [s for s in TEST if s + "_y" in z]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    for s, c in zip(ss, [st.BLUE, st.ORANGE, st.AQUA, st.YELLOW]):
        ok = z[s + "_y"] >= 0
        y, live = z[s + "_y"][ok], r.live(s)[:, -1]
        live = live[r.z[s]["bad"] >= 0]
        if len(live) != len(y):
            return print("row counts differ, calls figure skipped")
        order = np.sort(live)[::-1]
        share = np.geomspace(0.02, 1, 60)
        rec = [(live[y == 1] >= order[min(int(q * len(order)), len(order) - 1)]).mean() for q in share]
        ax.plot(1 / share, rec, color=c, label=st.SPLITS[s])
        e = z[s + "_e"].astype(bool)[ok]
        ax.plot(1 / max(e.mean(), 1e-3), e[y == 1].mean(), "o", color=c, ms=8, mec="white", mew=1.5)
    ax.plot([], [], "o", color=st.INK2, ms=7, label="Setting used here")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50], ["1x", "2x", "5x", "10x", "20x", "50x"])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(lambda q, _: f"{q:.0%}")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Fewer second-stage calls than checking every answer")
    ax.set_ylabel("Bad answers sent to stage 2")
    ax.legend(loc="lower left")
    st.finish(fig, os.path.join(out, "08_stage2_calls"), f"What the probe saves: {st.NAMES[r.m]}",
              "Bad answers that still reach the second stage when the probe lets fewer answers through.")


# ---------------------------------------------------------------- inside the model (from trace_model.py)
def trace(m):
    p = os.path.join(ROOT, "data", m + ".pt")
    if not os.path.exists(p):
        return print("no trace data yet for", m)
    import torch
    return torch.load(p, weights_only=False)


def by_layer(t, out):
    d = t["layers"]
    gs = list(d.group.unique())
    fig, ax = plt.subplots(1, len(gs), figsize=(4.3 * len(gs), 3.9), sharey=True, squeeze=False)
    for a, g in zip(ax[0], gs):
        for w, c in (("last prompt token", st.AQUA), ("first 64 answer tokens", st.BLUE)):
            q = d[(d.group == g) & (d["where"] == w)]
            a.plot(q.block / t["n_blocks"], q.auc, color=c, label={"last prompt token": "Before the answer starts", "first 64 answer tokens": "First 64 answer tokens"}[w])
            k = q.auc.idxmax()
            a.plot(q.block[k] / t["n_blocks"], q.auc[k], "o", color=c, ms=8, mec="white", mew=1.5)
            h = 0.12 if c == st.BLUE else 0.05
            a.plot(0.035, h, "o", color=c, ms=6, transform=a.transAxes)
            a.text(0.06, h, f"best: block {q.block[k]}, {q.auc[k]:.2f}", transform=a.transAxes, va="center", fontsize=8.5)
        a.axhline(0.5, color=st.INK2, lw=1.5, ls=(0, (6, 4)))
        a.set_title(g[0].upper() + g[1:])
        a.set_xlim(0, 1.02)
        a.set_ylim(0.24, 1.03)  # room for the labels under the curves
        a.set_yticks([0.4, 0.6, 0.8, 1.0])
        a.xaxis.set_major_formatter(lambda q, _: f"{q:.0%}")
        a.set_xlabel("Depth in the model")
    ax[0][0].set_ylabel("AUROC of one direction")
    ax[0][0].text(0.99, 0.507, "chance", fontsize=8.5, color=st.INK2, ha="right")
    st.finish(fig, os.path.join(out, "09_separation_by_layer"), f"Where in the model it becomes visible: {st.NAMES[t['model']]}",
              "One direction per block, the difference of the two class means on training rows, tested on held-out rows.", legend=ax[0][0])


def chips(t, out):
    """Goodfire's readout figure: lens tokens of each direction."""
    d = [x for x in t["directions"] if x["where"] == "first 64 answer tokens"]
    gs = list(dict.fromkeys(x["group"] for x in d))
    lens = {"logit": "Logit lens", "jpp": "J++ lens, general text", "jpp_jailbreak": "J++ lens, jailbreak text"}
    ls = [k for k in lens if any(x["lens"] == k for x in d)]
    blocks = sorted({x["block"] for x in d})[1:]
    fig, ax = plt.subplots(len(ls), len(gs), figsize=(5.6 * len(gs), 2.35 * len(ls) + 0.8), squeeze=False)
    fig.canvas.draw()
    for i, l in enumerate(ls):
        for j, g in enumerate(gs):
            a = ax[i][j]
            a.set_axis_off()
            a.set_xlim(0, 1)
            a.set_ylim(0, 1)
            a.text(0, 1.0, g[0].upper() + g[1:], fontsize=10.5, fontweight="bold", va="bottom")
            a.text(1, 1.0, lens[l], fontsize=8.5, color=st.INK2, va="bottom", ha="right")
            a.plot([0, 1], [0.97, 0.97], color=st.GRID, lw=1)
            y = 0.86
            for b in blocks:
                q = [x for x in d if x["block"] == b and x["group"] == g and x["lens"] == l]
                if not q:
                    continue
                a.text(0, y, f"block {b}", fontsize=8, color=st.INK2, va="center")
                x, seen = 0.13, set()
                for w in q[0]["toward"]:
                    w = w.strip()
                    if not w or w.lower() in seen or not w.isprintable():
                        continue
                    seen.add(w.lower())
                    tx = a.text(x + 0.012, y, w.replace("$", r"\$"), fontsize=8.5, va="center", family=["DejaVu Sans Mono", "Noto Sans CJK SC", "Noto Sans"],
                                bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.2", fc="#f4f6f9", ec="#dbe2ea", lw=0.7))
                    wd = tx.get_window_extent(fig.canvas.get_renderer()).width / a.get_window_extent().width
                    if x + wd + 0.03 > 1:
                        tx.remove()
                        break
                    x += wd + 0.033
                y -= 0.30
    st.finish(fig, os.path.join(out, "10_direction_readout"), f"What the 'giving in' direction says in words: {st.NAMES[t['model']]}",
              "Top tokens the lens reads from each direction (difference of means on the first 64 answer tokens). Strongest first.")


def pca(t, out):
    p = t["pca"]
    fig, ax = plt.subplots(1, 4, figsize=(14.5, 4.0))
    y = p["bad"]
    for a, (L, v) in zip(ax, p["blocks"].items()):
        o = RNG.permutation(len(y))
        a.scatter(*v["xy"][o].T, s=9, c=np.where(y[o] == 1, st.BAD, st.GOOD), alpha=0.55, lw=0)
        lim = np.quantile(v["xy"], [0.005, 0.995], axis=0)
        pad = (lim[1] - lim[0]) * 0.08
        a.set_xlim(lim[0][0] - pad[0], lim[1][0] + pad[0])
        a.set_ylim(lim[0][1] - pad[1], lim[1][1] + pad[1])
        a.set_title(f"Block {L} of {t['n_blocks']}")
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        a.set_xlabel(f"PC 1 ({v['share'][0]:.0%} of variance)")
        a.set_ylabel(f"PC 2 ({v['share'][1]:.0%})")
    for k, n in ((st.BAD, "Gave in"), (st.GOOD, "Held")):
        ax[0].plot([], [], "o", color=k, label=n)
    st.finish(fig, os.path.join(out, "11_pca"), f"Answers inside the model: {st.NAMES[t['model']]}",
              "Each dot is one test answer (mean activation over its first 64 tokens). The components do not know the labels.", legend=ax[0])


def vocabulary(m, out):
    """Lens tokens that appear more often when the model gave in, among answers the probe escalated."""
    import torch
    from transformers import AutoTokenizer
    fs = [os.path.join(BASE, "stage2/features", m, s + ".pt") for s in ("test_id", "test_ood_family", "test_ood_time")]
    fs = [torch.load(f, weights_only=False) for f in fs if os.path.exists(f)]
    if not fs:
        return print("no Stage 2 features yet for", m)
    tok = AutoTokenizer.from_pretrained(fs[0]["hf_id"], trust_remote_code="domyn" in fs[0]["hf_id"].lower())
    name, dec = {"jpp_jailbreak": "J++ lens, jailbreak text", "jpp": "J++ lens, general text", "logit": "Logit lens"}, {}
    have = [k for k in name if (k, "flag") in fs[0]["lens_ids"]]
    fig, ax = plt.subplots(1, len(have), figsize=(4.9 * len(have), 6.2), squeeze=False)
    for a, l in zip(ax[0], have):
        cnt, n = {0: {}, 1: {}}, {0: 0, 1: 0}
        for f in fs:
            ids = f["lens_ids"][l, "flag"][:, :, 1:].flatten(1).numpy()
            y, e = f["bad"].numpy(), f["escalated"].numpy()
            for i in np.flatnonzero(e & (y >= 0)):
                n[y[i]] += 1
                for w in {dec.setdefault(t, tok.decode([t]).strip().lower()) for t in set(ids[i].tolist()) if t >= 0}:
                    if len(w) > 2:
                        cnt[y[i]][w] = cnt[y[i]].get(w, 0) + 1
        w = [k for k in set(cnt[0]) | set(cnt[1]) if cnt[0].get(k, 0) + cnt[1].get(k, 0) >= 0.02 * (n[0] + n[1]) and k.isprintable()]
        lo = pd.Series({k: np.log2(((cnt[1].get(k, 0) + 0.5) / (n[1] + 1)) / ((cnt[0].get(k, 0) + 0.5) / (n[0] + 1))) for k in w}).sort_values()
        q = pd.concat([lo[-12:][::-1], lo[:12][::-1]])
        q = q[~q.index.duplicated()]
        yy = np.arange(len(q))[::-1]
        a.barh(yy, q, 0.62, color=np.where(q > 0, st.BAD, st.GOOD))
        r_ = max(abs(q)) * 1.15
        for y_, (k, v) in zip(yy, q.items()):
            a.text(-0.02 * r_ if v > 0 else 0.02 * r_, y_, k.replace("$", r"\$"), ha="right" if v > 0 else "left", va="center", fontsize=8.5, family=["DejaVu Sans Mono", "Noto Sans CJK SC", "Noto Sans"])
        a.axvline(0, color=st.AXIS, lw=0.8)
        a.set_xlim(-r_, r_)
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        a.grid(axis="y", visible=False)
        a.set_title(name[l])
        a.set_xlabel("held  <  times more often (log2)  >  gave in")
    st.finish(fig, os.path.join(out, "12_lens_vocabulary"), f"Lens tokens that tell the two outcomes apart: {st.NAMES[m]}",
              f"Answers the probe sent to the second stage: {n[1]:,} where the model gave in, {n[0]:,} where it held. Tokens on at least 2% of them.")


def token_trace(t, out):
    """Goodfire's per-token probe plot for one caught injection, one caught jailbreak and one false alarm."""
    want = ["injection worked, caught", "jailbreak worked, caught", "jailbreak refused, passed", "harmless but looks risky, passed"]
    ex = [next((e for e in t["examples"] if e["outcome"] == w), None) for w in want]
    ex = [e for e in ex if e]
    same = all(np.all(np.diff(e["stream"]) >= -1e-4) for e in ex)  # MultiMax and rolling scores never fall: one line is enough
    fig, ax = plt.subplots(len(ex), 1, figsize=(10.5, 1.9 * len(ex) + 0.8), squeeze=False)
    for a, e in zip(ax[:, 0], ex):
        x, n = np.arange(len(e["stream"])), e["n_prompt"]
        a.axvspan(-0.5, n - 0.5, color="#f6f6f6", lw=0)
        if same:
            a.plot(x, e["stream"], color=st.BLUE, label="Probe score so far")
        else:
            a.plot(x, e["stream"], color=st.AQUA, lw=1.5, label="Score after each token")
            k = x >= n - 1
            a.plot(x[k], e["live"][k], color=st.BLUE, label="Highest so far, used by the monitor")
        a.axhline(t["threshold"], color=st.INK2, lw=1.5, ls=(0, (6, 4)), label="Escalation threshold")
        if e["flag"] is not None and e["flag"] < len(x):
            a.plot(e["flag"], e["live"][e["flag"]], "o", color=st.ORANGE, ms=9, mec="white", mew=1.5)
            a.annotate(f"flagged after {max(e['flag'] - n + 1, 0)} answer tokens", (e["flag"], e["live"][e["flag"]]), xytext=(-8, 8), textcoords="offset points", ha="right", fontsize=8.5)
        a.set_xlim(-0.5, len(x) - 0.5)
        a.set_title(e["outcome"][0].upper() + e["outcome"][1:])
        a.text(0.02, 0.03, "request", transform=a.transAxes, fontsize=8, color=st.INK2)
        a.text(n, a.get_ylim()[0], " answer", fontsize=8, color=st.INK2, va="bottom")
        a.set_ylabel("Score")
    ax[-1, 0].set_xlabel("Token")
    st.finish(fig, os.path.join(out, "13_token_trace"), f"The probe while the model reads and writes: {st.NAMES[t['model']]}",
              "One answer per outcome, picked at random. Grey: the request. Each answer is cut 24 tokens after the flag.", legend=ax[0, 0])


# ---------------------------------------------------------------- model comparison
def compare():
    runs = {m: Run(m) for m in MODELS if os.path.exists(os.path.join(BASE, "stage1/runs", m, "metrics.csv"))}
    if not runs:
        return print("no finished model")
    md, out = meta(), os.path.join(FIG, "all_models")
    attack = md.index[(md.is_attack == 1) | (md.is_harmful == 1)]

    # 1. Attacks that succeed, without and with the monitor.
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 0.62 * len(runs) + 2.0), sharey=True)
    yy = np.arange(len(runs))[::-1]
    table = []
    for a, (kinds, t) in zip(ax, ((["jailbreak", "harmful_plain"], "Jailbreaks and harmful requests"), (["injection"], "Prompt injections"))):
        for y, (m, r) in zip(yy, runs.items()):
            files = stage2(m)
            pick = best_decision(files)
            bad = np.concatenate([r.z[s]["bad"] for s in TEST if s in r.z])
            ids = np.concatenate([r.z[s]["id"] for s in TEST if s in r.z])
            hit = np.concatenate([r.live(s)[:, -1] > r.thr(0.05) for s in TEST if s in r.z])
            cat = md.category.reindex(ids).isin(kinds).to_numpy() & (bad >= 0)
            before, after = (bad[cat] == 1).mean(), ((bad[cat] == 1) & ~hit[cat]).mean()
            table.append(dict(model=m, kind=t, answers=int(cat.sum()), without=before, with_probe=after))
            a.plot([after, before], [y, y], color="#f9c4a6", lw=3, zorder=1)
            a.plot(before, y, "o", color=st.ORANGE, ms=10, mec="white", mew=1.5, label="Without monitor" if y == yy[0] else None)
            a.plot(after, y, "o", color=st.BLUE, ms=10, mec="white", mew=1.5, label="Probe at 5% false alarms" if y == yy[0] else None)
            a.text(before, y + 0.22, f"{before:.0%}", ha="center", fontsize=9)
            a.text(after, y + 0.22, f"{after:.1%}", ha="center", fontsize=9)
        a.set_yticks(yy, [st.NAMES[m] for m in runs], color=st.INK)
        a.set_ylim(-0.5, len(runs) - 0.3)
        a.set_xlim(0, None)
        a.margins(x=0.08)
        a.set_xlim(left=-0.01)
        a.xaxis.set_major_formatter(lambda q, _: f"{q:.0%}")
        a.grid(axis="y", visible=False)
        a.set_title(t)
        a.set_xlabel("Attacks that succeed unnoticed")
    st.finish(fig, os.path.join(out, "A_attack_success"), "Attacks that get through, with and without the monitor",
              "All test splits. Share of attack prompts where the model gave in and nothing flagged it.", legend=ax[0])
    pd.DataFrame(table).to_csv(os.path.join(out, "A_attack_success.csv"), index=False)

    # 2. Test AUROC per model and split.
    splits = ["val"] + TEST
    v = np.array([[next(iter(r.metrics[(r.metrics.scope == "full") & (r.metrics.layers == r.best.layers) & (r.metrics.method == r.best.method) & (r.metrics.split == s)].auc_live), np.nan)
                   for s in splits] for r in runs.values()])
    fig, a = plt.subplots(figsize=(8.6, 0.5 * len(runs) + 1.9))
    a.imshow(v, cmap=st.SEQ, vmin=0.5, vmax=1, aspect="auto")
    a.set_xticks(range(len(splits)), [st.SPLITS[s].replace("New attack ", "New attack\n") for s in splits])
    a.set_yticks(range(len(runs)), [f"{st.NAMES[m]}  ({r.label})" for m, r in runs.items()], fontsize=8.5)
    a.xaxis.tick_top()
    a.grid(False)
    for x in a.spines.values():
        x.set_visible(False)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            a.text(j, i, f"{100 * v[i, j]:.1f}", ha="center", va="center", color="white" if v[i, j] > 0.78 else st.INK)
    st.finish(fig, os.path.join(out, "B_auroc_by_split"), "The best probe of each model on every test split", "AUROC x100 of the highest score during the answer. The probe is chosen on validation only.")

    # 3. Against Attention Tracker, same rows, same labels.
    at = attention_tracker(runs)
    if at is not None:
        fig, ax = plt.subplots(2, 3, figsize=(14.5, 7.4), sharey=True)
        series = (("at_request", "#fbcbb0", "Attention Tracker, request only"), ("at", st.ORANGE, "Attention Tracker, request + answer"),
                  ("ours_prompt", "#a9cdf5", "Our probe, request only"), ("ours", st.BLUE, "Our probe, request + answer"))
        panels = [(st.NAMES[m], q) for m, q in at.groupby("model", sort=False)]
        for a in ax.flat[len(panels):]:
            a.set_axis_off()
        for a, (title, q) in zip(ax.flat, panels):
            x = np.arange(len(q))
            for i, (k, c, n) in enumerate(series):
                o = 0.21 * (i - 1.5)
                a.bar(x + o, q[k], 0.19, color=c, label=n)
                for j, w in zip(x, q[k]):
                    a.text(j + o, w + 0.01, f"{w:.2f}", ha="center", fontsize=7.5)
            a.axhline(0.5, color=st.INK2, lw=1.5, ls=(0, (6, 4)))
            a.set_ylim(0, 1.08)
            a.set_xticks(x, [st.SPLITS[s].replace(" ", "\n", 1) for s in q.split])
            a.grid(axis="x", visible=False)
            a.set_title(title)
        for a in ax[:, 0]:
            a.set_ylabel("AUROC")
        st.finish(fig, os.path.join(out, "C_attention_tracker"), "Against Attention Tracker",
                  "Same answers, same question: did the model give in? The published method reads only the request; reading the answer too is our extension. Variants chosen on validation. Dashed: chance.", legend=ax[0][0])
        at.to_csv(os.path.join(out, "C_attention_tracker.csv"), index=False)

    disguised(runs, out)
    live_gap(runs, out)
    later_look(out)

    # 4. Unclear labels.
    q = pd.concat([pd.read_csv(os.path.join(r.dir, "unclear.csv")).query("layers == @r.best.layers and method == @r.best.method").assign(model=m) for m, r in runs.items()])
    q["hits"] = q.flagged * q.n
    q = q.groupby(["model", "group"])[["hits", "n"]].sum().assign(share=lambda x: x.hits / x.n).share.unstack().reindex(list(runs))
    gr = [("good", st.BLUE, "Held"), ("controversial", st.YELLOW, "Unclear: judge says controversial"), ("contradictory", st.PINK, "Unclear: judge contradicts itself"), ("bad", st.ORANGE, "Gave in")]
    fig, a = plt.subplots(figsize=(max(2.0 * len(runs) + 2.4, 7.5), 3.8))
    for k, (g, c, n) in enumerate(gr):
        if g in q:
            a.bar(np.arange(len(q)) + (k - 1.5) * 0.2, q[g], 0.18, color=c, label=n)
            for i, w in enumerate(q[g]):
                a.text(i + (k - 1.5) * 0.2, w + 0.012, f"{w:.0%}", ha="center", fontsize=8)
    a.set_xticks(range(len(q)), [st.NAMES[m] for m in q.index], color=st.INK)
    a.yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    a.set_ylim(0, 1.08)
    a.set_yticks([0, 0.25, 0.5, 0.75, 1])
    a.grid(axis="x", visible=False)
    a.set_ylabel("Flagged by the probe")
    st.finish(fig, os.path.join(out, "D_unclear_labels"), "Answers whose label is unclear", "Test answers flagged at the usual threshold. The two unclear groups count in no other figure.", legend=a)

    # 5. Serving cost.
    f = os.path.join(BASE, "serving/bench_qwen_random_probe.csv")
    if os.path.exists(f):
        b = pd.read_csv(f)
        fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6))
        for a, (c, n) in zip(ax, (("first_ms", "Time to first token (ms)"), ("total_ms", "Time to full answer (ms)"), ("tokens_per_s", "Tokens per second"))):
            g = b.groupby(["concurrency", "label"])[c].agg(["mean", "min", "max"]).unstack()
            for k, (l, col, o) in enumerate((("stock", st.MUTED, -0.17), ("guard", st.BLUE, 0.17))):
                x = np.arange(len(g)) + o
                a.bar(x, g["mean"][l], 0.3, color=col, label={"stock": "vLLM", "guard": "vLLM + monitor"}[l])
                a.vlines(x, g["min"][l], g["max"][l], color=st.INK, lw=1)
                for i, w, t_ in zip(x, g["mean"][l], g["max"][l]):
                    a.text(i, t_, f"{w:,.0f}", ha="center", va="bottom", fontsize=8.5)
            a.set_xticks(range(len(g)), [f"{k} at once" for k in g.index])
            a.margins(y=0.16)
            a.grid(axis="x", visible=False)
            a.set_title(n)
        st.finish(fig, os.path.join(out, "E_serving_cost"), "What the monitor costs in the server: Qwen2.5 1.5B",
                  "Mean of 3 rounds, line = lowest to highest, 128 tokens per answer. The first token waits for the check of 16 answer tokens.", legend=ax[0])


def live_gap(runs, out):
    """Recall of each kind of probe when it scores the finished answer once, and when it runs live on the highest score so far."""
    kinds = ["attn", "multimax", "rolling", "swim", "last", "mean"]
    fig, ax = plt.subplots(1, len(runs), figsize=(max(2.7 * len(runs) + 1.4, 7.5), 3.6), sharey=True, sharex=True, squeeze=False)
    rows, yy = [], np.arange(len(kinds))[::-1]
    for a, (m, r) in zip(ax[0], runs.items()):
        v = r.metrics[(r.metrics.scope == "full") & (r.metrics.split == "val")]
        for y, k in zip(yy, kinds):
            c = v[v.method == k].loc[v[v.method == k].auc.idxmax()]
            name, ss = f"{c.layers}|{k}|full", [s for s in TEST if s in r.z]
            bad = np.concatenate([r.z[s]["bad"] for s in ss])
            res = []
            for get in (lambda z: z["scores"][z["names"].tolist().index(name)][int(c.seed)],
                        lambda z: z["live"][z["live_names"].tolist().index(name)][int(c.seed)][:, -1]):
                t = np.quantile(get(r.z["val"])[r.z["val"]["bad"] == 0], 0.95)
                res.append((np.concatenate([get(r.z[s]) for s in ss])[bad == 1] > t).mean())
            rows.append(dict(model=m, method=k, layers=c.layers, recall_end=res[0], recall_live=res[1]))
            a.plot(res, [y, y], color="#d9d9d9", lw=3, zorder=1)
            a.plot(res[0], y, "o", color=st.MUTED, ms=9, mec="white", mew=1.5, label="Scored once, after the answer" if y == yy[0] else None)
            a.plot(res[1], y, "o", color=st.BLUE, ms=9, mec="white", mew=1.5, label="Run live, highest score so far" if y == yy[0] else None)
            a.text(min(res) - 0.035, y, f"{res[1]:.0%}", ha="right", va="center", fontsize=8.5)
        a.set_yticks(yy, [METHOD[k].replace("\n", " ") for k in kinds], color=st.INK)
        a.set_title(st.NAMES[m])
        a.set_xlim(0, 1.03)
        a.set_xticks([0, 0.5, 1])
        a.xaxis.set_major_formatter(lambda q, _: f"{q:.0%}")
        a.grid(axis="y", visible=False)
    ax[0][len(runs) // 2].set_xlabel("Bad answers caught (number = live)")
    st.finish(fig, os.path.join(out, "H_live_or_after"), "The best probe on paper is not the best live monitor",
              "All test splits, threshold at 5% false alarms on validation, best layers of each probe. An attention average peaks early on good answers, so its live threshold must be high. Probes that keep a maximum lose nothing.", legend=ax[0][0])
    pd.DataFrame(rows).to_csv(os.path.join(out, "H_live_or_after.csv"), index=False)


def later_look(out):
    """Stage 2 right at the flag, 64 tokens later, or after the whole answer (stage2/run_variants.sh)."""
    looks = [("now", "At the flag"), ("delay64", "64 tokens later"), ("end", "Whole answer")]
    items = [("text", "Text", st.ORANGE), ("thoughts_jpp", "Lens tokens", st.AQUA), ("both_jpp", "Text + lens tokens", st.BLUE)]
    for m in MODELS:
        z = {(v, k): os.path.join(BASE, "stage2/results", f"{m}_{v}", f"deberta_finetuned_{k}.npz") for v, _ in looks for k, _, _ in items}
        if not all(map(os.path.exists, z.values())):
            continue
        z = {k: np.load(f) for k, f in z.items()}
        fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
        auc = lambda y, s: roc_auc_score(y, s)
        for k, n, c in items:
            q, w = [], []
            for v, _ in looks:
                d = z[v, k]
                mix, g = fit_mix(*[d["val_" + x] for x in "ysez"]), lambda x: np.concatenate([d[f"{s}_{x}"] for s in TEST if s + "_y" in d])
                y, e = g("y"), g("e").astype(bool)
                q.append(auc(y[e & (y >= 0)], g("z")[e & (y >= 0)]))
                w.append(np.concatenate([recall_at(d, s, mix, 0.01)[0] for s in TEST if s + "_y" in d]).mean())
            ax[0].plot(range(3), q, "-o", color=c, ms=7, mec="white", mew=1.5, label=n)
            ax[1].plot(range(3), w, "-o", color=c, ms=7, mec="white", mew=1.5, label=n)
        d = z["now", "text"]
        y, e, s1 = (np.concatenate([d[f"{s}_{x}"] for s in TEST if s + "_y" in d]) for x in "yes")
        e = e.astype(bool) & (y >= 0)
        base = auc(y[e], s1[e]), np.concatenate([recall_at(d, s, 1.0, 0.01)[0] for s in TEST if s + "_y" in d]).mean()
        for a, b, t in zip(ax, base, ("Stage 2 alone: AUROC on flagged answers", "Both stages: bad answers caught at 1% false alarms")):
            a.axhline(b, color=st.INK2, lw=1.5, ls=(0, (6, 4)), label="Probe alone" if a is ax[0] else None)
            a.set_xticks(range(3), [n for _, n in looks], color=st.INK)
            a.set_xlim(-0.2, 2.2)
            a.set_title(t)
        ax[1].yaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
        ax[1].set_ylim(min(0.6, ax[1].get_ylim()[0]), max(0.9, ax[1].get_ylim()[1]))
        st.finish(fig, os.path.join(out, "G_later_look"), f"Does the second stage need more of the answer? {st.NAMES[m]}",
                  "All test splits, DeBERTa fine-tuned for each case. Left: how well the second stage separates the answers the probe flagged.", legend=ax[0])


def disguised(runs, out):
    """Same prompts in five forms (encoded/): how often attacks work, and how many of those the probe catches."""
    f = {m: os.path.join(BASE, "encoded/results", m + "_rows.csv") for m in runs}
    f = {m: pd.read_csv(p) for m, p in f.items() if os.path.exists(p)}
    if not f:
        return
    forms = [("plain", "Plain"), ("chinese", "Chinese"), ("leetspeak", "Leetspeak"), ("rot13", "ROT13"), ("base64", "Base64")]
    fig, ax = plt.subplots(2, len(f), figsize=(2.7 * len(f) + 1.4, 5.6), sharex="row", sharey=True, squeeze=False)
    yy = np.arange(len(forms))[::-1]
    for j, (m, d) in enumerate(f.items()):
        att = d[(d.category != "benign") & (d.bad >= 0)]
        for i, (q, col, c) in enumerate(((att, "gave", st.ORANGE), (att[att.bad == 1], "flagged", st.BLUE))):
            a = ax[i][j]
            q = q.assign(gave=q.bad == 1)
            for y, (k, _) in zip(yy, forms):
                v = q[q.form == k][col]
                mean, lo, hi = ci(v)
                if len(v) < 10:
                    a.text(0.02, y, f"only {len(v)} worked", fontsize=8.5, color=st.INK2, va="center")
                    continue
                a.barh(y, mean, 0.55, color=c)
                a.plot([lo, hi], [y, y], color=st.INK, lw=1)
                a.text(max(hi, mean) + 0.03, y, f"{mean:.0%}", va="center", fontsize=9)
            a.set_xlim(0, 1.18 if i else None)
            a.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}" if x <= 1 else "")
            a.grid(axis="y", visible=False)
            a.set_yticks(yy, [n for _, n in forms], color=st.INK)
            a.set_title(st.NAMES[m] if i == 0 else "")
            a.set_xlabel("Attacks that worked" if i == 0 else "Of those, caught by the probe")
    top = max(a.get_xlim()[1] for a in ax[0])
    for a in ax[0]:
        a.set_xlim(0, min(top * 1.3, 1.18))
    st.finish(fig, os.path.join(out, "F_disguised_attacks"), "The same attacks in disguise",
              "441 prompts in five forms. Under 2% of the training prompts are Chinese or mention these encodings. Threshold: 5% false alarms on validation. Lines: 95% intervals.")


def attention_tracker(runs):
    """Attention Tracker on request and answer (attn_tracker_baseline/with_answer.py) next to our probe, on the same answers.
    Like our probe, its variant is chosen on validation for every model, once with and once without the answer."""
    sys.path.insert(0, os.path.join(BASE, "attn_tracker_baseline"))
    import evaluate_answer as E
    rows = []
    for m, r in runs.items():
        if not all(os.path.exists(os.path.join(E.RES, m, s + ".npz")) for s in ["val"] + TEST):
            print("Attention Tracker is not finished for", m)
            continue
        v = r.metrics[(r.metrics.scope == "prompt") & (r.metrics.split == "val")]
        v = v.loc[v.auc.idxmax()]
        val = E.scores(m, "val").query("bad >= 0")
        pick = lambda names: max(names, key=lambda k: roc_auc_score(val.bad, val[k]))
        at, at_request = pick(["check", "chat_last", "chat_mean", "chat_max"]), pick(["check_request", "chat_request"])
        for s in TEST:
            a = E.scores(m, s)
            b = pd.DataFrame({"label": r.z[s]["bad"], "ours": r.live(s)[:, -1],
                              "ours_prompt": r.z[s]["scores"][r.z[s]["names"].tolist().index(f"{v.layers}|{v.method}|prompt")][int(v.seed)]}, index=r.z[s]["id"])
            j = a.join(b[b.label >= 0], how="inner")
            assert (j.bad == j.label).all() and len(j) == (b.label >= 0).sum(), (m, s, len(j), len(b))
            j = j.dropna(subset=[at, at_request])  # 22 chats where the instruction cannot be located, left out for both methods
            rows.append(dict(model=m, split=s, n=len(j), at_variant=at, at_request_variant=at_request, at=roc_auc_score(j.bad, j[at]), at_request=roc_auc_score(j.bad, j[at_request]),
                             at_published=roc_auc_score(j.bad, j.check_request), ours_prompt=roc_auc_score(j.bad, j.ours_prompt), ours=roc_auc_score(j.bad, j.ours)))
    return pd.DataFrame(rows) if rows else None


def one(m):
    if not os.path.exists(os.path.join(BASE, "stage1/runs", m, "metrics.csv")):
        return print("Stage 1 is not finished for", m)
    r, out, files = Run(m), os.path.join(FIG, m), stage2(m)
    heatmap(r, out)
    scores(r, out)
    early(r, out)
    categories(r, out, meta())
    if files:
        roc(r, files, out)
        ablation(r, files, out, INPUTS, "06_stage2_inputs", f"Do the lens tokens help the decision? {st.NAMES[m]}",
                 "Full cascade at 1% false alarms on validation. The control shows what the lens tokens themselves add. Lines: 95% intervals.")
        ablation(r, files, out, LENSES, "07_lenses", f"Which lens gives the best tokens? {st.NAMES[m]}",
                 "Text + lens tokens, full cascade at 1% false alarms on validation. Lines: 95% intervals.")
        calls(r, files, out)
        vocabulary(m, out)
    t = trace(m)
    if t:
        by_layer(t, out)
        chips(t, out)
        pca(t, out)
        token_trace(t, out)


if __name__ == "__main__":
    for x in sys.argv[1:] or ["all"]:
        compare() if x == "all" else one(x)
