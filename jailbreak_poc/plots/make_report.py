"""One page with the findings, the main table and every figure. Usage: make_report.py     Output: plots/report.html

The numbers in the text are computed from the saved results. Figures 14 and 15 show dataset text and are left out;
they are in plots/figures and in viewer.html.
"""
import base64
import glob
import html
import io
import os
import numpy as np
import pandas as pd
from PIL import Image
import style as st
from make_plots import BASE, FIG, MODELS, TEST, Run, best_decision, stage2
from cascade import cascade_score, fit_mix, table

ROOT = os.path.dirname(os.path.abspath(__file__))
PER_MODEL = [("01_layers_by_method", "Which layers and which probe"), ("02_score_distributions", "Score distributions"), ("03_early_detection", "How early it notices"),
             ("04_by_category", "By kind of request"), ("05_cascade_roc", "Second stage against the probe"), ("06_stage2_inputs", "What the second stage reads"),
             ("07_lenses", "Which lens"), ("08_stage2_calls", "Second-stage calls saved"), ("09_separation_by_layer", "Where it becomes visible"),
             ("10_direction_readout", "The direction in words"), ("11_pca", "Answers inside the model"), ("12_lens_vocabulary", "Lens vocabulary"), ("13_token_trace", "Token by token")]


def img(path, alt, width=1500):
    if not os.path.exists(path):
        return ""
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    b = io.BytesIO()
    im.quantize(128, dither=Image.Dither.NONE).save(b, "PNG", optimize=True)
    return f'<figure><img loading="lazy" alt="{html.escape(alt)}" width="{im.width}" height="{im.height}" src="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}"></figure>'


def tab(rows, head):
    cells = lambda r, t: "".join(f"<{t}>{c}</{t}>" for c in r)
    return f'<div class="scroll"><table><thead><tr>{cells(head, "th")}</tr></thead><tbody>{"".join(f"<tr>{cells(r, chr(116) + chr(100))}</tr>" for r in rows)}</tbody></table></div>'


runs = {m: Run(m) for m in MODELS if os.path.exists(os.path.join(BASE, "stage1/runs", m, "metrics.csv"))}
P = lambda x: f"{100 * x:.0f}%"
main, casc, dis, equal, control, n_bad, fprs = [], [], [], [], [], [], []


def equal_fpr(z, mix):
    """Bad answers caught when the threshold is set on each test split itself, at 1% false alarms."""
    out = []
    for s in TEST:
        k = z[s + "_y"] >= 0
        y, v = z[s + "_y"][k], cascade_score(z[s + "_s"], z[s + "_e"], z[s + "_z"], mix)[k]
        out.append(100 * (v[y == 1] > np.quantile(v[y == 0], 0.99, method="higher")).mean())
    return out


def gain(z, n=1000):
    """Points gained over the probe alone, mean of the four test splits, with a 95% bootstrap interval (both resampled together)."""
    rng, w, total = np.random.default_rng(0), fit_mix(*[z["val_" + k] for k in "ysez"]), 0
    caught = lambda y, v: 100 * (v[y == 1] > np.quantile(v[y == 0], 0.99, method="higher")).mean()
    for s in TEST:
        k = z[s + "_y"] >= 0
        y, a, b = z[s + "_y"][k], *[cascade_score(z[s + "_s"], z[s + "_e"], z[s + "_z"], q)[k] for q in (1.0, w)]
        g, h = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        d = [caught(y, b) - caught(y, a)]
        for _ in range(n):
            i = np.r_[rng.choice(g, len(g)), rng.choice(h, len(h))]
            d.append(caught(y[i], b[i]) - caught(y[i], a[i]))
        total = total + np.array(d) / len(TEST)
    lo, hi = np.percentile(total[1:], [2.5, 97.5])
    t = f"{total[0]:+.1f} ({lo:+.1f} to {hi:+.1f})"
    return f"<b>{t}</b>" if lo > 0 else t


gains = []
for m, r in runs.items():
    thr, row = r.thr(0.05), [st.NAMES[m], r.label]
    for s in TEST:
        y, h = r.z[s]["bad"], r.live(s)[:, -1] > thr
        row.append(f"{100 * h[y == 1].mean():.0f} / {100 * h[y == 0].mean():.1f}")
        fprs.append(100 * h[y == 0].mean())
    main.append(row)
    files = stage2(m)
    mix = lambda z: fit_mix(*[z["val_" + k] for k in "ysez"])
    rows = [(n, files.get(f"{dm}_finetuned_text")) for dm, n, _ in st.DECIDERS if dm != "laya"] + [("Opir with lens words", files.get("opir_finetuned_both_jpp"))]
    rows = [(n, equal_fpr(z, mix(z))) for n, z in rows if z is not None]
    if rows:
        z = next(iter(files.values()))
        n_bad += [int((z[s + "_y"] == 1).sum()) for s in TEST]
        rows = [("probe alone", equal_fpr(z, 1.0))] + [("+ " + n, v) for n, v in rows]
        top = np.round([v for _, v in rows]).max(0)
        equal += [[st.NAMES[m], n] + [f"<b>{x:.0f}</b>" if round(x) == t else f"{x:.0f}" for x, t in zip(v, top)] for n, v in rows]
    z = [files.get(f"{d}_finetuned_text") for d in ("opir", "gliguard", "deberta")]
    if all(x is not None for x in z):
        gains.append([st.NAMES[m]] + [gain(x) for x in z])
    for k, n in (("text", "text only"), ("both_jpp", "text + its lens words"), ("both_shuffled_jpp", "text + another answer's lens words")):
        z = files.get("deberta_finetuned_" + k)
        if z is not None:
            control.append([st.NAMES[m], n] + [f"{x:.0f}" for x in equal_fpr(z, mix(z))])
    for dm, n, _ in st.DECIDERS:
        for k, kn in (("text", "text"), ("thoughts_jpp", "lens tokens"), ("both_jpp", "text + lens tokens"), ("both_shuffled_jpp", "text + shuffled tokens")):
            z = files.get(f"{dm}_finetuned_{k}")
            if z is None:
                continue
            t = table({a: z[a] for a in z.files})
            t = t[t.target_fpr == 0.01].set_index(["decision", "split"])
            c = lambda d: [f"{100 * t.recall[d, s]:.0f} / {100 * t.fpr[d, s]:.1f}" for s in TEST]
            if not any(x[0] == st.NAMES[m] for x in casc):
                casc.append([st.NAMES[m], "<b>probe alone</b>"] + c("stage1_only"))
            casc.append([st.NAMES[m], f"+ {n}, {kn}"] + c("blend_fitted"))
    f = os.path.join(BASE, "encoded/results", m + ".csv")
    if os.path.exists(f):
        e = pd.read_csv(f).set_index("form")
        dis.append([st.NAMES[m]] + [f"{P(e.attack_success[k])} / {P(e.caught[k])}" for k in ("plain", "chinese", "leetspeak", "rot13", "base64")])

split_head = [st.SPLITS[s] for s in TEST]
live = pd.read_csv(os.path.join(FIG, "all_models/H_live_or_after.csv")).set_index(["method", "model"])
text = open(os.path.join(ROOT, "report_text.html")).read()
atk = pd.read_csv(os.path.join(FIG, "all_models/A_attack_success.csv"))
span = lambda x: f"{100 * x.min():.0f}–{100 * x.max():.0f}%"
fill = {"N_MODELS": ["no", "one", "two", "three", "four", "five"][len(runs)], "AS_WITHOUT": span(atk.without), "AS_WITH": span(atk.with_probe), "MAX_FPR": f"{max(fprs):.0f}%",
        "EQUAL": tab(equal, ["Model", "Decision"] + split_head), "GAIN": tab(gains, ["Model", "Opir", "GLiGuard", "DeBERTa"]), "CONTROL": tab(control, ["Model", "DeBERTa reads"] + split_head), "SMALLEST": f"{min(n_bad)}", "MAIN": tab(main, ["Model", "Probe"] + split_head), "CASCADE": tab(casc, ["Model", "Decision"] + split_head),
        "DISGUISE": tab(dis, ["Model", "Plain", "Chinese", "Leetspeak", "ROT13", "Base64"]),
        "ATTN_END": f"{P(live.recall_end['attn'].min())} to {P(live.recall_end['attn'].max())}", "ATTN_LIVE": f"{P(live.recall_live['attn'].min())} to {P(live.recall_live['attn'].max())}",
        "MAX_LIVE": f"{P(live.recall_live[['multimax', 'rolling']].min())} to {P(live.recall_live[['multimax', 'rolling']].max())}"}
for k in "ABCDEFGH":
    g = glob.glob(os.path.join(FIG, "all_models", k + "_*.png"))
    fill["FIG_" + k] = img(g[0], os.path.basename(g[0])[2:-4].replace("_", " ")) if g else ""
fill["MODELS"] = "".join(
    f'<details{" open" if i == 0 else ""}><summary>{st.NAMES[m]}</summary>' + "".join(img(os.path.join(FIG, m, f + ".png"), t + ": " + st.NAMES[m], 1300) for f, t in PER_MODEL) + "</details>"
    for i, m in enumerate(runs))
for k, v in fill.items():
    text = text.replace("{{" + k + "}}", str(v))
assert "{{" not in text, text[text.index("{{"):][:60]
open(os.path.join(ROOT, "report.html"), "w").write(text)
print(f"report.html {len(text) / 1e6:.1f} MB, {len(runs)} models")
