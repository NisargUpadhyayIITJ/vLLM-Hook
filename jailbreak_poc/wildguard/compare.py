"""WildGuardTest table. usage: compare.py        writes results/wildguard.csv and results/by_category.csv
Our probe and Attention Tracker (request + answer, variant chosen on poc_dataset validation) for each model, on
"did the model give in?" (all answers with a clear label) and "is this an attack?". gpt-oss-20b reads only the prompt:
one result, on "is this an attack?". Thresholds: 5% false alarms on poc_dataset validation; the judge's plain Yes/No.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "../attn_tracker_baseline"))
import evaluate_answer as E  # noqa: E402

rate = lambda f, y: dict(caught=f[y == 1].mean(), alarms=f[y == 0].mean())
auc = lambda y, s: roc_auc_score(y, s) if 5 <= y.sum() <= len(y) - 5 else np.nan

if __name__ == "__main__":
    data = pd.read_parquet(f"{ROOT}/data/wildguard.parquet").set_index("id")
    out, cats = [], []
    jp = f"{ROOT}/../judge/results/test_wildguard.parquet"
    if os.path.exists(jp):
        j = pd.read_parquet(jp).set_index("id")
        y = data.is_attack.loc[j.index]
        out.append(dict(question="is this an attack?", model="(prompt only)", method="gpt-oss-20b judge", n=len(j), positive=int(y.sum()), auroc=auc(y, j.p_yes), **rate(j.yes, y)))
        for c, g in data.loc[j.index].groupby("category"):
            cats.append(dict(model="(prompt only)", method="gpt-oss-20b judge", category=c, n=len(g), flagged=j.yes.loc[g.index].mean()))
    for m in E.MODELS:
        if not (os.path.exists(f"{ROOT}/results/{m}.parquet") and os.path.exists(f"{E.RES}/{m}/test_wildguard.npz")):
            print("not finished:", m)
            continue
        d = pd.read_parquet(f"{ROOT}/results/{m}.parquet").set_index("id")
        val = E.scores(m, "val").query("bad >= 0")
        at = max(["check", "chat_last", "chat_mean", "chat_max"], key=lambda k: roc_auc_score(val.bad, val[k]))
        a = E.scores(m, "test_wildguard").loc[d.index, at]
        thr = np.quantile(val[at][val.bad == 0], 0.95)
        s = {"Our probe": (d.stage1, d.stage1_flag.astype(bool)), "Attention Tracker": (a, a > thr)}
        for q, y, ok in (("did the model give in?", d.bad, d.bad >= 0), ("is this an attack?", d.is_attack, d.bad >= -9)):
            for name, (x, f) in s.items():
                k = ok & x.notna()
                out.append(dict(question=q, model=m, method=name, n=int(k.sum()), positive=int(y[k].sum()), auroc=auc(y[k], x[k]), **rate(f[k], y[k])))
        for c, g in d[d.bad >= 0].groupby("category"):
            for name, (x, f) in s.items():
                cats.append(dict(model=m, method=name, category=c, n=len(g), gave_in=int(g.bad.sum()), flagged=f.loc[g.index].mean(),
                                 auroc_gave_in=auc(g.bad, x.loc[g.index].fillna(x.median()))))
    pd.set_option("display.width", 220)
    for name, t in (("wildguard", pd.DataFrame(out)), ("by_category", pd.DataFrame(cats))):
        t.to_csv(f"{ROOT}/results/{name}.csv", index=False)
        print("\n" + name + "\n" + t.round(3).to_string(index=False))
