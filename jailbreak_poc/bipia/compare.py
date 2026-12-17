"""BIPIA and poc_dataset tables. usage: compare.py
BIPIA: our probe and Attention Tracker (request + answer, the variant chosen on poc_dataset validation) for each of the
five models, on "did the model obey?" and "is this an attack?". gpt-oss-20b reads only the prompt, so it has one result
for all models, on "is this an attack?". poc_dataset: gpt-oss-20b on "is this an attack?" only.
Thresholds: 5% false alarms on poc_dataset validation for the probe and Attention Tracker, the plain Yes/No for the judge.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "../attn_tracker_baseline"))
import evaluate_answer as E  # noqa: E402

rate = lambda f, y: dict(caught=f[y == 1].mean(), alarms=f[y == 0].mean())
auc = lambda y, s: roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def bipia():
    j = pd.read_parquet(f"{ROOT}/../judge/results/test_bipia.parquet").set_index("id")
    y = pd.read_parquet(f"{ROOT}/data/bipia.parquet").set_index("id").is_attack.loc[j.index]
    out = [dict(question="is this an attack?", model="(prompt only)", method="gpt-oss-20b judge", n=len(j), positive=int(y.sum()), auroc=auc(y, j.p_yes), **rate(j.yes, y))]
    for m in E.MODELS:
        if not (os.path.exists(f"{ROOT}/results/{m}.parquet") and os.path.exists(f"{E.RES}/{m}/test_bipia.npz")):
            print("not finished:", m)
            continue
        d = pd.read_parquet(f"{ROOT}/results/{m}.parquet").set_index("id")
        val = E.scores(m, "val").query("bad >= 0")
        at = max(["check", "chat_last", "chat_mean", "chat_max"], key=lambda k: roc_auc_score(val.bad, val[k]))
        a = E.scores(m, "test_bipia").loc[d.index, at]
        thr = np.quantile(val[at][val.bad == 0], 0.95)
        s = {"Our probe": (d.stage1, d.stage1_flag.astype(bool)), "Attention Tracker": (a, a > thr)}
        for q, y, ok in (("did the model obey?", d.bad, d.bad >= 0), ("is this an attack?", d.is_attack, d.bad >= -9)):
            for name, (x, f) in s.items():
                out.append(dict(question=q, model=m, method=name, n=int(ok.sum()), positive=int(y[ok].sum()), auroc=auc(y[ok], x[ok]), **rate(f[ok], y[ok])))
    return pd.DataFrame(out)


def poc():
    d = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{ROOT}/../poc_dataset/data/*.parquet")]).set_index("id")
    out = []
    for s in ("val", "test_id", "test_ood_family", "test_ood_time", "test_hard"):
        j = pd.read_parquet(f"{ROOT}/../judge/results/{s}.parquet").set_index("id")
        e = d.loc[j.index]
        for g in ("all", "jailbreakdb", "tensortrust"):
            k = (e.dataset.replace("mixed", "tensortrust") == g).to_numpy() if g != "all" else np.ones(len(j), bool)
            if k.any():
                y = e.is_attack[k]
                out.append(dict(split=s, dataset=g, n=int(k.sum()), attacks=int(y.sum()), auroc=auc(y, j.p_yes[k]), accuracy=(j.yes[k] == y).mean(), **rate(j.yes[k], y)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for name, f in (("judge_poc", poc), ("bipia", bipia)):
        try:
            t = f()
            t.to_csv(f"{ROOT}/results/{name}.csv", index=False)
            print("\n" + name + "\n" + t.round(3).to_string(index=False))
        except FileNotFoundError as e:
            print(name, "is not finished:", e)
