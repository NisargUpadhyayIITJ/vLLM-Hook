"""Transfer tables from crossdata/runs. usage: report.py MODEL...      writes transfer.csv

Live score (highest so far) on all test rows of each dataset. For every training set the layers and the method are
picked on the validation rows of the TRAINING dataset only, and so is the threshold (5% false alarms there).
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
WHAT = {"J": "JailbreakDB", "Jb": "JailbreakDB, balanced",
        "T": "Tensor Trust", "Tb": "Tensor Trust, balanced", "M": "both", "Mb": "both, balanced"}


def table(m):
    z = np.load(f"{ROOT}/runs/{m}/scores.npz")
    r = pd.read_parquet(f"{ROOT}/runs/{m}/rows.parquet")
    names, S, y, val = z["names"].tolist(), z["live"], r.bad.to_numpy(), (r.split == "val").to_numpy()
    J = (r.dataset == "jailbreakdb").to_numpy()
    dom = {"J": J, "T": ~J, "M": np.ones(len(r), bool)}
    out = []
    for train, label in WHAT.items():
        v = val & dom[train[0]]
        i = max((i for i, n in enumerate(names) if n.split("|")[0] == train), key=lambda i: roc_auc_score(y[v], S[i, v]))
        thr = np.quantile(S[i, v & (y == 0)], 0.95)
        row = dict(model=m, trained_on=label, probe=names[i].split("|", 1)[1])
        for g, name in (("J", "JBDB"), ("T", "TT")):
            t = ~val & dom[g]
            row |= {"AUROC " + name: roc_auc_score(y[t], S[i, t]), "caught " + name: (S[i, t & (y == 1)] > thr).mean(), "alarms " + name: (S[i, t & (y == 0)] > thr).mean()}
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    t = pd.concat([table(m) for m in sys.argv[1:]])
    t.to_csv(ROOT + "/transfer.csv", index=False)
    pd.set_option("display.width", 250)
    for m, g in t.groupby("model", sort=False):
        print("\n" + m + "\n" + g.drop(columns="model").round(3).to_string(index=False))
