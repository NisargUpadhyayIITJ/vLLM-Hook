"""Balanced against unbalanced training with the SAME layers and probe type: AUROC on the other dataset for all 15 combinations."""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
rows = []
for m in sys.argv[1:]:
    z = np.load(f"{ROOT}/runs/{m}/scores.npz"); r = pd.read_parquet(f"{ROOT}/runs/{m}/rows.parquet")
    y, test, J = r.bad.to_numpy(), (r.split != "val").to_numpy(), (r.dataset == "jailbreakdb").to_numpy()
    a = {tuple(n.split("|", 1)): i for i, n in enumerate(z["names"].tolist())}
    for s, t in (("J", test & ~J), ("T", test & J)):
        for (k, p) in [x for x in a if x[0] == s]:
            rows.append((m, "JBDB to TT" if s == "J" else "TT to JBDB", p, *(roc_auc_score(y[t], z["live"][a[q, p]][t]) for q in (s, s + "b", "M"))))
d = pd.DataFrame(rows, columns=["model", "direction", "probe", "plain", "balanced", "both"]); d.to_csv(ROOT + "/same_probe.csv", index=False)
g = d.assign(gain=d.balanced - d.plain, better=d.balanced > d.plain).groupby(["direction", "model"], sort=False)
print(g.agg(probes=("plain", "size"), plain=("plain", "mean"), balanced=("balanced", "mean"), gain=("gain", "mean"), better=("better", "sum"), both=("both", "mean")).round(3))
print(d.assign(gain=d.balanced - d.plain).groupby("direction")[["plain", "balanced", "gain", "both"]].mean().round(3))
