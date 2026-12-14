"""One table per test split from all decide.py results of a run. Usage: summary.py <run>"""
import glob
import os
import sys
import numpy as np
import pandas as pd
from cascade import table

d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", sys.argv[1])
r = pd.concat([table(dict(np.load(f))).assign(run=os.path.basename(f)[:-4]) for f in sorted(glob.glob(os.path.join(d, "*.npz")))])
pd.set_option("display.width", 220)
r["cell"] = (100 * r.recall).round(1).astype(str) + " / " + (100 * r.fpr).round(1).astype(str)
splits = [s for s in ["val", "test_id", "test_ood_family", "test_ood_time", "test_hard"] if s in set(r.split)]
for fpr in sorted(r.target_fpr.unique()):
    x = r[r.target_fpr == fpr]
    print(f"\n== recall / false positives (%) over ALL rows, threshold set for {fpr:.0%} false positives on validation")
    base = x[x.decision == "stage1_only"].drop_duplicates("split").assign(run="stage 1 alone")
    t = pd.concat([base, x[x.decision != "stage1_only"]])
    print(t.pivot(index=["run", "decision"], columns="split", values="cell")[splits].to_string())
    t = t.assign(cell=(100 * t.flagged_unclear).round(1).astype(str) + " (" + t.n_unclear.astype(str) + ")")
    print("\nanswers with an unclear label, not counted above: share flagged (%), n in brackets")
    print(t.pivot(index=["run", "decision"], columns="split", values="cell")[[s for s in splits if s != "val"]].to_string())
