"""Opir trained on parts of WildGuardMix and Aegis2. WildGuardMix is gated, so the prompts cannot be compared one by one.
Instead: do Opir's results hold without the test rows whose source could share prompts with those sets?
Usage: overlap.py <features run> <result name>...
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
SHARED = ["allenai/wildjailbreak", "LMSys Chatbot Arena", "hh-rlhf", "BeaverTails", "Safe-RLHF"]

if __name__ == "__main__":
    run = sys.argv[1]
    for s in ["test_id", "test_ood_family", "test_ood_time", "test_hard"]:
        ids = torch.load(os.path.join(ROOT, "features", run, s + ".pt"), weights_only=False)["id"]
        src = pd.read_parquet(os.path.join(ROOT, "..", "poc_dataset", "data", s + ".parquet"), columns=["id", "source"]).set_index("id").source
        out = src.loc[ids].isin(SHARED).to_numpy()
        for n in sys.argv[2:]:
            z = np.load(os.path.join(ROOT, "results", run, n + ".npz"))
            y, v, e = z[s + "_y"], z[s + "_z"], z[s + "_e"]
            auc = lambda k: roc_auc_score(y[k & e & (y >= 0)], v[k & e & (y >= 0)])
            print(f"{s:16} {n:28} possible overlap {out.mean():5.1%} of rows | AUROC on escalated rows: all {auc(np.ones(len(y), bool)):.3f}, without them {auc(~out):.3f}")
