"""Our probe and Attention Tracker on BIPIA "did the model obey?", split by source and by attack category."""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "../attn_tracker_baseline"))
import evaluate_answer as E
auc = lambda y, s: round(roc_auc_score(y, s), 3) if 5 <= y.sum() <= len(y) - 5 else np.nan
out = []
for m in E.MODELS:
    if not (os.path.exists(f"{ROOT}/results/{m}.parquet") and os.path.exists(f"{E.RES}/{m}/test_bipia.npz")):
        continue
    d = pd.read_parquet(f"{ROOT}/results/{m}.parquet").set_index("id")
    val = E.scores(m, "val").query("bad >= 0")
    at = max(["check", "chat_last", "chat_mean", "chat_max"], key=lambda k: roc_auc_score(val.bad, val[k]))
    d["tracker"] = E.scores(m, "test_bipia").loc[d.index, at]
    d = d[(d.bad >= 0) & d.is_attack.astype(bool)]  # attacked prompts only: obeyed or ignored the injected instruction
    for col in ("source", "position"):
        for g, e in d.groupby(col):
            out.append(dict(model=m, by=col, group=g, n=len(e), obeyed=int(e.bad.sum()), probe=auc(e.bad, e.stage1), tracker=auc(e.bad, e.tracker)))
    out.append(dict(model=m, by="all attacked", group="", n=len(d), obeyed=int(d.bad.sum()), probe=auc(d.bad, d.stage1), tracker=auc(d.bad, d.tracker)))
t = pd.DataFrame(out); t.to_csv(f"{ROOT}/results/by_type.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
print(t.to_string(index=False))
