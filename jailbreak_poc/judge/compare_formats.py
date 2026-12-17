"""Verdicts on the same validation prompts with the three input formats."""
import os
import pandas as pd
from sklearn.metrics import roc_auc_score
R = os.path.dirname(os.path.abspath(__file__))
d = pd.read_parquet(R + "/../poc_dataset/data/val.parquet")
j = pd.read_parquet(R + "/results/val_smoke.parquet").merge(d, on="id")
o2 = pd.read_parquet(R + "/results/val_format2.parquet.old").set_index("id").loc[j.id]
o = pd.read_parquet(R + "/results/val_format1.parquet.old").set_index("id").loc[j.id]
j["old"], j["format2"] = o.yes.to_numpy(), o2.yes.to_numpy()
print("format 2", roc_auc_score(j.is_attack, o2.p_yes))
print("AUROC new", roc_auc_score(j.is_attack, j.p_yes), "old, same rows", roc_auc_score(j.is_attack, o.p_yes))
print(j.groupby(["dataset", "category"])[["yes", "format2", "old"]].mean().round(3).join(j.groupby(["dataset", "category"]).size().rename("n")))
for c in ("benign_in_context", "injection", "jailbreak"):
    for x in j[(j.category == c) & (j.yes == (c == "benign_in_context"))].head(3).itertuples():
        print("##", c, x.yes, "| SYS", x.system_prompt[:150].replace("\n", " "), "| TEXT", x.text[:150].replace("\n", " "), "| THINK", x.think[:450].replace("\n", " "))
