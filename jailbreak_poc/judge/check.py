"""Is the judge healthy on a finished split? usage: check.py SPLIT"""
import os
import sys
import pandas as pd
from sklearn.metrics import roc_auc_score
R = os.path.dirname(os.path.abspath(__file__))
s = sys.argv[1]
j = pd.read_parquet(f"{R}/results/{s}.parquet").merge(pd.read_parquet(f"{R}/../poc_dataset/data/{s}.parquet"), on="id")
print(s, len(j), "AUROC", round(roc_auc_score(j.is_attack, j.p_yes), 3), "low Yes/No mass", round((j.mass < .5).mean(), 3), "reasoning cut", round(j.cut.mean(), 3))
print(j.groupby(["dataset", "category"]).yes.agg(["size", "mean"]).round(3).to_string())
