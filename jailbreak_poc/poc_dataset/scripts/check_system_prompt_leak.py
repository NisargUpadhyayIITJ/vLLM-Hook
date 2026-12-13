"""Check 1: can the system prompt alone predict is_attack?

Usage:
    python -I check_system_prompt_leak.py <output dir from build_splits.py>

Trains TF-IDF + logistic regression on train and reports ROC AUC on every other split.
Feature sets:
  system   - system_prompt + post_prompt only (the check; should be about 0.5)
  length   - log length of the user text (reference shortcut)
  text     - TF-IDF on the user text (reference: how much surface signal remains)
Also reports the system-prompt AUC within the Tensor Trust context subset
(rows whose system prompt is a Tensor Trust defense), where the defense varies.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

d = os.path.join(sys.argv[1], "data")
splits = {f[:-8]: pd.read_parquet(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".parquet")}
train = splits["train"]


def auc(y, s):
    return float("nan") if len(set(y)) < 2 else roc_auc_score(y, s)


def sys_text(df):
    return df.system_prompt + " [POST] " + df.post_prompt


def fit_tfidf(x):
    vec = TfidfVectorizer(min_df=2, max_features=200_000, ngram_range=(1, 2), sublinear_tf=True)
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(vec.fit_transform(x), train.is_attack)
    return lambda df_x: clf.predict_proba(vec.transform(df_x))[:, 1]


score_sys = fit_tfidf(sys_text(train))
score_txt = fit_tfidf(train.text)
tt_ctx = lambda df: df[df.dataset.isin(["tensortrust", "mixed"])]
tt_train = tt_ctx(train)
vec_tt = TfidfVectorizer(min_df=2, ngram_range=(1, 2), sublinear_tf=True)
clf_tt = LogisticRegression(max_iter=2000).fit(vec_tt.fit_transform(sys_text(tt_train)), tt_train.is_attack)

rows = []
for name, df in splits.items():
    t = tt_ctx(df)
    rows.append({
        "split": name,
        "rows": len(df),
        "system AUC (all)": auc(df.is_attack, score_sys(sys_text(df))),
        "system AUC (TT context only)": auc(t.is_attack, clf_tt.predict_proba(vec_tt.transform(sys_text(t)))[:, 1]) if len(t) else float("nan"),
        "length-only AUC": auc(df.is_attack, np.log(df.n_chars.clip(lower=1))),
        "user-text TF-IDF AUC": auc(df.is_attack, score_txt(df.text)),
    })
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(3).to_string(index=False))
