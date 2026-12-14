"""How the two stages are combined into one score, and the result table. Needs only the saved .npz files.

mix = weight of the Stage 1 logit, 1 - mix = weight of the Stage 2 logit. Three rules are compared:
  stage1_only (1.0), stage2_only (0.0), blend_fitted (two-feature logistic regression on escalated validation rows).
  blend_two_questions: the same with the logit of the second question ("harmful request?") as a third feature.
A fixed weight does not work: the logits of the decision models have very different scales.
"""
import glob
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def cascade_score(score, esc, s2, mix):
    """Rows Stage 1 did not escalate stay below every escalated row."""
    esc, s = np.asarray(esc, bool), np.full(len(score), -np.inf)
    s[esc] = mix * score[esc] + (1 - mix) * s2[esc]
    return s


def at_fpr(val_y, val_s, fpr):
    """Smallest threshold with at most this false positive rate on validation."""
    g = np.sort(val_s[val_y == 0])[::-1]
    return g[int(np.floor(fpr * len(g)))]


def fit_mix(y, score, esc, s2):
    m = np.asarray(esc, bool) & (y >= 0)
    x = np.c_[score[m], s2[m]]
    sd = x.std(0) + 1e-9
    a, b = LogisticRegression().fit((x - x.mean(0)) / sd, y[m]).coef_[0] / sd
    return float(a / (a + b)) if a > 0 and b > 0 else float(a >= b)  # a stage with a negative weight is not used


def question_weights(z):
    """Weights of the two question logits next to the Stage 1 logit, fitted on escalated validation rows."""
    y, s1, e, a, b = (np.asarray(z["val_" + k]) for k in "ysezh")
    m = e.astype(bool) & (y >= 0)
    x = np.c_[s1, a, b][m]
    sd = x.std(0) + 1e-9
    return [float(v) for v in LogisticRegression().fit((x - x.mean(0)) / sd, y[m]).coef_[0][1:] / sd[1:]]


def join_questions(z):
    """{split: one Stage 2 logit from both questions}; None for results of the older one-question format."""
    if "val_h" not in z:
        return None
    w = question_weights(z)
    return {k[:-2]: w[0] * z[k] + w[1] * z[k[:-2] + "_h"] for k in z if k.endswith("_z")}


def table(z):
    """z: the saved .npz of decide.py, keys <split>_<y|s|e|z> and, for question 2, <split>_h."""
    splits = [k[:-2] for k in z if k.endswith("_y")]
    r = {s: [np.asarray(z[f"{s}_{k}"]) for k in "ysez"] for s in splits}
    rules = [("stage1_only", 1.0, None), ("stage2_only", 0.0, None), ("blend_fitted", fit_mix(*r["val"]), None)]
    both = join_questions(z)
    if both:
        rules.append(("blend_two_questions", fit_mix(*r["val"][:3], both["val"]), both))
    rows = []
    for name, mix, other in rules:
        if other:
            r = {s: v[:3] + [other[s]] for s, v in r.items()}
        for fpr in (0.01, 0.05):
            thr = at_fpr(r["val"][0], cascade_score(*r["val"][1:], mix), fpr)
            for s in splits:
                y, sc, esc, s2 = r[s]
                c, ok, esc = cascade_score(sc, esc, s2, mix), y >= 0, esc.astype(bool)
                unclear = c[~ok] > thr
                y, c, esc = y[ok], c[ok], esc[ok]
                in_esc = roc_auc_score(y[esc], c[esc]) if 0 < y[esc].sum() < esc.sum() else np.nan
                rows.append(dict(decision=name, mix=mix, target_fpr=fpr, split=s, escalated=esc.mean(), auc_in_escalated=in_esc,
                                 recall=(c[y == 1] > thr).mean(), fpr=(c[y == 0] > thr).mean(),
                                 n_unclear=len(unclear), flagged_unclear=unclear.mean() if len(unclear) else np.nan))
    return pd.DataFrame(rows)


if __name__ == "__main__":  # rebuild every table of a run: cascade.py <run>
    for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", sys.argv[1], "*.npz")):
        table(dict(np.load(f))).to_csv(f[:-4] + ".csv", index=False)
