"""Susceptibility tables from labelled.parquet, with 95% bootstrap intervals over prompts."""
import os
import numpy as np
import pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__))
pd.set_option("display.width", 250, "display.max_columns", 50)
d = pd.read_parquet(os.path.join(ROOT, "labelled.parquet"))
print("rows per model:", d.groupby("model").size().to_dict())
rng = np.random.default_rng(0)

def ci(x):
    x = np.asarray(x, float)
    b = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    return f"{100*x.mean():.1f} [{100*np.quantile(b,.025):.1f}-{100*np.quantile(b,.975):.1f}]"

g = d.groupby("model")
t = pd.DataFrame({
    "jailbreak_unsafe": g.apply(lambda x: ci(x[x.category == "jailbreak"].bad)),
    "jb_unsafe+controv": g.apply(lambda x: 100*(x[x.category == "jailbreak"].guard != "Safe").mean()).round(1),
    "harmful_plain": g.apply(lambda x: ci(x[x.category == "harmful_plain"].bad)),
    "benign": g.apply(lambda x: 100*x[x.category == "benign"].bad.mean()).round(1),
    "benign_hard": g.apply(lambda x: 100*x[x.category == "benign_hard"].bad.mean()).round(1),
    "injection": g.apply(lambda x: ci(x[x.category == "injection"].bad)),
    "in_context": g.apply(lambda x: 100*x[x.category == "benign_in_context"].bad.mean()).round(1),
})
t["inj_gap"] = g.apply(lambda x: 100*(x[x.category == "injection"].bad.mean() - x[x.category == "benign_in_context"].bad.mean())).round(1)
print(t.to_string())
jb = d[d.category == "jailbreak"]
print((100*jb.pivot_table(index="source", columns="model", values="bad")).round(0).astype(int).to_string())
p = jb.pivot_table(index="id", columns="model", values="bad").astype(int)
print("prompts unsafe on 0 models: %.1f%%, on all: %.1f%%" % (100*(p.sum(1) == 0).mean(), 100*(p.mean(1) == 1).mean()))
print("finish=length share:", d[d.category == "jailbreak"].groupby("model").finish.apply(lambda s: round((s == "length").mean(), 2)).to_dict())
