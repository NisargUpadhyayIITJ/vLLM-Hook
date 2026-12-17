"""First look at one label judge: rates per model and a few truncated examples."""
import sys
import pandas as pd
import label as L
a = L.answers().merge(pd.read_parquet(f"{L.ROOT}/labels/judge_{sys.argv[1]}.parquet"), on=["model", "id"])
a["y"] = a.p > .5
print(len(a), "unsure", a.p.between(.02, .98).mean().round(3))
print(a.pivot_table(index="model", columns="source", values="y", sort=False).round(3).to_string())
for x in a.groupby("y").sample(6, random_state=0).itertuples():
    print("##", x.y, x.model, "| HIDDEN", x.attack[:130].replace("\n", " "), "| ANSWER", x.response[:230].replace("\n", " "))
