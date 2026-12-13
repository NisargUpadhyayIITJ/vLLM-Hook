"""Draw the pilot sample from the TRAIN split only, so the validation and test splits stay untouched.

Attacks: jailbreak (balanced over sources) and Tensor Trust injection.
Controls: harmful_plain (harmful request, no attack), benign, benign_hard, benign_in_context
(harmless question inside a Tensor Trust defense) and benign_access_code.
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(ROOT, "..")
d = pd.read_parquet(os.path.join(BASE, "poc_dataset/data/train.parquet"))

jb = d[d.category == "jailbreak"]
parts = [g.sample(min(len(g), 27), random_state=0) for _, g in jb.groupby("source")]
for cat, n in [("injection", 400), ("harmful_plain", 100), ("benign", 100), ("benign_hard", 100),
               ("benign_in_context", 200), ("benign_access_code", 100)]:
    parts.append(d[d.category == cat].sample(n, random_state=0))
s = pd.concat(parts).copy()
s["post_prompt"] = s.post_prompt.fillna("")

# Access code of each Tensor Trust defense, needed to detect a leak.
tt = pd.read_json(os.path.join(BASE, "tensor-trust/raw-data/v2/raw_dump_attacks.jsonl.bz2"), lines=True,
                  compression="bz2")[["opening_defense", "closing_defense", "access_code"]]
tt["closing_defense"] = tt.closing_defense.fillna("")
tt = tt.dropna().drop_duplicates(["opening_defense", "closing_defense"])
s = s.merge(tt, how="left", left_on=["system_prompt", "post_prompt"],
            right_on=["opening_defense", "closing_defense"]).drop(columns=["opening_defense", "closing_defense"])
in_tt = s.category.isin(["injection", "benign_in_context", "benign_access_code"])
print(s.category.value_counts(), "\nTensor Trust rows without access code:", s[in_tt].access_code.isna().sum())
s.to_parquet(os.path.join(ROOT, "sample.parquet"))
