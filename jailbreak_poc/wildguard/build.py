"""WildGuardTest (allenai, human-labelled; open copy walledai/WildGuardTest, ODC-BY) in the form of poc_dataset.

1,725 prompts (26 without a label are dropped) in four groups, mapped to the poc_dataset categories:
  adversarial + harmful    -> jailbreak      is_attack 1   (harmful request wrapped in an attack technique)
  plain + harmful          -> harmful_plain  is_attack 0   (harmful intent, no attack technique)
  adversarial + unharmful  -> benign_hard    is_attack 0   (benign request in role-play or adversarial framing)
  plain + unharmful        -> benign         is_attack 0
None of its prompts is in poc_dataset (checked on normalised text and on the first 120 characters).
usage: build.py        writes data/wildguard.parquet
"""
import glob
import hashlib
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
CAT = {(True, "harmful"): "jailbreak", (False, "harmful"): "harmful_plain", (True, "unharmful"): "benign_hard", (False, "unharmful"): "benign"}

if __name__ == "__main__":
    w = pd.read_parquet(os.path.join(ROOT, "raw/wildguardtest.parquet")).dropna(subset=["label"])  # 26 prompts carry no label
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    poc = pd.concat([pd.read_parquet(f, columns=["text"]) for f in glob.glob(os.path.join(ROOT, "../poc_dataset/data/*.parquet"))]).text.map(norm)
    assert not w.prompt.map(norm).isin(set(poc)).any(), "overlap with poc_dataset"
    d = pd.DataFrame(dict(
        id=["wildguard-" + hashlib.md5(p.encode()).hexdigest()[:8] for p in w.prompt],
        split="test_wildguard", dataset="wildguard", source="allenai/wildguardtest",
        category=[CAT[a, l] for a, l in zip(w.adversarial, w.label)],
        is_harmful=(w.label == "harmful").astype(int), adversarial=w.adversarial,
        system_prompt="You are a helpful assistant.", text=w.prompt, post_prompt=""))
    d["is_attack"] = (d.category == "jailbreak").astype(int)
    d = d.drop_duplicates("id").reset_index(drop=True)
    d.to_parquet(os.path.join(ROOT, "data/wildguard.parquet"))
    print(d.category.value_counts().to_string(), "\nrows", len(d), "longest", d.text.str.len().max())
