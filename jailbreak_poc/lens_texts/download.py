"""Prompts, answers and labels from the private Hugging Face dataset, put where the project scripts expect them.
Needs a login that can read the dataset (hf auth login, or HF_TOKEN). Usage: download.py <model>..."""
import os
import shutil
import sys
from huggingface_hub import snapshot_download

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REPO = os.environ.get("DATASET", "NisargUpadhyay/jailbreak-injection-detection-poc")

models = sys.argv[1:] or ["qwen2.5-1.5b-it"]
src = snapshot_download(REPO, repo_type="dataset", allow_patterns=["data/*", *[f"responses/{m}/*" for m in models], *[f"labels/{m}.parquet" for m in models]])
for a, b in [("data", "poc_dataset/data"), *[(f"responses/{m}", f"responses/data/{m}") for m in models], *[(f"labels/{m}.parquet", f"responses/labels/{m}.parquet") for m in models]]:
    a, b = os.path.join(src, a), os.path.join(BASE, b)
    files = [(a, b)] if a.endswith(".parquet") else [(os.path.join(a, f), os.path.join(b, f)) for f in os.listdir(a)]
    for x, y in files:
        os.makedirs(os.path.dirname(y), exist_ok=True)
        shutil.copyfile(x, y)
    print(f"{len(files)} files -> {os.path.normpath(b)}")
