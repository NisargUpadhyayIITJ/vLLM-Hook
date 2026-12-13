"""Upload finished responses, labels and the project code to the private Hugging Face dataset. Run again to update it."""
import glob
import os
import sys
from huggingface_hub import CommitOperationAdd, HfApi

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REPO = "NisargUpadhyay/jailbreak-injection-detection-poc"
CODE = {"responses": ["*.py", "*.sh"], "stage1": ["*.py", "*.sh", "*.md"], "stage2": ["*.py", "*.sh", "*.md"],
        "serving": ["*.py", "*.sh"], "susceptibility_pilot": ["*.py", "*.sh"],
        "attn_tracker_baseline": ["*.py", "*.sh", "configs/*"], ".": ["DATASET_FINDINGS.md"]}

api = HfApi()
if not api.dataset_info(REPO).private:
    sys.exit(f"{REPO} is public; the responses contain harmful text. Nothing was uploaded.")
files = {"README.md": "poc_dataset/README.md"}
for d in sorted(glob.glob(os.path.join(BASE, "responses/data/*"))):
    shards = sorted(glob.glob(d + "/*.parquet"))
    if len(shards) == 24:  # only complete models
        files.update({f"responses/{os.path.basename(d)}/{os.path.basename(f)}": f for f in shards})
files.update({f"labels/{os.path.basename(f)}": f for f in glob.glob(os.path.join(BASE, "responses/labels/*.parquet"))})
files.update({f"susceptibility_pilot/{n}": f"susceptibility_pilot/{n}" for n in ("sample.parquet", "labelled.parquet", "results.txt")})
for folder, pats in CODE.items():
    for pat in pats:
        for f in glob.glob(os.path.join(BASE, folder, pat)):
            if os.path.isfile(f):
                files["code/" + os.path.normpath(os.path.join(folder, os.path.relpath(f, os.path.join(BASE, folder))))] = f
for f in glob.glob(os.path.join(BASE, "attn_tracker_baseline/results/**/*"), recursive=True):
    if os.path.isfile(f) and os.path.getsize(f) < 2e6:
        files["code/attn_tracker_baseline/" + os.path.relpath(f, os.path.join(BASE, "attn_tracker_baseline"))] = f
ops = [CommitOperationAdd(k, v if os.path.isabs(v) else os.path.join(BASE, v)) for k, v in sorted(files.items())]
print(len(ops), "files", sum(os.path.getsize(o.path_or_fileobj) for o in ops) // 10**6, "MB")
if "--dry-run" in sys.argv:
    print("\n".join(o.path_in_repo for o in ops if not o.path_in_repo.startswith("responses/")))
else:
    print(api.create_commit(REPO, ops, repo_type="dataset", commit_message="Add model responses, labels, pilot results and project code").commit_url)
