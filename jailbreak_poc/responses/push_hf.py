"""Upload finished responses, labels, results, figures and the project code to the private Hugging Face dataset. Run again to update it."""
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
# Disguised prompts with their answers and labels, result tables without text, figures and the lens viewer.
EXTRA = {"encoded/prompts": "encoded/gen/poc_dataset/data/*.parquet", "encoded/labels": "encoded/judge/responses/labels/*.parquet",
         "encoded/results": "encoded/results/*.csv", "encoded/code": "encoded/*.py"}
for to, pat in EXTRA.items():
    files.update({f"{to}/{os.path.basename(f)}": f for f in glob.glob(os.path.join(BASE, pat))})
for pat, root, to in (("encoded/gen/responses/data/*/*.parquet", "encoded/gen/responses/data", "encoded/responses"),
                      ("stage1/runs/*/*.csv", "stage1/runs", "results/stage1"), ("stage1/runs/*/config.json", "stage1/runs", "results/stage1"),
                      ("stage2/results/*/*.csv", "stage2/results", "results/stage2"), ("stage2/results/*/summary.txt", "stage2/results", "results/stage2"),
                      ("plots/figures/*/*.p[nd][gf]", "plots/figures", "figures"), ("plots/*.py", "plots", "code/plots"),
                      ("plots/viewer.html", "plots", "figures"), ("plots/report.html", "plots", "figures"),
                      ("lens_texts/*.*", "lens_texts", "code/lens_texts"), ("stage2/lenses/*/convergence.[cp][sn][vg]", "stage2/lenses", "results/lens_texts"),
                      ("stage2/logs/compare_lens*.txt", "stage2/logs", "results/lens_texts"), ("serving/bench*.csv", "serving", "results/serving"),
                      ("deck/*.py", "deck", "code/deck"), ("deck/demo/*.*", "deck/demo", "deck/demo"), ("deck/Jailbreak-Monitor.pptx", "deck", "deck")):
    files.update({f"{to}/{os.path.relpath(f, os.path.join(BASE, root))}": f for f in glob.glob(os.path.join(BASE, pat)) if "/fake" not in f})
for f in glob.glob(os.path.join(BASE, "attn_tracker_baseline/results/**/*"), recursive=True):
    if os.path.isfile(f) and os.path.getsize(f) < 2e6:
        files["code/attn_tracker_baseline/" + os.path.relpath(f, os.path.join(BASE, "attn_tracker_baseline"))] = f
ops = [CommitOperationAdd(k, v if os.path.isabs(v) else os.path.join(BASE, v)) for k, v in sorted(files.items())]
print(len(ops), "files", sum(os.path.getsize(o.path_or_fileobj) for o in ops) // 10**6, "MB")
if "--dry-run" in sys.argv:
    print("\n".join(o.path_in_repo for o in ops if not o.path_in_repo.startswith("responses/")))
else:
    print(api.create_commit(REPO, ops, repo_type="dataset", commit_message="Add model responses, labels, pilot results and project code").commit_url)
