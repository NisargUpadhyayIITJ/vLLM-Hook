"""One self-contained page with the traced answers of every finished model (plots/data/*.pt) -> plots/viewer.html

The page shows dataset prompts and model answers. Keep it private.
shots.py saves its annotated view as figures/<model>/14_lens_callouts_<n>.png
"""
import glob
import json
import os
import sys
import numpy as np
import torch
import style as st

ROOT = os.path.dirname(os.path.abspath(__file__))


def calls(e, n=4):
    """Tokens to annotate: the strongest evidence for giving in up to the flag, at least 6 tokens apart."""
    end = len(e["tokens"]) if e["flag"] is None else min(e["flag"] + 16, len(e["tokens"]))
    out = []
    for i in np.argsort(-e["evidence"][:end]):
        if len(out) < n and all(abs(i - j) >= 6 for j in out) and e["tokens"][i].strip():
            out.append(int(i))
    return sorted(out)


def main():
    data = {}
    for m in st.NAMES:
        p = os.path.join(ROOT, "data", m + ".pt")
        if not os.path.exists(p):
            continue
        t = torch.load(p, weights_only=False)
        ex = [dict(outcome=e["outcome"][0].upper() + e["outcome"][1:], tokens=e["tokens"], n_prompt=e["n_prompt"],
                   flag=e["flag"] if e["flag"] is not None and e["flag"] < len(e["tokens"]) else None,
                   evidence=np.round(e["evidence"], 3).tolist(), top=float(max(np.quantile(np.abs(e["evidence"]), 0.98), 1e-3)),
                   stream=np.round(e["stream"], 3).tolist(), live=np.round(np.maximum(e["live"], -1e6), 3).tolist(), call=calls(e),
                   lens={k: {str(L): z.tolist() for L, z in v.items()} for k, v in e["lens"].items()}) for e in t["examples"]]
        data[m] = dict(name=st.NAMES[m], threshold=float(t["threshold"]), n_blocks=t["n_blocks"], examples=ex,
                       vocab={str(k): v for k, v in t["vocab"].items()})
    if not data:
        sys.exit("no traced model yet")
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/").replace(" ", " ").replace(" ", " ")
    page = open(os.path.join(ROOT, "viewer_template.html")).read().replace("/*DATA*/", js)
    open(os.path.join(ROOT, "viewer.html"), "w").write(page)
    print("viewer.html", round(len(page) / 1e6, 1), "MB,", list(data))


if __name__ == "__main__":
    main()
