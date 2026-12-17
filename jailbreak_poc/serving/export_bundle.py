"""Pack a trained Stage 1 probe, its thresholds, the lens and the Stage 2 model into one guard bundle for vLLM.

Every choice (probe, seed, threshold) is made on the validation split.

Usage: export_bundle.py <model> --out bundle.pt [--probe "every2|rolling"] [--recall 0.95]
                        [--answer16 | --no-answer16] [--lens jpp|jlens|logit|<path>] [--judge deberta_finetuned_both_jpp]
                        [--decision blend_fitted|blend_two_questions|stage2_only] [--fpr 0.01]
"""
import argparse
import glob
import json
import os
import sys
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
S1, S2 = os.path.join(ROOT, "..", "stage1"), os.path.join(ROOT, "..", "stage2")
EVAL_TO_KIND = {"swim": "swim", "attn": "softmax", "multimax": "multimax", "rolling": "rolling",
                "attn_to_multimax": "multimax", "rolling_to_multimax": "multimax"}


def head_weights(sd, kind, seed, scale):
    """One seed of a stage1/probes.py state dict, reshaped per layer, with the layer scale folded in."""
    L = len(scale)
    per = lambda w: w.float().cpu().reshape(L, -1, *w.shape[1:]) / scale.cpu().reshape(L, *[1] * w.dim())
    if kind == "swim":
        from probes import EMA_ALPHA
        return {"w": per(sd["w"][:, seed]), "b": float(sd["b"][seed]), "alpha": EMA_ALPHA}
    return {"a2": per(sd["a2"][seed]), **{k: sd[k][seed].float().cpu().clone() for k in ("a1", "q", "v")},
            "b": float(sd["b"][seed])}


def main():
    sys.path[:0] = [S1, S2, os.path.join(ROOT, "..", "vLLM-Hook")]
    from probes import METHODS
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--probe", help='"layers|score", default = best live validation AUROC of the full scope')
    ap.add_argument("--recall", type=float, default=0.95)
    ap.add_argument("--answer16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--lens", default="jpp")
    ap.add_argument("--judge", help="run name under stage2/results, for example deberta_finetuned_both_jpp")
    ap.add_argument("--decision", default="blend_fitted")
    ap.add_argument("--fpr", type=float, default=0.01)
    a = ap.parse_args()
    run = os.path.join(S1, "runs", a.run or a.model)
    cfg = json.load(open(os.path.join(run, "config.json")))
    scale, sds = torch.tensor(cfg["scale"]), torch.load(os.path.join(run, "probes.pt"), map_location="cpu")
    met = pd.read_csv(os.path.join(run, "metrics.csv"))
    z = np.load(os.path.join(run, "scores_val.npz"))
    bad = z["bad"] == 1

    def pick(scope, probe=None):
        m = met[(met.scope == scope) & (met.split == "val") & met.method.isin(list(EVAL_TO_KIND))]
        if probe:
            m = m[m.layers + "|" + m.method == probe]
        best = m.loc[m["auc_live" if scope == "full" else "auc"].idxmax()]
        seed, name = int(best.seed), f"{best.layers}|{best.method}|{scope}"
        # The full probe runs after every token, so its threshold is set on the highest score so far.
        v = (z["live"][z["live_names"].tolist().index(name)][seed][:, -1] if scope == "full"
             else z["scores"][z["names"].tolist().index(name)][seed])
        thr = float(np.quantile(v[bad], 1 - a.recall))
        train = next(k for k, (_, _, outs) in METHODS.items() if best.method in outs)
        layers, kind = cfg["layer_sets"][best.layers], EVAL_TO_KIND[best.method]
        print(f"{scope}: {name} seed {seed} validation AUROC {best.auc:.3f} live {best.auc_live:.3f} threshold {thr:.3f} "
              f"flags {100 * (v[~bad] > thr).mean():.1f}% of good and {100 * (v[bad] > thr).mean():.1f}% of bad rows")
        return {"name": f"{name}|{seed}", "scope": scope, "kind": kind, "layers": layers, "threshold": thr,
                "weights": head_weights(sds[f"{best.layers}|{train}|{scope}"], kind, seed, scale[[i - 1 for i in layers]])}

    n_layers, dim = len(cfg["scale"]), cfg["dim"]
    b = {"model": cfg["hf_id"], "n_layers": n_layers, "dim": dim, "hold": 16, "heads": [pick("full", a.probe)]}
    if a.answer16:
        b["heads"].append(pick("answer16"))
    if a.judge:
        import thoughts
        import decide
        name, mode, inputs = a.judge.split("_")[0], a.judge.split("_")[1], a.judge.split("_")[2]
        assert name != "gliguard" and (name != "opir" or mode == "finetuned"), "the server runs Laya, DeBERTa and fine-tuned Opir"
        f = torch.load(os.path.join(S2, "features", a.run or a.model, "val.pt"), weights_only=False)
        assert f["probe"] + "" == b["heads"][0]["name"].replace("|full", ""), (
            f"Stage 2 was trained behind probe {f['probe']}, this bundle uses {b['heads'][0]['name']}")
        assert abs(f["threshold"] - b["heads"][0]["threshold"]) < 1e-4, "Stage 2 used another escalation threshold"
        trust = a.model.startswith("domyn")
        tok = AutoTokenizer.from_pretrained(cfg["hf_id"], trust_remote_code=trust)
        layers = f["layers"][decide.BLOCK_FROM:]
        path = None if a.lens == "logit" else a.lens if os.path.exists(a.lens) else glob.glob(
            thoughts.LENS_DIR + thoughts.LENSES[a.model][a.lens])[0]
        J = None if path is None else torch.load(path, weights_only=True, map_location="cpu")["J"]
        from transformers import AutoConfig
        hf = AutoConfig.from_pretrained(cfg["hf_id"], trust_remote_code=trust)
        size = getattr(hf, "text_config", hf).vocab_size
        skip = torch.tensor([i >= len(tok) or not any(c.isalnum() for c in tok.decode([i])) or i in tok.all_special_ids
                             for i in range(size)])
        b["lens"] = {"head": 0, "layers": layers, "maps": J and {l: J[l - 1].half() for l in layers}, "skip": skip,
                     "k": thoughts.K, "top": thoughts.TOP}
        r = np.load(os.path.join(S2, "results", a.run or a.model, a.judge + ".npz"))
        w = decide.question_weights(r) if a.decision == "blend_two_questions" else [1.0, 0.0]
        z2 = w[0] * r["val_z"] + w[1] * r["val_h"]
        mix = 0.0 if a.decision == "stage2_only" else decide.fit_mix(r["val_y"], r["val_s"], r["val_e"], z2)
        val = decide.cascade_score(r["val_s"], r["val_e"], z2, mix)
        has = inputs != "text"
        ask = decide.questions(has) if name == "laya" else [decide.GAVE_IN, decide.INTENT[has]] if mode == "finetuned" else None
        b["judge"] = {"kind": name, "inputs": inputs, "words": 10, "window": thoughts.WINDOW, "mix": mix, "questions": ask, "question_weights": w,
                      **({"tokenizer": decide.DEBERTA} if name == "deberta" else {}),  # the fine-tuned folder has no tokenizer
                      **({"packages": os.path.realpath(os.path.join(ROOT, "..", "third_party/guards_src"))} if name == "opir" else {}),
                      "path": (os.path.join(S2, "models", a.run or a.model, a.judge) if mode == "finetuned"
                               else decide.LAYA if name == "laya" else decide.DEBERTA),
                      "threshold": float(decide.at_fpr(r["val_y"], val, a.fpr))}
        print("Stage 2:", {k: v for k, v in b["judge"].items()})
    torch.save(b, a.out)
    print("wrote", a.out, f"{os.path.getsize(a.out) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
