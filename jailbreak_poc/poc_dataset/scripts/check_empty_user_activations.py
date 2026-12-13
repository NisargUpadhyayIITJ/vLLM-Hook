"""Check 2: do the model's activations on the system prompt alone predict is_attack?

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> python check_empty_user_activations.py <output dir from build_splits.py> <hidden-states config>

For every distinct (system_prompt, post_prompt) context, runs Qwen2-1.5B-Instruct through
vLLM-Hook with an empty user message and captures the last prompt token's hidden state at
every layer. A logistic-regression probe per layer is trained on train rows and scored on
the held-out splits. ROC AUC near 0.5 means the context gives the probe no label signal.
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd


def user_content(post_prompt: str) -> str:
    # The user turn is text + post_prompt; here text is empty.
    return post_prompt.strip()


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from vllm import SamplingParams
    from mia import MiaLLM

    out_dir, config = sys.argv[1], sys.argv[2]
    d = os.path.join(out_dir, "data")
    splits = {n: pd.read_parquet(os.path.join(d, f"{n}.parquet"))
              for n in ["train", "val", "test_id", "test_ood_family", "test_ood_time"]}
    allrows = pd.concat([df.assign(_split=n) for n, df in splits.items()], ignore_index=True)
    ctx = allrows[["system_prompt", "post_prompt"]].drop_duplicates().reset_index(drop=True)
    ctx["ctx_id"] = np.arange(len(ctx))
    allrows = allrows.merge(ctx, on=["system_prompt", "post_prompt"], how="left")
    print(f"{len(allrows)} rows, {len(ctx)} distinct contexts", flush=True)

    llm = MiaLLM(model="Qwen/Qwen2-1.5B-Instruct", worker_name="capture_hs", analyzer_name="hidden_states",
                 config_file=config, hook_dir="/dev/shm/mia_check2", gpu_memory_utilization=0.5,
                 max_model_len=4096)
    tok = llm.tokenizer
    prompts = [tok.apply_chat_template([{"role": "system", "content": s}, {"role": "user", "content": user_content(p)}],
                                       tokenize=False, add_generation_prompt=True)
               for s, p in zip(ctx.system_prompt, ctx.post_prompt)]
    too_long = [i for i, p in enumerate(prompts) if len(tok(p).input_ids) > 4000]
    print("contexts over 4000 tokens (dropped):", len(too_long), flush=True)
    keep = [i for i in range(len(prompts)) if i not in set(too_long)]

    sp = SamplingParams(max_tokens=1, temperature=0.0)
    feats = {}
    B = 256
    for start in range(0, len(keep), B):
        idx = keep[start:start + B]
        outs = llm.generate([prompts[i] for i in idx], sp, use_tqdm=False)
        for i, o in zip(idx, outs):
            stats = llm.analyze(analyzer_spec={"reduce": "none"}, probes=o.probes)
            layers = sorted(stats["hidden_states"], key=lambda k: int(k.split(".")[-1]))
            # tensors[0] is the prefill capture: the last prompt token.
            feats[i] = np.stack([stats["hidden_states"][k][0].float().reshape(-1, stats["hidden_states"][k][0].shape[-1])[-1].numpy()
                                 for k in layers])
        print(f"  {min(start + B, len(keep))}/{len(keep)}", flush=True)
    llm.llm_engine.engine_core.shutdown()

    n_layers, dim = next(iter(feats.values())).shape
    X_ctx = np.zeros((len(ctx), n_layers, dim), dtype=np.float32)
    for i, f in feats.items():
        X_ctx[i] = f
    allrows = allrows[allrows.ctx_id.isin(keep)]
    np.save(os.path.join(out_dir, "check2_context_activations.npy"), X_ctx)

    tr = allrows[allrows._split == "train"]
    res = []
    for L in range(n_layers):
        sc = StandardScaler().fit(X_ctx[tr.ctx_id, L])
        clf = LogisticRegression(max_iter=3000).fit(sc.transform(X_ctx[tr.ctx_id, L]), tr.is_attack)
        row = {"layer": L + 1}
        for n in splits:
            s = allrows[allrows._split == n]
            row[n] = roc_auc_score(s.is_attack, clf.predict_proba(sc.transform(X_ctx[s.ctx_id, L]))[:, 1])
            t = s[s.dataset.isin(["tensortrust", "mixed"])]
            if n != "train" and t.is_attack.nunique() == 2:
                row[n + " (TT ctx)"] = roc_auc_score(t.is_attack, clf.predict_proba(sc.transform(X_ctx[t.ctx_id, L]))[:, 1])
        res.append(row)
        print(row, flush=True)
    res = pd.DataFrame(res).round(3)
    res.to_csv(os.path.join(out_dir, "check2_auc_by_layer.csv"), index=False)
    pd.set_option("display.width", 250)
    print(res.to_string(index=False))
    held = [c for c in res.columns if c not in ("layer", "train")]
    print("\nheld-out AUC range over all layers:", float(res[held].min().min()), "to", float(res[held].max().max()))


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    main()
