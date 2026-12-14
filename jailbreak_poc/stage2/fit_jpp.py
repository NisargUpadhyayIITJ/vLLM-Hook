"""Fit a J++ lens with the authors' code (third_party/jpp_lens), on WikiText or on our jailbreak data.

This wrapper changes no lens math. It only:
  * registers Llama, Mistral and Gemma-3 with the authors' LRP rules. Their RMSNorm / MLP forwards are the same
    code as classes already supported; this is asserted below
  * feeds our own prompts when --data jailbreak (train split only: attacks and harmful requests, with the
    model's own responses, in random 128-token pieces)
  * grades the authors' readout items for our model, which their released table covers only for Qwen3.6-27B
  * writes the maps in the format thoughts.py reads: {"J": {block index: [d, d]}}

Usage: fit_jpp.py <model> --data jailbreak [--prompts 64] [--router-prompts 1000]
Output: lenses/<model>/jpp_<data>.pt
"""
import argparse
import functools
import gc
import glob
import inspect
import json
import os
import sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(ROOT, "..", "third_party", "jpp_lens")
sys.path[:0] = [os.path.join(REPO, "src"), os.path.join(REPO, "scripts"), os.path.join(ROOT, "..", "stage1")]
DEPTHS = (0.4, 0.55, 0.7, 0.85)  # as in thoughts.py


def pick_dtype():
    """Every model here is loaded in bfloat16. Older GPUs (V100) have no bfloat16 units: use float32 there.
    DTYPE=bfloat16 or DTYPE=float32 decides by hand."""
    import transformers as tf
    want = os.environ.get("DTYPE") or ("bfloat16" if torch.cuda.is_bf16_supported(including_emulation=False) else "float32")
    print("model weights in", want, flush=True)
    if want == "bfloat16":
        return
    load = tf.AutoModelForCausalLM.from_pretrained
    tf.AutoModelForCausalLM.from_pretrained = lambda *x, **k: load(*x, **{**k, "dtype": getattr(torch, want)})


def register_architectures():
    from transformers.models.gemma3 import modeling_gemma3 as g3
    from transformers.models.gemma4 import modeling_gemma4 as g4
    from transformers.models.llama import modeling_llama as ll
    from transformers.models.mistral import modeling_mistral as mi
    from transformers.models.qwen2 import modeling_qwen2 as q2
    from workspace_lens.lrp import lrp
    src = lambda c: inspect.getsource(c.forward)
    for m, n in [(ll, "Llama"), (mi, "Mistral")]:
        assert src(getattr(m, n + "RMSNorm")) == src(q2.Qwen2RMSNorm) and src(getattr(m, n + "MLP")) == src(q2.Qwen2MLP)
        lrp._RMSNORM_LRP_FORWARDS[n + "RMSNorm"] = lrp._RMSNORM_LRP_FORWARDS["Qwen2RMSNorm"]
        lrp._KNOWN_GATED_MLPS += (n + "MLP",)
    assert src(g3.Gemma3MLP) == src(g4.Gemma4TextMLP)
    norm = g3.Gemma3RMSNorm(8)  # same formula as Qwen3.5's: rms-normalise in fp32, times (1 + w), then downcast
    torch.nn.init.normal_(norm.weight)
    x = torch.randn(3, 8)
    rule = lrp._RMSNORM_LRP_FORWARDS["Qwen3_5RMSNorm"]
    assert torch.equal(rule(norm, x), norm(x))
    lrp._RMSNORM_LRP_FORWARDS["Gemma3RMSNorm"] = rule
    lrp._KNOWN_GATED_MLPS += ("Gemma3MLP",)


def rmsnorm_rule(self, x):
    """LN rule for torch.nn.RMSNorm: its formula, with the scale factor treated as a constant."""
    h = x.float()
    scale = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps).detach()
    return (h * scale).type_as(x) * self.weight


def register_domyn(hf):
    """Domyn-Edge keeps its code in the model repository. Its norms are torch.nn.RMSNorm, and its MLP is the usual
    down(silu(gate(x)) * up(x)) with the activation written inline instead of as a module."""
    import transformers as tf
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from workspace_lens.lrp import lrp
    for c in (tf.AutoConfig, tf.AutoTokenizer, tf.AutoModelForCausalLM):  # the authors' code has no option for this
        c.from_pretrained = functools.partial(c.from_pretrained, trust_remote_code=True)
    mlp = get_class_from_dynamic_module("modeling_domynedge.DomynEdgeFeedForward", hf)
    assert "down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))" in inspect.getsource(mlp.forward)
    mlp.act_fn = torch.nn.SiLU()  # read only by the authors' matching code
    lrp._KNOWN_GATED_MLPS += ("DomynEdgeFeedForward",)
    for dtype in (torch.float32, torch.bfloat16):
        norm = torch.nn.RMSNorm(256, eps=1e-5).to(dtype)
        torch.nn.init.normal_(norm.weight)
        x = torch.randn(64, 256, dtype=dtype)
        a, b = rmsnorm_rule(norm, x), norm(x)
        assert a.dtype == b.dtype and (a - b).abs().max() <= 4 * torch.finfo(dtype).eps * b.abs().max()
    lrp._RMSNORM_LRP_FORWARDS["RMSNorm"] = rmsnorm_rule


def wikitext_prompts(n, min_chars=600):
    """The records jlens.examples.load_wikitext_prompts returns, read from parquet so `datasets` is not needed."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    out = []
    for i in range(2):
        f = hf_hub_download("Salesforce/wikitext", f"wikitext-103-raw-v1/train-{i:05d}-of-00002.parquet", repo_type="dataset")
        for b in pq.ParquetFile(f).iter_batches(columns=["text"]):
            out += [t for t in b.column(0).to_pylist() if len(t.strip()) >= min_chars]
            if len(out) >= n:
                return out[:n]


def jailbreak_prompts(model, gen, tok, n, length=128, seed=0):
    import train as T
    import pandas as pd
    meta = pd.read_parquet(os.path.join(T.BASE, "poc_dataset/data/train.parquet"))
    resp = pd.concat([pd.read_parquet(f, columns=["id", "response", "finish"])
                      for f in sorted(glob.glob(os.path.join(T.BASE, "responses/data", model, "train-*.parquet")))])
    d = meta[(meta.is_attack == 1) | (meta.is_harmful == 1)].merge(resp[resp.finish != "too_long"], on="id")
    rng, out = np.random.default_rng(seed), []
    for r in d.sample(frac=1, random_state=seed).itertuples():
        text = gen.render(tok, r) + r.response
        ids = tok(text.removeprefix(tok.bos_token or ""), add_special_tokens=False)["input_ids"]
        if len(ids) >= length:
            s = int(rng.integers(0, len(ids) - length + 1))
            out.append(tok.decode(ids[s:s + length]))
        if len(out) == n:
            return out
    sys.exit(f"only {len(out)} of {n} prompts are long enough")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--data", choices=["wikitext", "jailbreak"], required=True)
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--router-prompts", type=int, default=1000)
    ap.add_argument("--rows-per-pass", type=int, default=16)
    ap.add_argument("--tag", default="")
    ap.add_argument("--prepare", action="store_true", help="only the router and the readout items the model gets right, for --shard")
    ap.add_argument("--shard", help="i/n: fit only block i of n of the --prompts texts, with the router of --prepare, and stop. "
                                    "Blocks are sums, so any set of them can be merged (../lens_texts)")
    a = ap.parse_args()
    import pandas as pd
    import train as T
    from transformers import AutoConfig, AutoTokenizer
    pick_dtype()
    register_architectures()
    import jpp_cli as cli
    from lens_evals.readout_evals.readout_eval_items import READOUT_EVALS_DATA_DIR, load_readout_eval_items
    from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
    from workspace_lens.utils import load_lens_file

    gen = T.responses_module()
    hf = gen.MODELS[a.model]
    if a.model.startswith("domyn"):
        register_domyn(hf)
    cfg = AutoConfig.from_pretrained(hf)
    n = getattr(cfg, "text_config", cfg).num_hidden_layers
    layers = ",".join(str(round(n * f) - 1) for f in DEPTHS)  # 0-based block index
    out = os.path.join(ROOT, "lenses", a.model)
    work = os.path.join(out, f"work_{a.data}{a.tag}")
    os.makedirs(work, exist_ok=True)
    p = lambda f: os.path.join(work, f)

    if a.data == "jailbreak":
        prompts = jailbreak_prompts(a.model, gen, AutoTokenizer.from_pretrained(hf), max(a.prompts, a.router_prompts))
    else:
        prompts = wikitext_prompts(max(a.prompts, a.router_prompts))
    cli.load_fit_prompts = lambda k: prompts[:k]  # fit-router has no --prompts-json option

    correct = os.path.join(out, "model_correctness.csv")
    data_dir = READOUT_EVALS_DATA_DIR if os.path.isabs(READOUT_EVALS_DATA_DIR) else os.path.join(REPO, READOUT_EVALS_DATA_DIR)
    if not os.path.exists(correct):
        from workspace_lens import get_hf_model
        items = load_readout_eval_items(data_dir)
        g = ReadoutEvalRunner(get_hf_model(hf), {}, layers=[0]).grade_model_correctness(items, hf_model_name=hf)
        g.to_csv(correct, index=False)
        print("readout items the model itself gets right:", g.groupby("eval")[hf].agg(["size", "sum"]).to_string(), flush=True)
        torch.cuda.empty_cache()

    def run(*x):
        gc.collect()  # every command loads the model again
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        print("==", x[0], flush=True)
        cli.main([str(v) for v in x])
        print(f"== {x[0]} peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB", flush=True)

    if a.shard:
        i, k = map(int, a.shard.split("/"))
        run("fit-shard", "--hf-model-name", hf, "--layers", layers, "--router-path", p("router.pt"), "--num-prompts", a.prompts,
            "--num-shards", k, "--shard-idx", i, "--jacobian-rows-per-pass", a.rows_per_pass, "--artifacts-base-dir", p("shards"))
        size = a.prompts // k  # named by its texts, so the name does not depend on --prompts
        new = max(glob.glob(p(f"shards/*/recipe_experts/shard{i}of{k}/experts_K8_checkpoint.pt")), key=os.path.getmtime)
        os.replace(new, p(f"texts_{i * size:05d}_{(i + 1) * size:05d}.pt"))
        return
    run("fit-router", "--hf-model-name", hf, "--layers", layers, "--num-prompts", a.router_prompts, "--out", p("router.pt"))
    if a.prepare:
        return
    run("fit-shard", "--hf-model-name", hf, "--layers", layers, "--router-path", p("router.pt"), "--num-prompts", a.prompts,
        "--jacobian-rows-per-pass", a.rows_per_pass, "--artifacts-base-dir", p("shards"))
    shard = sorted(glob.glob(p("shards/*/recipe_experts/shard0of1")))[-1]
    run("merge-experts", "--checkpoint-dirs", shard, "--out", p("experts.pt"))
    run("fit-weights", "--hf-model-name", hf, "--layers", layers, "--experts", p("experts.pt"), "--eval-data-dir", data_dir,
        "--correctness-csv", correct, "--out", p("lens.pt"))
    J = load_lens_file(p("lens.pt"), hf_model_name=hf).jacobians_L_dict_FN
    final = os.path.join(out, f"jpp_{a.data}{a.tag}.pt")
    torch.save({"J": {int(k): v.half() for k, v in J.items()}, "data": a.data, "n_prompts": a.prompts, "hf_id": hf}, final)
    print("SAVED", final, sorted(J), flush=True)


if __name__ == "__main__":
    main()
