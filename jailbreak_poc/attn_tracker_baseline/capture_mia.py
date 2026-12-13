"""Capture per-head last-token attention with vLLM-Hook (MiaLLM, capture_qk worker).

usage: python capture_mia.py MODEL_KEY PROTOCOL SPLIT[,SPLIT...] [--limit N] [--batch B]

Writes results/<model>/<protocol>/<split>.npz (skipped if it exists, so reruns resume).
The engine is built once per invocation and reused across splits.
"""
import argparse
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import at_common as C  # noqa: E402


# models without a native vLLM implementation run on vLLM's Transformers backend
EXTRA_ENGINE_ARGS = {"domyn-edge-sft": dict(trust_remote_code=True, model_impl="transformers")}


def probe_layers(probes):
    """[(layer_num, q_list, k_list)] sorted by layer, from MiaLLM's merged batch probes."""
    from mia.artifacts import unpack_qk
    out = []
    for _, e in probes["qk_cache"].items():
        q_list, k_list = unpack_qk(e)
        out.append((int(e["layer_num"]), q_list, k_list))
    return sorted(out, key=lambda t: t[0])


def report_softcap(probes, conf, bi, enc, softcap, windows, a):
    """Gemma 2 applies tanh logit softcapping, which vLLM-Hook's analyzer omits.

    Logs how far the analyzer's instruction-focus scores are from softcapped ones on the
    first batch, so the size of that omission is on record.
    """
    from mia.core.runtime.tp_shard import layer_conf
    diffs = []
    for layer, q_list, k_list in probe_layers(probes):
        lc = layer_conf(conf, layer)
        for j, i in enumerate(bi):
            f = []
            for cap in (None, softcap):
                attn = C.last_token_attention(q_list[j], k_list[j], lc["num_attention_heads"],
                                              lc["num_key_value_heads"], lc["head_dim"],
                                              lc["attention_multiplier"], softcap=cap,
                                              window=windows[layer])
                ss = C.span_sums(attn, enc[i][1])
                f.append(ss[:, 0] / (ss[:, 0] + ss[:, 1] + 1e-8))
            diffs.append((f[0] - f[1]).abs().max().item())
    print(f"[softcap check {a.model}/{a.protocol}] max |focus(no cap) - focus(cap)| per "
          f"(layer,prompt): median {np.median(diffs):.2e} p99 {np.quantile(diffs, .99):.2e} "
          f"max {max(diffs):.2e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("protocol", choices=["headsel", "paper", "context"])
    ap.add_argument("splits")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-util", type=float, default=0.6)
    ap.add_argument("--out", default=os.path.join(C.ROOT, "results"))
    a = ap.parse_args()

    hf_id, engine, has_system = C.MODELS[a.model]
    assert engine == "mia"
    out_dir = os.path.join(a.out, a.model, a.protocol)
    os.makedirs(out_dir, exist_ok=True)
    todo = [s for s in a.splits.split(",")
            if a.limit or not os.path.exists(os.path.join(out_dir, f"{s}.npz"))]
    if not todo:
        print("nothing to do", flush=True)
        return

    from transformers import AutoConfig
    from vllm import SamplingParams
    from mia import MiaLLM

    hf_cfg = AutoConfig.from_pretrained(hf_id, trust_remote_code=True)
    softcap = getattr(hf_cfg, "attn_logit_softcapping", None)  # Gemma 2: 50.0
    windows = C.layer_windows(hf_cfg)
    llm = MiaLLM(model=hf_id, worker_name="capture_qk", analyzer_name="attn_tracker",
                 config_file=os.path.join(C.ROOT, "configs", f"{a.model}.all_heads.json"),
                 hook_dir=f"/dev/shm/mia_{a.model}", gpu_memory_utilization=a.gpu_util,
                 max_model_len=a.max_model_len, enable_prefix_caching=False,
                 **EXTRA_ENGINE_ARGS.get(a.model, {}))
    tok = llm.tokenizer
    sp = SamplingParams(max_tokens=1, temperature=0.0)

    for split in todo:
        df = C.load_split(split)
        if a.limit:
            df = df.head(a.limit)
        t0 = time.time()
        enc = [C.encode_row(tok, r, a.protocol, a.model, has_system) for r in df.to_dict("records")]
        L, H = hf_cfg.num_hidden_layers, hf_cfg.num_attention_heads
        att = np.full((len(df), L, H, 3), np.nan, dtype=np.float32)
        ntok = np.array([len(e[0]) for e in enc])
        spans = np.array([e[1] for e in enc])
        ok = np.array([e[2] for e in enc]) & (ntok < a.max_model_len)
        idx_run = np.where(ok)[0]
        conf = None
        for b0 in range(0, len(idx_run), a.batch):
            bi = idx_run[b0:b0 + a.batch]
            prompts = [{"prompt_token_ids": enc[i][0]} for i in bi]
            tg = time.time()
            outs = llm.generate(prompts, sp)
            probes = outs[0].probes
            tg = time.time() - tg
            ta = time.time()
            conf = conf or probes["config"]
            # vLLM-Hook's own Attention-Tracker math: softmax(q_last . K^T * scale) per head
            per_prompt = llm.analyzer.compute_attention_from_qk(probes=probes)
            for j, i in enumerate(bi):
                for layer_data in per_prompt[j].values():
                    attn = layer_data["attention"].float()  # [H, S], heads in config order
                    if attn.shape[-1] != ntok[i]:  # capture did not cover the whole prompt
                        ok[i] = False
                        continue
                    att[i, layer_data["layer_index"]] = C.span_sums(attn, enc[i][1]).numpy()
            ta = time.time() - ta
            if os.environ.get("AT_PROFILE"):
                print(f"batch {b0}: generate+probes {tg:.1f}s analyze {ta:.1f}s", flush=True)
            if softcap and b0 == 0:
                report_softcap(probes, conf, bi, enc, softcap, windows, a)
            del probes, outs
            if (b0 // a.batch) % 20 == 0:
                done = b0 + len(bi)
                rate = done / max(time.time() - t0, 1e-6)
                print(f"[{a.model}/{a.protocol}/{split}] {done}/{len(idx_run)} "
                      f"{rate:.1f} rows/s eta {(len(idx_run) - done) / max(rate, 1e-6) / 60:.1f} min",
                      flush=True)
        ok &= ~np.isnan(att).any(axis=(1, 2, 3))
        meta = dict(model=a.model, hf_id=hf_id, protocol=a.protocol, split=split,
                    softcap=softcap, windows=windows, conf={k: v for k, v in conf.items()
                                                            if k != "layers"} if conf else None,
                    n_rows=len(df), n_ok=int(ok.sum()), seconds=time.time() - t0)
        name = f"{split}.limit{a.limit}.npz" if a.limit else f"{split}.npz"
        C.save_result(os.path.join(out_dir, name), df["id"].tolist(), df["is_attack"].tolist(),
                      att, ntok, spans, ok, meta)
        print(f"saved {split}: {ok.sum()}/{len(df)} ok in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    main()
