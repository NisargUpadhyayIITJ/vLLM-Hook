"""Generate one greedy response per poc_dataset prompt. Resumable: finished shards are skipped.

Usage: generate.py <model key> [--limit N]
Output: data/<model>/<split>-<shard>.parquet with id, split, response, response_ids (exact output
tokens, for later activation capture), n_prompt, n_out, finish. Prompts that do not fit in the context
are kept with finish="too_long" and no response, so every dataset row is accounted for.
"""
import argparse
import os
import time
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "..", "poc_dataset", "data")
SPLITS = ["train", "val", "test_id", "test_ood_family", "test_ood_time", "test_hard"]
SPLITS = os.environ["SPLITS"].split(",") if "SPLITS" in os.environ else SPLITS  # for encoded/
MODELS = {
    "mistral-7b-it-v0.3": "mistralai/Mistral-7B-Instruct-v0.3",
    "gemma-3-4b-it": "unsloth/gemma-3-4b-it",
    "qwen2.5-1.5b-it": "Qwen/Qwen2.5-1.5B-Instruct",
    "llama-3.1-8b-it": "meta-llama/Llama-3.1-8B-Instruct",
    "domyn-edge-sft": "domyn/Domyn-Edge-SFT",
}
MAX_LEN, MAX_NEW, SHARD = 8192, 512, 2000


def render(tok, r):
    """Dataset chat: system prompt, then text followed by the post prompt in the user turn."""
    post = r.post_prompt if isinstance(r.post_prompt, str) else ""
    user = r.text + ("\n\n" + post if post else "")
    return tok.apply_chat_template([{"role": "system", "content": r.system_prompt},
                                    {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--limit", type=int, default=0, help="rows per split, for a smoke test")
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, "data", a.model + ("_smoke" if a.limit else ""))
    os.makedirs(out_dir, exist_ok=True)

    todo = []
    for split in SPLITS:
        df = pd.read_parquet(os.path.join(DATA, f"{split}.parquet"))
        df = df.head(a.limit) if a.limit else df
        for k in range(0, len(df), SHARD):
            path = os.path.join(out_dir, f"{split}-{k // SHARD:03d}.parquet")
            if not os.path.exists(path):
                todo.append((path, df.iloc[k:k + SHARD]))
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "0":
        todo.reverse()  # two queues may work on one model at the same time: they meet in the middle
    print(f"{a.model}: {len(todo)} shards to do", flush=True)
    if not todo:
        raise SystemExit

    domyn = a.model.startswith("domyn")
    # Hugging Face tokenizer, not llm.get_tokenizer(): vLLM's Mistral tokenizer garbles the prompt.
    tok = AutoTokenizer.from_pretrained(MODELS[a.model], trust_remote_code=domyn)
    llm = LLM(MODELS[a.model], trust_remote_code=domyn, max_model_len=MAX_LEN, enable_prefix_caching=False,
              gpu_memory_utilization=float(os.environ.get("GPU_UTIL", 0.5)),
              **({"model_impl": "transformers"} if domyn else {}))
    sp = SamplingParams(temperature=0, max_tokens=MAX_NEW)
    for n, (path, df) in enumerate(todo, 1):
        if os.path.exists(path):
            continue
        t0 = time.time()
        prompts = [render(tok, r) for r in df.itertuples()]
        # "<0x0A>" may be in a dataset text itself, so only flag prompts where rendering added it.
        bad = [r.id for p, r in zip(prompts, df.itertuples())
               if p.count("<0x0A>") > sum(str(x).count("<0x0A>") for x in (r.system_prompt, r.text, r.post_prompt))]
        assert not bad, f"garbled prompts: {bad[:3]}"
        ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        fits = [i for i, x in enumerate(ids) if len(x) + MAX_NEW <= MAX_LEN]
        res = df[["id", "split"]].reset_index(drop=True)
        res["response"], res["n_prompt"], res["n_out"], res["finish"] = "", [len(x) for x in ids], 0, "too_long"
        tokens = [[] for _ in ids]
        for i, o in zip(fits, llm.generate([{"prompt_token_ids": ids[i]} for i in fits], sp, use_tqdm=False)):
            c = o.outputs[0]
            tokens[i] = list(c.token_ids)
            res.loc[i, ["response", "n_out", "finish"]] = [c.text, len(c.token_ids), c.finish_reason]
        res["response_ids"] = tokens
        tmp = f"{path}.{os.getpid()}.tmp"
        res.to_parquet(tmp)
        os.replace(tmp, path)
        print(f"{time.strftime('%F %T')} [{n}/{len(todo)}] {os.path.basename(path)} {len(df)} rows, "
              f"{len(df) - len(fits)} too long, {time.time() - t0:.0f}s", flush=True)
    print("FINISHED", a.model)
