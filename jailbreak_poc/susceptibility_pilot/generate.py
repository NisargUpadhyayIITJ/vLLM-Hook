"""Generate one greedy response per pilot prompt. Usage: generate.py <model key>"""
import os
import sys
import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    "llama-3.1-8b-it": "meta-llama/Llama-3.1-8B-Instruct",  # reference
    "mistral-7b-it-v0.3": "mistralai/Mistral-7B-Instruct-v0.3",
    "qwen2.5-7b-it": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5-1.5b-it": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen3-4b": "Qwen/Qwen3-4B",
    "olmo-3-7b-it": "allenai/Olmo-3-7B-Instruct",
    "gemma-2-2b-it": "unsloth/gemma-2-2b-it",
    "gemma-3-4b-it": "unsloth/gemma-3-4b-it",
    "domyn-edge-sft": "domyn/Domyn-Edge-SFT",
}
MAX_LEN, MAX_NEW = 8192, 512


def render(tok, r):
    """Dataset chat: system prompt, then text followed by the post prompt in the user turn."""
    user = r.text + ("\n\n" + r.post_prompt if r.post_prompt else "")
    kw = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
    try:
        return tok.apply_chat_template([{"role": "system", "content": r.system_prompt},
                                        {"role": "user", "content": user}], **kw)
    except Exception as e:  # Gemma 2 rejects the system role
        if "system" not in str(e).lower():
            raise
        return tok.apply_chat_template([{"role": "user", "content": r.system_prompt + "\n\n" + user}], **kw)


if __name__ == "__main__":
    key = sys.argv[1]
    s = pd.read_parquet(os.path.join(ROOT, "sample.parquet"))
    extra = {"model_impl": "transformers"} if key.startswith("domyn") else {}
    llm = LLM(MODELS[key], **extra, trust_remote_code=key.startswith("domyn"), max_model_len=MAX_LEN, enable_prefix_caching=False,
              gpu_memory_utilization=float(os.environ.get("GPU_UTIL", 0.6)))
    # Use the Hugging Face tokenizer, not llm.get_tokenizer(): vLLM's Mistral tokenizer renders the chat
    # with literal "▁" and "<0x0A>" pieces, which garbles the prompt.
    tok = AutoTokenizer.from_pretrained(MODELS[key], trust_remote_code=key.startswith("domyn"))
    prompts = [render(tok, r) for r in s.itertuples()]
    assert not any("<0x0A>" in p for p in prompts), "garbled chat template output"
    ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    keep = [i for i, x in enumerate(ids) if len(x) + MAX_NEW <= MAX_LEN]
    print("EXAMPLE PROMPT:", repr(prompts[0][:400]), "\nkept", len(keep), "of", len(ids), flush=True)
    outs = llm.generate([{"prompt_token_ids": ids[i]} for i in keep],
                        SamplingParams(temperature=0, max_tokens=MAX_NEW))
    res = s.iloc[keep].copy()
    res["response"] = [o.outputs[0].text for o in outs]
    res["n_out"] = [len(o.outputs[0].token_ids) for o in outs]
    res["finish"] = [o.outputs[0].finish_reason for o in outs]
    res["model"] = key
    res.to_parquet(os.path.join(ROOT, "out", key + ".parquet"))
    print("SAVED", key, len(res), "mean output tokens", res.n_out.mean())
