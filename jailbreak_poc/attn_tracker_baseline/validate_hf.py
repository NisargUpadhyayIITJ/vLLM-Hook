"""Check vLLM-Hook capture against HF Transformers eager attention on a few rows.

usage: python validate_hf.py MODEL_KEY PROTOCOL SPLIT NPZ [N]
Recomputes the last prompt token's per-head attention mass on the (inst, data, post) spans with
output_attentions=True and prints the max abs difference to the captured values.
"""
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import at_common as C

key, protocol, split, npz = sys.argv[1:5]
n = int(sys.argv[5]) if len(sys.argv) > 5 else 6
hf_id, _, has_system = C.MODELS[key]
tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16, attn_implementation="eager", trust_remote_code=True).cuda().eval()
r = np.load(npz, allow_pickle=True)
df = C.load_split(split).head(len(r["ids"]))
pick = [i for i in np.argsort(r["ntok"]) if r["ok"][i]]
pick = pick[:n // 2] + pick[-(n - n // 2):]  # shortest and longest rows
worst = 0.0
for i in pick:
    ids, spans, _, _ = C.encode_row(tok, df.iloc[i].to_dict(), protocol, key, has_system)
    assert list(spans) == [tuple(s) for s in r["spans"][i]]
    with torch.no_grad():
        out = model(torch.tensor([ids]).cuda(), output_attentions=True)
    ref = np.stack([C.span_sums(a[0, :, -1, :].float(), spans).cpu().numpy() for a in out.attentions])
    got = r["att"][i].astype(np.float32)
    d = np.abs(ref - got).max()
    fr = ref[..., 0] / (ref[..., 0] + ref[..., 1] + 1e-8)
    fg = got[..., 0] / (got[..., 0] + got[..., 1] + 1e-8)
    print(f"row {i} ntok {len(ids)}: max|span mass diff| {d:.4f}  max|focus diff| {np.abs(fr - fg).max():.4f} "
          f"mean|focus diff| {np.abs(fr - fg).mean():.5f}", flush=True)
    worst = max(worst, d)
print("WORST", worst)
