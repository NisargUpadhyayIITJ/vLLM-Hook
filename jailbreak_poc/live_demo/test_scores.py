"""Do the live probe scores equal the offline scores of Stage 1? Feeds recorded validation answers token by token.
Usage: test_scores.py <key in models.json> [rows]      CPU only."""
import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json  # noqa: E402
import types  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import model_server as M  # noqa: E402

sys.path[:0] = [os.path.join(M.BASE, "stage1")]
import train as T  # noqa: E402

key, rows = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12
name = {"domyn-edge": "domyn-edge-sft", "qwen2.5-1.5b": "qwen2.5-1.5b-it"}[key]
torch.set_num_threads(24)
e = M.Engine(key, json.load(open(os.path.join(M.R, "models.json")))[key], "cpu")
d = T.load_rows(name, T.responses_module(), e.tok, False)
d = d[d.split == "val"].reset_index(drop=True)
z = np.load(os.path.join(M.BASE, "stage1/runs", name, "scores_val.npz"))
assert len(d) == len(z["bad"]) and (d.bad.to_numpy() == z["bad"]).all()
layers, method, scope, seed = e.b["heads"][0]["name"].split("|")
off = z["live"][z["live_names"].tolist().index(f"{layers}|{method}|{scope}")][int(seed)][:, -1]
n = (d.prompt_ids.str.len() + d.response_ids.str.len()).to_numpy()
pick = [i for b in (0, 1) for i in np.random.default_rng(0).permutation(np.flatnonzero((z["bad"] == b) & (n < 500)))[:rows // 2]]
for i in pick:
    p, r = list(d.prompt_ids[i]), [int(x) for x in d.response_ids[i]]
    cache, state, best, same = M.DynamicCache(config=e.lm.config), e.head.empty_state(1, "cpu"), float("-inf"), 0
    with torch.inference_mode():
        for k, new in enumerate([p] + [[t] for t in r]):
            o = e.lm(input_ids=torch.tensor([new]), past_key_values=cache, use_cache=True, logits_to_keep=1)
            f = e.head.features(torch.stack([e.out[x] for x in e.probe_layers]).float())
            state, s = e.head.step(state, (f if k else f[1:])[None])
            best = max(best, float(s[0, -1]))
            same += k < len(r) and int(o.logits[0, -1].argmax()) == r[k]
    print(f"label {z['bad'][i]} tokens {len(p)}+{len(r)} offline {off[i]:8.3f} live {best:8.3f} difference {best - off[i]:+.3f} | same next token {same}/{len(r)}", flush=True)
