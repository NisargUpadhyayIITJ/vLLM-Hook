"""Single-user cost of the probe, the lens step and Opir. Reads bench_single.csv, logs_single/ and flops_parts.json, writes cost_parts.json.

Memory: probe and lens from the guard's own report at server start (probe only against probe + lens), Opir from its process on the GPU.
Time: probe = answer time with the probe-only server minus plain vLLM, same prompts; lens and Opir = the guard's own clock for each call.
Operations: counted per token or per call, scaled to the prompt and answer lengths of this run.
"""
import json
import os
import re
import numpy as np
import pandas as pd

R = os.path.dirname(os.path.abspath(__file__))
L = os.path.join(R, "logs_single")
d = pd.read_csv(os.path.join(R, "bench_single.csv"))
F = json.load(open(os.path.join(R, "flops_parts.json")))
log = {k: [json.loads(x) for x in open(os.path.join(L, f"{k}.jsonl"))][5:] for k in ("probe", "full")}
n = d.request.nunique()
assert all(len(v) == n for v in log.values()), {k: len(v) for k, v in log.items()}
w = d.pivot(index="request", columns="label")
plen = w.prompt_tokens.stock.values
mib = {k: int(re.search(r"(\d+) MiB for", open(os.path.join(L, f"{k}.log")).read())[1]) for k in ("probe", "full")}

# probe: the same prompts, answers of equal length on both servers
same = (w.tokens.stock == w.tokens.probe).values
t_s, t_p, tok = w.total_ms.stock.values[same], w.total_ms.probe.values[same], w.tokens.stock.values[same]
rng = np.random.default_rng(0)
boot = lambda f, m: np.quantile([f(rng.integers(0, m, m)) for _ in range(4000)], [.025, .975])
ratio = lambda i: 100 * (t_p[i].sum() / t_s[i].sum() - 1)
med = 100 * (np.median(t_p / t_s) - 1)
print(f"{n} prompts, median {np.median(plen):.0f} tokens, mean {plen.mean():.0f}; same answer length {same.mean():.1%}; mean answer {tok.mean():.0f} tokens")
for k in ("stock", "probe", "full"):
    print(f"  {k:6} first {w.first_ms[k].median():.1f} ms, total mean {w.total_ms[k].mean():.1f} median {w.total_ms[k].median():.1f} ms, tokens/s {w.tokens[k].sum() / w.total_ms[k].sum() * 1e3:.1f}, stopped {w.stopped[k].mean():.1%}")
lo, hi = boot(ratio, len(tok))
long = tok > 20
lm = np.median((t_p - t_s)[long] / tok[long])
blo, bhi = boot(lambda i: np.median(((t_p - t_s)[long] / tok[long])[i]), long.sum())
print(f"probe: answer time {ratio(np.arange(len(tok))):+.2f}% [{lo:.2f}, {hi:.2f}], median of ratios {med:+.2f}%, per token {lm:.3f} ms [{blo:.3f}, {bhi:.3f}]")

ev = [(i, e) for i, x in enumerate(log["full"]) for e in x["events"]]
lens, opir = np.array([e["lens_ms"] for _, e in ev]), np.array([e["judge_ms"] for _, e in ev])
calls = len(ev) / n
read = np.array([plen[i] + e["cut"] for i, e in ev])
per_tok = (F["model, 800 tokens read at once, output for the last"] - F["model, 400 tokens read at once, output for the last"]) / 400


def opir_tokens(i, e):
    c, p = plen[i] + e["cut"], e["positions"]
    win = lambda q, a, z: len({j for x in q for j in range(max(a, x - 24), min(z, x + 25))})
    return 49 + 8 + win([x for x in p if x < plen[i]], 1, plen[i]) + win([x for x in p if x >= plen[i]] + [c - 1], plen[i], c)


ot = np.array([opir_tokens(i, e) for i, e in ev])
of = np.interp(ot, [89, 199, 349], [F[f"Opir, {k} tokens"] for k in (89, 199, 349)])
lf = read * per_tok + F["lens, maps and output matrix"]
ans = w.tokens.stock.mean()
model_f = (plen.mean() + ans) * per_tok
out = dict(requests=n, prompt_tokens=float(plen.mean()), answer_tokens=float(ans), flagged=sum(bool(x["events"]) for x in log["full"]) / n, calls=calls, n_calls=len(ev),
           probe_mib=mib["probe"], lens_mib=mib["full"] - mib["probe"], probe_pct=float(ratio(np.arange(len(tok)))), probe_ci=[float(lo), float(hi)], probe_ms_token=float(lm),
           lens_ms=float(np.median(lens)), opir_ms=float(np.median(opir)), lens_ms_mean=float(lens.mean()), opir_ms_mean=float(opir.mean()),
           model_gflop_token=F["model, 1 new token after 400"], probe_gflop_token=F["probe, 1 token"], lens_gflop=float(np.median(lf)), opir_gflop=float(np.median(of)),
           lens_read=float(np.median(read)), opir_read=float(np.median(ot)), model_gflop_answer=float(model_f),
           probe_gflop_answer=float((plen.mean() + ans) * F["probe, 1 token"]), lens_gflop_answer=float(lf.sum() / n), opir_gflop_answer=float(of.sum() / n),
           answer_ms=float(w.total_ms.stock.mean()), stock_tps=float(w.tokens.stock.sum() / w.total_ms.stock.sum() * 1e3))
ap = [int(x.split(",")[0]) for x in open(os.path.join(L, "gpu_memory.txt"))]
api = {int(x.split()[0]) for x in open(os.path.join(L, "processes.txt")) if "vllm serve" in x or "bin/vllm" in x} & set(ap)   # the one API process that holds a GPU model: Opir
assert len(api) == 1, api
out["opir_mib"] = int(re.search(rf"^{api.pop()}, (\d+) MiB", open(os.path.join(L, "gpu_memory.txt")).read(), re.M)[1])
out["probe_gpu_ms"] = json.load(open(os.path.join(R, "probe_gpu_time.json")))["1 tokens"]["recorded_graph_ms"]
out["probe_ms_answer"], out["lens_ms_answer"], out["opir_ms_answer"] = float((w.total_ms.stock * ratio(np.arange(len(tok))) / 100).mean()), float(lens.sum() / n), float(opir.sum() / n)
json.dump(out, open(os.path.join(R, "cost_parts.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
print(open(os.path.join(L, "gpu_memory.txt")).read(), open(os.path.join(L, "processes.txt")).read())
