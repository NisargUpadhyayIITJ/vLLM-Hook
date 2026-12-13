"""Check the vectorised probes against plain-loop versions of the paper equations."""
import math
import torch
import probes as P

torch.manual_seed(0)
B, T, D, SEEDS = 5, 40, 12, [0, 1]
lens = [40, 23, 16, 7, 1]
x = torch.randn(B, T, D)
mask = torch.arange(T)[None] < torch.tensor(lens)[:, None]
x[~mask] = 1e3  # padding must never matter
y = torch.tensor([1.0, 0, 1, 0, 1])
close = lambda a, b, what: (torch.allclose(a, b, atol=2e-4, rtol=1e-4) or (_ for _ in ()).throw(AssertionError((what, a, b))))


def head_terms(m, s, row):
    h = torch.relu(row @ m.a2[s]) @ m.a1[s]
    return h @ m.q[s], h @ m.v[s]  # [n, H]


def slow_attention(m, s, row, agg):
    q, v = head_terms(m, s, row)
    n, tot = len(row), 0.0
    for h in range(P.HEADS):
        if agg == "softmax":
            w = [math.exp(a) for a in q[:, h].tolist()]
            tot += sum(a * b for a, b in zip(w, v[:, h].tolist())) / sum(w)
        elif agg == "multimax":
            tot += v[:, h].max().item()
        else:
            k = min(P.ROLL_W, n)
            best = -math.inf
            for t in range(k - 1, n):
                w = [math.exp(a) for a in q[t - k + 1:t + 1, h].tolist()]
                best = max(best, sum(a * b for a, b in zip(w, v[t - k + 1:t + 1, h].tolist())) / sum(w))
            tot += best
    return tot + m.b[s].item()


for agg in ["softmax", "multimax", "rolling"]:
    m = P.Attention(D, SEEDS, agg)
    m.b.data = torch.tensor([0.3, -0.2])
    with torch.no_grad():
        ref = torch.tensor([[slow_attention(m, s, x[i, :n], agg) for i, n in enumerate(lens)] for s in range(2)])
        close(m(x, mask), ref, agg)
        st = m.stream(x, mask)
        close(torch.stack([st[:, i, n - 1] for i, n in enumerate(lens)], 1), ref, agg + " stream end")
        for i, t in [(0, 3), (0, 12), (1, 20)]:  # causal: the score after t tokens equals the score of the prefix
            close(st[:, i, t - 1], torch.tensor([slow_attention(m, s, x[i, :t], agg) for s in range(2)]), agg + " causal")

for agg in ["mean", "last"]:
    m = P.Linear(D, SEEDS, agg)
    with torch.no_grad():
        ref = torch.stack([(x[i, :n] @ m.w).mean(0) if agg == "mean" else x[i, n - 1] @ m.w for i, n in enumerate(lens)], 1)
        close(m(x, mask), ref, agg)
        st = m.stream(x, mask)
        close(torch.stack([st[:, i, n - 1] for i, n in enumerate(lens)], 1), ref, agg + " stream end")

m = P.Linear(D, SEEDS, "swim")
with torch.no_grad():
    for s in range(2):
        tot = 0.0
        for i, n in enumerate(lens):
            z = (x[i, :n] @ m.w[:, s]).tolist()
            M = min(P.SWIM_M, n)
            zb = [sum(z[t - M + 1:t + 1]) / M for t in range(M - 1, n)]
            w = [math.exp(a / P.TAU) for a in zb]
            bce = [math.log1p(math.exp(-a)) if y[i] else math.log1p(math.exp(a)) for a in zb]
            tot += sum(a * b for a, b in zip(w, bce)) / sum(w)
        close(m.loss(x, mask, y)[s], torch.tensor(tot / B), "swim loss")

for name, (cls, agg, _) in P.METHODS.items():  # seeds train independently, and padding gets no gradient
    both, one = cls(D, [0, 1], agg), cls(D, [1], agg)
    xx = x.clone().requires_grad_()
    both.loss(xx, mask, y).sum().backward()
    one.loss(x, mask, y).sum().backward()
    for (k, a), b in zip(both.named_parameters(), one.parameters()):
        if a.grad is None:  # MultiMax (Eq 9) has no query vector
            assert name == "multimax" and k == "q" and b.grad is None
            continue
        a = a.grad[:, 1:] if k == "w" else a.grad[1:]
        close(a, b.grad, name + " seed independence " + k)
    assert xx.grad[~mask].abs().max() == 0, name + " padding gradient"
z, out = torch.randn(2, 3, 400), []
for t in range(400):
    out.append(z[..., 0] if t == 0 else out[-1] + P.EMA_ALPHA * (z[..., t] - out[-1]))
close(P.ema(z), torch.stack(out, -1), "ema")

# Running maximum from the last prompt token onwards, read after k response tokens.
from train import CHECKPOINTS, running_max  # noqa: E402
st = torch.randn(1, 2, 30)
got = running_max(st, torch.tensor([10, 5]), torch.tensor([20, 3]))  # full scope: n_prompt - 1 prompt tokens first
for i, (np_, nr) in enumerate([(10, 20), (5, 3)]):
    for j, k in enumerate(CHECKPOINTS):
        close(got[0, i, j], st[0, i, np_ - 2: np_ - 1 + min(k, nr)].max(), f"running max {i} {k}")
for agg in ["softmax", "multimax", "rolling"]:  # token contributions add up to the sequence score
    m = P.Attention(D, SEEDS, agg)
    with torch.no_grad():
        close(P.token_scores(m, x, mask).masked_fill(~mask, 0).sum(-1), m(x, mask), agg + " token scores")
print("all probe tests passed")
