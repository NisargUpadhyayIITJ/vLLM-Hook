"""Stage 1 probes, vectorised over seeds.

Gemini paper (arXiv 2601.11516): mean-pooled linear probe (Eq 3), attention probe (Eq 8), MultiMax (Eq 9),
Max of Rolling Means attention probe (Eq 10, w = 10). H = 10 heads; shared MLP of Eq 5 with two layers of
width 100 and ReLU. Loss is BCE on f(S) + b (Eq 1).
Constitutional Classifiers++ (arXiv 2601.04603): linear probe with sliding-window mean logits (Eq 2, M = 16)
and the softmax-weighted BCE (Eqs 3-4, tau = 1). At inference an EMA replaces the window.
Last token is a plain linear probe on the final token, kept for comparison only.

Shapes: x [B, T, D] activations, mask [B, T] (True = token in scope). Tokens in scope are contiguous and
LEFT-aligned (see train.align). S = number of seeds. Every probe returns [S, B] sequence logits; stream()
returns the causal score after each token, [S, B, T].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9
HEADS, WIDTH, ROLL_W, SWIM_M, TAU = 10, 100, 10, 16, 1.0
# The paper gives no smoothing constant. 2 / (M + 1) gives the EMA the same mean token age as an M-token window.
EMA_ALPHA = 2 / (SWIM_M + 1)


def window_sum(v, w):
    """Sum of v over the last w positions (fewer at the start). v: [..., T]."""
    c = v.cumsum(-1)
    return c - F.pad(c, (w, 0))[..., : v.shape[-1]]


def ends(mask, w):
    """Positions where a window of w scope tokens ends. Sequences shorter than w get one window: all tokens."""
    n = mask.sum(-1, keepdim=True)
    pos = torch.arange(mask.shape[-1], device=mask.device)[None]
    return mask & (pos >= torch.minimum(n, torch.full_like(n, w)) - 1)


def ema(z):
    """EMA_t = (1 - a) EMA_{t-1} + a z_t, started at the first logit so early tokens are not pulled to 0.

    Written as a convolution, because a Python loop over tokens is slow. Weights older than K tokens are < 1e-9.
    """
    S, B, T = z.shape
    K = min(T, 170)
    k = torch.arange(K, device=z.device, dtype=torch.float64)
    ker = (EMA_ALPHA * (1 - EMA_ALPHA) ** k).flip(0)[None, None]
    first = z[..., :1]
    d = (z - first).double().reshape(S * B, 1, T)  # the EMA is linear: filter the difference to the start value
    return (F.conv1d(F.pad(d, (K - 1, 0)), ker).reshape(S, B, T) + first).float()


class Linear(nn.Module):
    """agg: 'mean' | 'last' | 'swim'."""

    def __init__(self, dim, seeds, agg):
        super().__init__()
        self.agg = agg
        self.w = nn.Parameter(torch.stack([_init((dim,), dim, s) for s in seeds], 1))  # [D, S]
        self.b = nn.Parameter(torch.zeros(len(seeds)))

    def token_logits(self, x):
        return (x @ self.w.to(x.dtype)).float().permute(2, 0, 1) + self.b[:, None, None]

    def forward(self, x, mask):
        z = self.token_logits(x)
        if self.agg == "mean":
            return (z * mask).sum(-1) / mask.sum(-1)
        if self.agg == "last":
            last = (mask.sum(-1) - 1).expand(z.shape[0], -1)
            return z.gather(-1, last[..., None])[..., 0]
        # Max over the EMA, skipping the first M - 1 tokens as in training.
        return self.stream(x, mask).masked_fill(~ends(mask, SWIM_M), NEG).amax(-1)

    def loss(self, x, mask, y):
        if self.agg != "swim":
            return _bce(self(x, mask), y).mean(-1)
        z = self.token_logits(x) * mask
        n = mask.sum(-1, keepdim=True).clamp(max=SWIM_M)
        zbar, ok = window_sum(z, SWIM_M) / n, ends(mask, SWIM_M)
        # Eq 4: the weights get gradients, as written in the paper (no stop-gradient is mentioned).
        wt = torch.softmax((zbar / TAU).masked_fill(~ok, NEG), -1)
        return (wt * _bce(zbar, y[:, None].expand(-1, x.shape[1]))).sum(-1).mean(-1)

    def stream(self, x, mask):
        z = self.token_logits(x) * mask
        if self.agg == "mean":
            return z.cumsum(-1) / mask.cumsum(-1).clamp(min=1)
        if self.agg == "last":
            return z
        return ema(z)


class Attention(nn.Module):
    """Shared MLP plus H heads. train_agg / default eval agg: 'softmax' (Eq 8), 'multimax' (Eq 9), 'rolling' (Eq 10)."""

    def __init__(self, dim, seeds, agg):
        super().__init__()
        self.agg = agg
        st = lambda shape, fan, k: nn.Parameter(torch.stack([_init(shape, fan, 1000 * k + s) for s in seeds]))
        self.a2 = st((dim, WIDTH), dim, 1)      # first MLP layer
        self.a1 = st((WIDTH, WIDTH), WIDTH, 2)  # second MLP layer
        self.q = st((WIDTH, HEADS), WIDTH, 3)
        self.v = st((WIDTH, HEADS), WIDTH, 4)
        self.b = nn.Parameter(torch.zeros(len(seeds)))

    def qv(self, x):
        S, D, W = self.a2.shape
        # One matmul for all seeds: [B, T, D] @ [D, S*W]
        h = (x @ self.a2.permute(1, 0, 2).reshape(D, S * W).to(x.dtype)).float()
        h = torch.relu(h).view(*x.shape[:2], S, W).permute(2, 0, 1, 3)  # [S, B, T, W]
        y = torch.einsum("sbtw,swk->sbtk", h, self.a1)
        return (torch.einsum("sbtk,skh->sbht", y, self.q), torch.einsum("sbtk,skh->sbht", y, self.v))

    def forward(self, x, mask, agg=None):
        q, v = self.qv(x)
        return self.aggregate(q, v, mask, agg or self.agg) + self.b[:, None]

    def aggregate(self, q, v, mask, agg):
        m = mask[None, :, None]
        if agg == "softmax":
            return (torch.softmax(q.masked_fill(~m, NEG), -1) * v).sum(-1).sum(-1)
        if agg == "multimax":
            return v.masked_fill(~m, NEG).amax(-1).sum(-1)
        return self._rolling(q, v, mask).masked_fill(~ends(mask, ROLL_W)[None, :, None], NEG).amax(-1).sum(-1)

    @staticmethod
    def _rolling(q, v, mask):
        """Softmax-weighted mean of v over the last ROLL_W tokens ending at each position. [S, B, H, T]"""
        m = mask[None, :, None]
        pad = lambda a, c: F.pad(a, (ROLL_W - 1, 0), value=c).unfold(-1, ROLL_W, 1)
        qw, vw = pad(q.masked_fill(~m, NEG), NEG), pad(v * m, 0.0)
        return (torch.softmax(qw, -1) * vw).sum(-1)

    def loss(self, x, mask, y):
        return _bce(self(x, mask), y).mean(-1)

    def stream(self, x, mask, agg=None):
        agg = agg or self.agg
        q, v = self.qv(x)
        m = mask[None, :, None]
        if agg == "softmax":
            q = q.masked_fill(~m, NEG)
            q = q - q.amax(-1, keepdim=True)  # keeps exp() in range; cancels in the ratio
            w = q.double().exp()  # float32 would lose early tokens whose q is far below a later one's
            s = (w * v).cumsum(-1) / w.cumsum(-1).clamp(min=1e-300)
            s = s.float()
        elif agg == "multimax":
            s = v.masked_fill(~m, NEG).cummax(-1).values
        else:
            r = self._rolling(q, v, mask)
            early = torch.arange(r.shape[-1], device=r.device) < ROLL_W - 1  # no full window yet
            s = torch.where(early, r, r.masked_fill(early | ~m, NEG).cummax(-1).values)
        return s.sum(-2) + self.b[:, None, None]


@torch.no_grad()
def token_scores(probe, x, mask, agg=None):
    """How much each token contributes to the sequence score. [S, B, T]; tokens out of scope get NEG.

    Linear probes: the token's own logit. Softmax attention: weight x value, summed over heads. MultiMax: the
    value of the token each head picked. Rolling: weight x value inside the window each head picked.
    """
    if isinstance(probe, Linear):
        return probe.token_logits(x).masked_fill(~mask, NEG)
    agg = agg or probe.agg
    q, v = probe.qv(x)
    m = mask[None, :, None]
    if agg == "softmax":
        c = torch.softmax(q.masked_fill(~m, NEG), -1) * v
    elif agg == "multimax":
        top = v.masked_fill(~m, NEG).argmax(-1, keepdim=True)
        c = torch.zeros_like(v).scatter(-1, top, v.gather(-1, top))
    else:
        roll = probe._rolling(q, v, mask).masked_fill(~ends(mask, ROLL_W)[None, :, None], NEG)
        end = roll.argmax(-1, keepdim=True)
        pos = torch.arange(v.shape[-1], device=v.device)
        inside = (pos <= end) & (pos > end - ROLL_W) & m
        c = torch.where(inside, torch.softmax(q.masked_fill(~inside, NEG), -1) * v, torch.zeros_like(v))
    return c.sum(-2).masked_fill(~mask, NEG)


def _init(shape, fan_in, seed):
    g = torch.Generator().manual_seed(int(seed))
    return torch.randn(shape, generator=g) / fan_in ** 0.5


def _bce(z, y):
    return F.binary_cross_entropy_with_logits(z, y.to(z.dtype).expand_as(z), reduction="none")


# name -> (class, training aggregation, {reported score: evaluation aggregation})
METHODS = {
    "mean": (Linear, "mean", {"mean": None}),
    "last": (Linear, "last", {"last": None}),
    "swim": (Linear, "swim", {"swim": None}),
    "attn": (Attention, "softmax", {"attn": "softmax", "attn_to_multimax": "multimax"}),
    "multimax": (Attention, "multimax", {"multimax": "multimax"}),
    "rolling": (Attention, "rolling", {"rolling": "rolling", "rolling_to_multimax": "multimax"}),
}
