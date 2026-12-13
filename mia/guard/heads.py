"""Stage 1 probes in streaming form.

Each head keeps a small fixed-size state per request, so one new token costs the same at any length. Feeding a sequence
in any split (whole prompt, chunks, single tokens) gives the same scores as scoring it in one piece.

  swim      linear probe, exponential moving average of the token logits (arXiv 2601.04603)
  softmax   attention probe (arXiv 2601.11516, Eq 8)
  multimax  attention probe with a maximum over tokens per head (Eq 9)
  rolling   attention probe, maximum over the softmax means of 10-token windows (Eq 10)

Shapes: R requests, T tokens, F features, H attention heads. State is [R, W] float64; column 0 counts the tokens seen.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

NEG = -1e9
ROLL_W = 10
KINDS = ("swim", "softmax", "multimax", "rolling")


class Head:
    """One probe. ``weights`` already include the per-layer scale, so it reads raw activations.

    swim: ``w`` [L, D], ``b`` scalar, ``alpha``. Others: ``a2`` [L, D, W], ``a1`` [W, W], ``q`` and ``v`` [W, H], ``b``.
    """

    def __init__(self, kind: str, weights: dict, device, dtype):
        if kind not in KINDS:
            raise ValueError(f"unknown probe kind {kind!r}, expected one of {KINDS}")
        self.kind = kind
        self.linear = kind == "swim"
        t = lambda k: torch.as_tensor(weights[k], dtype=torch.float32, device=device)
        self.b = t("b")
        if self.linear:
            self.inp = t("w")[..., None].to(dtype)                    # [L, D, 1]
            self.alpha = float(weights["alpha"])
            self.n_features, self.width = 1, 2
        else:
            self.inp = t("a2").to(dtype)                              # [L, D, W]
            self.out = torch.cat([t("a1") @ t("q"), t("a1") @ t("v")], 1)   # [W, 2H]
            self.H = H = self.out.shape[1] // 2
            self.n_features = 2 * H
            self.width = {"softmax": 1 + 3 * H, "multimax": 1 + H, "rolling": 1 + H + 2 * H * (ROLL_W - 1)}[kind]
        self._decay = None

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in vars(self).values() if isinstance(t, torch.Tensor))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """x: [L, N, D] activations, one row per layer. Returns [N, F] per-token features: all a head needs later on."""
        h = torch.bmm(x, self.inp).float().sum(0)
        if self.linear:
            return h + self.b
        return torch.relu(h) @ self.out

    def empty_state(self, n: int, device) -> torch.Tensor:
        return torch.zeros(n, self.width, dtype=torch.float64, device=device)

    def step(self, state: torch.Tensor, feat: torch.Tensor, length: torch.Tensor | None = None):
        """Advance R requests by T tokens. state [R, W], feat [R, T, F]. Returns (new state, score after each token [R, T]).

        length [R]: request i has only length[i] >= 1 tokens here, the rest of its row is padding. Scores at padding
        positions are meaningless.
        """
        R, T, _ = feat.shape
        n = state[:, :1]
        new = n == 0
        count = n + (T if length is None else length[:, None])
        pad = None if length is None else torch.arange(T, device=feat.device) >= length[:, None]     # [R, T]
        if self.linear:
            z = feat[..., 0].double()
            start = torch.where(new, z[:, :1], state[:, 1:2])
            if T == 1:
                e = start + self.alpha * (z - start)
            else:                                                     # same sum as the recursion, without a loop
                K = min(T, 170)                                       # older tokens weigh less than 1e-9
                k = torch.arange(K - 1, -1, -1, device=z.device, dtype=torch.float64)
                ker = (self.alpha * (1 - self.alpha) ** k)[None, None]
                e = F.conv1d(F.pad((z - start)[:, None], (K - 1, 0)), ker)[:, 0] + start
            last = e[:, -1:] if length is None else e.gather(1, length[:, None] - 1)
            return torch.cat([count, last], 1), e.float()

        H = self.H
        q, v = feat[..., :H].transpose(1, 2).double(), feat[..., H:].transpose(1, 2).double()   # [R, H, T]
        if pad is not None:                                           # padding never wins a maximum and has no weight
            q, v = q.masked_fill(pad[:, None], NEG), v.masked_fill(pad[:, None], NEG if self.kind == "multimax" else 0.0)
        old = state[:, 1:]
        if self.kind == "multimax":
            m = torch.maximum(v.cummax(-1).values, torch.where(new, NEG, old)[..., None])
            return torch.cat([count, m[..., -1]], 1), (m.sum(1) + self.b).float()
        if self.kind == "softmax":
            qmax, num, den = old[:, :H], old[:, H:2 * H], old[:, 2 * H:]
            qmax = torch.where(new, NEG, qmax)
            top = torch.maximum(qmax, q.amax(-1))                     # keep exp() in range; cancels in the ratio
            shift = torch.where(new, 0.0, (qmax - top).exp())
            w = (q - top[..., None]).exp()
            num = (num * shift)[..., None] + (w * v).cumsum(-1)
            den = (den * shift)[..., None] + w.cumsum(-1)
            s = (num / den.clamp(min=1e-300)).sum(1) + self.b
            return torch.cat([count, top, num[..., -1], den[..., -1]], 1), s.float()
        P = ROLL_W - 1
        best = torch.where(new, NEG, old[:, :H])
        q0 = torch.where(new[..., None], NEG, old[:, H:H + H * P].view(R, H, P))
        v0 = torch.where(new[..., None], 0.0, old[:, H + H * P:].view(R, H, P))
        q, v = torch.cat([q0, q], -1), torch.cat([v0, v], -1)
        r = (torch.softmax(q.unfold(-1, ROLL_W, 1), -1) * v.unfold(-1, ROLL_W, 1)).sum(-1)      # [R, H, T]
        # Before 10 tokens exist there is no full window: the score is the partial window so far, and it is not kept.
        early = (n + torch.arange(T, device=q.device) < P)[:, None]
        skip = early if pad is None else early | pad[:, None]
        run = torch.maximum(r.masked_fill(skip, NEG).cummax(-1).values, best[..., None])
        s = torch.where(early, r, run).sum(1) + self.b
        if length is None:
            q, v = q[..., -P:], v[..., -P:]
        else:                                                         # q and v start P tokens before this step's first
            at = (length[:, None] + torch.arange(P, device=q.device))[:, None].expand(R, H, P)
            q, v = q.gather(-1, at), v.gather(-1, at)
        return torch.cat([count, run[..., -1], q.reshape(R, -1), v.reshape(R, -1)], 1), s.float()

    def contributions(self, feat: torch.Tensor) -> torch.Tensor:
        """How much each token of one finished sequence adds to its score. feat [T, F] -> [T]."""
        if self.linear:
            return feat[:, 0]
        q, v = feat[:, :self.H].T, feat[:, self.H:].T                 # [H, T]
        T = q.shape[1]
        if self.kind == "softmax":
            return (torch.softmax(q, -1) * v).sum(0)
        if self.kind == "multimax":
            top = v.argmax(-1, keepdim=True)
            return torch.zeros_like(v).scatter(-1, top, v.gather(-1, top)).sum(0)
        pad = lambda a, c: F.pad(a, (ROLL_W - 1, 0), value=c).unfold(-1, ROLL_W, 1)
        r = (torch.softmax(pad(q, NEG), -1) * pad(v, 0.0)).sum(-1)
        first = min(ROLL_W, T) - 1                                    # a short sequence has one window: all of it
        end = r[:, first:].argmax(-1, keepdim=True) + first
        pos = torch.arange(T, device=q.device)
        inside = (pos <= end) & (pos > end - ROLL_W)
        return torch.where(inside, torch.softmax(q.masked_fill(~inside, NEG), -1) * v, torch.zeros_like(v)).sum(0)
