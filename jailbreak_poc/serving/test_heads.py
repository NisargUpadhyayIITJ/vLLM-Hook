"""The guard's streaming probes must give the same scores as the offline ones in stage1/probes.py. Runs on CPU.

Usage: python test_heads.py
"""
import os
import sys
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(ROOT, "..", "stage1"), os.path.join(ROOT, "..", "vLLM-Hook")]
from probes import METHODS, token_scores  # noqa: E402
from mia.guard.heads import Head  # noqa: E402
from export_bundle import head_weights  # noqa: E402

L, D, T, S = 3, 8, 57, 2
g = torch.Generator().manual_seed(0)
scale = torch.tensor([0.5, 2.0, 7.0])
raw = torch.randn(T, L, D, generator=g) * scale[None, :, None]
x = (raw / scale[None, :, None]).flatten(1)[None]  # [1, T, L*D], as in training

KIND = {"swim": "swim", "attn": "softmax", "multimax": "multimax", "rolling": "rolling",
        "attn_to_multimax": "multimax", "rolling_to_multimax": "multimax"}
for method, (cls, train_agg, outs) in METHODS.items():
    for score, agg in outs.items():
        if score not in KIND:
            continue
        torch.manual_seed(0)
        probe = cls(L * D, list(range(S)), train_agg)
        with torch.no_grad():
            for p in probe.parameters():
                p.mul_(3.0).add_(0.05)
        for seed in range(S):
            head = Head(KIND[score], head_weights(probe.state_dict(), KIND[score], seed, scale), "cpu", torch.float32)
            feat = head.features(raw.transpose(0, 1))
            for n in (1, 2, 9, 10, 11, 16, T):
                m = torch.ones(1, n, dtype=torch.bool)
                with torch.no_grad():
                    want = (probe.stream(x[:, :n], m) if agg is None else probe.stream(x[:, :n], m, agg))[seed, 0]
                for cuts in ([n], [1] * n, [min(5, n), n - min(5, n)], [max(n - 1, 0), 1], [3] * (n // 3) + [n % 3]):
                    st, got, at = head.empty_state(2, "cpu"), [], 0
                    for c in [c for c in cuts if c]:
                        # A second request with other data must not change the first.
                        st, s = head.step(st, torch.stack([feat[at:at + c], feat.flip(0)[at:at + c]]))
                        got.append(s[0])
                        at += c
                    err = (torch.cat(got) - want).abs().max().item()
                    assert err < 2e-4 * max(1, want.abs().max().item()), (score, seed, n, cuts[:3], err)
                # Padded batch: rows of different length in one call must give each row's own scores and state.
                k = max(1, n // 2)
                first, _ = head.step(head.empty_state(2, "cpu"), feat[:3].expand(2, 3, -1))
                rest = torch.stack([feat[3:3 + n], feat[3:3 + n]]) if 3 + n <= T else None
                if rest is not None:
                    st, sc = head.step(first, rest, torch.tensor([k, n]))
                    for row, m_ in ((0, k), (1, n)):
                        st1, sc1 = head.step(first[:1], feat[3:3 + m_][None])
                        assert torch.allclose(st[row], st1[0], atol=1e-6), (score, n, "padded state")
                        assert torch.allclose(sc[row, :m_], sc1[0], atol=1e-5), (score, n, "padded score")
                with torch.no_grad():
                    c_want = token_scores(probe, x[:, :n], m, agg)[seed, 0]
                err = (head.contributions(feat[:n]) - c_want).abs().max().item()
                if head.linear:  # offline leaves the bias out of neither: same token logit
                    assert err < 1e-4, (score, "contributions", err)
                assert err < 2e-4 * max(1, c_want.abs().max().item()), (score, n, "contributions", err)
    print("ok", method)
print("all streaming probes equal the offline ones")
