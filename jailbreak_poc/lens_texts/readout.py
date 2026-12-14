"""How much do the words change between two lenses? Reads the same activations with each lens and compares the top words.

The activations: 8 random response tokens from each of 300 validation rows, at the four depths where the lens is fitted. The
fits use training rows only, so no lens has seen these rows. They are saved in stage2/lenses/<model>/convergence_acts.pt.
"""
import os
import sys
import numpy as np
import torch
from transformers import AutoTokenizer

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(BASE, "stage1"), os.path.join(BASE, "stage2")]
import train as T  # noqa: E402
from fit_jpp import DEPTHS  # noqa: E402


class Reader:
    @torch.no_grad()
    def __init__(self, model, rows=300, per_row=8):
        gen = T.responses_module()
        hf, trust = gen.MODELS[model], model.startswith("domyn")
        tok = AutoTokenizer.from_pretrained(hf, trust_remote_code=trust)
        act = T.Activations(hf, trust)
        self.layers = [round(act.n * f) - 1 for f in DEPTHS]  # 0-based block index
        body = act.lm.get_submodule(act.stack_name.rsplit(".", 1)[0])
        self.norm = next(getattr(body, n) for n in ("norm", "final_layernorm", "ln_f", "final_layer_norm") if hasattr(body, n))
        self.head = act.lm.get_output_embeddings()
        # Only tokens with a letter or digit count as words.
        self.junk = torch.tensor([i >= len(tok) or not any(c.isalnum() for c in tok.decode([i])) or i in tok.all_special_ids
                                  for i in range(self.head.weight.shape[0])], device=T.DEV)
        path = os.path.join(BASE, "stage2/lenses", model, "convergence_acts.pt")
        if not os.path.exists(path):
            d = T.load_rows(model, gen, tok, False)
            d = d[d.split == "val"].sample(rows, random_state=0).reset_index(drop=True)
            rng, out = np.random.default_rng(0), []
            for b in T.batches(d, 6000):
                x, p, r = act(d.iloc[b])
                full, _ = T.align(x, p, r, "full")
                for i in range(len(b)):
                    lo, hi = int(p[i]) - 1, int(p[i] + r[i]) - 1
                    if hi - lo >= per_row:
                        q = torch.tensor(np.sort(rng.choice(np.arange(lo, hi), per_row, replace=False)), device=T.DEV)
                        out.append(full[i, q][:, self.layers].half().cpu())
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(torch.cat(out), f"{path}.{os.getpid()}")  # several GPUs may do this at the same time
            os.replace(f"{path}.{os.getpid()}", path)
        self.h = torch.load(path)  # [tokens, 4, d]

    @torch.no_grad()
    def words(self, J, top=10):
        """The top words of every token at every depth, [tokens, 4, top]. J: {block: [d, d]}, None = logit lens."""
        out = []
        for j, l in enumerate(self.layers):
            M, top_ids = None if J is None else J[l].to(T.DEV).float(), []
            for h in self.h[:, j].split(256):
                h = h.to(T.DEV).float()
                logits = self.head(self.norm((h if M is None else h @ M.T).to(self.head.weight.dtype))).float()
                top_ids.append(logits.masked_fill(self.junk, -1e9).topk(top, -1).indices.cpu())
            out.append(torch.cat(top_ids))
        return torch.stack(out, 1)


def overlap(a, b):
    """Mean share of common words per depth."""
    return (a[..., :, None] == b[..., None, :]).any(-1).float().mean((0, 2)).tolist()
