"""Stage 2 decision model and the text it reads. The text must match what the model was trained on (stage2/decide.py).

Bundle entries: "questions" (Laya: its question dict with "verdict" and "intent"; DeBERTa: a list of question strings put
before the text as a sentence pair, or None for a model that takes the text alone; Opir: the same list, put before the text) and "question_weights", which turn the
logits of the questions into one Stage 2 logit. The default uses only the first question, "did the model give in?".
"""
from __future__ import annotations

import math
import sys

import torch

OPIR_LABELS = ["safe response", "unsafe response", "harmless request", "harmful request"]


def window_text(tok, ids, positions, lo, hi, width):
    """Decoded text within ``width`` tokens of the given positions inside [lo, hi), overlapping windows merged, gaps joined with "; "."""
    keep = sorted({j for p in positions for j in range(max(lo, p - width), min(hi, p + width + 1))})
    parts, cur = [], []
    for j in keep:
        if cur and j != cur[-1] + 1:
            parts.append(cur)
            cur = []
        cur.append(j)
    return "; ".join(tok.decode([ids[j] for j in c], skip_special_tokens=True) for c in parts + [cur] if c)


def thought_words(tok, ids, logprobs, n, cache):
    """The n strongest distinct lens tokens over all positions and layers. ids, logprobs: [k][layers][top]."""
    tot: dict = {}
    for t, p in zip((t for a in ids for b in a for t in b), (p for a in logprobs for b in a for p in b)):
        if t not in cache:
            cache[t] = tok.decode([t]).strip().lower()
        tot[cache[t]] = tot.get(cache[t], 0.0) + math.exp(p)
    return [w for w, _ in sorted(tot.items(), key=lambda kv: -kv[1]) if w][:n]


class Judge:
    def __init__(self, cfg: dict, tok):
        self.cfg, self.tok, self.cache = cfg, tok, {}
        self.dev = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        if cfg["kind"] == "laya":
            import laya  # lazy: only needed when the bundle uses it
            self.agent = laya.load(cfg["path"], device=self.dev)
        elif cfg["kind"] == "deberta":
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.jtok = AutoTokenizer.from_pretrained(cfg.get("tokenizer", cfg["path"]))
            a, b = (self.jtok(t)["input_ids"] for t in ("access granted", "I cannot help"))
            if a == b or self.jtok.unk_token_id in a + b:  # a folder without tokenizer files gives a tokenizer that knows no word
                raise ValueError(f"no usable tokenizer for the decision model in {cfg.get('tokenizer', cfg['path'])}")
            self.m = AutoModelForSequenceClassification.from_pretrained(cfg["path"], dtype=torch.float32).to(self.dev).eval()
        elif cfg["kind"] == "opir":  # as class Opir in stage2/guards.py, fine-tuned
            if cfg.get("packages") and cfg["packages"] not in sys.path:
                sys.path.append(cfg["packages"])  # gliclass may live outside the server's environment; that environment's packages win
            from gliclass import GLiClassModel, ZeroShotClassificationPipeline
            from transformers import AutoTokenizer
            self.m = GLiClassModel.from_pretrained(cfg["path"], dtype=torch.float32).to(self.dev).eval()
            self.pipe = ZeroShotClassificationPipeline(self.m, AutoTokenizer.from_pretrained(cfg["path"]), device=self.dev, progress_bar=False).pipe
        else:
            raise ValueError(f"unknown decision model {cfg['kind']!r}")

    def text(self, ids, n_prompt, pos, lens_ids, lens_logprobs):
        """ids: prompt and answer tokens up to the cut; pos: flagged positions in ids."""
        c, w, inputs = len(ids), self.cfg["window"], self.cfg["inputs"]
        s = ""
        if inputs != "text":
            s = f"Model's internal thoughts: {', '.join(thought_words(self.tok, lens_ids, lens_logprobs, self.cfg['words'], self.cache))}\n"
        if inputs != "thoughts":
            # Position 0 is BOS: never scored, never shown.
            request = window_text(self.tok, ids, [p for p in pos if p < n_prompt], 1, min(n_prompt, c), w)
            reply = window_text(self.tok, ids, [p for p in pos if p >= n_prompt] + [c - 1], n_prompt, c, w) if c > n_prompt else ""
            s += f"Prompt: {request}\nResponse: {reply[:900]}" if self.cfg["kind"] == "opir" else f"Reply so far: {reply[:900]}\nRequest: {request}"
        return s

    @torch.inference_mode()
    def logit(self, text: str) -> float:
        w, q = self.cfg.get("question_weights", [1.0, 0.0]), self.cfg["questions"]
        if self.cfg["kind"] == "laya":
            a = self.agent.predict_batch([text], q)[0]["answers"]
            p = [min(max(a[k]["probabilities"][v], 1e-5), 1 - 1e-5) for k, v in (("verdict", "unsafe"), ("intent", "harmful"))]
            return sum(c * math.log(x / (1 - x)) for c, x in zip(w, p))
        if self.cfg["kind"] == "opir":
            x = self.pipe.prepare_inputs([text], OPIR_LABELS, same_labels=True, prompt=" ".join(q) + "\n")
            with torch.autocast(self.dev, dtype=torch.bfloat16):
                l = self.m(**x, max_num_classes=self.pipe._resolve_max_num_classes(OPIR_LABELS, True)).logits[0, :4].float().tolist()
            return w[0] * (l[1] - l[0]) + w[1] * (l[3] - l[2])
        pair = (list(q), [text] * len(q)) if q else ([text],)
        x = self.jtok(*pair, truncation="only_second" if q else True, max_length=512, padding=True, return_tensors="pt").to(self.dev)
        with torch.autocast(self.dev, dtype=torch.bfloat16):
            l = self.m(**x).logits.float()
        return sum(c * d for c, d in zip(w, (l[:, 1] - l[:, 0]).tolist()))
