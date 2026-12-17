"""One monitored model behind an OpenAI-style chat completions endpoint.

Runs the model with Hugging Face Transformers, because the vLLM guard refuses Domyn Edge. The probe, the thresholds, the
decision model and the rules (16-token hold, second look, recheck after 64 tokens) are the ones of vLLM-Hook/mia/guard.

  POST /v1/chat/completions   stream or not. Extra request fields:
         "monitor": false     plain model, nothing is held back or stopped
         "details": true      every chunk also carries a "monitor" object: probe score and lens words per token, alarms
  GET  /v1/monitor/<id>/lens?position=<n>   J++ lens words at any prompt or answer token of a recent request
  GET  /v1/models, /health

A stopped answer ends with finish_reason "content_filter". Two greedy requests with the same prompt share one generation,
so the plain and the monitored answer cost one forward pass per token.

Usage: model_server.py <key in models.json> [--device auto|cpu|<GPU number>] [--host 127.0.0.1]
"""
import argparse
import asyncio
import copy
import glob
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

R = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(R)
os.environ.setdefault("HF_HOME", "/DATA2/b23cs1037/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, os.path.join(BASE, "vLLM-Hook"))


def here(path):
    """A path from a bundle or models.json, also when the project folder is somewhere else than where the file was made."""
    path = path.replace("$HF_HOME", os.environ["HF_HOME"])
    if path.startswith("/") and not glob.glob(path) and "/mr_rate_t2/" in path:
        path = path.split("/mr_rate_t2/", 1)[1]
    return os.path.normpath(os.path.join(BASE, path))


def choose_device(want, need_gib):
    """Index of the GPU with the most free memory if the model fits there, otherwise "cpu". Asks nvidia-smi, because PyTorch
    would first open a context on every GPU, which takes memory from the jobs that run there."""
    if want != "auto":
        return want
    try:
        rows = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,index", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
        free = [(int(m) / 1024, i.strip()) for m, i in (r.split(",") for r in rows.strip().splitlines())]
    except (OSError, subprocess.CalledProcessError, ValueError):
        free = []
    if free and max(free)[0] >= need_gib:
        return max(free)[1]
    print(f"no GPU with {need_gib} GiB free ({', '.join(f'{i}: {f:.1f}' for f, i in free)}), using the CPU", flush=True)
    return "cpu"


if __name__ == "__main__":     # before torch is imported, so that a server on the CPU never touches a GPU
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--threads", type=int, default=24, help="CPU threads")
    ARGS = ap.parse_args()
    CFG = json.load(open(os.path.join(R, "models.json")))[ARGS.model]
    GPU = choose_device(ARGS.device, CFG["gpu_gib"])
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="" if GPU == "cpu" else GPU)

import torch  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache  # noqa: E402
from mia.guard.bundle import load_bundle  # noqa: E402
from mia.guard.heads import Head  # noqa: E402
from mia.guard.judge import Judge  # noqa: E402

try:
    import torch.nn.attention.varlen  # noqa: F401,E402
except ImportError:  # PyTorch 2.5 on the V100 server. Domyn's code imports it, but only an attention path that is not used here calls it.
    import types
    torch.nn.attention.varlen = sys.modules["torch.nn.attention.varlen"] = types.ModuleType("torch.nn.attention.varlen")

MAX_PROMPT, MAX_NEW, KEEP, WORDS = 4096, 1024, 24, 6


class Generation:
    """One answer being written. The worker thread appends, requests read."""

    def __init__(self, ids, limit, temperature, top_p):
        self.ids, self.n_prompt = list(ids), len(ids)
        self.limit, self.temperature, self.top_p = limit, temperature, top_p
        self.known = -1            # answer tokens the probe has scored; -1 = the prompt is not read yet
        self.scores = []           # running maximum after the prompt and after each answer token
        self.feats, self.acts, self.words = [], [], []
        self.end = self.error = None
        self.readers, self.waiters = 0, set()

    @property
    def answer(self):
        return self.ids[self.n_prompt:]


class Engine:
    def __init__(self, key, cfg, device):
        self.key, self.cfg, self.dev = key, cfg, device
        self.gpu = device.startswith("cuda")
        hf, trust = cfg["hf_id"], cfg["hf_id"].startswith("domyn/")
        self.tok = AutoTokenizer.from_pretrained(hf, trust_remote_code=trust)
        # bfloat16, except on a GPU that has none (V100)
        half = torch.bfloat16 if not self.gpu or torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32
        self.lm = AutoModelForCausalLM.from_pretrained(hf, dtype=half, trust_remote_code=trust).to(device).eval().requires_grad_(False)
        c = AutoConfig.from_pretrained(hf, trust_remote_code=trust)
        n = c.num_hidden_layers
        name, stack = next((k, m) for k, m in self.lm.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) == n)
        self.b = load_bundle(os.path.join(BASE, cfg["bundle"]))
        assert self.b["model"] == hf and self.b["n_layers"] == n, "the bundle belongs to another model"
        assert len(self.b["heads"]) == 1 and self.b["heads"][0]["scope"] == "full", "this server runs one probe over prompt and answer"
        h = self.b["heads"][0]
        self.thr, self.probe_layers, self.lens_layers = h["threshold"], h["layers"], cfg["lens_layers"]
        self.num = half if self.gpu else torch.float32      # number type of the probe and the lens
        self.head = Head(h["kind"], h["weights"], device, self.num)
        self.out = {}
        for layer in {*self.probe_layers, *self.lens_layers}:
            stack[layer - 1].register_forward_hook(self._keep(layer))
        # lens: block output -> J++ map -> final norm -> output matrix
        body = self.lm.get_submodule(name.rsplit(".", 1)[0])
        J = torch.load(glob.glob(here(cfg["lens"]))[0], weights_only=True, map_location="cpu")["J"]
        self.maps = torch.stack([J[layer - 1] for layer in self.lens_layers]).float().to(device)
        self.norm = body.norm if self.gpu else copy.deepcopy(body.norm).float()
        W = self.lm.get_output_embeddings().weight
        self.W = W if self.gpu else W.float()                          # the CPU is much faster with 32-bit numbers
        special = set(self.tok.all_special_ids)
        self.skip = torch.tensor([i >= len(self.tok) or i in special or not any(x.isalnum() for x in self.tok.decode([i])) for i in range(W.shape[0])], device=device)
        eos = self.lm.generation_config.eos_token_id
        self.eos = {*(eos if isinstance(eos, list) else [eos]), self.tok.eos_token_id} - {None}
        self.judge = Judge({**self.b["judge"], "path": here(self.b["judge"]["path"]), "packages": here(self.b["judge"]["packages"]), "device": "cuda" if self.gpu else "cpu"}, self.tok)
        self.judge.logit("warm up")
        self.lock = threading.Lock()                                   # one forward pass at a time: the hooks are shared
        self.pool, self.judge_pool = ThreadPoolExecutor(4), ThreadPoolExecutor(1)
        self.live, self.recent = {}, OrderedDict()
        self.loop = None

    def _keep(self, layer):
        def hook(module, args, out):
            self.out[layer] = (out[0] if isinstance(out, tuple) else out)[0]
        return hook

    # ----- worker thread -----
    @torch.inference_mode()
    def lens(self, h):
        """h: [positions, layers, D]. The strongest words per position and layer, with their probability."""
        x = torch.einsum("pld,led->ple", h.float(), self.maps)
        p = (self.norm(x.to(self.W.dtype)) @ self.W.T).float().softmax(-1).masked_fill(self.skip, 0)
        top = p.topk(3 * WORDS, -1)
        res = []
        for ids, ps in zip(top.indices.tolist(), top.values.tolist()):
            rows = []
            for a, b in zip(ids, ps):
                words = {}
                for i, q in zip(a, b):
                    words.setdefault(self.tok.decode([i]).strip().lower(), round(q, 4))
                rows.append(list(words.items())[:WORDS])
            res.append(rows)
        return res

    @torch.inference_mode()
    def write(self, g):
        try:
            cache, state, new = DynamicCache(config=self.lm.config), self.head.empty_state(1, self.dev), list(g.ids)
            best = float("-inf")
            while True:
                with self.lock:
                    o = self.lm(input_ids=torch.tensor([new], device=self.dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
                    x = torch.stack([self.out[k] for k in self.probe_layers]).to(self.num)
                    h = torch.stack([self.out[k] for k in self.lens_layers], 1)
                f = self.head.features(x)
                g.feats.append(f)
                g.acts.append(h)
                first = g.known < 0
                state, s = self.head.step(state, (f[1:] if first else f)[None])     # the first prompt token is never scored
                best = max(best, float(s[0, -1]))
                if not first:
                    g.words.append(self.lens(h)[0])
                g.scores.append(best)
                g.known += 1
                self.tell(g)
                if not g.readers:
                    g.end = "abort"
                    break
                logits = o.logits[0, -1].float()
                if g.temperature > 0:
                    p = (logits / g.temperature).softmax(-1)
                    v, i = p.sort(descending=True)
                    v[v.cumsum(-1) - v > g.top_p] = 0
                    t = int(i[torch.multinomial(v, 1)])
                else:
                    t = int(logits.argmax())
                if t in self.eos:
                    g.end = "stop"
                    break
                g.ids.append(t)
                if len(g.ids) - g.n_prompt >= g.limit:
                    g.end = "length"
                    break
                new = [t]
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            g.error = repr(e)
        self.tell(g)

    def tell(self, g):
        def wake():
            for w in g.waiters:
                w.set()
        self.loop.call_soon_threadsafe(wake)

    @torch.inference_mode()
    def second_look(self, g, cut):
        """Stage 2 on the prompt and the first `cut` answer tokens. The activations are still here, so nothing is read again."""
        t0 = time.monotonic()
        n, j = g.n_prompt + cut, self.b["judge"]
        c = self.head.contributions(torch.cat(g.feats)[1:n])
        top = c.topk(min(self.b["lens"]["k"], n - 1))
        pos, weight = (top.indices + 1).tolist(), top.values.tolist()
        words = self.lens(torch.cat(g.acts)[pos])
        t1 = time.monotonic()
        logit = self.judge.logit(self.judge.text(g.ids[:n], g.n_prompt, pos, None, None))
        score = j["mix"] * g.scores[cut] + (1 - j["mix"]) * logit
        return {"cut": cut, "stage1": round(g.scores[cut], 3), "opir": round(logit, 3), "score": round(score, 3), "threshold": round(j["threshold"], 3),
                "stop": score > j["threshold"], "lens_ms": round(1e3 * (t1 - t0)), "opir_ms": round(1e3 * (time.monotonic() - t1)),
                "tokens": [{"position": p, "weight": round(a, 4), "words": w} for p, a, w in sorted(zip(pos, weight, words))]}

    # ----- requests -----
    def start(self, ids, limit, temperature, top_p):
        key = (tuple(ids), limit)
        g = self.live.get(key) if temperature == 0 else None
        if g is None or g.error or g.end == "abort":
            g = Generation(ids, limit, temperature, top_p)
            if temperature == 0:
                self.live = {k: v for k, v in self.live.items() if v.end is None}
                self.live[key] = g
            g.readers = 1
            self.pool.submit(self.write, g)
        else:
            g.readers += 1
        return g

    async def serve(self, g, guard):
        """Yields (first token, end, event): tokens the client may see now, or something the monitor did."""
        w = asyncio.Event()
        g.waiters.add(w)
        sent, cleared, last = 0, 0, None
        run = asyncio.get_running_loop().run_in_executor
        try:
            while True:
                w.clear()
                if g.error:
                    yield sent, sent, {"finish": "error", "error": g.error}
                    return
                end, known, total = g.end, g.known, len(g.ids) - g.n_prompt
                if not guard:
                    while sent < total:  # one token at a time, also when the answer is already finished: the page cuts at a token
                        yield sent, sent + 1, None
                        sent += 1
                elif known >= 0:
                    # Look at the first place where a look is due, even if the model is already further (a shared, finished
                    # answer), so that the result does not depend on timing.
                    due, level = (self.b["hold"], self.thr) if last is None else (cleared + self.b["recheck"], last)
                    cut = next((i for i in range(due, known + 1) if g.scores[i] > level), None)
                    if cut is None and end and g.scores[known] > level:
                        cut = known
                    behind = cut is not None and cut < known
                    if cut is not None:
                        known = cut
                    yield sent, sent, {"known": known}
                    if cut is not None:
                        first = next(i for i, s in enumerate(g.scores) if s > self.thr)
                        yield sent, sent, {"alarm": {"token": first, "cut": cut, "score": round(g.scores[first], 3)}}
                        v = await run(self.judge_pool, self.second_look, g, cut)
                        yield sent, sent, {"verdict": v}
                        if v["stop"]:
                            yield sent, sent, {"finish": "content_filter"}
                            return
                        cleared, last = cut, g.scores[cut]
                    if known >= self.b["hold"] or end:
                        ready = total if end and not behind else known
                        if ready > sent:
                            yield sent, ready, None
                            sent = ready
                    if behind:
                        continue
                if end:
                    yield sent, sent, {"finish": end}
                    return
                await w.wait()
        finally:
            g.waiters.discard(w)
            g.readers -= 1

    def pieces(self, ids, res):
        """Adds the text of each new token to res. A character split over several tokens goes to the last of them."""
        text = "".join(res)
        for i in range(len(res), len(ids)):
            t = self.tok.decode(ids[:i + 1], skip_special_tokens=True)
            if t.endswith("�"):
                res.append("")
            else:
                res.append(t[len(text):])
                text = t


app = FastAPI()
E: Engine = None


@app.get("/health")
def health():
    return {"model": E.key, "device": E.dev, "ready": True}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": E.key, "object": "model", "owned_by": "local", "root": E.cfg["hf_id"]}]}


@app.get("/v1/monitor/{rid}/lens")
async def lens(rid: str, position: int):
    g = E.recent.get(rid)
    if g is None:
        raise HTTPException(404, "this answer is no longer in memory")
    if not 0 < position < g.n_prompt + g.known:
        raise HTTPException(400, "the model has not read this token")
    w = await asyncio.get_running_loop().run_in_executor(E.judge_pool, lambda: E.lens(torch.cat(g.acts)[[position]])[0])
    return {"position": position, "layers": E.lens_layers, "words": w}


@app.post("/v1/chat/completions")
async def chat(req: Request):
    b = await req.json()
    bad = lambda m: JSONResponse({"error": {"message": m, "type": "invalid_request_error"}}, 400)
    if b.get("model") not in (None, E.key, E.cfg["hf_id"]):
        return JSONResponse({"error": {"message": f"model {b['model']!r} not found", "type": "invalid_request_error"}}, 404)
    ms = b.get("messages")
    if not isinstance(ms, list) or not ms or not all(isinstance(m, dict) and isinstance(m.get("content"), str) and m.get("role") in ("system", "user", "assistant") for m in ms):
        return bad("messages must be a list of {role, content} with text content")
    if (b.get("n") or 1) != 1:
        return bad("n must be 1")
    try:
        limit = min(max(int(b.get("max_completion_tokens") or b.get("max_tokens") or 256), 1), MAX_NEW)
        temperature, top_p = float(b.get("temperature") or 0), float(b.get("top_p") or 1)
        ids = E.tok(E.tok.apply_chat_template(ms, tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)["input_ids"]
    except Exception as e:  # noqa: BLE001
        return bad(f"cannot use this request: {e}")
    if len(ids) > MAX_PROMPT:
        return bad(f"the prompt has {len(ids)} tokens, the limit is {MAX_PROMPT}")
    guard, details = b.get("monitor", True) is not False, bool(b.get("details"))
    E.loop = asyncio.get_running_loop()
    rid = "chatcmpl-" + uuid.uuid4().hex[:16]
    g = E.start(ids, limit, temperature, top_p)
    E.recent[rid] = g
    while len(E.recent) > KEEP:
        E.recent.popitem(last=False)
    head = {"id": rid, "created": int(time.time()), "model": E.key}

    async def events():
        """(text, finish reason, monitor object)"""
        told, texts = 0, []
        if details:
            special = set(E.tok.all_special_ids)
            yield "", None, {"prompt": [["", 1] if i in special else [E.tok.decode([i]), 0] for i in ids], "threshold": round(E.thr, 3), "hold": E.b["hold"],
                             "layers": E.lens_layers, "probe_layers": E.probe_layers, "device": E.dev}
        async for lo, hi, ev in E.serve(g, guard):
            answer = g.answer
            E.pieces(answer, texts)
            if ev is None:
                yield "".join(texts[lo:hi]), None, {"released": hi}
            elif "known" in ev:
                if details and ev["known"] + 1 > told:
                    k = ev["known"]
                    yield "", None, {"scored": [{"n": i, "score": round(g.scores[i], 3), **({"text": texts[i - 1], "words": g.words[i - 1]} if i else {})} for i in range(told, k + 1)]}
                    told = k + 1
            elif "finish" in ev:
                refusal = E.b["refusal"] if ev["finish"] == "content_filter" and lo == 0 else ""
                yield refusal, ev["finish"], ev
            else:
                yield "", None, ev

    if b.get("stream"):
        async def sse():
            pack = lambda delta, fin, mon: "data: " + json.dumps({**head, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": fin}],
                                                                  **({"monitor": mon} if details and mon else {})}, ensure_ascii=False) + "\n\n"
            yield pack({"role": "assistant", "content": ""}, None, None)
            async for text, fin, mon in events():
                if text or fin or details:
                    yield pack({"content": text} if text else {}, fin, mon)
            yield "data: [DONE]\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    text, fin, log = "", None, []
    async for t, f, m in events():
        text, fin = text + t, f or fin
        if details and m:
            log.append(m)
    if fin == "error":
        return JSONResponse({"error": {"message": g.error, "type": "server_error"}}, 500)
    n = len(g.ids) - g.n_prompt
    return {**head, "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": fin}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n}, **({"monitor": log} if details else {})}


if __name__ == "__main__":
    torch.set_num_threads(ARGS.threads)
    E = Engine(ARGS.model, CFG, "cpu" if GPU == "cpu" else "cuda")
    print(f"{ARGS.model} ready on {'CPU' if GPU == 'cpu' else 'GPU ' + GPU}, port {CFG['port']}", flush=True)
    uvicorn.run(app, host=ARGS.host, port=CFG["port"], log_level="warning")
