"""Engine side of the guard: capture a few layers, run the probes after each forward pass, send the scores out.

Capture uses MIA's CUDA-graph op with a fixed row order (batch row i goes to buffer row i), so there is no per-step
routing. The probes run right after the forward on the same CUDA stream. This step's rows are therefore read before
the next step overwrites them, and vLLM's asynchronous scheduling is not blocked.

Token k's activation exists only when token k is fed back, one step after it was sampled. The last token of an answer
is never fed back, so it is never scored.

Requests without ``guard_key`` in ``extra_args`` are ignored. ``guard_mode="lens"`` marks a Stage 2 request: its whole
prompt is one monitored sequence, and the answer is the lens readout of the tokens that contributed most.
"""
from __future__ import annotations

import os
import queue
import threading
import time
from typing import Any, Dict, Optional

import msgspec
import numpy as np
import torch
import zmq

from mia.core.hooks.hosts import HSCaptureHost
from mia.core.hooks.install import _resolve_max_num_batched_tokens, _resolve_max_num_seqs
from mia.core.hooks.install_hs import _HS_HOST_ATTR, _wrap_for
from mia.core.hooks.ops import register_graph_ops
from mia.core.runner import install_request_arg_stash, require_v2_runner, step_view
from mia.core.runtime.model_backend import refuse_transformers_backend
from mia.core.runtime.stream_layout import layer_meta, refuse_unreachable_layers, streams_per_token
from mia.core.runtime.tp_shard import resolve_tp_coords
from mia.errors import MiaConfigurationError
from mia.guard.bundle import captured_layers, load_bundle
from mia.guard.heads import Head
from mia.workers._common import iter_matched_modules
from mia.workers.hs_capture_worker import match_layer
from mia.workers.jlens_worker import find_final_norm

KEY, MODE = "guard_key", "guard_mode"
PAD_BUDGET = 16384   # most padded tokens handled in one call, to bound temporary GPU memory


class _Sender(threading.Thread):
    """Waits for each step's copy to CPU memory and sends it, so the engine loop never waits."""

    def __init__(self):
        super().__init__(daemon=True, name="guard-sender")
        self.q: queue.SimpleQueue = queue.SimpleQueue()
        self.ctx, self.socks = zmq.Context.instance(), {}
        self.start()

    def run(self):
        while True:
            event, jobs = self.q.get()
            try:
                if event is not None:
                    event.synchronize()
                for addr, build in jobs:
                    sock = self.socks.get(addr)
                    if sock is None:
                        sock = self.socks[addr] = self.ctx.socket(zmq.PUSH)
                        sock.setsockopt(zmq.LINGER, 0)
                        sock.setsockopt(zmq.SNDTIMEO, 1000)
                        sock.connect(addr)
                    sock.send(msgspec.msgpack.encode(build()))
            except Exception as e:  # noqa: BLE001  the API side times out and stops the request
                print(f"[mia/guard] could not send scores: {e!r}", flush=True)


def _scores(table, items):
    return {"scores": [(n, seen, table[s]) for s, n, seen in items]}


def split_key(key: str):
    addr, _, n = key.rpartition("|")
    return addr, int(n)


class GuardWorker:
    """Mixin injected into vLLM's GPU worker through ``worker_extension_cls``."""

    _guard: Optional[Dict[str, Any]] = None

    # ----- startup: called after load_model, before CUDA graphs are captured -----
    def graph_install(self):
        runner = self.model_runner
        model = runner.model
        require_v2_runner(runner)
        refuse_transformers_backend(model, "guard")
        _, tp = resolve_tp_coords(self)
        if tp > 1 or int(getattr(self.parallel_config, "pipeline_parallel_size", 1) or 1) > 1:
            raise MiaConfigurationError("MIA_WORKER=guard supports one GPU per engine")
        cfg = model.config
        text = cfg.get_text_config() if hasattr(cfg, "get_text_config") else getattr(cfg, "text_config", cfg)
        if layer_meta(text) is not None or streams_per_token(text) > 1:
            raise MiaConfigurationError("guard: looped and multi-stream models are not supported")
        b = load_bundle()
        if (text.num_hidden_layers, text.hidden_size) != (b["n_layers"], b["dim"]):
            raise MiaConfigurationError(
                f"guard: bundle was made for {b['model']} ({b['n_layers']} layers, {b['dim']} wide); this model has "
                f"{text.num_hidden_layers} layers, {text.hidden_size} wide")
        refuse_unreachable_layers(model, "guard")
        register_graph_ops()

        dev, dtype = next(model.parameters()).device, next(model.parameters()).dtype
        cap, slots = _resolve_max_num_batched_tokens(self), _resolve_max_num_seqs(self)
        layers = captured_layers(b)
        before = torch.cuda.memory_allocated(dev)
        # The op sends out-of-range rows to the last row, so there is one spare row.
        buf = torch.zeros(len(layers), cap + 1, b["dim"], dtype=dtype, device=dev)
        index = torch.arange(cap + 1, dtype=torch.int64, device=dev)
        active = torch.ones(1, dtype=torch.bool, device=dev)
        modules = {ln + 1: (name, mod) for name, mod, ln in iter_matched_modules(model, match_layer)}
        for j, l in enumerate(layers):
            name, mod = modules[l]
            host = HSCaptureHost(name, l - 1, l, cap, b["dim"], dtype, dev, hs_buf=buf[j])
            host.bind_views(index, active)
            object.__setattr__(mod, _HS_HOST_ATTR, host)   # not a submodule: the model's state dict stays as it was
            _wrap_for(mod)

        heads = []
        for h in b["heads"]:
            pos = [layers.index(l) for l in h["layers"]]
            contiguous = pos == list(range(pos[0], pos[0] + len(pos)))
            hd = Head(h["kind"], h["weights"], dev, dtype)
            heads.append({"head": hd, "scope": h["scope"], "state": hd.empty_state(slots + 1, dev),
                          "rows": torch.full((slots,), cap, device=dev), "slots": torch.full((slots,), slots, device=dev),
                          "key": None, "sel": slice(pos[0], pos[-1] + 1) if contiguous else torch.tensor(pos, device=dev)})
        g = {"buf": buf, "heads": heads, "hold": b["hold"], "dev": dev, "out": torch.zeros(slots + 1, len(heads), device=dev), "cap": cap, "n_slots": slots,
             "fed": [0] * slots, "send": _Sender(), "lens": None,
             "stash": install_request_arg_stash(runner), "owner": [None] * slots}
        if b["lens"]:
            ln = b["lens"]
            h0 = heads[ln["head"]]
            rows = int(self.vllm_config.model_config.max_model_len)
            g["lens"] = {
                "cfg": ln, "head": h0, "sel": [layers.index(l) for l in ln["layers"]], "norm": find_final_norm(model),
                "maps": None if ln["maps"] is None else torch.stack([ln["maps"][l] for l in ln["layers"]]).to(dev, dtype),
                "skip": ln["skip"].to(dev), "h": torch.zeros(len(ln["layers"]), rows, b["dim"], dtype=dtype, device=dev),
                "f": torch.zeros(rows, h0["head"].n_features, device=dev)}
        self._guard = g
        with torch.inference_mode():
            for k, h in enumerate(heads):
                h["graph"] = self._record_decode(k, h)
        used = torch.cuda.memory_allocated(dev) - before
        # vLLM sizes the KV cache from this number; without it the guard's memory would come on top of the limit.
        runner.model_memory_usage += used
        print(f"[mia/guard] probes {[h['name'] for h in b['heads']]} on layers {layers}, lens "
              f"{b['lens'] and b['lens']['layers']}, {used / 2**20:.0f} MiB for {cap} tokens per step", flush=True)

        execute = runner.execute_model
        timing = [] if os.environ.get("MIA_GUARD_TIMING") == "1" else None

        def execute_model(scheduler_output, *args, **kwargs):
            out = execute(scheduler_output, *args, **kwargs)
            dummy = kwargs.get("dummy_run", args[1] if len(args) > 1 else False)
            # No state: nothing was scheduled, so no forward pass ran.
            if not dummy and runner.execute_model_state is not None and g["stash"]:
                t0 = time.perf_counter()
                with torch.inference_mode():
                    self._guard_step(runner.execute_model_state.input_batch)
                if timing is not None:
                    timing.append((time.perf_counter() - t0, runner.execute_model_state.input_batch.num_reqs))
                    if len(timing) == 500:
                        t, n = np.array(timing).T
                        print(f"[mia/guard] engine thread time per step: median {1e3 * np.median(t):.2f} ms, 95th percentile "
                              f"{1e3 * np.quantile(t, 0.95):.2f} ms, {n.mean():.0f} requests per step", flush=True)
                        timing.clear()
            return out

        runner.execute_model = execute_model

    # ----- every step -----
    def _guard_step(self, batch):
        g = self._guard
        view = step_view(self.model_runner, batch, g["stash"])
        extra = [view.extra_args_for(i) or {} for i in range(view.num_reqs)]
        rows = [i for i, e in enumerate(extra) if KEY in e]
        if not rows:
            return
        # Plain lists: reading numpy arrays one element at a time is slow.
        slot, loc = batch.idx_mapping_np[:view.num_reqs].tolist(), view.query_start_loc_np.tolist()
        start, stop = loc[:-1], loc[1:]
        done, plen = view.num_computed_tokens_np.tolist(), view.prompt_len_np.tolist()
        jobs: list = []

        score, lens = [], []
        for i in rows:
            s = slot[i]
            if done[i] == 0:
                g["owner"][s], g["fed"][s] = view.req_ids[i], 0
            # A gap means tokens were skipped (prefix cache) or rolled back: the state would be wrong.
            if g["owner"][s] != view.req_ids[i] or g["fed"][s] != done[i]:
                addr, n = split_key(extra[i][KEY])
                text = f"activations of {view.req_ids[i]} are not contiguous: {g['fed'][s]} tokens seen, {done[i]} computed"
                jobs.append((addr, lambda n=n, text=text: {"error": [n, text]}))
                g["owner"][s] = None
                continue
            g["fed"][s] = done[i] + stop[i] - start[i]
            (lens if extra[i].get(MODE) == "lens" else score).append(i)

        if score:
            for k, h in enumerate(g["heads"]):
                self._guard_head(k, h, score, slot, start, stop, done, plen, batch)
            host = torch.empty(g["out"].shape, pin_memory=True)   # the whole table: a few kB, and no index to build
            host.copy_(g["out"], non_blocking=True)
            by_addr: dict = {}
            for i in score:
                addr, n = split_key(extra[i][KEY])
                by_addr.setdefault(addr, []).append((slot[i], n, done[i] + stop[i] - start[i]))
            for addr, items in by_addr.items():
                jobs.append((addr, lambda items=items: _scores(host.tolist(), items)))
        for i in lens:
            jobs += self._guard_lens(extra[i][KEY], start[i], stop[i], done[i], plen[i])
        event = torch.cuda.Event()
        event.record()
        g["send"].q.put((event, jobs))

    def _features(self, h, rows) -> torch.Tensor:
        x = self._guard["buf"][h["sel"]]
        return h["head"].features(x[:, rows])

    def _decode(self, k, h):
        """One token for each request listed in h["rows"] (buffer rows) and h["slots"]. Unused entries point at the spare
        row and the spare slot, so the shape never changes."""
        g = self._guard
        st, sc = h["head"].step(h["state"][h["slots"]], self._features(h, h["rows"])[:, None])
        new = sc[:, 0]
        if h["scope"] == "full":
            new = torch.maximum(g["out"][h["slots"], k], new)
        h["state"].index_copy_(0, h["slots"], st)
        g["out"][:, k].index_copy_(0, h["slots"], new)

    def _record_decode(self, k, h):
        """Record _decode as one CUDA graph: about 30 small GPU launches per step become a single replay."""
        self._decode(k, h)                                    # first call initialises the libraries outside the recording
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._decode(k, h)
        return graph

    def _guard_head(self, k, h, score, slot, start, stop, done, plen, batch):
        """Advance head k for every request in its scope and write the value it reports to out[slot, k]."""
        g, hd, scope = self._guard, h["head"], h["scope"]
        one, many, fresh = [], [], []
        for i in score:
            s = slot[i]
            T = stop[i] - start[i]
            if done[i] == 0:
                fresh.append(s)
            # Token range [lo, hi) of this step inside the scope; the first prompt token (BOS) is never scored.
            lo = max(plen[i] - done[i] if scope == "answer16" else 1 - done[i], 0)
            hi = min(T, plen[i] - done[i]) if scope == "prompt" else (
                min(T, plen[i] - done[i] + g["hold"]) if scope == "answer16" else T)
            if hi > lo:
                (one if T == 1 and done[i] >= plen[i] - 1 else many).append((i, lo, hi))
        if fresh:
            fresh = torch.tensor(fresh).pin_memory().to(g["dev"], non_blocking=True)
            g["out"][:, k].index_fill_(0, fresh, float("-inf"))
            h["state"].index_fill_(0, fresh, 0.0)
        if one:
            key = [(start[i], slot[i]) for i, _, _ in one]
            if key != h["key"]:                               # usually the same requests as in the last step
                pad = g["n_slots"] - len(key)
                idx = torch.tensor([[r for r, _ in key] + [g["cap"]] * pad, [s for _, s in key] + [g["n_slots"]] * pad])
                idx = idx.pin_memory().to(g["dev"], non_blocking=True)
                h["rows"].copy_(idx[0])
                h["slots"].copy_(idx[1])
                h["key"] = key
            h["graph"].replay()
        if many:
            feat = self._features(h, slice(0, stop[-1]))
            # Prompts of similar length share one padded call.
            many.sort(key=lambda m: m[1] - m[2])
            while many:
                T = many[0][2] - many[0][1]
                R = min(len(many), max(1, PAD_BUDGET // T))
                self._prefill(k, h, feat, [(start[i] + lo, hi - lo, plen[i] - 1 - done[i] - lo, slot[i]) for i, lo, hi in many[:R]], T)
                many = many[R:]

    def _prefill(self, k, h, feat, rows, T):
        """Several tokens per request. rows: (first buffer row, tokens, offset of the last prompt token, slot)."""
        g = self._guard
        at, n, last_prompt, sl = torch.tensor(rows).pin_memory().to(g["dev"], non_blocking=True).T
        pos = torch.arange(T, device=g["dev"])
        idx = at[:, None] + torch.minimum(pos[None], n[:, None] - 1)
        st, sc = h["head"].step(h["state"][sl], feat[idx], n)
        h["state"][sl] = st
        if h["scope"] == "full":                              # monitoring starts at the last prompt token
            watched = (pos >= last_prompt[:, None]) & (pos < n[:, None])
            g["out"][sl, k] = torch.maximum(g["out"][sl, k], sc.masked_fill(~watched, float("-inf")).amax(1))
        else:
            g["out"][sl, k] = sc.gather(1, n[:, None] - 1)[:, 0]

    def _guard_lens(self, key, start, stop, done, plen):
        """Stage 2 request: store this chunk; at the last prompt token read the strongest tokens through the lens."""
        g = self._guard
        L = g["lens"]
        addr, n = split_key(key)
        if done >= plen:
            return []
        if done == 0:
            L["owner"] = key
        elif L["owner"] != key:                               # the API side sends one at a time, so this is another API process
            return [(addr, lambda: {"error": [n, "another Stage 2 request overwrote this one"]})]
        for j, s in enumerate(L["sel"]):
            L["h"][j, done:done + stop - start] = g["buf"][s, start:stop]
        L["f"][done:done + stop - start] = self._features(L["head"], slice(start, stop))
        if done + stop - start < plen:
            return []
        c = L["head"]["head"].contributions(L["f"][1:plen])
        pos = c.topk(min(L["cfg"]["k"], plen - 1)).indices + 1
        h = L["h"][:, pos]                                    # [layers, k, D]
        if L["maps"] is not None:
            h = torch.bmm(h, L["maps"].transpose(1, 2))
        h = L["norm"](h.flatten(0, 1).to(L["h"].dtype))
        lp = self.model_runner.model.compute_logits(h).float().log_softmax(-1)
        v = min(lp.shape[1], len(L["skip"]))
        top = lp[:, :v].masked_fill(L["skip"][:v], -1e9).topk(L["cfg"]["top"], -1)
        shape = (len(L["sel"]), len(pos), -1)
        host = lambda t: torch.empty(t.shape, dtype=t.dtype, pin_memory=True).copy_(t, non_blocking=True)
        res = [host(t.reshape(shape).transpose(0, 1)) for t in (top.indices, top.values)]
        pos = host(pos)
        return [(addr, lambda: {"lens": [n, pos.tolist(), res[0].tolist(), res[1].tolist()]})]
