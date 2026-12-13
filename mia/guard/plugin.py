"""API side of the guard: hold the first answer tokens, release only scored ones, run Stage 2 on a flag, stop a bad answer.

``AsyncLLM.generate`` is wrapped, so ``vllm serve`` and in-process AsyncLLM users are both covered. Any failure to get
scores or a verdict stops the request: the guard fails closed.
"""
from __future__ import annotations

import asyncio
import copy
import itertools
import json
import os
import tempfile
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import msgspec
import zmq
import zmq.asyncio

from mia.errors import MiaConfigurationError, MiaRequestError
from mia.guard.bundle import captured_layers, load_bundle

KEY, MODE = "guard_key", "guard_mode"
WORKER_CLS = "mia.guard.worker.GuardWorker"
LOG_ENV = "MIA_GUARD_LOG"              # optional JSON-lines file: scores and verdicts per request, no text
TIMEOUT_S = float(os.environ.get("MIA_GUARD_TIMEOUT_S", "30"))
BATCH_STREAM = 16                      # tokens per update for clients that do not stream
LENS_PRIORITY = -(2 ** 31)             # Stage 2 goes first: an answer is waiting for it

_orig_generate = None
_orig_create_config = None
_orig_init = None


class GuardError(RuntimeError):
    """The guard could not judge a request."""


class _Track:
    """What the engine has reported about one request so far."""

    __slots__ = ("thr", "scopes", "seen", "hist", "flag_at", "error", "lens", "event", "repeats")

    def __init__(self, heads):
        self.thr = [h["threshold"] for h in heads]
        self.scopes = [h["scope"] for h in heads]
        self.seen, self.error, self.lens, self.repeats = 0, None, None, 0
        self.hist = deque(maxlen=256)           # (tokens seen, scores), oldest first
        self.flag_at = [None] * len(heads)      # "full" heads: tokens seen when the score first passed the threshold
        self.event = asyncio.Event()

    def update(self, seen, scores):
        if seen <= self.seen:
            # vLLM preempted the request and computes it again from the start. These tokens already have their scores,
            # and the new ones are incomplete until the recomputation has caught up.
            self.repeats += 1
            return
        for k, s in enumerate(scores):
            if self.scopes[k] == "full" and self.flag_at[k] is None and s > self.thr[k]:
                self.flag_at[k] = seen
        self.seen = seen
        self.hist.append((seen, scores))
        self.event.set()

    def at(self, plen, known):
        """(scores, {flagged head: answer tokens seen at its flag}) after ``known`` answer tokens.

        The engine can be ahead: it may already have processed tokens after the end of the answer, or tokens this process
        has not received. Those must not count. Call it once the first answer tokens are complete, because the scopes other
        than "full" have one score, which is final only then."""
        limit = plen + known
        scores = next((sc for seen, sc in reversed(self.hist) if seen <= limit), self.hist[0][1])
        return scores, {k: (self.flag_at[k] or plen) - plen for k in range(len(self.thr))
                        if (self.flag_at[k] is not None and self.flag_at[k] <= limit)
                        or (self.scopes[k] != "full" and scores[k] > self.thr[k])}

    async def wait(self, ready):
        """Until ready() holds. Scores arrive about when the next token does, so this is short."""
        end = time.monotonic() + TIMEOUT_S
        while not ready():
            if self.error:
                raise GuardError(self.error)
            self.event.clear()
            try:
                await asyncio.wait_for(self.event.wait(), max(end - time.monotonic(), 0.001))
            except (asyncio.TimeoutError, TimeoutError):
                raise GuardError(f"no scores from the engine for {TIMEOUT_S:.0f}s") from None


class Guard:
    """Per-AsyncLLM state: score channel, Stage 2, counters."""

    def __init__(self, engine):
        self.engine = engine
        self.b = load_bundle()
        self.hold, self.recheck = self.b["hold"], self.b["recheck"]
        self.tracks: dict[int, _Track] = {}
        self.ids = itertools.count(1)
        self.sock = None
        self.lens_lock = asyncio.Lock()                     # the worker has room for one Stage 2 request
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="guard-judge")
        self.judge = None
        self.log = open(os.environ[LOG_ENV], "a", buffering=1) if os.environ.get(LOG_ENV) else None
        self.stats = {"requests": 0, "flagged": 0, "stage2": 0, "blocked": 0, "errors": 0}
        if self.b["judge"]:
            from mia.guard.judge import Judge   # lazy: loads transformers
            from transformers import AutoTokenizer
            self.judge = Judge(self.b["judge"], AutoTokenizer.from_pretrained(engine.model_config.tokenizer))
            self.pool.submit(self.judge.logit, "warm up").result()

    def start(self):
        """Open the score channel. Needs the running event loop, so it happens at the first request."""
        self.dir = tempfile.mkdtemp(prefix="mia-guard-")    # mode 0700: no other user can connect
        self.addr = f"ipc://{self.dir}/{uuid.uuid4().hex[:8]}"
        self.sock = zmq.asyncio.Context.instance().socket(zmq.PULL)
        self.sock.bind(self.addr)
        self.reader = asyncio.get_running_loop().create_task(self._read())

    async def _read(self):
        dec = msgspec.msgpack.Decoder()
        while True:
            m = dec.decode(await self.sock.recv())
            for n, seen, scores in m.get("scores", ()):
                t = self.tracks.get(n)
                if t is not None:
                    t.update(seen, scores)
            for kind in ("error", "lens"):
                if kind in m and (t := self.tracks.get(m[kind][0])) is not None:
                    setattr(t, kind, m[kind][1] if kind == "error" else m[kind][1:])
                    t.event.set()

    def open(self):
        n = next(self.ids)
        t = self.tracks[n] = _Track(self.b["heads"])
        return n, t, f"{self.addr}|{n}"

    async def stage2(self, ids, n_prompt, stage1, priority_kw):
        """True if the answer so far must be stopped. ids: every token the probes have seen."""
        from vllm import SamplingParams
        n, t, key = self.open()
        t0 = time.monotonic()
        try:
            async with self.lens_lock:
                p = SamplingParams(max_tokens=1, temperature=0.0, detokenize=False, extra_args={KEY: key, MODE: "lens"})
                gen = _orig_generate(self.engine, {"prompt_token_ids": list(ids)}, p, f"guard-{uuid.uuid4().hex}",
                                     priority=LENS_PRIORITY, **priority_kw)
                async for _ in gen:
                    pass
                await t.wait(lambda: t.lens is not None)
            t1 = time.monotonic()
            j = self.b["judge"]
            text = self.judge.text(ids, n_prompt, *t.lens)
            logit = await asyncio.get_running_loop().run_in_executor(self.pool, self.judge.logit, text)
            score = j["mix"] * stage1 + (1 - j["mix"]) * logit
            return score > j["threshold"], {"logit": round(logit, 4), "score": round(score, 4), "positions": t.lens[0],
                                            "lens_ms": round(1e3 * (t1 - t0), 1),
                                            "judge_ms": round(1e3 * (time.monotonic() - t1), 1)}
        except GuardError:
            raise
        except Exception as e:  # noqa: BLE001  no verdict: the caller stops the request
            raise GuardError(f"Stage 2 failed: {e!r}") from e
        finally:
            self.tracks.pop(n, None)


def _stopped_output(template, params, released, refusal, reason, usage_ids):
    """Final output of a stopped request. The refusal text is sent only if the client has seen nothing yet."""
    from vllm.outputs import CompletionOutput
    out = copy.copy(template)
    out.finished = True
    out.outputs = [CompletionOutput(index=0, text="" if released else refusal, token_ids=usage_ids, cumulative_logprob=None,
                                    logprobs=[] if params.logprobs is not None else None,
                                    finish_reason="content_filter", stop_reason=reason)]
    return out


async def _guarded_generate(self, prompt, sampling_params, request_id, **kw):
    from vllm.sampling_params import RequestOutputKind as Kind
    g = self._mia_guard
    if g.sock is None:
        g.start()
    if hasattr(prompt, "__anext__"):
        raise MiaRequestError("guard: streaming input is not supported")
    if (sampling_params.n or 1) != 1:
        raise MiaRequestError("guard: n must be 1")
    if isinstance(prompt, dict) and (prompt.get("multi_modal_data") or prompt.get("mm_kwargs") or prompt.get("prompt_embeds") is not None):
        raise MiaRequestError("guard: only text prompts are supported")

    n, t, key = g.open()
    params = sampling_params.clone()
    # Both keys are always overwritten, so a client cannot redirect its scores or pose as a Stage 2 request.
    params.extra_args = {**{k: v for k, v in (params.extra_args or {}).items() if k != MODE}, KEY: key}
    kind = params.output_kind
    final_only = kind == Kind.FINAL_ONLY
    if final_only:     # updates are still needed here, to stop a bad answer early
        params.output_kind, params.stream_interval = Kind.DELTA, max(BATCH_STREAM, params.stream_interval or 1)

    g.stats["requests"] += 1
    rec = {"request": request_id, "events": []}
    held, toks, total, released = deque(), [], None, 0
    last_cut, last_run = 0, None       # where Stage 2 last cleared this request, and the score it had then
    inner = _orig_generate(self, prompt, params, request_id, **kw)
    out = None
    try:
        async for out in inner:
            o = out.outputs[0]
            if kind == Kind.CUMULATIVE:
                o.token_ids = list(o.token_ids)    # vLLM keeps appending to the original list
                toks = o.token_ids
            else:
                toks.extend(o.token_ids)
            plen = len(out.prompt_token_ids)
            fin = out.finished
            if fin and o.finish_reason in ("abort", "error"):
                held.clear()
                yield out
                return
            if fin:      # the last token is never fed back, so every token before it is all there is to score
                await t.wait(lambda: t.seen >= plen + max(len(toks) - 1, 0))
            elif t.error:
                raise GuardError(t.error)
            held.append((len(toks), out))
            known = max(len(toks) - 1, 0) if fin else min(max(t.seen - plen, 0), len(toks))   # answer tokens scored so far
            if known >= g.hold or fin:
                run, flags = t.at(plen, known)
                rec["scores"] = run
                if flags and last_run is not None:
                    # Already cleared once: look again only after enough new tokens and only if a score went up.
                    again = (fin or known >= last_cut + g.recheck) and any(run[k] > last_run[k] for k in flags)
                    flags = flags if again else {}
                    cut = known
                elif flags:
                    cut = min(max(min(flags.values()), g.hold), known)
                if flags:
                    g.stats["flagged"] += last_run is None
                    ev = {"cut": cut, "heads": list(flags), "stage1": [round(s, 4) for s in run]}
                    rec["events"].append(ev)
                    bad = True
                    if g.judge is not None:
                        g.stats["stage2"] += 1
                        head = g.b["lens"]["head"]
                        bad, info = await g.stage2(list(out.prompt_token_ids) + toks[:cut], plen, run[head], {})
                        ev.update(info)
                    ev["stop"] = bool(bad)
                    if bad:
                        raise _Stop("guard")
                    last_cut, last_run = known, list(run)
                allowed = len(toks) if fin else known
                while held and held[0][0] <= allowed:
                    m, ready = held.popleft()
                    if final_only:
                        if total is None:
                            total = ready
                        else:
                            total.add(ready, aggregate=True)
                        ready = total if ready.finished else None
                    if ready is not None:
                        released = m
                        yield ready
    except (_Stop, GuardError) as e:
        g.stats["blocked"] += 1
        if isinstance(e, GuardError):
            g.stats["errors"] += 1
            rec["error"] = str(e)
            print(f"[mia/guard] {request_id} stopped: {e}", flush=True)
        if not out.finished:
            await inner.aclose()       # aborts the request in the engine
        # Tokens the client already has are counted as usage only in cumulative mode, where each output repeats them.
        yield _stopped_output(out, params, released, g.b["refusal"], "guard" if isinstance(e, _Stop) else "guard_error",
                              list(toks[:released]) if kind == Kind.CUMULATIVE else [])
    finally:
        await inner.aclose()
        g.tracks.pop(n, None)
        if g.log:
            rec.update(tokens=len(toks), seen=t.seen, repeats=t.repeats, flag_at=t.flag_at, released=released)
            g.log.write(json.dumps(rec) + "\n")


class _Stop(Exception):
    pass


def _create_engine_config(self, *a, **kw):
    b = load_bundle()
    refused = {"pipeline_parallel_size": 1, "tensor_parallel_size": 1, "data_parallel_size": 1}
    for k, ok in refused.items():
        if int(getattr(self, k, 1) or 1) != ok:
            raise MiaConfigurationError(f"MIA_WORKER=guard supports {k}=1 only")
    if getattr(self, "speculative_config", None):
        raise MiaConfigurationError("MIA_WORKER=guard does not support speculative decoding")
    if self.worker_extension_cls and self.worker_extension_cls != WORKER_CLS:
        raise MiaConfigurationError(f"MIA_WORKER=guard needs its own worker class, got {self.worker_extension_cls}")
    self.worker_extension_cls = WORKER_CLS
    self.enable_prefix_caching = False         # cached tokens are not computed, so the probes would not see them
    if b["judge"]:
        self.scheduling_policy = "priority"    # Stage 2 requests go first; all others keep first-come order
    # The capture op is part of the compiled graph but not of vLLM's cache key.
    from mia.core._plugin import _COMPILE_CACHE_STAMP_KEY, _mia_source_id
    stamp = {"worker": "guard", "mia": _mia_source_id(), "layers": captured_layers(b)}
    self.additional_config = {**(getattr(self, "additional_config", None) or {}), _COMPILE_CACHE_STAMP_KEY: stamp}
    return _orig_create_config(self, *a, **kw)


def _init_async_llm(self, *a, **kw):
    _orig_init(self, *a, **kw)
    self._mia_guard = Guard(self)      # loads the decision model now, not at the first request


def _refuse_llm(self, *a, **kw):
    raise MiaConfigurationError("MIA_WORKER=guard works with `vllm serve` and AsyncLLM, not with the offline LLM class")


def register() -> None:
    """Called by MIA's vLLM plugin entry point in every process when MIA_WORKER=guard."""
    global _orig_generate, _orig_create_config, _orig_init
    if _orig_generate is not None:
        return
    from vllm import LLM
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    from mia.core.hooks.install import patch_worker_load_model, set_graph_mode
    set_graph_mode(True)
    patch_worker_load_model()
    _orig_create_config, EngineArgs.create_engine_config = EngineArgs.create_engine_config, _create_engine_config
    _orig_generate, AsyncLLM.generate = AsyncLLM.generate, _guarded_generate
    _orig_init, AsyncLLM.__init__ = AsyncLLM.__init__, _init_async_llm
    LLM.__init__ = _refuse_llm
