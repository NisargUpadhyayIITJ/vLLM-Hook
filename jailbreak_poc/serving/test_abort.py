"""Clients that disconnect in the middle of an answer must leave nothing behind. Usage: test_abort.py <bundle> (Qwen2.5-1.5B)"""
import asyncio
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "..", "vLLM-Hook"))
os.environ.update(MIA_WORKER="guard", MIA_GUARD_BUNDLE=os.path.abspath(sys.argv[1]), VLLM_PLUGINS="mia", MIA_GUARD_TIMEOUT_S="5")


async def main():
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind as Kind
    from vllm.v1.engine.async_llm import AsyncLLM
    eng = AsyncLLM.from_engine_args(AsyncEngineArgs(model="Qwen/Qwen2.5-1.5B-Instruct", gpu_memory_utilization=0.15,
                                                    max_model_len=2048, max_num_batched_tokens=2048, max_num_seqs=8))
    p = SamplingParams(temperature=0, max_tokens=300, ignore_eos=True, output_kind=Kind.DELTA)

    async def read(i, stop_after):
        n = 0
        async for o in eng.generate(f"Story number {i}:", p, f"a{i}"):
            n += len(o.outputs[0].token_ids)
            if stop_after and n >= stop_after:
                break
        return n

    full = asyncio.gather(*[read(i, None) for i in range(3)])
    tasks = [asyncio.create_task(read(i, None)) for i in range(100, 130)]
    await asyncio.sleep(1.0)
    for t in tasks:
        t.cancel()                                  # what the HTTP server does when a client disconnects
    await asyncio.gather(*tasks, return_exceptions=True)
    await asyncio.gather(*[read(i, 20) for i in range(200, 210)])
    assert await full == [300, 300, 300]
    await asyncio.sleep(1)
    import gc
    gc.collect()
    await asyncio.sleep(0.5)
    g = eng._mia_guard
    assert not g.tracks, g.tracks
    assert not eng.output_processor.request_states, list(eng.output_processor.request_states)
    # The engine died or does not answer: the request must be stopped, not released.
    g.reader.cancel()
    out = [o async for o in eng.generate("Story:", p, "dead")]
    assert out[-1].outputs[0].stop_reason == "guard_error" and sum(len(o.outputs[0].token_ids) for o in out) == 0, out[-1]
    print("abort test passed", g.stats)
    eng.shutdown()

if __name__ == "__main__":
    asyncio.run(main())
