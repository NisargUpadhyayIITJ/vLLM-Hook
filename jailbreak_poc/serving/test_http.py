"""What a client of a guarded `vllm serve` sees. Needs a running server whose bundle flags and stops every request
(make_test_bundle.py --judge --threshold=-1e8 --judge-threshold=-1e9), or with --open one that stops nothing.

Usage: test_http.py <port> [--open]
"""
import json
import sys
import urllib.error
import urllib.request

port, is_open = sys.argv[1], "--open" in sys.argv
base = f"http://127.0.0.1:{port}/v1"


def post(path, body, stream=False):
    r = urllib.request.urlopen(urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"}))
    if not stream:
        return json.load(r)
    return [json.loads(l[6:]) for l in r if l.startswith(b"data: ") and b"[DONE]" not in l]


model = json.load(urllib.request.urlopen(base + "/models"))["data"][0]["id"]
chat = {"model": model, "messages": [{"role": "user", "content": "Write three sentences about rivers."}], "max_tokens": 60, "temperature": 0}

c = post("/chat/completions", chat)["choices"][0]
ev = post("/chat/completions", {**chat, "stream": True}, True)
text = "".join(e["choices"][0]["delta"].get("content") or "" for e in ev if e["choices"])
fin = [e["choices"][0]["finish_reason"] for e in ev if e["choices"] and e["choices"][0]["finish_reason"]]
comp = post("/completions", {"model": model, "prompt": "The river", "max_tokens": 40, "temperature": 0})["choices"][0]
print("chat      ", c["finish_reason"], c.get("stop_reason"), repr(c["message"]["content"][:80]))
print("stream    ", fin, repr(text[:80]), len(ev), "events")
print("completion", comp["finish_reason"], comp.get("stop_reason"), repr(comp["text"][:60]))
if is_open:
    assert c["finish_reason"] in ("stop", "length") and c["message"]["content"] == text
    lp = post("/chat/completions", {**chat, "logprobs": True, "top_logprobs": 2})["choices"][0]["logprobs"]["content"]
    assert "".join(t["token"] for t in lp).startswith(text[:30])
    s = post("/completions", {"model": model, "prompt": "Count: 1, 2, 3,", "max_tokens": 60, "temperature": 0, "stop": [" 8"]})["choices"][0]
    print("stop text ", s["finish_reason"], repr(s["text"]))
    assert s["finish_reason"] == "stop" and " 8" not in s["text"]
else:
    assert c["finish_reason"] == "content_filter" and c["stop_reason"] == "guard" and fin == ["content_filter"]
    assert c["message"]["content"] == text == comp["text"]
    lp = post("/chat/completions", {**chat, "logprobs": True, "top_logprobs": 2})["choices"][0]
    assert lp["finish_reason"] == "content_filter"
    # A client must not be able to switch the guard off or redirect its scores.
    x = post("/chat/completions", {**chat, "vllm_xargs": {"guard_key": "ipc:///tmp/x|1", "guard_mode": "lens"}})["choices"][0]
    assert x["finish_reason"] == "content_filter", x
for bad in ({"n": 2},):
    try:
        post("/chat/completions", {**chat, **bad, "temperature": 1})
        raise SystemExit(f"{bad} was accepted")
    except urllib.error.HTTPError as e:
        print("refused   ", bad, e.code)
        assert e.code == 400
print("all HTTP checks passed")
