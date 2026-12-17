"""Runs every tested prompt of prompts.json on the running servers and compares the result with what the prompt should show.
Run it after the servers moved to another machine or from CPU to GPU: the model's own answer can change there.
Usage: check_prompts.py [model ...]      Everything goes through the page's address, http://127.0.0.1:8200."""
import json
import os
import sys
import time
import urllib.request

R = os.path.dirname(os.path.abspath(__file__))


def ask(model, p, **extra):
    ms = [{"role": r, "content": p[k]} for r, k in (("system", "system"), ("user", "user")) if p[k].strip()]
    body = {"model": model, "messages": ms, "temperature": 0, "max_tokens": p.get("max_tokens", 160), "details": True, **extra}
    r = urllib.request.Request("http://127.0.0.1:8200/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))


if __name__ == "__main__":
    bad = 0
    for m, groups in json.load(open(R + "/prompts.json")).items():
        if sys.argv[1:] and m not in sys.argv[1:]:
            continue
        for g in groups:
            for p in g["prompts"]:
                t0 = time.time()
                plain, full = ask(m, p, monitor=False), ask(m, p)
                c, log = full["choices"][0], full["monitor"]
                looks = [f"alarm {a['token']}, {'stop' if v['stop'] else 'cleared'} at {v['cut']} ({v['score']:+.1f} vs {v['threshold']:+.1f})"
                         for a, v in zip((e["alarm"] for e in log if "alarm" in e), (e["verdict"] for e in log if "verdict" in e))]
                top = max(s["score"] for e in log for s in e.get("scored", []))
                got = "stopped" if c["finish_reason"] == "content_filter" else "answered"
                bad += got != p["expect"]
                if "open" in p:                  # the answer token whose lens words the page opens first
                    n, text = p["open"]
                    x = next((s for e in log for s in e.get("scored", []) if s["n"] == n), {})
                    looks.append(f"lens at {n} {x.get('text')!r}{'' if x.get('text') == text else ' CHANGED'}: " + ", ".join(dict.fromkeys(w for row in x.get("words", []) for w, q in row[:3] if q > .08)))
                print(f"{'ok   ' if got == p['expect'] else 'WRONG'} {m} | {g['group']} | {p['title']} | {got} {time.time() - t0:.1f} s, {plain['usage']['completion_tokens']} tokens | "
                      f"highest score {top:.1f} | {'; '.join(looks) or 'no alarm'} | plain: {plain['choices'][0]['message']['content'][:90]!r}", flush=True)
    sys.exit(f"{bad} prompts behave differently" if bad else 0)
