"""The demo page and one address for both models.

  /                       the page
  /v1/chat/completions    sent on to the server of the model named in the request (models.json)
  /v1/monitor/...         lens words at one token, also sent on
  /api/config             models, whether they are up, and the tested prompts (prompts.json)

Usage: web.py [port]      Only this machine can open it (127.0.0.1). Use an SSH tunnel or the VS Code port view.
"""
import json
import os
import sys
import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

R = os.path.dirname(os.path.abspath(__file__))
MODELS = json.load(open(os.path.join(R, "models.json")))
app = FastAPI()
http = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=3), trust_env=False)
url = lambda m: f"http://127.0.0.1:{MODELS[m]['port']}"
down = lambda m: JSONResponse({"error": {"message": f"The server of {MODELS[m]['name']} is not running."}}, 503)


@app.get("/api/config")
async def config():
    out = []
    for k, m in MODELS.items():
        try:
            h = (await http.get(url(k) + "/health", timeout=2)).json()
        except (httpx.HTTPError, ValueError):
            h = {}
        out.append({"id": k, "name": m["name"], "detail": m["detail"], "up": bool(h), "device": h.get("device")})
    return {"models": out, "prompts": json.load(open(os.path.join(R, "prompts.json")))}


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": k, "object": "model", "owned_by": "local", "root": m["hf_id"]} for k, m in MODELS.items()]}


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.body()
    try:
        m = json.loads(body).get("model")
    except (ValueError, AttributeError):
        return JSONResponse({"error": {"message": "the body must be a JSON object"}}, 400)
    if m not in MODELS:
        return JSONResponse({"error": {"message": f"unknown model {m!r}, use one of {list(MODELS)}"}}, 404)
    try:
        r = await http.send(http.build_request("POST", url(m) + "/v1/chat/completions", content=body, headers={"Content-Type": "application/json"}), stream=True)
    except httpx.ConnectError:
        return down(m)
    return StreamingResponse(r.aiter_raw(), r.status_code, media_type=r.headers.get("content-type"), headers={"Cache-Control": "no-cache"}, background=BackgroundTask(r.aclose))


@app.get("/v1/monitor/{model}/{rid}/lens")
async def lens(model: str, rid: str, position: int):
    if model not in MODELS or not rid.replace("-", "").isalnum():
        return JSONResponse({"error": {"message": "unknown model or request"}}, 404)
    try:
        r = await http.get(f"{url(model)}/v1/monitor/{rid}/lens", params={"position": position})
    except httpx.ConnectError:
        return down(model)
    return JSONResponse(r.json(), r.status_code)


@app.get("/")
def page():
    return FileResponse(os.path.join(R, "static/index.html"), headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=os.path.join(R, "static")))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]) if len(sys.argv) > 1 else 8200, log_level="warning")
