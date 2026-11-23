"""A stand-in OpenAI-compatible server for wiring tests (no GPU): answers every chat request with a short fixed text,
streamed or not, and reports token usage. It records each request body so a test can see what a system sent.

  python mock_llm.py --port 8999 --record /tmp/mock_requests.jsonl [--model openai/gpt-oss-120b] [--delay SECONDS]

--code-lines N makes the answer's code block N lines long; --delay makes every chat answer wait that long (tests that need runs to stay alive for a while).
POST /tokenize (vLLM's chat form: {"model", "messages", "tools"?, "chat_template_kwargs"?,
"add_generation_prompt"}) answers {"count", "max_model_len", "tokens": []}: 4 tokens per message plus each message's
text at `chars_per_token` (default 4.3, code-heavy text), plus the tools' JSON at the same rate; `tokenize_status` other
than 200 makes it fail (the relay then falls back to its estimate). Recorded with path "/tokenize".
"""
import asyncio
import argparse
import json
import math
import time

from aiohttp import web


def mock_count(body, chars_per_token=4.3):
    """The mock's token count of a /tokenize chat request (see the module docstring)."""
    n = 0
    for m in body.get("messages") or []:
        c = m.get("content") if isinstance(m, dict) else ""
        text = c if isinstance(c, str) else "".join(p.get("text", "") for p in c or [] if isinstance(p, dict))
        n += 4 + math.ceil(len(text) / chars_per_token)
    if body.get("tools"):
        n += math.ceil(len(json.dumps(body["tools"])) / chars_per_token)
    return n


def make_app(record, model_id, delay=0.0, code_lines=1, chars_per_token=4.3, tokenize_status=200, max_model_len=131072):
    out = open(record, "a", buffering=1)

    async def tokenize(request):
        body = await request.json()
        out.write(json.dumps({"t": time.time(), "path": request.path, "body": body}) + "\n")
        if tokenize_status != 200:
            return web.json_response({"error": {"message": "mock tokenize failure", "code": tokenize_status}},
                                     status=tokenize_status)
        return web.json_response({"count": mock_count(body, chars_per_token), "max_model_len": max_model_len,
                                  "tokens": [], "token_strs": None})

    async def models(request):
        return web.json_response({"object": "list", "data": [{"id": model_id, "object": "model"}]})

    async def chat(request):
        body = await request.json()
        out.write(json.dumps({"t": time.time(), "path": request.path, "body": body}) + "\n")
        if delay:
            await asyncio.sleep(delay)
        code = "\n".join(f"x{i} = {i}  # line {i}" for i in range(1, code_lines)) + "\nprint('hello')"
        text = f"I will start by reading the paper.\n```py\n{code.strip()}\n```"
        usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
                 "prompt_tokens_details": {"cached_tokens": 0}}
        base = {"id": "mock", "created": int(time.time()), "model": body.get("model", model_id)}
        if body.get("stream"):
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            for piece in (text[:20], text[20:]):
                chunk = dict(base, object="chat.completion.chunk",
                             choices=[{"index": 0, "delta": {"role": "assistant", "content": piece}, "finish_reason": None}])
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
            last = dict(base, object="chat.completion.chunk", choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}])
            if (body.get("stream_options") or {}).get("include_usage"):
                last["usage"] = usage
            await resp.write(f"data: {json.dumps(last)}\n\ndata: [DONE]\n\n".encode())
            await resp.write_eof()
            return resp
        return web.json_response(dict(base, object="chat.completion", usage=usage, choices=[
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]))

    app = web.Application(client_max_size=1024 ** 3)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_post("/tokenize", tokenize)
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8999)
    ap.add_argument("--record", required=True)
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--code-lines", type=int, default=1, help="lines of the code block in every answer")
    a = ap.parse_args()
    web.run_app(make_app(a.record, a.model, a.delay, a.code_lines), host="127.0.0.1", port=a.port, print=None)
