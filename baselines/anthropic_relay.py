"""Relay between every system under test (Paper2Frame, direct, the baselines) and the Anthropic API.

  ANTHROPIC_API_KEY=... python anthropic_relay.py --listen 8200 --unix runs_local/.relay/8200/relay.sock \
      --secret-file runs_local/.relay/8200/secret --model claude-sonnet-5-5 --log runs_local/<tag>/proxy_usage.jsonl

Only this process holds the real key, so neither the systems nor the code they run can read it. Who may call, and as
which run, is relay_common.py's: TCP 127.0.0.1:<port> and the control socket take a request only with a valid run key
(derived from --secret-file; the pipeline arms send it as their API key), and a baseline's sandbox reaches the relay
only through a socket bound to its own run (run_baseline.py asks for it), so every call is charged to the run it
belongs to, whatever run id its URL names. Only POST /v1/messages is served; every other method or path, and every
request without a valid key, is refused and logged (a row with "refused").
The relay sets the same model settings for every system, the way llm_proxy.py does for the local models:
  - the model is the one given here (a request naming another model is answered by this one; the log keeps the name);
  - `output_config.effort` is --effort (adaptive thinking, as Paper2Frame and direct already ask for); a sampling
    temperature/top_p/top_k, which the API does not accept with thinking, is dropped, and max_tokens is set to exactly
    --max-tokens (32000, Paper2Frame's own output budget), lowered as well as raised, the same limit for every system.
    DeepCode's harness caps its own client's max_tokens at 21000 (run_baseline.py setup_deepcode: the Anthropic SDK
    refuses an unstreamed call above ~21333 on the client side); the relay then sets 32000 on the server side, so
    DeepCode's calls carry 32000 like every other system's;
  - no media fetched by the API: a request with an image or document block (or a container_upload block) whose source
    is a URL or a Files API file is refused (400, logged with "refused"); base64 and text sources pass (DeepCode's
    mcp-agent turns an image a tool returns into a base64 block; no baseline sends url/file sources);
  - if the API rejects a request because a thinking block of an earlier turn was changed or left out (a 400 whose text
    names thinking together with block binding / prefix mismatch; any other 400 is passed back unchanged), the request
    is sent again with the API's drop-block setting (what Paper2Frame's own adapter does on the same error);
  - no server-side tools: only custom tools (no "type", or "custom") are passed on; Anthropic-defined tool types (web
    search, web fetch, code execution, computer use, bash, text editor, memory, tool search, MCP toolsets, ...) are
    removed, and so are the top-level `mcp_servers` and `container`; anthropic-beta values other than ALLOWED_BETAS are
    removed. What was removed is logged (stripped_tools, stripped_fields, stripped_betas).
  - one thinking configuration for every system: a `thinking` field a system sends is removed (logged as
    thinking_removed), so every request runs the API's default adaptive thinking at --effort; only the drop-block form
    (DROP_BLOCK, the relay's own retry form, which Paper2Frame's adapter also sends after a binding error) passes;
  - paths with '%' or '..' are refused (relay_common.Gate), and the upstream URL is always --upstream + /v1/messages.
It adds no prompt caching: a system's own cache_control markers pass through, a system without them is not cached.
Every Messages call is logged with its run id, token usage (input, cache reads, cache writes, output), cost, the
stop_reason, the max_tokens sent (after setting) and the effort / thinking settings actually sent.
With --run-cap, a run's Messages calls are refused with an invalid-request error once the cap would be passed (one USD
cap per run, the same for every system; the run then stops with the code it has, and is reported as
"stopped: cost_cap" with its spend). A call is admitted only when the run's spend so far, plus the reservations of its
calls in flight, plus this call's own reservation (estimate_usd) stays within the cap; the reservation is released when
the call ends and its true cost is charged. The reservation: max_tokens (after setting) at the output price, plus the
estimated input: the request's JSON text (system, messages, tools; base64 media data left out) at
INPUT_CHARS_PER_TOKEN = 2.5 characters per token x INPUT_MARGIN 1.15 + INPUT_OVERHEAD tokens, IMAGE_TOKENS per base64
image and 1 token per 2 characters of a base64 document, at the cache-write price when the request carries any
cache_control marker (else the input price). 2.5 is measured: over 218 turns of Claude transcripts, a turn's new tool
output had p5 2.0, median 2.9, p95 3.25 JSON characters per token (code, LaTeX, markdown). On those turns chars/2.5 x
1.15 gives an estimate / true ratio of median 1.35, 11% under, true at most 1.16 x the estimate (chars/3.5
underestimated all 218 turns). How close a run gets to the cap: it is refused from the call whose reservation would
pass the cap, i.e. up to one reservation (0.32 USD of output at 32000 max_tokens plus about 0.2-0.3 USD of input at a
90K context) before it; it passes the cap only by what the input estimate falls short for the calls in flight (about
0.03 USD for a 90K-token call 1.16 x the estimate), never by output, whose reservation is the hard max_tokens.
When the client goes away before the answer is complete, the upstream request is stopped at once
(relay_common.AbortOnDisconnect closes the upstream connection) and the row is logged with disconnected=true and
aborted=true. A stream is then charged the usage seen so far (input from message_start, output estimated from the
streamed text: usage_partial=true; the API may bill more output than that estimate); an aborted non-streamed call has
no usage at all (usage_missing=true) and is not charged, so the run's spend lacks that call (at most its reserve_usd,
which the row keeps). The spend of each run id is read back from the log at start (recomputed from the logged tokens
with the current prices, row_cost). The usage log is relay_common.SafeLog: a row that cannot be written (full disk)
never turns an answered call into an error; it is counted, printed on stderr and kept in relay_errors.jsonl when
possible (its cost still counts in this process's spend).
"""
import argparse
import asyncio
import json
import os
import re
import time

from aiohttp import ClientSession, ClientTimeout, web

import relay_common

API = "https://api.anthropic.com"
HOP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive", "accept-encoding", "x-api-key",
       "authorization"}
RESP_HOP = HOP | {"content-encoding"}  # aiohttp hands the body over decompressed
BINDING_BETA = "thinking-binding-controls-2026-08-01"
DROP_BLOCK = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}  # the retry form
# the thinking-binding error only: both a thinking mention and the binding / prefix-mismatch wording
BINDING_ERROR = (re.compile(r"block.?binding|binding|prefix.?mismatch", re.I), re.compile(r"thinking", re.I))
ALLOWED_BETAS = ("thinking-binding-controls-", "interleaved-thinking-", "fine-grained-tool-streaming-",
                 "token-efficient-tools-", "prompt-caching-", "output-128k-")
FORWARD_QUERY = {"beta"}  # the Python SDK's beta client adds ?beta=true
# USD per million tokens (list prices), cache writes at the 5-minute TTL. claude-opus-5-5: cache write taken as
# 1.25 x input.
PRICES = {"claude-sonnet-5-5": {"input": 2.0, "output": 10.0, "cache_read": 0.20, "cache_write": 2.50},
          "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.00},
          "claude-sonnet-5": {"input": 2.0, "output": 10.0, "cache_read": 0.20, "cache_write": 2.50},
          # two rate cards by prompt length (input + cache reads + cache writes)
          "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125,
                               "long_above": 100000,
                               "long": {"input": 0.50, "output": 2.50, "cache_read": 0.05, "cache_write": 0.625}}}


def allowed(method, path):
    return method == "POST" and path == "/v1/messages"


def is_binding_error(text):
    return all(r.search(text or "") for r in BINDING_ERROR)


def cost(model, u):
    p = PRICES.get(model)
    if not p or not u:
        return None
    prompt = sum(u.get(k, 0) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
    if p.get("long") and prompt > p["long_above"]:
        p = p["long"]
    return round((u.get("input_tokens", 0) * p["input"] + u.get("output_tokens", 0) * p["output"]
                  + u.get("cache_read_input_tokens", 0) * p["cache_read"]
                  + u.get("cache_creation_input_tokens", 0) * p["cache_write"]) / 1e6, 6)


def row_cost(r):
    """USD of one log row, recomputed from its token counts with the current table; a row without token counts costs
    what it says (0)."""
    u = {k: r[k] for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
         if k in r}
    c = cost(r.get("model"), u) if u else None
    return c if c is not None else (r.get("cost_usd") or 0)


INPUT_CHARS_PER_TOKEN, INPUT_MARGIN, INPUT_OVERHEAD = 2.5, 1.15, 256  # the input estimate (module docstring)
IMAGE_TOKENS = 1600  # a base64 image (the API resizes larger images to about this many tokens)
REMOTE_SOURCES = {"url", "file"}  # media the API would fetch itself / from the Files API (refused)


def _blocks(payload):
    """Every content block of a request: the system blocks, each message's blocks, and the blocks nested in a
    tool_result's content or a document's content source (a tool_use block's input is the model's own JSON: not
    walked)."""
    stack = [b for b in (payload.get("system") if isinstance(payload.get("system"), list) else [])]
    for m in payload.get("messages") or []:
        if isinstance(m, dict) and isinstance(m.get("content"), list):
            stack.extend(m["content"])
    while stack:
        b = stack.pop()
        if not isinstance(b, dict):
            continue
        yield b
        if b.get("type") == "tool_result" and isinstance(b.get("content"), list):
            stack.extend(b["content"])
        src = b.get("source")
        if isinstance(src, dict) and src.get("type") == "content" and isinstance(src.get("content"), list):
            stack.extend(src["content"])


def remote_media(payload):
    """Blocks that make the API fetch something: a block (image, document, ...) whose source type is
    url or file, and container_upload blocks (a Files API file); as 'type/source' strings."""
    bad = []
    for b in _blocks(payload):
        src = b.get("source")
        if isinstance(src, dict) and src.get("type") in REMOTE_SOURCES:
            bad.append(f"{b.get('type')}/{src.get('type')}")
        elif b.get("type") == "container_upload" or "file_id" in b:
            bad.append(str(b.get("type")))
    return bad


def input_tokens_estimate(payload):
    """The input tokens a request may count (module docstring): its JSON text without base64 data at
    INPUT_CHARS_PER_TOKEN x INPUT_MARGIN + INPUT_OVERHEAD, IMAGE_TOKENS per base64 image, 1 per 2 characters of a
    base64 document."""
    media = 0
    def strip(o):
        nonlocal media
        if isinstance(o, dict):
            if o.get("type") == "base64" and isinstance(o.get("data"), str):
                media += IMAGE_TOKENS if str(o.get("media_type", "")).startswith("image/") else len(o["data"]) // 2
                return {k: v for k, v in o.items() if k != "data"}
            return {k: strip(v) for k, v in o.items()}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o
    text = json.dumps(strip({k: payload.get(k) for k in ("system", "messages", "tools", "tool_choice")}))
    return int(len(text) / INPUT_CHARS_PER_TOKEN * INPUT_MARGIN) + INPUT_OVERHEAD + media


def estimate_usd(model, payload):
    """The most a call in flight is taken to cost, reserved against the per-run cap until it ends (module docstring):
    every output token it may produce (max_tokens, after setting) at the output price, plus its estimated input at the
    cache-write price when it carries a cache_control marker, else the input price."""
    p = PRICES.get(model) or {"input": 0, "output": 0, "cache_write": 0}
    p = p.get("long") or p  # the reserve takes the dearer rate card
    cached = '"cache_control"' in json.dumps({k: v for k, v in payload.items() if k != "max_tokens"})
    price_in = max(p["input"], p.get("cache_write", 0)) if cached else p["input"]
    return (input_tokens_estimate(payload) * price_in + int(payload.get("max_tokens") or 0) * p["output"]) / 1e6


def usage_from_events(text):
    """Token usage and stop_reason of a streamed response: message_start carries the input side, message_delta the
    final output and the stop reason (returned under "_stop_reason"); "_final" when message_delta's usage arrived and
    "_chars" the characters of streamed text / thinking / tool input (for an estimate when it did not)."""
    u = {"_chars": 0}
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        try:
            ev = json.loads(line[5:].strip())
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        if ev.get("type") == "message_start":
            u.update((ev.get("message") or {}).get("usage") or {})
        elif ev.get("type") == "content_block_delta":
            d = ev.get("delta") or {}
            u["_chars"] += sum(len(d.get(k) or "") for k in ("text", "thinking", "partial_json"))
        elif ev.get("type") == "message_delta":
            u.update({k: v for k, v in (ev.get("usage") or {}).items() if v is not None})
            u["_final"] = True
            if (ev.get("delta") or {}).get("stop_reason"):
                u["_stop_reason"] = ev["delta"]["stop_reason"]
    return u


def strip_server_side(payload, rec):
    """Only custom tools pass; Anthropic-defined (server-side or special) tool types, mcp_servers and container go."""
    tools = payload.get("tools")
    if isinstance(tools, list):
        keep = [t for t in tools if isinstance(t, dict) and t.get("type") in (None, "custom")]
        gone = [str(t.get("type") if isinstance(t, dict) else type(t).__name__) for t in tools
                if not (isinstance(t, dict) and t.get("type") in (None, "custom"))]
        if gone:
            rec["stripped_tools"] = gone
            names = {t.get("name") for t in keep}
            if keep:
                payload["tools"] = keep
            else:
                payload.pop("tools")
            tc = payload.get("tool_choice")
            if tc is not None and (not keep or (isinstance(tc, dict) and tc.get("type") == "tool"
                                                 and tc.get("name") not in names)):
                payload.pop("tool_choice")
                rec.setdefault("stripped_fields", []).append("tool_choice")
    for k in ("mcp_servers", "container"):
        if k in payload:
            payload.pop(k)
            rec.setdefault("stripped_fields", []).append(k)
    return payload


def filter_betas(headers, rec):
    raw = [b.strip() for b in headers.pop("anthropic-beta", "").split(",") if b.strip()]
    keep = [b for b in raw if b.startswith(ALLOWED_BETAS)]
    if len(keep) != len(raw):
        rec["stripped_betas"] = [b for b in raw if b not in keep]
    if keep:
        headers["anthropic-beta"] = ",".join(keep)


def sent_settings(payload, rec):
    """What this request finally carries: max_tokens (after setting), effort and thinking."""
    rec["max_tokens"] = payload.get("max_tokens")
    rec["effort"] = (payload.get("output_config") or {}).get("effort")
    rec["thinking"] = payload.get("thinking")


def make_app(key, model, effort, max_tokens, log_path, run_cap=0.0, upstream=API, secret=b""):
    """The relay app and its gate (relay_common.Gate; `secret` makes and checks the run keys)."""
    spent, inflight = {}, {}
    if os.path.exists(log_path):
        for line in open(log_path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            spent[r.get("run", "-")] = spent.get(r.get("run", "-"), 0.0) + row_cost(r)
    log = relay_common.SafeLog(log_path)  # never raises on a failed write
    gate = relay_common.Gate(secret, allowed, log, allow_query=True)  # ?beta=true; never '%' or '..'
    session = {}

    async def start(app):
        session["s"] = ClientSession(timeout=ClientTimeout(total=None, sock_connect=60, sock_read=7200))

    async def stop(app):
        await session["s"].close()

    def settle(payload, rec):
        """The same model settings for every system (see the module docstring); returns the request body."""
        rec["model_requested"] = payload.get("model")
        payload["model"] = model
        if effort:
            oc = dict(payload.get("output_config") or {})
            if oc.get("effort") != effort:
                oc["effort"] = effort
                rec["effort_set"] = True
            payload["output_config"] = oc
            for k in ("temperature", "top_p", "top_k"):
                if k in payload:
                    rec.setdefault("dropped", []).append(k)
                    payload.pop(k)
        if max_tokens:  # exactly this for every system, lowered as well as raised
            rec["max_tokens_requested"] = payload.get("max_tokens")
            if payload.get("max_tokens") != max_tokens:
                payload["max_tokens"] = max_tokens
                rec["max_tokens_set"] = True
        # one thinking configuration for every system: a system's own `thinking` field (enabled with a
        # budget, disabled, ...) is removed, so every request runs the API's default adaptive thinking at the effort
        # above; only the drop-block form, which the relay itself sends on a thinking-binding error (and Paper2Frame's
        # adapter sends after one), passes
        if "thinking" in payload and payload["thinking"] != DROP_BLOCK:
            rec["thinking_removed"] = payload.pop("thinking")
            rec.setdefault("stripped_fields", []).append("thinking")
        return payload

    async def relay(request):
        who = gate.identify(request)
        if isinstance(who, web.StreamResponse):
            return who
        run, via, url_run, path = who
        body = await request.read()
        try:
            payload = json.loads(body)
            if not isinstance(payload, dict):
                raise ValueError
        except ValueError:
            return gate.refuse(request, run, 400, "the body is not a JSON object", via=via)
        remote = remote_media(payload)
        if remote:  # the API would fetch these (a way out of the sandbox through the model)
            return gate.refuse(request, run, 400, f"media from a URL or a file id is not accepted here (base64 is): "
                                                  f"{sorted(set(remote))}", via=via)
        rec = {"t": round(time.time(), 3), "run": run, "via": via, "path": path}
        if url_run and url_run != run:
            rec["url_run"] = url_run
        payload = strip_server_side(settle(payload, rec), rec)
        stream = bool(payload.get("stream"))
        rec.update(model=model, stream=stream)
        est = estimate_usd(model, payload)
        # admitted only when the spend so far, the reservations of its calls in flight and this call's own most
        # cost all fit under the cap: parallel calls of one run can never take it past the cap
        if run_cap and spent.get(run, 0.0) + inflight.get(run, 0.0) + est > run_cap:
            rec.update(status=400, capped=True, spent_usd=round(spent.get(run, 0.0), 6),
                       inflight_usd=round(inflight.get(run, 0.0), 6), reserve_usd=round(est, 6), cap_usd=run_cap,
                       error=f"cost cap: run spent {spent.get(run, 0.0):.2f} USD"
                       + (f" (+{inflight[run]:.2f} USD reserved in flight)" if inflight.get(run) else "")
                       + f"; this call may cost up to {est:.2f} USD; cap {run_cap:g} USD")
            log.write(json.dumps(rec) + "\n")
            return web.json_response({"type": "error", "error": {
                "type": "invalid_request_error",
                "message": f"This run reached its cost cap of {run_cap:g} USD; no further calls are allowed."}},
                status=400)
        inflight[run] = inflight.get(run, 0.0) + est
        rec["reserve_usd"] = round(est, 6)
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
        headers = {k.lower() if k.lower() == "anthropic-beta" else k: v for k, v in headers.items()}
        filter_betas(headers, rec)
        headers["x-api-key"] = key
        headers.setdefault("anthropic-version", "2023-06-01")
        params = {k: v for k, v in request.query.items() if k in FORWARD_QUERY}
        t0 = time.time()
        resp, seen = None, []

        def account(u):
            u = {k: v for k, v in u.items() if k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                                      "cache_creation_input_tokens")}
            if u:
                rec.update({k: u.get(k, 0) or 0 for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                                           "cache_creation_input_tokens")})
                rec["cost_usd"] = cost(model, u)
                spent[run] = spent.get(run, 0.0) + (rec["cost_usd"] or 0)

        def partial(u):  # a stream that ended before message_delta: output estimated from the streamed text
            u["output_tokens"] = max(int(u.get("output_tokens") or 0), u.get("_chars", 0) // 4)
            rec["usage_partial"] = True
            return u

        abort = relay_common.AbortOnDisconnect(request)  # client gone -> upstream request stopped
        try:
            for attempt in range(2):
                sent_settings(payload, rec)
                async with session["s"].post(f"{upstream}/v1/messages", params=params,
                                             data=json.dumps(payload).encode(), headers=headers) as up:
                    if up.status == 400 and attempt == 0:
                        err = await up.text()
                        if is_binding_error(err) and "block_binding" not in json.dumps(payload.get("thinking", {})):
                            payload["thinking"] = dict(DROP_BLOCK)
                            betas = [b for b in headers.get("anthropic-beta", "").split(",") if b]
                            headers["anthropic-beta"] = ",".join(betas + [BINDING_BETA])
                            rec["retried_drop_block"] = True
                            continue
                        rec["status"] = 400
                        rec["error"] = err[:300]
                        resp = web.Response(status=400, text=err, content_type="application/json")
                        break
                    rec["status"] = up.status
                    out_headers = {k: v for k, v in up.headers.items() if k.lower() not in RESP_HOP}
                    if "text/event-stream" in up.headers.get("Content-Type", ""):
                        resp = web.StreamResponse(status=up.status, headers=out_headers)
                        gone = False
                        try:
                            await resp.prepare(request)
                        except (ConnectionError, RuntimeError):
                            gone = True
                        while not gone:
                            chunk = await up.content.readany()
                            if not chunk:
                                break
                            seen.append(chunk)
                            try:
                                await resp.write(chunk)
                            except (ConnectionError, RuntimeError):  # the client went away: stop
                                gone = True
                        if not gone:
                            try:
                                await resp.write_eof()
                            except (ConnectionError, RuntimeError):
                                gone = True
                        u = usage_from_events(b"".join(seen).decode("utf-8", "ignore"))
                        rec["stop_reason"] = u.pop("_stop_reason", None)
                        chars, final = u.pop("_chars", 0), u.pop("_final", False)
                        if gone:
                            rec["disconnected"] = True
                            if not final:  # stopped before the end; the upstream connection is closed
                                rec["aborted"] = True
                                up.close()
                                u = partial({**u, "_chars": chars})
                    else:
                        raw = await up.read()
                        resp = web.Response(status=up.status, body=raw, headers=out_headers)
                        try:
                            obj = json.loads(raw) or {}
                            u = obj.get("usage") or {}
                            rec["stop_reason"] = obj.get("stop_reason")
                        except (ValueError, AttributeError):
                            u = {}
                    account(u)
                    break
        except asyncio.CancelledError:  # the client went away while the upstream had not answered
            if not abort.caught():         # (leaving the `async with` closed the upstream connection)
                raise
            rec.update(disconnected=True, aborted=True)
            if seen:  # a stream: the usage seen so far, output estimated
                u = usage_from_events(b"".join(seen).decode("utf-8", "ignore"))
                rec["stop_reason"] = u.pop("_stop_reason", None)
                account(partial(u))
            else:
                rec["usage_missing"] = True
            resp = resp if resp is not None and resp.prepared else web.Response(status=499, text="client disconnected")
        except Exception as exc:  # the client sees a 502 and handles it like any server error
            rec.update(status=502, error=repr(exc)[:300])
            resp = web.Response(status=502, text=f"relay error: {exc!r}")
        finally:
            abort.stop()
            inflight[run] = max(0.0, inflight.get(run, 0.0) - est)
            rec["secs"] = round(time.time() - t0, 2)
            log.write(json.dumps(rec) + "\n")
        return resp

    app = web.Application(client_max_size=1024 ** 3)
    app.on_startup.append(start)
    app.on_cleanup.append(stop)
    relay_common.add_routes(app, gate, relay)
    return app, gate


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", type=int, required=True, help="TCP port on 127.0.0.1 (keyed requests only)")
    ap.add_argument("--unix", required=True, help="the control socket (per-run sockets go beside it, in runs/)")
    ap.add_argument("--secret-file", required=True, help="the relay's secret (relay_common.py newsecret)")
    ap.add_argument("--upstream", default=API, help="the Messages API base (tests point this at a mock server)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tokens", type=int, default=32000,
                    help="every request's max_tokens is set to exactly this (0 = the request's own)")
    ap.add_argument("--run-cap", type=float, default=0.0, help="USD per run id; 0 = no cap")
    a = ap.parse_args()
    k = os.environ.pop("ANTHROPIC_API_KEY", "")
    if not k:
        raise SystemExit("ANTHROPIC_API_KEY is not set")
    app, gate = make_app(k, a.model, a.effort, a.max_tokens, a.log, a.run_cap, a.upstream.rstrip("/"),
                         relay_common.load_secret(a.secret_file))
    relay_common.run(app, a.listen, a.unix, gate)
