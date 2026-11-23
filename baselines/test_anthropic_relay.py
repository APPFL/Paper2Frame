"""Unit-style test of anthropic_relay.py against an in-process stand-in Messages API (no real API call, no key).

  python baselines/test_anthropic_relay.py        (a Python with aiohttp; or with pytest, if installed)

Checks: the price table (claude-sonnet-5-5 cache reads 0.20 USD/MTok), the logged stop_reason / max_tokens (after
setting) / effort / thinking / output tokens for plain and streamed answers, the per-run cost cap (refused calls are
logged with capped=true) and its in-flight reservation for parallel calls (5 parallel calls near the cap never pass
it); access: TCP and the control socket refuse requests without a valid run key, a per-run socket charges its own run
whatever URL or key a request carries, only POST /v1/messages is served, the admin calls work only on the control
socket; server-side tools, mcp_servers/container and unknown betas are removed; the drop-block retry only for the
thinking-binding error; a system's thinking field is removed (except the drop-block form); a client that goes away
stops the upstream request, streamed or not (usage seen so far for a stream, charged; none for a plain call); raw
paths with '%' or '..' are refused; max_tokens set to exactly 32000 (a request asking 40000 is lowered, one asking
1000 raised); image/document blocks with a url or file source refused (base64 passes; a tool_use input is the model's
own JSON and is not inspected); the reservation's input estimate (JSON text at 2.5 characters per token x 1.15 + 256,
base64 images at 1600, the cache-write price only with cache_control); a failed usage-log write never fails the
answered call.
"""
import asyncio
import json
import os
import sys
import tempfile

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anthropic_relay as AR  # noqa: E402
import relay_common as RC  # noqa: E402

USAGE = {"input_tokens": 1000, "output_tokens": 300, "cache_read_input_tokens": 2000, "cache_creation_input_tokens": 400}
SECRET = b"0123456789abcdef0123456789abcdef-test-secret"


def mock_messages(seen):
    async def messages(request):
        body = await request.json()
        seen.append({"body": body, "key": request.headers.get("x-api-key"),
                     "beta": request.headers.get("anthropic-beta"), "query": dict(request.query)})
        text = json.dumps(body.get("messages", [{}])[-1].get("content", ""))
        if "ERR:" in text and "block_binding" not in json.dumps(body.get("thinking") or {}):
            msg = text.split("ERR:", 1)[1].strip('"')
            return web.json_response({"type": "error", "error": {"type": "invalid_request_error", "message": msg}},
                                     status=400)
        usage = dict(USAGE, output_tokens=body.get("max_tokens")) if "WORST" in text else USAGE  # the most a call costs
        msg = {"id": "msg_mock", "type": "message", "role": "assistant", "model": body.get("model"),
               "content": [{"type": "text", "text": "ok"}], "stop_reason": "max_tokens", "usage": usage}
        if "SLOWPLAIN" in text:
            await asyncio.sleep(0.5)
        if "HOLD" in text:  # a 5 s answer; noted as closed when the relay cancels it first
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:  # the server cancels a handler whose connection was lost
                seen.append({"closed": True})
                raise
            seen.append({"completed": True})
        if not body.get("stream"):
            return web.json_response(msg)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        start = dict(msg, content=[], stop_reason=None, usage=dict(USAGE, output_tokens=1))
        events = [("message_start", {"type": "message_start", "message": start})]
        n = 40 if "SLOWSTREAM" in text else 1
        events += [("content_block_delta", {"type": "content_block_delta", "index": 0,
                                            "delta": {"type": "text_delta", "text": "x" * 400}})] * n
        events += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                                      "usage": {"output_tokens": 300}}),
                   ("message_stop", {"type": "message_stop"})]
        try:
            for name, data in events:
                t = request.transport
                if t is None or t.is_closing():
                    raise ConnectionResetError
                await resp.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())
                if n > 1:
                    await asyncio.sleep(0.05)
            await resp.write_eof()
        except (ConnectionError, RuntimeError, asyncio.CancelledError):  # the relay closed it
            seen.append({"closed": True})
            return resp
        if n > 1:
            seen.append({"completed": True})
        return resp
    app = web.Application()
    app.router.add_post("/v1/messages", messages)
    return app


def short_tmp():
    """$TMPDIR when a Unix socket path under it fits (AF_UNIX paths are limited to 107 bytes; a session scratch TMPDIR
    can be longer), else /tmp."""
    base = tempfile.gettempdir()
    return base if len(base) <= 40 else "/tmp"


class Relay:
    """mock upstream + relay (TCP, control socket) in this event loop."""

    def __init__(self, tmp, run_cap=0.0):
        self.tmp, self.run_cap, self.seen = tmp, run_cap, []
        self.log = os.path.join(tmp, "usage.jsonl")

    async def __aenter__(self):
        self.up = TestServer(mock_messages(self.seen))
        await self.up.start_server()
        app, self.gate = AR.make_app("mock-key", "claude-sonnet-5-5", "high", 32000, self.log, self.run_cap,
                                     str(self.up.make_url("")).rstrip("/"), SECRET)
        self.control = os.path.join(self.tmp, "relay", "relay.sock")
        self.runner = await RC.start(app, 0, self.control, self.gate)
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        await RC.stop(self.runner, self.gate)
        await self.up.close()

    def key(self, run):
        return RC.run_key(SECRET, run)

    async def bind(self, run):
        return await asyncio.get_running_loop().run_in_executor(None, RC.bind_run, self.control, self.key(run))

    async def post(self, path="/v1/messages", body=None, key=None, sock=None, method="POST", headers=None,
                   read=True):
        conn = aiohttp.UnixConnector(path=sock) if sock else None
        h = dict(headers or {})
        if key:
            h["x-api-key"] = key
        async with aiohttp.ClientSession(connector=conn) as s:
            async with s.request(method, f"http://127.0.0.1:{self.port}{path}", json=body, headers=h) as r:
                data = await r.read() if read else b""
                return r.status, data

    def rows(self):
        return [json.loads(x) for x in open(self.log)] if os.path.exists(self.log) else []


def body(stream=False, content="hi", **extra):
    return {"model": "claude-x", "max_tokens": 1000, "temperature": 0.5, "stream": stream,
            "messages": [{"role": "user", "content": content}], **extra}


def scenario(fn, run_cap=0.0):
    with tempfile.TemporaryDirectory(dir=short_tmp()) as tmp:
        async def go():
            async with Relay(tmp, run_cap) as r:
                return await fn(r)
        return asyncio.run(go())


def test_price_table():
    assert AR.PRICES["claude-sonnet-5-5"] == {"input": 2.0, "output": 10.0, "cache_read": 0.20, "cache_write": 2.50}
    # 1000*2 + 300*10 + 2000*0.2 + 400*2.5 = 6400 per million
    assert AR.cost("claude-sonnet-5-5", USAGE) == 0.0064


def test_logging_plain_and_streamed():
    async def fn(r):
        sock = await r.bind("run1")
        st = [(await r.post(body=body(), key=r.key("run1")))[0],
              (await r.post(body=body(True, thinking={"type": "adaptive"}), sock=sock))[0]]
        return r.seen, r.rows(), st
    seen, log, statuses = scenario(fn)
    assert statuses == [200, 200]
    assert all(s["key"] == "mock-key" for s in seen)  # the client's key never reaches the API
    for s in seen:
        assert s["body"]["model"] == "claude-sonnet-5-5" and s["body"]["max_tokens"] == 32000
        assert s["body"]["output_config"]["effort"] == "high" and "temperature" not in s["body"]
    assert [r["run"] for r in log] == ["run1", "run1"] and [r["via"] for r in log] == ["tcp", "run-socket"]
    assert [r["stop_reason"] for r in log] == ["max_tokens", "end_turn"]
    assert [r["max_tokens"] for r in log] == [32000, 32000]
    assert [r["max_tokens_requested"] for r in log] == [1000, 1000] and all(r["max_tokens_set"] for r in log)
    assert [r["effort"] for r in log] == ["high", "high"]
    assert [r["thinking"] for r in log] == [None, None]  # a system's thinking field is removed
    assert "thinking" not in seen[1]["body"] and log[1]["thinking_removed"] == {"type": "adaptive"}
    assert [r["output_tokens"] for r in log] == [300, 300]
    assert [r["cost_usd"] for r in log] == [0.0064, 0.0064]


def test_max_tokens_exact():
    """Every call carries exactly 32000, lowered (40000) as well as raised (1000, 21000: DeepCode's
    client cap); a request that already asks 32000 is left as it is."""
    async def fn(r):
        k = r.key("run1")
        for mt in (40000, 1000, 21000, 32000):
            await r.post(body=dict(body(), max_tokens=mt), key=k)
        return r.seen, r.rows()
    seen, rows = scenario(fn)
    assert [s["body"]["max_tokens"] for s in seen] == [32000] * 4
    assert [x["max_tokens_requested"] for x in rows] == [40000, 1000, 21000, 32000]
    assert [bool(x.get("max_tokens_set")) for x in rows] == [True, True, True, False]


def test_remote_media_refused():
    """Blocks the API would fetch (url / file sources, container_upload) are refused, also inside a
    tool_result; base64 sources pass; a tool_use input is not inspected."""
    img_url = {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}
    doc_file = {"type": "document", "source": {"type": "file", "file_id": "file_x"}}
    doc_url = {"type": "document", "source": {"type": "url", "url": "https://example.com/a.pdf"}}
    nested = {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "x"}, img_url]}
    upload = {"type": "container_upload", "file_id": "file_y"}
    b64 = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
    tool_use = {"type": "tool_use", "id": "t1", "name": "Read", "input": {"source": {"type": "url", "url": "x"}}}
    async def fn(r):
        k = r.key("run1")
        sock = await r.bind("run1")
        out = []
        for i, content in enumerate([[img_url], [doc_file], [doc_url], [nested], [upload],
                                     [{"type": "text", "text": "see"}, b64]]):
            msgs = [{"role": "user", "content": content}]
            out.append((await r.post(body=dict(body(), messages=msgs), key=None if i % 2 else k,
                                     sock=sock if i % 2 else None))[0])
        msgs = [{"role": "user", "content": "go"}, {"role": "assistant", "content": [tool_use]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}]
        out.append((await r.post(body=dict(body(), messages=msgs), key=k))[0])
        return out, r.seen, r.rows()
    out, seen, rows = scenario(fn)
    assert out == [400, 400, 400, 400, 400, 200, 200], out
    assert len(seen) == 2
    refused = [x for x in rows if x.get("refused")]
    assert len(refused) == 5 and all("URL or a file id" in x["refused"] for x in refused)
    assert "image/url" in refused[0]["refused"] and "document/file" in refused[1]["refused"]


def test_reservation_estimate():
    """The input estimate is the JSON text (base64 data left out) at 2.5 characters per token x 1.15 +
    256, plus 1600 per base64 image; the price is the input price, the cache-write price only with cache_control."""
    text = "x" * 25000
    p = {"model": "claude-sonnet-5-5", "max_tokens": 32000, "messages": [{"role": "user", "content": text}]}
    chars = len(json.dumps({"system": None, "messages": p["messages"], "tools": None, "tool_choice": None}))
    assert AR.input_tokens_estimate(p) == int(chars / 2.5 * 1.15) + 256
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "A" * 1_000_000}}
    p_img = dict(p, messages=[{"role": "user", "content": [{"type": "text", "text": text}, img]}])
    assert AR.input_tokens_estimate(p_img) - AR.input_tokens_estimate(p) < 1600 + 100  # not 500K for the data
    plain, cached = AR.estimate_usd("claude-sonnet-5-5", p), AR.estimate_usd(
        "claude-sonnet-5-5", dict(p, system=[{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}]))
    tok = AR.input_tokens_estimate(p)
    assert abs(plain - (tok * 2.0 + 32000 * 10.0) / 1e6) < 1e-9
    assert cached > plain and abs(cached - (AR.input_tokens_estimate(dict(p, system=[{"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}])) * 2.5 + 320000) / 1e6) < 1e-9


def test_log_write_failure_keeps_the_answer():
    """A usage row that cannot be written (ENOSPC from /dev/full) is counted and kept in
    relay_errors.jsonl; the call is still answered and its cost still counts for the run's cap."""
    async def fn(r):
        os.dup2(os.open("/dev/full", os.O_WRONLY), r.gate.log.fd)
        k = r.key("run1")
        st = [(await r.post(body=body(content="WORST"), key=k))[0], (await r.post(body=body(content="WORST"), key=k))[0]]
        return st, r.gate.log.errors, [json.loads(x) for x in open(os.path.join(r.tmp, "relay_errors.jsonl"))]
    st, errors, lost = scenario(fn, run_cap=0.7)
    assert st == [200, 200] and errors == 2 and len(lost) == 2, (st, errors)
    assert json.loads(lost[0]["lost_row"])["cost_usd"] == 0.3234


def test_unauthenticated_refused():
    async def fn(r):
        forged = RC.run_key(b"another-secret-of-32-characters-or-more!!", "run1")
        out = [(await r.post(body=body()))[0],                               # no key on TCP
               (await r.post(body=body(), key="relay-holds-key"))[0],        # a fixed placeholder key
               (await r.post(body=body(), key=forged))[0],                   # a key made with another secret
               (await r.post(body=body(), key=r.key("run1")[:-1] + "x"))[0],  # a key naming another run
               (await r.post(body=body(), headers={"Authorization": "Bearer " + r.key("run1")}))[0],  # bearer: ok
               (await r.post(body=body(), sock=r.control))[0]]                # no key on the control socket
        return out, r.rows(), r.seen
    out, rows, seen = scenario(fn)
    assert out == [401, 401, 401, 401, 200, 401], out
    assert len(seen) == 1
    refused = [x for x in rows if x.get("refused")]
    assert len(refused) == 5 and all(x["status"] == 401 and x["run"] == "?" for x in refused)
    assert [x["via"] for x in refused] == ["tcp", "tcp", "tcp", "tcp", "control"]


def test_bound_socket_charges_its_run():
    async def fn(r):
        sa = await r.bind("runA")
        # through A's socket, with B's key and B's URL: charged to A
        s1 = (await r.post("/r/runB/v1/messages", body=body(content="WORST"), key=r.key("runB"), sock=sa))[0]
        # TCP with A's key and B's URL: charged to A
        s2 = (await r.post("/r/runB/v1/messages", body=body(content="WORST"), key=r.key("runA")))[0]
        # A is at its cap now (2 x 0.32 spent; one more worst-case call would pass 0.7): B's key through A's socket is refused too, B's own key is not
        s3 = (await r.post(body=body(content="WORST"), key=r.key("runB"), sock=sa))[0]
        s4 = (await r.post(body=body(content="WORST"), key=r.key("runB")))[0]
        # unbind: the socket is gone
        await asyncio.get_running_loop().run_in_executor(None, RC.unbind_run, r.control, r.key("runA"))
        return [s1, s2, s3, s4], r.rows(), os.path.exists(sa)
    st, rows, still = scenario(fn, run_cap=0.7)
    assert st == [200, 200, 400, 200], st
    assert [x["run"] for x in rows] == ["runA", "runA", "runA", "runB"]
    assert rows[0]["url_run"] == "runB" and rows[1]["url_run"] == "runB" and rows[2].get("capped")
    assert not still


def test_allowlist_and_admin():
    async def fn(r):
        k = r.key("run1")
        sock = await r.bind("run1")
        out = [(await r.post("/v1/messages/count_tokens", body=body(), key=k))[0],
               (await r.post("/v1/models", key=k, method="GET"))[0],
               (await r.post("/v1/files", body={}, key=k))[0],
               (await r.post("/v1/messages", key=k, method="GET"))[0],
               (await r.post("/v1/messages/", body=body(), key=k))[0],
               (await r.post("/_relay/bind", body={}, key=k))[0],              # admin over TCP
               (await r.post("/_relay/bind", body={}, key=k, sock=sock))[0],   # admin over a run socket
               (await r.post("/v1/complete", body=body(), sock=sock))[0]]
        return out, r.rows(), r.seen
    out, rows, seen = scenario(fn)
    assert seen == [] and all(s == 404 for s in out), out
    refused = [x for x in rows if x.get("refused")]
    assert len(refused) == len(out) and all(x["refused"].startswith("not allowed") for x in refused)


def test_server_tools_and_betas_stripped():
    async def fn(r):
        tools = [{"name": "Read", "input_schema": {"type": "object"}},
                 {"type": "custom", "name": "Run", "input_schema": {"type": "object"}},
                 {"type": "web_search_20250305", "name": "web_search"},
                 {"type": "web_fetch_20250910", "name": "web_fetch"},
                 {"type": "code_execution_20250825", "name": "code_execution"},
                 {"type": "computer_20250124", "name": "computer", "display_width_px": 1, "display_height_px": 1},
                 {"type": "mcp_toolset", "mcp_server_name": "x"}]
        b = body(tools=tools, tool_choice={"type": "tool", "name": "web_search"},
                 mcp_servers=[{"type": "url", "url": "https://example.com/mcp", "name": "x"}],
                 container={"id": "c"})
        st = (await r.post("/v1/messages?beta=true&foo=1", body=b, key=r.key("run1"),
                           headers={"anthropic-beta": "web-fetch-2025-09-10,interleaved-thinking-2025-05-14,"
                                                      "mcp-client-2025-04-04"}))[0]
        only_server = body(tools=[{"type": "web_search_20250305", "name": "web_search"}], tool_choice={"type": "any"})
        st2 = (await r.post(body=only_server, key=r.key("run1")))[0]
        return st, st2, r.seen, r.rows()
    st, st2, seen, rows = scenario(fn)
    assert st == 200 and st2 == 200
    sent = seen[0]["body"]
    assert [t["name"] for t in sent["tools"]] == ["Read", "Run"]
    assert "tool_choice" not in sent and "mcp_servers" not in sent and "container" not in sent
    assert seen[0]["beta"] == "interleaved-thinking-2025-05-14" and seen[0]["query"] == {"beta": "true"}
    assert rows[0]["stripped_tools"] == ["web_search_20250305", "web_fetch_20250910", "code_execution_20250825",
                                         "computer_20250124", "mcp_toolset"]
    assert set(rows[0]["stripped_fields"]) == {"tool_choice", "mcp_servers", "container"}
    assert rows[0]["stripped_betas"] == ["web-fetch-2025-09-10", "mcp-client-2025-04-04"]
    assert "tools" not in seen[1]["body"] and "tool_choice" not in seen[1]["body"]


def test_binding_retry_only_for_binding_error():
    async def fn(r):
        k = r.key("run1")
        a = await r.post(body=body(content="ERR:thinking.budget_tokens: must be at least 1024"), key=k)
        b = await r.post(body=body(content="ERR:messages.1.content.0: thinking block prefix mismatch"), key=k)
        return [a[0], b[0]], r.rows(), r.seen
    st, rows, seen = scenario(fn)
    assert st == [400, 200], st
    assert not rows[0].get("retried_drop_block") and rows[1].get("retried_drop_block")
    assert len(seen) == 3 and seen[2]["beta"] == AR.BINDING_BETA


def test_cost_cap():
    async def fn(r):
        k = r.key("run1")
        sock = await r.bind("run1")
        st = [(await r.post(body=body(content="WORST"), key=k))[0], (await r.post(body=body(content="WORST"), key=k))[0],
              (await r.post(body=body(True, content="WORST"), sock=sock))[0]]
        return st, r.rows(), r.seen
    statuses, log, seen = scenario(fn, run_cap=0.33)
    assert statuses == [200, 400, 400] and len(seen) == 1
    assert [bool(r.get("capped")) for r in log] == [False, True, True]


def test_cap_reserves_calls_in_flight():
    # a call is admitted only when spend + reservations in flight + its own most cost (32000 output tokens at
    # 10 USD/MTok = 0.32 USD, plus the body) fit under the cap. The mock makes every call cost its worst case.
    # Cap 1.0: one call first (spent 0.32); then 5 parallel calls near the cap: only 2 fit, and the run never passes
    # the cap
    async def fn(r):
        k = r.key("run1")
        first = (await r.post(body=body(content="WORST"), key=k))[0]
        res = await asyncio.gather(*[r.post(body=body(content="SLOWPLAIN WORST"), key=k) for _ in range(5)])
        return first, sorted(s for s, _ in res), r.rows()
    first, st, rows = scenario(fn, run_cap=1.0)
    assert first == 200 and st == [200, 200, 400, 400, 400], st
    spent = sum(x.get("cost_usd") or 0 for x in rows)
    assert 0.9 < spent <= 1.0, spent
    capped = [x for x in rows if x.get("capped")]
    assert len(capped) == 3 and all(x["spent_usd"] + x["inflight_usd"] + x["reserve_usd"] > 1.0 for x in capped)
    assert all(abs(x["reserve_usd"] - 0.32) < 0.01 for x in rows if not x.get("capped"))


def test_thinking_stripped_except_drop_block():
    async def fn(r):
        k = r.key("run1")
        for th in ({"type": "enabled", "budget_tokens": 2048}, {"type": "disabled"}, dict(AR.DROP_BLOCK), None):
            await r.post(body=body(**({"thinking": th} if th is not None else {})), key=k)
        return r.seen, r.rows()
    seen, rows = scenario(fn)
    assert [s["body"].get("thinking") for s in seen] == [None, None, AR.DROP_BLOCK, None]
    assert [x.get("thinking_removed") for x in rows] == [{"type": "enabled", "budget_tokens": 2048},
                                                         {"type": "disabled"}, None, None]
    assert all(s["body"]["output_config"]["effort"] == "high" for s in seen)


def test_paths_refused():
    """'%' and '..' in the raw path are refused before anything else (sent raw: an HTTP client would
    normalise them); the upstream URL is always /v1/messages."""
    async def fn(r):
        k = r.key("run1")
        out = []
        for path in ("/v1/../v1/messages", "/v1/messages/..", "/v1/%6Dessages", "/r/x/../v1/messages",
                     "/v1/messages?beta=true", "/v1/messages?x=%2e%2e"):
            out.append(await raw_http(r.port, "POST", path, k, json.dumps(body())))
        return out, r.seen, r.rows()
    out, seen, rows = scenario(fn)
    assert out == [400, 400, 400, 400, 200, 400], out
    assert len(seen) == 1 and seen[0]["query"] == {"beta": "true"}


async def raw_http(port, method, path, key, data):
    """One HTTP/1.1 request with the path exactly as given; its status code."""
    rd, wr = await asyncio.open_connection("127.0.0.1", port)
    payload = data.encode()
    wr.write((f"{method} {path} HTTP/1.1\r\nHost: x\r\nx-api-key: {key}\r\nContent-Type: application/json\r\n"
              f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n").encode() + payload)
    await wr.drain()
    line = await rd.readline()
    await rd.read()
    wr.close()
    return int(line.split()[1])


def _leave_early(r, k, stream=True, wait=None):
    """The client hangs up: a stream after its first events, a plain call after `wait` s (its request timeout)."""
    async def go():
        t0 = asyncio.get_running_loop().time()
        old, RC.AbortOnDisconnect.POLL = RC.AbortOnDisconnect.POLL, 0.1
        try:
            timeout = aiohttp.ClientTimeout(total=wait) if wait else None
            try:
                async with aiohttp.ClientSession(timeout=timeout) as s:
                    async with s.post(f"http://127.0.0.1:{r.port}/v1/messages",
                                      json=body(stream, content="SLOWSTREAM" if stream else "HOLD"),
                                      headers={"x-api-key": k}) as resp:
                        await resp.content.read(2000)  # some events, then hang up
            except asyncio.TimeoutError:
                pass
            for _ in range(200):
                if r.rows() and any(len(x) == 1 for x in r.seen):
                    break
                await asyncio.sleep(0.05)
        finally:
            RC.AbortOnDisconnect.POLL = old
        return r.rows(), [x for x in r.seen if len(x) == 1], asyncio.get_running_loop().time() - t0
    return go()


def test_disconnected_stream_aborted():
    """After the client hangs up the relay stops reading and closes the upstream connection; the row has the usage
    seen so far, input from message_start and the output estimated from the text (usage_partial), and is charged."""
    rows, ends, waited = scenario(lambda r: _leave_early(r, r.key("run1")))
    assert ends == [{"closed": True}] and waited < 1.9, (ends, waited)  # the full stream takes 2 s
    assert len(rows) == 1 and rows[0]["disconnected"] and rows[0]["aborted"] and rows[0]["usage_partial"], rows
    assert rows[0]["input_tokens"] == 1000 and rows[0]["output_tokens"] >= 1 and rows[0]["cost_usd"] > 0


def test_disconnected_plain_call_aborted():
    """A non-streamed call whose client gives up (its request timeout) is stopped at once: the upstream
    sees the connection closed; no usage is known (usage_missing), nothing is charged, the reservation is released."""
    def fn(r):
        async def go():
            out = await _leave_early(r, r.key("run1"), stream=False, wait=0.5)
            return out
        return go()
    rows, ends, waited = scenario(fn)
    assert ends == [{"closed": True}] and waited < 3.0, (ends, waited)  # the answer would take 5 s
    assert len(rows) == 1 and rows[0]["disconnected"] and rows[0]["aborted"] and rows[0]["usage_missing"], rows
    assert "cost_usd" not in rows[0] and "input_tokens" not in rows[0], rows


def test_slow_answers_not_aborted():
    """A client that waits gets the whole answer (plain after 0.5 s, a 2 s stream) with the watcher
    polling every 0.1 s; the rows have the final usage and no aborted mark."""
    async def fn(r):
        old, RC.AbortOnDisconnect.POLL = RC.AbortOnDisconnect.POLL, 0.1
        try:
            a = await r.post(body=body(content="SLOWPLAIN"), key=r.key("run1"))
            b = await r.post(body=body(True, content="SLOWSTREAM"), key=r.key("run1"))
        finally:
            RC.AbortOnDisconnect.POLL = old
        return a[0], b[0], r.rows(), [x for x in r.seen if len(x) == 1]
    a, b, rows, ends = scenario(fn)
    assert a == 200 and b == 200 and ends == [{"completed": True}], (a, b, ends)
    assert len(rows) == 2 and not any(x.get("aborted") or x.get("disconnected") for x in rows), rows
    assert rows[0]["output_tokens"] == 300 and rows[1]["output_tokens"] == 300 and rows[1]["stop_reason"] == "end_turn"


def test_bindings_survive_restart():
    with tempfile.TemporaryDirectory(dir=short_tmp()) as tmp:
        async def first():
            async with Relay(tmp) as r:
                return await r.bind("runR")
        sock = asyncio.run(first())
        assert not os.path.exists(sock)  # gone with the relay ...

        async def second():
            async with Relay(tmp) as r:  # ... and back with the next one, still bound to runR
                assert os.path.exists(sock) and (os.stat(sock).st_mode & 0o777) == 0o600
                st = (await r.post(body=body(), sock=sock))[0]
                return st, r.rows()
        st, rows = asyncio.run(second())
        assert st == 200 and rows[-1]["run"] == "runR" and rows[-1]["via"] == "run-socket"
        assert (os.stat(os.path.join(tmp, "relay")).st_mode & 0o777) == 0o700


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all anthropic_relay tests passed")
