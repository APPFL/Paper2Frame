"""Unit-style test of llm_proxy.py against the stand-in server mock_llm.py (no GPU, no network beyond loopback).

  python baselines/test_llm_proxy.py        (a Python with aiohttp; or with pytest, if installed)

Checks: effort / template settings per model (gpt-oss: reasoning_effort; Gemma: chat_template_kwargs on and a sent
reasoning_effort removed when --effort is empty), --max-tokens off by default and, when on, setting the limit to exactly
N (lowered as well as raised), usage + finish_reason + max_tokens in the log for streamed and plain answers,
stream_options.include_usage forced, non-text content parts refused, a failed log write never failing the answered
request, temperature / top_p / max_tokens logged and --temperature, TCP requests need a run key, a per-run socket
charges its own run whatever URL or key it carries, only chat/completions and models are served, non-function tools
removed, raw paths with '..', '%' or '?' refused and the upstream sees only constant paths, a client that goes away
stops the upstream request (non-streamed and streamed), a slow answer to a waiting client is not stopped.
"""
import asyncio
import json
import os
import re
import sys
import tempfile

import aiohttp
from aiohttp.test_utils import TestServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_proxy  # noqa: E402
import mock_llm  # noqa: E402
import relay_common  # noqa: E402


def lines(path):
    return [json.loads(x) for x in open(path) if x.strip()]



def short_tmp():
    """$TMPDIR when a Unix socket path under it fits (AF_UNIX paths are limited to 107 bytes; a session scratch TMPDIR
    can be longer), else /tmp."""
    base = tempfile.gettempdir()
    return base if len(base) <= 40 else "/tmp"


SECRET = b"0123456789abcdef0123456789abcdef-test-secret"


async def _relay(tmp, effort, effort_models, tkw, min_max, temperature=None, window=0, mock_kw=None):
    record, log = os.path.join(tmp, "upstream.jsonl"), os.path.join(tmp, "proxy.jsonl")
    for f in (record, log):
        open(f, "w").close()
    up = TestServer(mock_llm.make_app(record, "m", **(mock_kw or {})))
    await up.start_server()
    app, gate = llm_proxy.make_app(str(up.make_url("")).rstrip("/"), log, effort, effort_models, tkw, min_max, SECRET,
                                   temperature, window)
    control = os.path.join(tmp, "relay", "relay.sock")
    runner = await relay_common.start(app, 0, control, gate)
    tcp = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
    await tcp.start()
    port = tcp._server.sockets[0].getsockname()[1]
    return up, runner, gate, port, control, record, log


async def _scenario(tmp, effort, effort_models, tkw, min_max, requests, temperature=None, window=0, mock_kw=None,
                    tok=None):
    """Start mock upstream + proxy (TCP with run1's key, and a socket bound to run1); send `requests`
    [(model, extra, stream, via_unix)]; return (chat bodies the upstream saw, proxy log rows). `tok`: a list that gets
    the /tokenize bodies the upstream saw."""
    up, runner, gate, port, control, record, log = await _relay(tmp, effort, effort_models, tkw, min_max, temperature,
                                                                window, mock_kw)
    key = relay_common.run_key(SECRET, "run1")
    sock = await asyncio.get_running_loop().run_in_executor(None, relay_common.bind_run, control, key)
    try:
        for model, extra, stream, via_unix in requests:
            body = {"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": stream, **extra}
            conn = aiohttp.UnixConnector(path=sock) if via_unix else None
            async with aiohttp.ClientSession(connector=conn) as s:
                async with s.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body,
                                  headers={} if via_unix else {"Authorization": f"Bearer {key}"}) as r:
                    assert r.status == 200, await r.text()
                    await r.read()
    finally:
        await relay_common.stop(runner, gate)
        await up.close()
    if tok is not None:
        tok.extend(x["body"] for x in lines(record) if x["path"] == "/tokenize")
    return [x["body"] for x in lines(record) if x["path"] != "/tokenize"], lines(log)


def run(effort, effort_models, tkw, min_max, requests, temperature=None, window=0, mock_kw=None, tok=None):
    with tempfile.TemporaryDirectory(dir=short_tmp()) as tmp:
        return asyncio.run(_scenario(tmp, effort, effort_models, tkw, min_max, requests, temperature, window, mock_kw,
                                     tok))


def test_gptoss_effort_and_logging():
    bodies, log = run("high", ".", None, 0, [("openai/gpt-oss-120b", {"reasoning_effort": "low", "max_tokens": 100},
                                               False, False),
                                              ("openai/gpt-oss-120b", {}, True, True)])
    assert [b["reasoning_effort"] for b in bodies] == ["high", "high"]
    assert bodies[0]["max_tokens"] == 100 and "max_tokens" not in bodies[1]  # --max-tokens off: unchanged
    assert bodies[1]["stream_options"] == {"include_usage": True}
    assert [r["finish_reason"] for r in log] == ["stop", "stop"]
    assert [r["max_tokens"] for r in log] == [100, None]
    assert all(r["prompt_tokens"] == 100 and r["completion_tokens"] == 10 for r in log)
    assert all(r["run"] == "run1" and r["effort_set"] for r in log)
    assert [r["via"] for r in log] == ["tcp", "run-socket"]
    assert log[1]["usage_requested"] is True


def test_gemma_template_kwargs_and_no_effort():
    bodies, log = run("", ".", {"enable_thinking": True}, 0,
                      [("google/gemma-4-31B-it", {"reasoning_effort": "low"}, False, False)])
    assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": True}
    assert "reasoning_effort" not in bodies[0]
    assert log[0]["effort_set"] is True and log[0]["reasoning_effort"] is None


def test_effort_models_filter():
    bodies, _ = run("high", "gpt-oss", None, 0, [("other/model", {}, False, False)])
    assert "reasoning_effort" not in bodies[0]


def test_max_tokens_exact():
    """--max-tokens N sets every chat request's limit to exactly N: a request asking 40000 is lowered, one
    asking 1000 is raised, one without a limit gets N; max_completion_tokens (or both keys) likewise."""
    bodies, log = run("high", ".", None, 32000,
                      [("openai/gpt-oss-120b", {"max_tokens": 40000}, False, False),
                       ("openai/gpt-oss-120b", {"max_tokens": 1000}, False, True),
                       ("openai/gpt-oss-120b", {}, True, False),
                       ("openai/gpt-oss-120b", {"max_completion_tokens": 50}, True, True),
                       ("openai/gpt-oss-120b", {"max_tokens": 32000, "max_completion_tokens": 64000}, False, False)],
                      window=131072)
    assert [b.get("max_tokens") for b in bodies] == [32000, 32000, 32000, None, 32000]
    assert bodies[3]["max_completion_tokens"] == 32000 and bodies[4]["max_completion_tokens"] == 32000
    assert [r["max_tokens"] for r in log] == [32000] * 5
    assert [r["max_tokens_requested"] for r in log] == [40000, 1000, None, 50, 32000]
    assert [bool(r.get("max_tokens_set")) for r in log] == [True, True, True, True, True]


def test_max_tokens_capped_by_window():
    """With --window, the limit stays within window - estimated prompt - margin (2048), never under MIN_ROOM, and is
    logged; a short prompt gets exactly N. (This is the fallback path, with the upstream's /tokenize failing; the
    exact path is test_max_tokens_exact_prompt_count.)"""
    long_msgs = [{"role": "user", "content": "x" * 300_000}]  # about 100K estimated tokens (3 characters per token)
    huge_msgs = [{"role": "user", "content": "x" * 390_000}]  # past the window by the estimate
    est = llm_proxy.prompt_estimate({"messages": long_msgs})
    bodies, log = run("high", ".", None, 32000,
                      [("openai/gpt-oss-120b", {"max_tokens": 40000}, False, False),          # short: exactly N
                       ("openai/gpt-oss-120b", {"messages": long_msgs, "max_tokens": 100}, False, False),
                       ("openai/gpt-oss-120b", {"messages": long_msgs}, False, True),
                       ("openai/gpt-oss-120b", {"messages": huge_msgs, "max_tokens": 31000}, False, False)],
                      temperature=0.2, window=131072, mock_kw={"tokenize_status": 500})
    assert all("tokenize_error" in r for r in log[1:]) and "prompt_tokens_exact" not in log[1]
    room = 131072 - est - 2048
    assert 0 < room < 32000, room
    assert bodies[0]["max_tokens"] == 32000 and "max_tokens_capped" not in log[0]
    assert bodies[1]["max_tokens"] == room and log[1]["max_tokens_capped"]["room"] == room
    assert log[1]["max_tokens_requested"] == 100 and log[1]["max_tokens"] == room
    assert bodies[2]["max_tokens"] == room and log[2]["max_tokens_requested"] is None
    assert bodies[3]["max_tokens"] == llm_proxy.MIN_ROOM and log[3]["max_tokens_capped"]["room"] < 0
    assert [b["temperature"] for b in bodies] == [0.2] * 4


def test_max_tokens_exact_prompt_count():
    """Code-heavy prompts run about 4.3 characters per token, so the 3.0 estimate alone would cut max_tokens to about
    11K at about 80K real tokens. When the estimate would cut it, the relay asks the upstream's /tokenize (vLLM's
    chat form: the settled messages, tools and chat_template_kwargs, with the generation prompt) and uses
    min(32000, window - exact - margin): at about 60K, 70K and 80K real tokens max_tokens stays 32000, and the exact
    count is in the usage row; past that the exact count still caps (about 120K: window - exact - 2048)."""
    cpt = 4.3
    sizes = [60_000, 70_000, 80_000, 120_000]
    msgs = {n: [{"role": "user", "content": "x" * int(n * cpt)}] for n in sizes}
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}},
             {"type": "web_search"}]  # the non-function tool is removed before counting, as it is before sending
    tok = []
    bodies, log = run("high", ".", None, 32000,
                      [("openai/gpt-oss-120b", {"messages": msgs[n], "max_tokens": 1000, "tools": tools}, False, n % 2 == 0)
                       for n in sizes], window=131072, mock_kw={"chars_per_token": cpt}, tok=tok)
    exact = {n: mock_llm.mock_count({"messages": msgs[n], "tools": tools[:1]}, cpt) for n in sizes}
    ests = {n: llm_proxy.prompt_estimate({"messages": msgs[n], "tools": tools}) for n in sizes}
    print("  real ~tokens -> estimate / exact / max_tokens:",
          [(n, ests[n], exact[n], b["max_tokens"]) for n, b in zip(sizes, bodies)])
    assert [b["max_tokens"] for b in bodies[:3]] == [32000, 32000, 32000]
    assert bodies[3]["max_tokens"] == 131072 - exact[120_000] - 2048 < 32000
    assert log[3]["max_tokens_capped"]["exact_prompt_tokens"] == exact[120_000]
    # 60K: the estimate leaves room for 32000 (no /tokenize call); 70K, 80K, 120K: it does not, so /tokenize is asked
    assert 131072 - ests[60_000] - 2048 >= 32000 and "prompt_tokens_exact" not in log[0]
    assert [r.get("prompt_tokens_exact") for r in log[1:]] == [exact[n] for n in sizes[1:]]
    assert all(131072 - ests[n] - 2048 < 32000 for n in sizes[1:])  # the estimate alone would have cut these
    assert "max_tokens_capped" not in log[1] and "max_tokens_capped" not in log[2]
    assert len(tok) == 3 and all(t["add_generation_prompt"] is True and t["model"] == "openai/gpt-oss-120b"
                                  and t["tools"] == tools[:1] and t["chat_template_kwargs"] == {"reasoning_effort": "high"}
                                  and t["messages"] == msgs[n] for t, n in zip(tok, sizes[1:]))


def test_include_usage_forced():
    """Every streamed request asks for usage, whatever stream_options it had; other options stay."""
    bodies, log = run("high", ".", None, 0,
                      [("openai/gpt-oss-120b", {"stream_options": {"include_usage": False}}, True, False),
                       ("openai/gpt-oss-120b", {"stream_options": {"continuous_usage_stats": True}}, True, True),
                       ("openai/gpt-oss-120b", {"stream_options": {"include_usage": True}}, True, False),
                       ("openai/gpt-oss-120b", {}, True, False),
                       ("openai/gpt-oss-120b", {}, False, False)])
    assert [b.get("stream_options") for b in bodies] == [
        {"include_usage": True}, {"continuous_usage_stats": True, "include_usage": True}, {"include_usage": True},
        {"include_usage": True}, None]
    assert [bool(r.get("usage_requested")) for r in log] == [True, True, False, True, False]
    assert all(r["prompt_tokens"] == 100 for r in log)  # every streamed answer reported its usage


def test_media_parts_refused():
    """A content part other than text (vLLM would fetch an http(s) media URL itself) is refused, 400,
    logged as refused; text parts pass."""
    async def go(tmp):
        up, runner, gate, port, control, record, log = await _relay(tmp, "high", ".", None, 0)
        k1 = relay_common.run_key(SECRET, "run1")
        sock = await asyncio.get_running_loop().run_in_executor(None, relay_common.bind_run, control, k1)
        parts = [[{"type": "image_url", "image_url": {"url": "http://example.com/a.png"}}],
                 [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}],
                 [{"image_url": {"url": "http://example.com/a.png"}}],             # no type: vLLM reads the key
                 [{"type": "video_url", "video_url": {"url": "http://example.com/v.mp4"}}],
                 [{"type": "input_audio", "input_audio": {"data": "AA", "format": "wav"}}],
                 [{"type": "file", "file": {"file_id": "f"}}],
                 [{"type": "text", "text": "look", "image_url": {"url": "http://x"}}],  # text with a media key
                 [{"type": "text", "text": "fine"}, "also fine"],
                 "plain"]
        out = []
        try:
            for i, content in enumerate(parts):
                body = {"model": "m", "messages": [{"role": "user", "content": content}]}
                conn = aiohttp.UnixConnector(path=sock) if i % 2 else None
                async with aiohttp.ClientSession(connector=conn) as s:
                    async with s.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body,
                                      headers={} if i % 2 else {"Authorization": f"Bearer {k1}"}) as r:
                        await r.read()
                        out.append(r.status)
        finally:
            await relay_common.stop(runner, gate)
            await up.close()
        return out, lines(log), lines(record)
    with tempfile.TemporaryDirectory(dir=short_tmp()) as tmp:
        out, rows, upstream = asyncio.run(go(tmp))
    assert out == [400] * 7 + [200, 200], out
    assert len(upstream) == 2  # nothing refused reached the server
    refused = [r for r in rows if r.get("refused")]
    assert len(refused) == 7 and all("only text content" in r["refused"] for r in refused), refused
    assert "image_url" in refused[0]["refused"] and "input_audio" in refused[4]["refused"]


def _hold_upstream(events, seconds=5.0):
    """A stand-in model server for the disconnect tests: it answers after `seconds` (non-streamed) or streams a chunk every
    0.05 s for `seconds`, and notes in `events` whether its client (the relay) closed the connection first."""
    def closed(request):
        t = request.transport
        return t is None or t.is_closing()

    async def chat(request):
        try:
            return await answer(request)
        except asyncio.CancelledError:  # the server cancels a handler whose connection was lost
            events.append("closed")
            raise

    async def answer(request):
        body = await request.json()
        t0 = asyncio.get_running_loop().time()
        final = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 11, "completion_tokens": 22}}
        if not body.get("stream"):
            while asyncio.get_running_loop().time() - t0 < seconds:
                if closed(request):
                    events.append("closed")
                    return aiohttp.web.Response(status=499)
                await asyncio.sleep(0.02)
            events.append("completed")
            return aiohttp.web.json_response(final)
        resp = aiohttp.web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        try:
            while asyncio.get_running_loop().time() - t0 < seconds:
                if closed(request):
                    raise ConnectionResetError
                chunk = {"choices": [{"index": 0, "delta": {"content": "y" * 200}, "finish_reason": None}]}
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
                await asyncio.sleep(0.05)
            last = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": final["usage"]}
            await resp.write(f"data: {json.dumps(last)}\n\ndata: [DONE]\n\n".encode())
            await resp.write_eof()
        except (ConnectionError, RuntimeError):
            events.append("closed")
            return resp
        events.append("completed")
        return resp
    app = aiohttp.web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    return app


async def _hold_case(tmp, stream, client_wait, seconds=5.0):
    """Relay in front of _hold_upstream; the client gives up after `client_wait` s (None: reads the whole answer).
    Returns (client status or None, upstream events, relay log rows, seconds until the upstream saw the close)."""
    old = relay_common.AbortOnDisconnect.POLL
    relay_common.AbortOnDisconnect.POLL = 0.1
    events = []
    up = TestServer(_hold_upstream(events, seconds))
    await up.start_server()
    log = os.path.join(tmp, "proxy.jsonl")
    app, gate = llm_proxy.make_app(str(up.make_url("")).rstrip("/"), log, "high", ".", None, 0, SECRET)
    runner = await relay_common.start(app, 0, os.path.join(tmp, "relay", "relay.sock"), gate)
    tcp = aiohttp.web.TCPSite(runner, "127.0.0.1", 0)
    await tcp.start()
    port = tcp._server.sockets[0].getsockname()[1]
    status, t0 = None, asyncio.get_running_loop().time()
    try:
        timeout = aiohttp.ClientTimeout(total=client_wait) if client_wait else None
        try:
            async with aiohttp.ClientSession(timeout=timeout) as s:
                async with s.post(f"http://127.0.0.1:{port}/v1/chat/completions",
                                  json={"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                        "stream": stream},
                                  headers={"Authorization": f"Bearer {relay_common.run_key(SECRET, 'run1')}"}) as r:
                    status = r.status
                    await r.read()
        except asyncio.TimeoutError:
            pass  # the client's request timeout: it closes its connection
        for _ in range(200):
            if events and os.path.exists(log) and lines(log):
                break
            await asyncio.sleep(0.05)
        waited = asyncio.get_running_loop().time() - t0
    finally:
        await relay_common.stop(runner, gate)
        await up.close()
        relay_common.AbortOnDisconnect.POLL = old
    return status, events, lines(log), waited


def test_disconnect_aborts_upstream():
    """A client that goes away (here: its request timeout) before the answer is complete makes the relay close the
    upstream connection at once, non-streamed and streamed; the row has disconnected and aborted, and no usage
    (usage_missing)."""
    for stream in (False, True):
        with tempfile.TemporaryDirectory(dir=short_tmp()) as tmp:
            status, events, rows, waited = asyncio.run(_hold_case(tmp, stream, client_wait=0.5, seconds=5.0))
        assert events == ["closed"], (stream, events)
        assert waited < 3.0, (stream, waited)  # well before the 5 s answer
        assert len(rows) == 1 and rows[0]["disconnected"] and rows[0]["aborted"], rows
        assert rows[0]["usage_missing"] and "prompt_tokens" not in rows[0], rows


def test_slow_answer_not_aborted():
    """A client that waits gets the whole answer, streamed or not, however long the upstream takes; the
    watcher (polling every 0.1 s here) never stops it."""
    for stream in (False, True):
        with tempfile.TemporaryDirectory(dir=short_tmp()) as tmp:
            status, events, rows, _ = asyncio.run(_hold_case(tmp, stream, client_wait=None, seconds=1.0))
        assert status == 200 and events == ["completed"], (stream, status, events)
        assert len(rows) == 1 and not rows[0].get("aborted") and not rows[0].get("disconnected"), rows
        assert rows[0]["prompt_tokens"] == 11 and rows[0]["completion_tokens"] == 22, rows


def test_log_write_failure_keeps_the_answer():
    """A usage row that cannot be written (here: ENOSPC from /dev/full) is counted and kept in relay_errors.jsonl; the
    request it belongs to is still answered."""
    async def go(tmp):
        up, runner, gate, port, control, record, log = await _relay(tmp, "high", ".", None, 0)
        os.dup2(os.open("/dev/full", os.O_WRONLY), gate.log.fd)  # every write to the usage log now fails
        k1 = relay_common.run_key(SECRET, "run1")
        out = []
        try:
            for stream in (False, True):
                async with aiohttp.ClientSession() as s:
                    async with s.post(f"http://127.0.0.1:{port}/v1/chat/completions",
                                      json={"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                            "stream": stream}, headers={"Authorization": f"Bearer {k1}"}) as r:
                        out.append((r.status, len(await r.read()) > 0))
        finally:
            await relay_common.stop(runner, gate)
            await up.close()
        return out, gate.log.errors, lines(os.path.join(tmp, "relay_errors.jsonl"))
    with tempfile.TemporaryDirectory(dir=short_tmp()) as tmp:
        out, errors, lost = asyncio.run(go(tmp))
    assert out == [(200, True), (200, True)], out
    assert errors == 2 and len(lost) == 2 and json.loads(lost[0]["lost_row"])["run"] == "run1", lost


def test_socket_path_convention():
    assert re.search(r"/runs_local/\.relay/8101/relay\.sock$", relay_common.socket_path("/x/v3", 8101))


def test_sampling_settings_logged_and_temperature_option():
    bodies, log = run("high", ".", None, 0, [("openai/gpt-oss-120b", {"temperature": 0.2, "top_p": 0.9,
                                                                      "max_tokens": 64}, False, False),
                                              ("openai/gpt-oss-120b", {}, False, True)])
    assert [(r["temperature"], r["top_p"], r["max_tokens"]) for r in log] == [(0.2, 0.9, 64), (None, None, None)]
    assert "temperature" not in bodies[1]  # off by default: nothing set
    bodies, log = run("high", ".", None, 0, [("openai/gpt-oss-120b", {"temperature": 0.2}, False, False),
                                              ("openai/gpt-oss-120b", {}, False, True)], temperature=1.0)
    assert [b["temperature"] for b in bodies] == [1.0, 1.0]
    assert [r["temperature"] for r in log] == [1.0, 1.0] and [r["temperature_set_from"] for r in log] == [0.2, None]


def test_access_and_allowlist():
    async def go(tmp):
        up, runner, gate, port, control, record, log = await _relay(tmp, "high", ".", None, 0)
        k1, k2 = relay_common.run_key(SECRET, "run1"), relay_common.run_key(SECRET, "run2")
        sock = await asyncio.get_running_loop().run_in_executor(None, relay_common.bind_run, control, k1)
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}},
                          {"type": "web_search_preview"}]}
        out = []
        try:
            for method, path, key, via in [("POST", "/v1/chat/completions", None, None),        # no key: 401
                                           ("POST", "/v1/chat/completions", "EMPTY", None),     # placeholder: 401
                                           ("POST", "/v1/chat/completions", k2, sock),          # run1's socket
                                           ("POST", "/r/run2/v1/chat/completions", k1, None),   # run1's key
                                           ("GET", "/v1/models", k1, None),
                                           ("GET", "/v1/models", None, sock),
                                           ("POST", "/v1/completions", k1, None),               # not allowed
                                           ("POST", "/v1/responses", None, sock),               # not allowed
                                           ("POST", "/v1/embeddings", k1, None),                # not allowed
                                           ("DELETE", "/v1/models/m", k1, None)]:               # not allowed
                conn = aiohttp.UnixConnector(path=via) if via else None
                h = {"Authorization": f"Bearer {key}"} if key else {}
                async with aiohttp.ClientSession(connector=conn) as s:
                    async with s.request(method, f"http://127.0.0.1:{port}{path}", headers=h,
                                         json=body if method == "POST" else None) as r:
                        await r.read()
                        out.append(r.status)
        finally:
            await relay_common.stop(runner, gate)
            await up.close()
        return out, lines(log), [x["body"] for x in lines(record)]
    with tempfile.TemporaryDirectory(dir=short_tmp()) as tmp:
        out, rows, bodies = asyncio.run(go(tmp))
    assert out == [401, 401, 200, 200, 200, 200, 404, 404, 404, 404], out
    used = [r for r in rows if not r.get("refused")]
    assert [r["run"] for r in used] == ["run1", "run1"] and used[1]["url_run"] == "run2"
    assert used[0]["stripped_tools"] == ["web_search_preview"]
    assert all(len(b["tools"]) == 1 for b in bodies)
    refused = [r for r in rows if r.get("refused")]
    assert [r["status"] for r in refused] == [401, 401, 404, 404, 404, 404]


def test_paths_refused_and_upstream_constant():
    """'..', '%' and '?' in the raw path are refused (400) before the allowlist; a model id must match
    MODEL_ID; the upstream sees only the constant paths."""
    async def go(tmp):
        up, runner, gate, port, control, record, log = await _relay(tmp, "high", ".", None, 0)
        k1 = relay_common.run_key(SECRET, "run1")
        body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()
        out = []
        try:
            for method, path in [("POST", "/v1/chat/completions"), ("POST", "/v1/../v1/chat/completions"),
                                 ("POST", "/v1/chat/completions/.."), ("POST", "/v1/chat%2Fcompletions"),
                                 ("POST", "/v1/chat/completions?api-version=1"), ("GET", "/v1/models/..%2F..%2Fadmin"),
                                 ("GET", "/v1/models/a/b/c"), ("GET", "/v1/models/openai/gpt-oss-120b"),
                                 ("GET", "/v1/models/-x"), ("GET", "/v1/models")]:
                rd, wr = await asyncio.open_connection("127.0.0.1", port)
                data = body if method == "POST" else b""
                wr.write((f"{method} {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {k1}\r\n"
                          f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\nConnection: close\r\n\r\n"
                          ).encode() + data)
                await wr.drain()
                line = await rd.readline()
                await rd.read()
                wr.close()
                out.append(int(line.split()[1]))
        finally:
            await relay_common.stop(runner, gate)
            await up.close()
        return out, lines(log)
    with tempfile.TemporaryDirectory(dir=short_tmp()) as tmp:
        out, rows = asyncio.run(go(tmp))
    # the mock upstream answers /v1/models/<id> with 404 (it serves only the list): the relay passed it through
    assert out == [200, 400, 400, 400, 400, 400, 404, 404, 404, 200], out
    refused = [r for r in rows if r.get("refused")]
    assert [r["status"] for r in refused] == [400, 400, 400, 400, 400, 404, 404], refused
    assert llm_proxy.upstream_path("GET", "/v1/models/openai/gpt-oss-120b") == "/v1/models/openai/gpt-oss-120b"
    assert llm_proxy.upstream_path("POST", "/v1/models") is None


def test_gateway_cache_write_cost():
    """Prompt-cache writes are read from the usual gateway fields and charged at the cache_write price when the price
    row has one (else at the input price)."""
    prices = {"input": 2.0, "output": 12.0, "cached": 0.2, "cache_write": 2.5}
    for usage in ({"prompt_tokens": 1000, "completion_tokens": 10,
                   "prompt_tokens_details": {"cached_tokens": 300, "cache_write_tokens": 500}},
                  {"prompt_tokens": 1000, "completion_tokens": 10, "cache_read_input_tokens": 300,
                   "cache_creation_input_tokens": 500},
                  {"prompt_tokens": 1000, "completion_tokens": 10,
                   "prompt_tokens_details": {"cached_tokens": 300, "cache_creation_tokens": 500}}):
        u = llm_proxy.usage_of({"usage": usage})
        assert u["cached_tokens"] == 300 and u["cache_write_tokens"] == 500, u
        want = (200 * 2.0 + 300 * 0.2 + 500 * 2.5 + 10 * 12.0) / 1e6
        assert abs(llm_proxy.gateway_cost(prices, u) - want) < 1e-9, (u, llm_proxy.gateway_cost(prices, u))
    # no cache_write price: the written tokens cost the input price
    u = llm_proxy.usage_of({"usage": {"prompt_tokens": 1000, "completion_tokens": 10,
                                      "prompt_tokens_details": {"cached_tokens": 300, "cache_write_tokens": 500}}})
    old = {"input": 2.0, "output": 12.0, "cached": 0.2}
    assert abs(llm_proxy.gateway_cost(old, u) - (700 * 2.0 + 300 * 0.2 + 10 * 12.0) / 1e6) < 1e-9
    # a gateway that reports cached/written apart from prompt_tokens: prompt_tokens is the uncached part
    u = {"prompt_tokens": 100, "completion_tokens": 0, "cached_tokens": 300, "cache_write_tokens": 500}
    assert abs(llm_proxy.gateway_cost(prices, u) - (100 * 2.0 + 300 * 0.2 + 500 * 2.5) / 1e6) < 1e-9
    # no cache fields at all: nothing changes (no cache_write_tokens key in the row)
    u = llm_proxy.usage_of({"usage": {"prompt_tokens": 10, "completion_tokens": 5}})
    assert "cache_write_tokens" not in u and u["cached_tokens"] is None
    # the reservation prices the input at max(input, cache_write)
    pay = {"messages": [{"role": "user", "content": "x" * 250}], "max_tokens": 100}
    n = llm_proxy.input_estimate(pay)
    assert abs(llm_proxy.reserve_usd(prices, pay) - (n * 2.5 + 100 * 12.0) / 1e6) < 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("all llm_proxy tests passed")
