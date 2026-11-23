"""Relay between every system under test (Paper2Frame, direct, the baselines) and the local vLLM server.

  python llm_proxy.py --listen 8100 --unix runs_local/.relay/8100/relay.sock --secret-file runs_local/.relay/8100/secret \
      --upstream http://127.0.0.1:8000 --log logs/proxy_usage.jsonl

Who may call, and as which run, is relay_common.py's: TCP 127.0.0.1:<port> and the control socket take a request only
with a valid run key (the pipeline arms send it as their API key, base URL http://127.0.0.1:<port>/v1), and a
baseline's sandbox reaches the relay only through a socket bound to its own run (run_baseline.py asks for it), so each
request is logged under the run it belongs to, whatever its URL says. Only POST /v1/chat/completions and
GET /v1/models[/<id>] are served; everything else, and every request without a valid key, is refused and logged (a row
with "refused"). A path with '%', '..' or a query ('?') is refused, and the upstream URL is --upstream plus a constant
path (a model id only when it matches MODEL_ID), never the request's path. Tools other than plain functions are removed
(stripped_tools).
The relay otherwise does these things only:
  - it sets the same model settings for every system: for models matching --effort-models, `reasoning_effort` is set
    to --effort (Paper2Frame and direct already send "high"; Paper2Code sends none and DeepCode's config sends "low");
    --template-kwargs is merged into `chat_template_kwargs` for those models (Gemma 4: {"enable_thinking": true}, its
    reasoning switch), and with an empty --effort a `reasoning_effort` a system sent is removed (no effort levels);
  - with --max-tokens N (off by default; the local launchers pass 32000), every chat request's output limit is set to
    exactly N, lowered as well as raised: max_tokens, or max_completion_tokens, or both, whichever the request uses
    (max_tokens when it has none). vLLM rejects a request whose prompt plus max_tokens exceeds the served window, so
    with --window W (the served max_model_len; 0 = unknown, no cap) the limit is at most W - estimated prompt tokens -
    --window-margin (prompt estimated from the characters of the messages and tools, CHARS_PER_TOKEN, on the high
    side), and never under MIN_ROOM; a capped limit is logged (`max_tokens_capped` in the usage row, and a line on
    stderr). The estimate (3 characters per token) is far too high for code-heavy prompts (about 4.3), so whenever it
    would put the limit under N, the relay asks the upstream's own /tokenize (vLLM; the settled request's messages,
    tools and chat_template_kwargs, chat template applied) for the exact prompt count and uses
    min(N, W - exact - margin) instead; the count is logged (`prompt_tokens_exact`); when /tokenize fails the estimate
    is used (`tokenize_error` in the row);
  - with --temperature T (off by default; the local launchers pass 0.2), every request's temperature is set to T;
  - no media: a chat request whose messages carry any content part other than text (image_url, input_image,
    video_url, audio_url, input_audio, file, *_embeds, ... or a part with such a key) is refused (400, logged with
    "refused"): vLLM would fetch an http(s) media URL itself, a way out of the baselines' sandbox through the model.
    vLLM is also started with no media allowed;
  - it records the token usage the server reports (one JSON line per request, with the finish_reason, and the
    temperature, top_p and max_tokens the request finally carried, None when absent = the server's default), so that
    systems that do not report their own token counts are measured the same way as the others. Every streamed request
    asks for usage (stream_options.include_usage is set to true whatever the request had; a final chunk without
    choices, as the OpenAI API sends). When the client goes away before the answer is complete, streamed or not, the
    upstream request is stopped at once (relay_common.AbortOnDisconnect: the upstream connection is closed, so vLLM
    stops generating) and the row is logged with disconnected=true and aborted=true; its usage is then usually missing
    (usage_missing=true when no usage arrived; in gateway mode an aborted stream is charged the estimate as any answer
    without usage, an aborted non-streamed call is not charged);
  - its usage log is relay_common.SafeLog: a row that cannot be written (full disk) never turns an answered request
    into an error; it is counted, printed on stderr and kept in relay_errors.jsonl when possible.
Requests and responses are otherwise passed through unchanged (streaming included).

Gateway mode (every option below is off by default): an OpenAI-compatible API gateway in front of an API model
(GPT-5.6-Terra, Gemini 3.5 Flash):
  - --gateway-env FILE: KEY=VALUE lines, read only by this process (the file must not be readable by group or others):
    GATEWAY_BASE_URL (the gateway's OpenAI base URL, e.g. http://host:port/v1; a trailing /v1 is removed, the relay adds
    /v1/chat/completions), GATEWAY_API_KEY (optional; sent as "Authorization: Bearer <key>", or as the raw value of the
    header GATEWAY_AUTH_HEADER when that is set), GATEWAY_EXTRA_HEADERS (optional JSON object of further headers); the
    environment's HTTP(S)_PROXY / NO_PROXY apply to the gateway connection (aiohttp trust_env), as they do for curl;
  - --force-model M: every chat request is sent for model M (the name the system sent is logged as model_requested);
  - --drop-sampling: temperature and top_p are removed from every request (API reasoning models take no temperature),
    logged as sampling_removed;
  - --limit-key max_tokens|max_completion_tokens: --max-tokens is sent under this key only (any other limit key the
    system sent is removed); default "request" = the key(s) the request used;
  - --drop-effort: reasoning_effort is removed from every request; --merge-json JSON: an object merged into every chat
    request (e.g. a provider's own reasoning switch when reasoning_effort is not accepted);
  - --cache-marks: Anthropic cache breakpoints are added to every chat request (cache_marks);
  - --prices JSON {"input", "output", "cached"[, "cache_write"]} (USD per million tokens) and --run-cap USD: each usage
    row gets cost_usd = (prompt - cached - written) x input + cached x cached-price + written x cache-write price +
    output x output, where output is completion_tokens, or total_tokens - prompt_tokens when that is larger (a gateway
    that leaves thinking out of completion_tokens). "written" are the prompt-cache write tokens when the gateway
    reports them (cache_write_tokens in the row; read generically from usage prompt_tokens_details.cache_write_tokens /
    cache_creation_tokens / cache_creation_input_tokens or a top-level cache_creation_input_tokens) and are charged at
    the row's cache_write price when it has one (else at the input price); cached reads also come from a top-level
    cache_read_input_tokens when prompt_tokens_details has none. Cached and written tokens are taken to be part of
    prompt_tokens (as OpenAI-compatible gateways report Anthropic usage); when prompt_tokens is smaller than their sum
    (a gateway that reports them apart), the uncached part is prompt_tokens itself. The reservation of a call prices
    its input at max(input, cache_write); a 200 answer without usage is charged an estimate (usage_estimated). A call
    is admitted only when the run's spend, the reservations of its calls in flight and its own reservation (max_tokens
    at the output price plus the request's JSON characters / 2.5 x 1.15 + 256 tokens at the input price, as
    anthropic_relay.py) fit under --run-cap; otherwise it is refused with HTTP 400 "This run reached its cost cap of
    N USD" (core/agent.py is_cost_cap, run_baseline.py capped_requests), logged with capped=true. Spend per run is read
    back from the log at start;
  - --restore-extras: fields a model attaches to an assistant message or to its tool calls beyond the standard ones
    (Gemini's OpenAI-compatible tool calls carry extra_content with a thought signature that must come back on the
    next request) are remembered per run (by tool-call id, or by name + arguments when the id is empty) and put back
    into later requests whose assistant messages lack them (counted as extras_restored). The systems' own clients
    (Paper2Frame's agent loop among them) rebuild assistant messages from the standard fields only.
"""
import argparse
import asyncio
import collections
import copy
import hashlib
import json
import os
import re
import stat
import sys
import time

from aiohttp import ClientSession, ClientTimeout, web

import relay_common

HOP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive", "accept-encoding", "x-api-key",
       "authorization"}
RESP_HOP = HOP | {"content-encoding"}  # aiohttp hands the body over decompressed (a gateway may compress)
LIMIT_KEYS = ("max_tokens", "max_completion_tokens")
MIN_ROOM = 1024  # the window cap never sets the limit under this (the prompt estimate is on the high side)
TEXT_PARTS = {"text", "refusal"}  # the content part types passed on
MEDIA_KEYS = {"image_url", "input_image", "image", "image_pil", "image_embeds", "audio_url", "input_audio", "audio",
              "audio_embeds", "video_url", "video", "video_embeds", "file", "file_url", "file_id", "file_data", "url"}
CHARS_PER_TOKEN = 3.0  # for the window cap only: fewer characters per token than code and prose usually have, so the
#                        prompt is overestimated and the raised limit stays inside the window


def prompt_estimate(payload):
    """Estimated prompt tokens of a chat request (messages and tools as JSON; on the high side)."""
    return int(len(json.dumps([payload.get("messages") or "", payload.get("tools") or []], ensure_ascii=False))
               / CHARS_PER_TOKEN)


# a model id as vLLM serves it ("openai/gpt-oss-120b", "google/gemma-4-31B-it"): one or two plain segments
MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}(/[A-Za-z0-9][A-Za-z0-9._-]{0,127})?")


def media_parts(payload):
    """The content parts of a chat request's messages that are not plain text: a part passes only when it is a
    string or a dict whose type is text/refusal (or absent) and that has none of MEDIA_KEYS (vLLM also reads a
    part without a type by its keys)."""
    bad = []
    for m in payload.get("messages") or []:
        content = m.get("content") if isinstance(m, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, str):
                continue
            if not isinstance(part, dict) or part.get("type", "text") not in TEXT_PARTS or set(part) & MEDIA_KEYS:
                bad.append(str(part.get("type") if isinstance(part, dict) else type(part).__name__))
    return bad


def upstream_path(method, path):
    """The upstream path for an allowed request, built from constants and a model id matching MODEL_ID (never the
    request's own path); None when the request is not allowed."""
    if method == "POST" and path == "/v1/chat/completions":
        return "/v1/chat/completions"
    if method == "GET" and path == "/v1/models":
        return "/v1/models"
    if method == "GET" and path.startswith("/v1/models/") and MODEL_ID.fullmatch(path[len("/v1/models/"):]):
        return "/v1/models/" + MODEL_ID.fullmatch(path[len("/v1/models/"):]).group(0)
    return None


def allowed(method, path):
    return upstream_path(method, path) is not None


CACHE_WRITE_FIELDS = ("cache_write_tokens", "cache_creation_tokens", "cache_creation_input_tokens")


def usage_of(obj):
    u = (obj or {}).get("usage") or {}
    details = u.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    if cached is None:  # a gateway passing the Anthropic field through at the top level
        cached = u.get("cache_read_input_tokens")
    out = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
           "cached_tokens": cached} if u else None
    if out is not None:  # also what an API gateway reports beside them (absent from vLLM: not logged)
        if u.get("total_tokens") is not None:
            out["total_tokens"] = u.get("total_tokens")
        written = next((v for v in [details.get(k) for k in CACHE_WRITE_FIELDS] + [u.get("cache_creation_input_tokens")]
                        if v is not None), None)
        if written is not None:  # prompt-cache writes, when the gateway reports them
            out["cache_write_tokens"] = written
        reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if reasoning is not None:
            out["reasoning_tokens"] = reasoning
    return out


# ---- gateway mode (module docstring) --------------------------------------------------------------------------------
INPUT_CHARS_PER_TOKEN, INPUT_MARGIN, INPUT_OVERHEAD = 2.5, 1.15, 256  # the reservation's input estimate
# fields of an assistant message / of a tool call that every OpenAI-compatible client sends back on its own (or must
# not: reasoning text), so they are never "restored"
STD_MSG_KEYS = {"role", "content", "tool_calls", "refusal", "annotations", "audio", "function_call", "reasoning",
                "reasoning_content", "name", "tool_call_id", "index"}
STD_CALL_KEYS = {"id", "type", "function", "index"}
EXTRAS_PER_RUN = 50000  # remembered extra-field entries per run (oldest dropped first)


def load_gateway_env(path):
    """{"url", "headers"} from a KEY=VALUE file readable by its owner only (module docstring). The key never leaves
    this process except as the upstream's auth header."""
    st = os.stat(path)
    if st.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SystemExit(f"{path} is readable by group or others (mode {stat.S_IMODE(st.st_mode):o}); chmod 600 it")
    env = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k.startswith("export "):
            k = k[len("export "):].strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        env[k] = v
    url = env.get("GATEWAY_BASE_URL", "").rstrip("/")
    if not url:
        raise SystemExit(f"{path} has no GATEWAY_BASE_URL")
    if url.endswith("/v1"):
        url = url[:-3]
    headers = {}
    if env.get("GATEWAY_EXTRA_HEADERS"):
        headers.update({str(k): str(v) for k, v in json.loads(env["GATEWAY_EXTRA_HEADERS"]).items()})
    key = env.get("GATEWAY_API_KEY", "")
    if key:
        name = env.get("GATEWAY_AUTH_HEADER", "") or "Authorization"
        headers[name] = f"Bearer {key}" if name.lower() == "authorization" else key
    return {"url": url, "headers": headers}


def output_billed(u):
    """Output tokens to charge: completion_tokens, or total - prompt when that is larger (thinking left out of
    completion_tokens by a gateway)."""
    out = u.get("completion_tokens") or 0
    if u.get("total_tokens") is not None and u.get("prompt_tokens") is not None:
        out = max(out, (u.get("total_tokens") or 0) - (u.get("prompt_tokens") or 0))
    return out


def gateway_cost(prices, u):
    """USD of one call from its usage row fields (module docstring)."""
    prompt, cached, written = (u.get("prompt_tokens") or 0, u.get("cached_tokens") or 0,
                               u.get("cache_write_tokens") or 0)
    uncached = prompt - cached - written if prompt >= cached + written else prompt
    return round((uncached * prices["input"] + cached * prices.get("cached", prices["input"])
                  + written * prices.get("cache_write", prices["input"])
                  + output_billed(u) * prices["output"]) / 1e6, 6)


def input_estimate(payload):
    return int(len(json.dumps([payload.get("messages") or "", payload.get("tools") or []], ensure_ascii=False))
               / INPUT_CHARS_PER_TOKEN * INPUT_MARGIN) + INPUT_OVERHEAD


def reserve_usd(prices, payload):
    """The most a call in flight is taken to cost until it ends: every output token it may produce at the output
    price plus its estimated input at the full input price."""
    limit = next((payload[k] for k in LIMIT_KEYS if payload.get(k) is not None), 0) or 0
    price_in = max(prices["input"], prices.get("cache_write", 0))  # a call may write the cache
    return (input_estimate(payload) * price_in + int(limit) * prices["output"]) / 1e6


def call_key(call):
    """The key an assistant tool call's extra fields are remembered under: its id, or its name and arguments."""
    if not isinstance(call, dict):
        return None
    if call.get("id"):
        return "id:" + str(call["id"])
    f = call.get("function") or {}
    return "fa:" + hashlib.sha256(json.dumps([f.get("name"), f.get("arguments")]).encode()).hexdigest()


def message_key(msg):
    calls = msg.get("tool_calls") or []
    if calls:
        return "msg:" + "|".join(str(call_key(c)) for c in calls)
    return "txt:" + hashlib.sha256(str(msg.get("content") or "").encode()).hexdigest()


class Extras:
    """Per run: the extra fields the model attached to its assistant messages and tool calls (module docstring)."""

    def __init__(self):
        self.runs = {}

    def _of(self, run):
        return self.runs.setdefault(run, collections.OrderedDict())

    def remember(self, run, msg):
        """msg: an assistant message as the model sent it (non-streamed, or assembled from a stream). Returns how
        many entries were stored."""
        if not isinstance(msg, dict):
            return 0
        store, n = self._of(run), 0
        for c in msg.get("tool_calls") or []:
            extra = {k: v for k, v in c.items() if k not in STD_CALL_KEYS} if isinstance(c, dict) else {}
            if extra and call_key(c):
                store[call_key(c)] = extra
                n += 1
        extra = {k: v for k, v in msg.items() if k not in STD_MSG_KEYS}
        if extra:
            store[message_key(msg)] = extra
            n += 1
        while len(store) > EXTRAS_PER_RUN:
            store.popitem(last=False)
        return n

    def restore(self, run, payload):
        """Put remembered fields back into the request's assistant messages where they are missing; returns how many
        fields were added."""
        store = self.runs.get(run)
        if not store:
            return 0
        n = 0
        for m in payload.get("messages") or []:
            if not (isinstance(m, dict) and m.get("role") == "assistant"):
                continue
            for c in m.get("tool_calls") or []:
                for k, v in (store.get(call_key(c)) or {}).items():
                    if k not in c:
                        c[k] = v
                        n += 1
            for k, v in (store.get(message_key(m)) or {}).items():
                if k not in m:
                    m[k] = v
                    n += 1
        return n


class StreamMessage:
    """Assembles the assistant message of a streamed answer (role, content, tool calls by index, any other fields)
    from its SSE lines, for Extras.remember."""

    def __init__(self):
        self.partial, self.msg, self.calls = b"", {}, {}

    def feed(self, chunk):
        data = self.partial + chunk
        lines = data.split(b"\n")
        self.partial = lines.pop()
        for line in lines:
            line = line.strip()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            try:
                obj = json.loads(line[5:].strip())
                delta = obj["choices"][0].get("delta") or {}
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                continue
            for k, v in delta.items():
                if k == "tool_calls":
                    for c in v or []:
                        if not isinstance(c, dict):
                            continue
                        cur = self.calls.setdefault(c.get("index", len(self.calls)), {"function": {}})
                        for ck, cv in c.items():
                            if ck == "function" and isinstance(cv, dict):
                                for fk, fv in cv.items():
                                    if fk == "arguments":
                                        cur["function"]["arguments"] = cur["function"].get("arguments", "") + (fv or "")
                                    elif fv is not None:
                                        cur["function"][fk] = fv
                            elif ck != "index" and cv is not None:
                                cur[ck] = cv
                elif k == "content":
                    self.msg["content"] = self.msg.get("content", "") + (v or "")
                elif v is not None:
                    self.msg[k] = v

    def message(self):
        msg = dict(self.msg)
        if self.calls:
            msg["tool_calls"] = [self.calls[i] for i in sorted(self.calls, key=lambda x: (str(type(x)), x))]
        return msg


def finish_of(obj):
    """finish_reason of the first choice."""
    choices = (obj or {}).get("choices") or []
    if choices and isinstance(choices[0], dict) and choices[0].get("finish_reason"):
        return choices[0]["finish_reason"]
    return None


def tokenize_body(payload):
    """The vLLM /tokenize request (vLLM 0.30.0 TokenizeChatRequest) for a settled chat request: its messages, tools and
    chat_template_kwargs, with the generation prompt, as the chat completion renders them."""
    body = {"model": payload.get("model"), "messages": payload.get("messages") or [], "add_generation_prompt": True}
    if payload.get("tools"):
        body["tools"] = payload["tools"]
    kw = dict(payload.get("chat_template_kwargs") or {})
    if payload.get("reasoning_effort") and "reasoning_effort" not in kw:
        kw["reasoning_effort"] = payload["reasoning_effort"]  # gpt-oss's template reads it (a few tokens)
    if kw:
        body["chat_template_kwargs"] = kw
    return body


def deep_merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            deep_merge(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)


def gateway_before(payload, rec, gw):
    """Gateway mode, before settle(): the model name and the removal of a system's own reasoning_effort."""
    changed = False
    if gw.get("force_model") and payload.get("model") != gw["force_model"]:
        rec["model_requested"] = payload.get("model")
        payload["model"] = gw["force_model"]
        changed = True
    if gw.get("drop_effort") and payload.pop("reasoning_effort", None) is not None:
        rec["effort_removed"] = True
        changed = True
    return changed


CACHE_MARK = {"type": "ephemeral"}


def cache_marks(messages):
    """Gateway mode, --cache-marks: Anthropic cache breakpoints in an OpenAI-format request, placed as
    core/anthropic_chat.py mark_cache places them on the native API: the system message, the last assistant message
    with text, and the last message (3 of the 4 the Claude API allows). Without them a gateway in front of a Claude
    model caches only a fixed prefix and the growing conversation is billed uncached every turn. A string content
    becomes one text part carrying the mark; in a list the last text part gets it. The text itself is unchanged.
    Returns how many marks were placed."""
    def mark(m):
        c = m.get("content")
        if isinstance(c, str) and c:
            m["content"] = [{"type": "text", "text": c, "cache_control": CACHE_MARK}]
            return 1
        if isinstance(c, list):
            for i in range(len(c) - 1, -1, -1):
                if isinstance(c[i], dict) and c[i].get("type") == "text" and c[i].get("text"):
                    c[i] = dict(c[i], cache_control=CACHE_MARK)
                    return 1
        return 0
    if not isinstance(messages, list) or not messages:
        return 0
    targets = [m for m in messages if isinstance(m, dict) and m.get("role") == "system"][:1]
    last_text = next((m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "assistant"
                      and m.get("content")), None)
    for m in ([last_text] if last_text is not None else []) + [messages[-1]]:
        if isinstance(m, dict) and all(m is not t for t in targets):
            targets.append(m)
    return sum(mark(m) for m in targets)


def gateway_after(payload, rec, gw):
    """Gateway mode, after settle(): the limit key, no sampling settings, the merged object, the cache marks; rec
    updated to what is sent."""
    changed = False
    if gw.get("cache_marks"):
        n = cache_marks(payload.get("messages"))
        if n:
            rec["cache_marks"] = n
            changed = True
    key = gw.get("limit_key") or "request"
    if key != "request":
        value = next((payload[k] for k in LIMIT_KEYS if payload.get(k) is not None), None)
        for k in LIMIT_KEYS:
            if k != key and k in payload:
                payload.pop(k)
                changed = True
        if value is not None and payload.get(key) != value:
            payload[key] = value
            changed = True
        rec["limit_key"] = key
    if gw.get("drop_sampling"):
        gone = {k: payload.pop(k) for k in ("temperature", "top_p") if k in payload}
        if gone:
            rec["sampling_removed"] = gone
            changed = True
    if gw.get("merge"):
        deep_merge(payload, gw["merge"])
        rec["merged"] = True
        changed = True
    rec["max_tokens"] = next((payload[k] for k in LIMIT_KEYS if payload.get(k) is not None), None)
    rec["temperature"] = payload.get("temperature")
    rec["top_p"] = payload.get("top_p")
    rec["reasoning_effort"] = payload.get("reasoning_effort")
    return changed


def settle(payload, tail, rec, effort, effort_re, template_kwargs=None, max_tokens=0, temperature=None, window=0,
           window_margin=2048, prompt_tokens=None):
    """The same model settings for every system (module docstring). Changes `payload` in place; returns True when it
    changed it. Notes what was changed in `rec`. `prompt_tokens`: the exact prompt count from the upstream's
    /tokenize, used for the window cap instead of the estimate."""
    model = payload.get("model")
    changed = False
    if effort and model and effort_re.search(str(model)) and payload.get("reasoning_effort") != effort:
        payload["reasoning_effort"] = effort
        changed = True
    if template_kwargs and model and effort_re.search(str(model)):  # a model whose reasoning is a template switch
        kw = dict(payload.get("chat_template_kwargs") or {})
        if any(kw.get(k) != v for k, v in template_kwargs.items()):
            payload["chat_template_kwargs"] = {**kw, **template_kwargs}
            changed = True
        if not effort and payload.pop("reasoning_effort", None) is not None:  # no effort levels for this model
            changed = True
    rec["effort_set"] = changed
    if max_tokens and tail.endswith("completions"):
        keys = [k for k in LIMIT_KEYS if payload.get(k) is not None] or ["max_tokens"]
        want = max_tokens
        if window:  # never past the served window (vLLM refuses prompt + max_tokens > max_model_len)
            est = prompt_estimate(payload) if prompt_tokens is None else prompt_tokens
            room = window - est - window_margin
            if room < want:
                rec["max_tokens_capped"] = {"wanted": want, "room": room,
                                            ("est_prompt_tokens" if prompt_tokens is None else "exact_prompt_tokens"): est,
                                            "window": window, "margin": window_margin, "floor": MIN_ROOM}
                print(f"llm_proxy: max_tokens capped by the window: wanted {want}, room {room} (window "
                      f"{window}, {'est.' if prompt_tokens is None else 'exact'} prompt {est}, margin {window_margin}; floor {MIN_ROOM}); request had "
                      f"{payload.get(keys[0])}", file=sys.stderr, flush=True)
                want = max(room, MIN_ROOM)
        rec["max_tokens_requested"] = payload.get(keys[0])
        for k in keys:
            if payload.get(k) != want:
                payload[k] = want
                rec["max_tokens_set"] = True
                changed = True
    if temperature is not None and payload.get("temperature") != temperature:
        rec["temperature_set_from"] = payload.get("temperature")
        payload["temperature"] = temperature
        changed = True
    tools = payload.get("tools")
    if isinstance(tools, list) and any(not (isinstance(t, dict) and t.get("type", "function") == "function")
                                       for t in tools):
        rec["stripped_tools"] = [str(t.get("type") if isinstance(t, dict) else t) for t in tools
                                 if not (isinstance(t, dict) and t.get("type", "function") == "function")]
        payload["tools"] = [t for t in tools if isinstance(t, dict) and t.get("type", "function") == "function"]
        if not payload["tools"]:
            payload.pop("tools")
            payload.pop("tool_choice", None)
        changed = True
    so = payload.get("stream_options")
    if payload.get("stream") and not (isinstance(so, dict) and so.get("include_usage") is True):
        # every streamed answer reports its usage (a final chunk with no choices, as OpenAI sends), also when the
        # request had stream_options without it, or with include_usage false
        payload["stream_options"] = {**(so if isinstance(so, dict) else {}), "include_usage": True}
        rec["usage_requested"] = True
        changed = True
    rec["max_tokens"] = next((payload[k] for k in LIMIT_KEYS if payload.get(k) is not None), None)
    rec["temperature"] = payload.get("temperature")
    rec["top_p"] = payload.get("top_p")
    rec["reasoning_effort"] = payload.get("reasoning_effort")
    if payload.get("chat_template_kwargs"):
        rec["chat_template_kwargs"] = payload["chat_template_kwargs"]
    return changed


def make_app(upstream, log_path, effort, effort_models, template_kwargs=None, max_tokens=0, secret=b"",
             temperature=None, window=0, window_margin=2048, gw=None):
    """The relay app and its gate (relay_common.Gate; `secret` makes and checks the run keys). `gw` (gateway
    mode; None = off): {"headers", "force_model", "drop_sampling", "drop_effort", "limit_key", "merge", "cache_marks",
    "prices", "run_cap", "restore"} (module docstring)."""
    gw = gw or {}
    log = relay_common.SafeLog(log_path)  # never raises on a failed write
    effort_re = re.compile(effort_models)
    gate = relay_common.Gate(secret, allowed, log)
    session = {}
    prices, run_cap = gw.get("prices"), float(gw.get("run_cap") or 0)
    extras = Extras() if gw.get("restore") else None
    spent, inflight = {}, {}  # USD per run id: charged, reserved by calls in flight
    if prices:
        try:
            for line in open(log_path, errors="ignore"):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if isinstance(r, dict) and r.get("cost_usd"):
                    spent[r.get("run", "-")] = spent.get(r.get("run", "-"), 0.0) + float(r["cost_usd"])
        except FileNotFoundError:
            pass

    async def start(app):
        # gateway mode: HTTP(S)_PROXY / NO_PROXY of the environment apply, as they do for curl
        session["s"] = ClientSession(timeout=ClientTimeout(total=None, sock_connect=60, sock_read=7200),
                                     trust_env=bool(gw))

    async def stop(app):
        await session["s"].close()

    async def exact_prompt(payload, rec):
        """The exact prompt tokens of the chat request `payload` would become after settle(), from the upstream's
        /tokenize; None (and rec["tokenize_error"]) when that fails."""
        trial = copy.deepcopy(payload)
        settle(trial, "completions", {}, effort, effort_re, template_kwargs)  # the settled messages/tools/kwargs only
        try:
            async with session["s"].post(upstream + "/tokenize", json=tokenize_body(trial),
                                         timeout=ClientTimeout(total=120)) as r:
                data = await r.json(content_type=None)
                n = data.get("count") if isinstance(data, dict) else None
                if r.status != 200 or not isinstance(n, int) or isinstance(n, bool) or n < 0:
                    raise ValueError(f"status {r.status}: {str(data)[:200]}")
                return n
        except Exception as exc:
            rec["tokenize_error"] = repr(exc)[:300]
            return None

    async def relay(request):
        who = gate.identify(request)
        if isinstance(who, web.StreamResponse):
            return who
        run, via, url_run, tail = who
        body = await request.read()
        model, stream, rec_extra = None, False, {"effort_set": False}
        if request.method == "POST":
            try:
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise ValueError
            except ValueError:
                return gate.refuse(request, run, 400, "the body is not a JSON object", via=via)
            model, stream = payload.get("model"), bool(payload.get("stream"))
            media = media_parts(payload) if tail.endswith("completions") else []
            if media:  # no media through the model (vLLM fetches media URLs itself)
                return gate.refuse(request, run, 400, f"only text content is accepted here; refused parts: "
                                                      f"{sorted(set(media))}", via=via)
            exact = None
            if (max_tokens and window and tail.endswith("completions")
                    and window - prompt_estimate(payload) - window_margin < max_tokens):
                exact = await exact_prompt(payload, rec_extra)  # the estimate would cut max_tokens
                if exact is not None:
                    rec_extra["prompt_tokens_exact"] = exact
            chat = tail.endswith("completions")
            changed = bool(gw) and chat and gateway_before(payload, rec_extra, gw)
            model = payload.get("model")
            if settle(payload, tail, rec_extra, effort, effort_re, template_kwargs, max_tokens, temperature,
                      window, window_margin, exact):
                changed = True
            if gw and chat and gateway_after(payload, rec_extra, gw):
                changed = True
            if extras is not None and chat:
                n = extras.restore(run, payload)
                if n:
                    rec_extra["extras_restored"] = n
                    changed = True
            if changed:
                body = json.dumps(payload).encode()
            if prices and chat:
                reserve = reserve_usd(prices, payload)
                if run_cap and spent.get(run, 0.0) + inflight.get(run, 0.0) + reserve > run_cap:
                    rec = {"t": round(time.time(), 3), "run": run, "via": via, "path": tail, "model": model,
                           "stream": stream, **rec_extra, "status": 400, "capped": True,
                           "spent_usd": round(spent.get(run, 0.0), 6), "inflight_usd": round(inflight.get(run, 0.0), 6),
                           "reserve_usd": round(reserve, 6), "cap_usd": run_cap,
                           "error": f"cost cap: run spent {spent.get(run, 0.0):.2f} USD; this call may cost up to "
                                    f"{reserve:.2f} USD; cap {run_cap:g} USD"}
                    log.write(json.dumps(rec) + "\n")
                    return web.json_response({"error": {
                        "type": "invalid_request_error", "code": "cost_cap",
                        "message": f"This run reached its cost cap of {run_cap:g} USD; no further calls are allowed."}},
                        status=400)
                inflight[run] = inflight.get(run, 0.0) + reserve
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
        headers.update(gw.get("headers") or {})  # the gateway's own credentials, never the caller's
        t0 = time.time()
        rec = {"t": round(t0, 3), "run": run, "via": via, "path": tail, "model": model, "stream": stream, **rec_extra}
        if url_run and url_run != run:
            rec["url_run"] = url_run
        reserved = reserve if (prices and request.method == "POST" and tail.endswith("completions")) else 0.0
        sm = StreamMessage() if extras is not None else None
        answered = 0  # bytes of the answer (the usage estimate when a gateway reports none)
        resp = None
        abort = relay_common.AbortOnDisconnect(request)  # client gone -> upstream request stopped
        try:
            async with session["s"].request(request.method, upstream + upstream_path(request.method, tail),
                                            data=body or None,
                                            headers=headers) as up:
                rec["status"] = up.status
                out_headers = {k: v for k, v in up.headers.items() if k.lower() not in RESP_HOP}
                if "text/event-stream" in up.headers.get("Content-Type", ""):
                    resp = web.StreamResponse(status=up.status, headers=out_headers)
                    buf, gone = b"", False
                    try:
                        await resp.prepare(request)
                    except (ConnectionError, RuntimeError):
                        gone = True
                    while not gone:
                        chunk = await up.content.readany()
                        if not chunk:
                            break
                        buf = (buf + chunk)[-65536:]
                        answered += len(chunk)
                        if sm is not None:
                            sm.feed(chunk)
                        try:
                            await resp.write(chunk)
                        except (ConnectionError, RuntimeError):  # the client went away: stop reading
                            gone = True
                    for line in buf.decode("utf-8", "ignore").splitlines()[::-1]:  # usage and finish are at the end
                        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                            continue
                        try:
                            obj = json.loads(line[5:].strip())
                        except ValueError:
                            continue
                        u = usage_of(obj) if '"usage"' in line else None
                        if u and "prompt_tokens" not in rec:
                            rec.update(u)
                        if "finish_reason" not in rec and finish_of(obj):
                            rec["finish_reason"] = finish_of(obj)
                        if "prompt_tokens" in rec and "finish_reason" in rec:
                            break
                    if sm is not None and up.status == 200 and not gone:
                        n = extras.remember(run, sm.message())
                        if n:
                            rec["extras_remembered"] = n
                    if gone:  # the upstream connection is closed, the server stops generating
                        rec.update(disconnected=True, aborted=True)
                        up.close()
                    else:
                        try:
                            await resp.write_eof()
                        except (ConnectionError, RuntimeError):
                            rec["disconnected"] = True
                else:
                    data = await up.read()
                    answered = len(data)
                    resp = web.Response(status=up.status, body=data, headers=out_headers)
                    try:
                        obj = json.loads(data)
                        u = usage_of(obj)
                        if u:
                            rec.update(u)
                        rec["finish_reason"] = finish_of(obj)
                        if extras is not None and up.status == 200:
                            n = extras.remember(run, ((obj.get("choices") or [{}])[0] or {}).get("message"))
                            if n:
                                rec["extras_remembered"] = n
                    except (ValueError, AttributeError, TypeError):
                        pass
                    if up.status >= 400:  # what the upstream said (a gateway's refusals are read here)
                        rec["upstream_error"] = data[:500].decode("utf-8", "replace")
        except asyncio.CancelledError:  # the client went away while the upstream had not answered
            if not abort.caught():         # (leaving the `async with` closed the upstream connection)
                raise
            rec.update(disconnected=True, aborted=True)
            resp = resp if resp is not None and resp.prepared else web.Response(status=499, text="client disconnected")
        except Exception as exc:  # the client sees a 502 and handles it like any server error
            rec.update(status=502, error=repr(exc)[:300])
            resp = web.Response(status=502, text=f"relay error: {exc!r}")
        finally:
            abort.stop()
            if rec.get("aborted") and rec.get("prompt_tokens") is None:
                rec["usage_missing"] = True
                if reserved:  # gateway mode: the most this call could have cost (it is not charged when not answered)
                    rec["reserve_usd"] = round(reserved, 6)
            rec["secs"] = round(time.time() - t0, 2)
            if reserved:
                inflight[run] = max(0.0, inflight.get(run, 0.0) - reserved)
            if prices and request.method == "POST" and tail.endswith("completions") and rec.get("status") == 200:
                u = {k: rec.get(k) for k in ("prompt_tokens", "completion_tokens", "cached_tokens", "total_tokens",
                                             "cache_write_tokens")}
                if u["prompt_tokens"] is None:  # no usage from the gateway: an estimate is charged (and marked)
                    u = {"prompt_tokens": input_estimate(payload), "completion_tokens": int(answered / 3),
                         "cached_tokens": 0}
                    rec["usage_estimated"] = u
                rec["cost_usd"] = gateway_cost(prices, u)
                spent[run] = spent.get(run, 0.0) + rec["cost_usd"]
            if tail.endswith("completions"):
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
    ap.add_argument("--upstream", default="", help="the upstream base URL (vLLM); required unless --gateway-env")
    ap.add_argument("--log", required=True)
    ap.add_argument("--effort", default="high", help="reasoning_effort for models matching --effort-models ('' = off)")
    ap.add_argument("--effort-models", default=r"gpt-oss")
    ap.add_argument("--template-kwargs", default="", help='JSON set as chat_template_kwargs, e.g. {"enable_thinking": true}')
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="set every chat request's max_tokens (or its own limit key) to exactly this, within --window; "
                         "0 = off (default)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="set every request's temperature to this (default: off, the request's own value)")
    ap.add_argument("--window", type=int, default=0,
                    help="the served model's window (max_model_len): --max-tokens stays within it; 0 = unknown")
    ap.add_argument("--window-margin", type=int, default=2048,
                    help="tokens kept free beside the estimated prompt and max_tokens (with --window)")
    # gateway mode (module docstring)
    ap.add_argument("--gateway-env", default="", help="KEY=VALUE file with GATEWAY_BASE_URL, GATEWAY_API_KEY, ... (mode 600)")
    ap.add_argument("--force-model", default="", help="send every chat request for this model")
    ap.add_argument("--drop-sampling", action="store_true", help="remove temperature and top_p from every request")
    ap.add_argument("--drop-effort", action="store_true", help="remove reasoning_effort from every request")
    ap.add_argument("--limit-key", default="request", choices=("request", "max_tokens", "max_completion_tokens"))
    ap.add_argument("--merge-json", default="", help="a JSON object merged into every chat request")
    ap.add_argument("--cache-marks", action="store_true",
                    help="Anthropic cache_control marks on the system, last assistant and last message (Claude API models)")
    ap.add_argument("--prices", default="", help='USD per million tokens, {"input": 2, "output": 12, "cached": 0.2, '
                                                 '"cache_write": 2.5} (cache_write optional)')
    ap.add_argument("--run-cap", type=float, default=0.0, help="USD per run id (needs --prices); 0 = no cap")
    ap.add_argument("--restore-extras", action="store_true",
                    help="put back extra fields of earlier assistant messages / tool calls a client left out")
    a = ap.parse_args()
    gw, upstream = None, a.upstream.rstrip("/")
    if a.gateway_env:
        g = load_gateway_env(a.gateway_env)
        upstream = g["url"]
        gw = {"headers": g["headers"], "force_model": a.force_model, "drop_sampling": a.drop_sampling,
              "drop_effort": a.drop_effort, "limit_key": a.limit_key,
              "merge": json.loads(a.merge_json) if a.merge_json else None, "cache_marks": a.cache_marks,
              "prices": json.loads(a.prices) if a.prices else None, "run_cap": a.run_cap,
              "restore": a.restore_extras}
        if a.run_cap and not gw["prices"]:
            raise SystemExit("--run-cap needs --prices")
    elif not upstream:
        raise SystemExit("--upstream or --gateway-env is required")
    app, gate = make_app(upstream, a.log, a.effort, a.effort_models,
                         json.loads(a.template_kwargs) if a.template_kwargs else None, a.max_tokens,
                         relay_common.load_secret(a.secret_file), a.temperature, a.window, a.window_margin, gw)
    relay_common.run(app, a.listen, a.unix, gate)
