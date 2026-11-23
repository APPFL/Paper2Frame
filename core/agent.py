"""Minimal tool-using agent loop over an OpenAI-compatible chat endpoint (e.g. vLLM) or the Claude API.

One agent = one conversation. The loop sends the conversation with the tool
schemas, executes every requested tool call through a ToolBox (which enforces
read/write roots), and stops when the model calls `Finish` or a turn/token
budget is exhausted. Every request and tool result is appended to a JSONL
transcript, and token usage is accumulated for cost accounting.
"""

import json
import re
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from openai import OpenAI
import openai

# Request limit of the OpenAI-compatible client: the OpenAI SDK's own defaults, the same per-request limit as every
# published baseline (which keep their SDK default): read/write/pool 600 s, connect 5 s, and the SDK retries a
# timed-out request (also a connection error, 408/409/429/5xx) up to 2 times.
REQUEST_TIMEOUT = openai.DEFAULT_TIMEOUT          # httpx Timeout(connect=5.0, read=600, write=600, pool=600)
REQUEST_RETRIES = openai.DEFAULT_MAX_RETRIES      # 2


@dataclass
class ModelEndpoint:
    base_url: str
    model: str
    api_key: str = "EMPTY"
    temperature: float = 0.2
    max_tokens: int = 32000  # the same for every model and system
    reasoning_effort: str = ""
    provider: str = "openai"  # "openai" (any OpenAI-compatible server, e.g. local vLLM) or "anthropic" (Claude API)
    # chat_template_kwargs sent with every request (OpenAI-compatible servers only); the launcher supplies them
    # (PAPER2FRAME_<prefix>_TEMPLATE_KWARGS); None or {} = none
    template_kwargs: dict = None
    # request rules the launcher supplies (PAPER2FRAME_<prefix>_LIMIT_KEY, _SEND_TEMPERATURE, _THINKING_BUDGET;
    # from_env); none is keyed on a model name:
    limit_key: str = "max_tokens"   # the request field that carries max_tokens (e.g. "max_completion_tokens")
    send_temperature: bool = True   # False: no temperature in the requests (the server's default)
    thinking_budget: int = 0        # Claude API only: thinking {"type": "enabled", "budget_tokens": N} instead of effort
    # send each earlier turn's reasoning back as the assistant message's "reasoning" field
    # (OpenAI-compatible servers that accept it, e.g. vLLM; PAPER2FRAME_<prefix>_RETURN_REASONING=1). Off by default: the
    # Claude adapter keeps thinking blocks on its own, and an API that rejects the field must not get it.
    return_reasoning: bool = False

    @classmethod
    def from_env(cls, prefix, base_url, model, reasoning_effort="", max_tokens=16000):
        """prefix GEN or JUDGE: PAPER2FRAME_<prefix>_PROVIDER, _BASE_URL, _MODEL, _API_KEY, _TEMPERATURE, _MAX_TOKENS,
        _REASONING (reasoning effort; empty = none sent), _TEMPLATE_KWARGS (JSON object sent as chat_template_kwargs;
        unset or empty = none), _LIMIT_KEY (request field for max_tokens; default max_tokens), _SEND_TEMPERATURE
        (0/false/no = send no temperature; default 1), _THINKING_BUDGET (Claude API only: an integer N >= 1024 and
        below max_tokens; the requests then carry thinking {"type": "enabled", "budget_tokens": N} and no effort).
        With PROVIDER=anthropic the key defaults to ANTHROPIC_API_KEY and the base URL to Anthropic's.
        `max_tokens`: the default when _MAX_TOKENS is not set (the generator passes 32000, paper2frame/pipeline.py).
        Nothing here depends on the model's name; a setting a provider cannot take raises ValueError."""
        e = lambda k, d: os.environ.get(f"PAPER2FRAME_{prefix}_{k}", d)
        provider = e("PROVIDER", "openai")
        if provider == "anthropic":
            base_url = None
            key = e("API_KEY", os.environ.get("ANTHROPIC_API_KEY", ""))
        else:
            key = e("API_KEY", "EMPTY")
        tkw = e("TEMPLATE_KWARGS", None)
        tkw = None if tkw is None else (json.loads(tkw) if tkw.strip() else {})
        if tkw is not None and not isinstance(tkw, dict):
            raise ValueError(f"PAPER2FRAME_{prefix}_TEMPLATE_KWARGS must be a JSON object")
        limit_key = e("LIMIT_KEY", "").strip() or "max_tokens"
        send_temperature = e("SEND_TEMPERATURE", "1").strip().lower() not in ("0", "false", "no", "off")
        budget = int(e("THINKING_BUDGET", "").strip() or 0)
        return_reasoning = e("RETURN_REASONING", "0").strip().lower() in ("1", "true", "yes", "on")
        if return_reasoning and provider == "anthropic":
            raise ValueError(f"PAPER2FRAME_{prefix}_RETURN_REASONING is for OpenAI-compatible servers (the Claude adapter "
                             "sends thinking back on its own)")
        max_tokens = int(e("MAX_TOKENS", str(max_tokens)))
        if budget and provider != "anthropic":
            raise ValueError(f"PAPER2FRAME_{prefix}_THINKING_BUDGET is for PROVIDER=anthropic only; an OpenAI-compatible "
                             f"server takes its reasoning switch through PAPER2FRAME_{prefix}_TEMPLATE_KWARGS")
        if budget and not 1024 <= budget < max_tokens:
            raise ValueError(f"PAPER2FRAME_{prefix}_THINKING_BUDGET must be at least 1024 and below max_tokens ({max_tokens})")
        if provider == "anthropic" and limit_key != "max_tokens":
            raise ValueError(f"PAPER2FRAME_{prefix}_LIMIT_KEY: the Claude API takes max_tokens only")
        return cls(e("BASE_URL", base_url), e("MODEL", model), key, float(e("TEMPERATURE", "0.2")),
                   max_tokens, e("REASONING", reasoning_effort), provider, tkw, limit_key, send_temperature, budget,
                   return_reasoning)

    def client(self):
        if self.provider == "anthropic":
            from anthropic_chat import AnthropicChat
            return AnthropicChat(api_key=self.api_key, base_url=self.base_url)
        return OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=REQUEST_TIMEOUT,
                      max_retries=REQUEST_RETRIES)


@dataclass
class AgentResult:
    finished: bool
    summary: str
    turns: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: int = 0
    seconds: float = 0.0
    stop_reason: str = ""
    cached_tokens: int = 0       # part of prompt_tokens read from the provider's prompt cache
    cache_write_tokens: int = 0  # part of prompt_tokens written to the cache (providers that bill it separately)
    billed_input: float = 0.0    # input in budget units (input_units: uncached 1, cache writes 1.25, cache reads 0.1)
    extra: dict = field(default_factory=dict)

    def usage(self):
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "cached_tokens": self.cached_tokens, "cache_write_tokens": self.cache_write_tokens,
                "billed_input": int(self.billed_input),
                "tool_calls": self.tool_calls, "turns": self.turns, "seconds": round(self.seconds, 1)}


CONTEXT_TOKENS = int(os.environ.get("PAPER2FRAME_CONTEXT_TOKENS", "131072"))  # the served model's max_model_len
# Token limits: the conversation is kept under CONTEXT_BUDGET tokens (old tool outputs are removed first; files stay
# on disk), and every agent has its own input/output budget, counted in input_units (the same rule for every provider).
# The default of 90K is the same for every model and every arm (Paper2Frame, direct, port): with a 131,072-token
# window, max_tokens 32,000 and margin 8,000 the window allows 91,072 (`limit` in run_agent).
CONTEXT_BUDGET = int(os.environ.get("PAPER2FRAME_CONTEXT_BUDGET", "90000"))
CONTEXT_MARGIN = 8000  # tokens kept free beside the prompt and the reply
# Compaction: every compaction rewrites the start of the conversation, so the provider's prompt cache restarts there.
# Compacting only when the prompt passes TRIGGER of the budget and then down to TARGET in one go keeps the prefix
# unchanged for many turns between compactions.
COMPACT_TRIGGER = float(os.environ.get("PAPER2FRAME_COMPACT_TRIGGER", "0.9"))
COMPACT_TARGET = float(os.environ.get("PAPER2FRAME_COMPACT_TARGET", "0.5"))
# The newest messages kept whole by a compaction: the latest turn, then earlier messages up to PROTECT of the budget
# (a fixed number of newest messages can hold most of the budget and keep a compaction from reaching its target).
COMPACT_PROTECT = float(os.environ.get("PAPER2FRAME_COMPACT_PROTECT", "0.2"))
MAX_INPUT_TOKENS = int(os.environ.get("PAPER2FRAME_MAX_INPUT_TOKENS", "8000000"))
# Input budget unit, one rule for every provider: input units = uncached prompt tokens + 1.25 x cache writes + 0.1 x
# cache reads, from whatever usage the provider reports (input_units). PAPER2FRAME_BILLED_INPUT is ignored.
CACHE_WRITE_WEIGHT, CACHE_READ_WEIGHT = 1.25, 0.1
MAX_OUTPUT_TOKENS = int(os.environ.get("PAPER2FRAME_MAX_OUTPUT_TOKENS", "1000000"))


def input_units(usage):
    """Input of one response in budget units (the same rule for every provider): uncached prompt tokens
    + CACHE_WRITE_WEIGHT x cache writes + CACHE_READ_WEIGHT x cache reads. Cache reads: prompt_tokens_details.
    cached_tokens (OpenAI-compatible servers, vLLM when it reports them, the Claude adapter); cache writes:
    usage.cache_write_tokens (the Claude adapter) or prompt_tokens_details.cache_write_tokens (APIs that report them).
    A provider that reports neither counts every prompt token as uncached. Returns (units, cache reads, cache writes)."""
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    details = getattr(usage, "prompt_tokens_details", None)
    read = (getattr(details, "cached_tokens", 0) or 0) if details else 0
    write = (getattr(usage, "cache_write_tokens", 0) or 0) or \
        ((getattr(details, "cache_write_tokens", 0) or 0) if details else 0)
    uncached = max(0, prompt - read - write)
    return uncached + CACHE_WRITE_WEIGHT * write + CACHE_READ_WEIGHT * read, read, write


def template_kwargs_for(endpoint):
    """chat_template_kwargs sent with every request: the endpoint's own (PAPER2FRAME_<prefix>_TEMPLATE_KWARGS); {} for
    the Claude API and when none is set (no per-model default)."""
    if endpoint.provider == "anthropic":
        return {}
    return dict(endpoint.template_kwargs or {})


def request_kwargs(endpoint, **kw):
    """Request parameters as the endpoint's settings say (no rule keyed on a model's name): the Claude
    adapter sends no temperature; otherwise temperature unless send_temperature is off; max_tokens under limit_key;
    reasoning_effort when set (and no thinking budget); the Claude adapter's thinking budget; chat_template_kwargs
    (template_kwargs_for) in the request body (extra_body)."""
    if endpoint.provider == "anthropic" or not getattr(endpoint, "send_temperature", True):
        kw.pop("temperature", None)
    limit_key = getattr(endpoint, "limit_key", "max_tokens") or "max_tokens"
    if limit_key != "max_tokens" and "max_tokens" in kw:
        kw[limit_key] = kw.pop("max_tokens")
    budget = getattr(endpoint, "thinking_budget", 0)
    if budget:
        kw["thinking_budget"] = budget
    elif endpoint.reasoning_effort:
        kw["reasoning_effort"] = endpoint.reasoning_effort
    tkw = template_kwargs_for(endpoint)
    if tkw:
        kw["extra_body"] = {"chat_template_kwargs": tkw}
    return kw


def reasoning_sent(endpoint, kw):
    """What the requests carry for reasoning, as sent (the start event)."""
    if endpoint.provider == "anthropic":
        if kw.get("thinking_budget"):
            return {"effort": None, "thinking": f"enabled, budget_tokens {kw['thinking_budget']}"}
        return {"effort": kw.get("reasoning_effort"), "thinking": "adaptive (model default; not sent)"}
    tkw = (kw.get("extra_body") or {}).get("chat_template_kwargs") or {}
    out = {"reasoning_effort": kw.get("reasoning_effort"), "chat_template_kwargs": tkw or None}
    if kw.get("reasoning_effort"):
        out["effective"] = f"reasoning_effort {kw['reasoning_effort']}"
    elif tkw.get("enable_thinking") is True:
        out["effective"] = "thinking on through the chat template (enable_thinking); no effort levels"
    else:
        out["effective"] = "no reasoning setting sent (the server's default, or what a relay sets)"
    return out


def _size(m):
    """Characters of a message, including tool-call arguments (long Write/Append contents live there)."""
    n = len(str(m.get("content") or "")) + len(str(m.get("reasoning") or ""))  # returned reasoning
    for c in m.get("tool_calls") or []:
        n += len(c["function"].get("arguments") or "")
    return n


CHARS_PER_TOKEN = 3.5  # a first guess only: `scale` (provider tokens per estimated token) is measured on every turn
THINKING_BLOCKS = ("thinking", "redacted_thinking")


def _has_thinking(m):
    return any(b.get("type") in THINKING_BLOCKS for b in m.get("_anthropic_content") or [])


def _tokens(m, scale=1.0):
    """Estimated prompt tokens of a message: its visible characters (times `scale`, the provider's tokens per estimated
    token, measured on every turn), plus the thinking of a Claude turn, which is sent back and counted by the API
    although its text is not returned."""
    return _size(m) / CHARS_PER_TOKEN * scale + (m.get("_think_tokens", 0) if _has_thinking(m) else 0)


def _tail_start(messages, keep_last, protect, scale):
    """First index of the messages a compaction keeps whole: the last `keep_last` assistant turns with their tool
    outputs, then earlier messages while all of them fit in `protect` tokens."""
    i, turns = len(messages), 0
    while i > 2 and turns < keep_last:
        i -= 1
        turns += messages[i]["role"] == "assistant"
    used = sum(_tokens(m, scale) for m in messages[i:])
    while i > 2 and used + _tokens(messages[i - 1], scale) <= protect:
        i -= 1
        used += _tokens(messages[i], scale)
    return i


def _compact(messages, est_tokens, trigger, target, keep_last=1, protect=0, scale=1.0):
    """Token-aware compaction: when the estimated prompt is above `trigger` tokens, go from the oldest message on and
    blank tool outputs, shorten the arguments of old Write/Append/Edit calls (keeping the path) and drop the thinking
    blocks of old Claude turns, until the estimate is below `target` tokens. The newest messages (see _tail_start)
    stay whole."""
    if est_tokens <= trigger:
        return 0
    need = est_tokens - target
    removed = 0
    tail = _tail_start(messages, keep_last, protect, scale)
    idx = [i for i, m in enumerate(messages[:tail]) if m["role"] in ("tool", "assistant")]
    for i in idx:
        m = messages[i]
        if m["role"] == "tool" and not str(m["content"]).startswith("[older tool output removed"):
            need -= len(str(m["content"])) / CHARS_PER_TOKEN * scale
            m["content"] = "[older tool output removed to save context; call the tool again if needed]"
            removed += 1
        elif m["role"] == "assistant":
            for c in m.get("tool_calls") or []:
                f = c["function"]
                if f["name"] in ("Write", "Append", "Edit", "EditLines") and len(f.get("arguments") or "") > 400:
                    try:
                        path = json.loads(f["arguments"]).get("path", "")
                    except Exception:
                        path = ""
                    need -= len(f["arguments"]) / CHARS_PER_TOKEN * scale
                    short = {"path": path, "content": "[older content omitted; Read the file if needed]"}
                    f["arguments"] = json.dumps(short)
                    for b in m.get("_anthropic_content") or []:  # the same call as the Claude API saw it
                        if b.get("type") == "tool_use" and b.get("id") == c.get("id"):
                            b["input"] = short
                    removed += 1
            if m.get("reasoning"):  # returned reasoning of old turns goes first, like Claude's thinking
                need -= len(str(m["reasoning"])) / CHARS_PER_TOKEN * scale
                m.pop("reasoning")
                removed += 1
            if _has_thinking(m):  # the API accepts a turn without its thinking blocks; only the latest turns keep theirs
                need -= m.get("_think_tokens", 0)
                m["_anthropic_content"] = [b for b in m["_anthropic_content"] if b.get("type") not in THINKING_BLOCKS]
                removed += 1
        if need <= 0:
            break
    return removed


def absent_readable(toolbox, path):
    """A path the agent named that lies inside its readable roots and does not exist (the "Not on disk" hint)."""
    try:
        return toolbox._readable(path) and not os.path.lexists(path)
    except (OSError, ValueError):
        return False


def api_error_record(exc):
    """What the run's report keeps of a request that failed every attempt: the exception's type and
    module, the HTTP status code when the client has one (openai/anthropic APIStatusError.status_code, or the code of
    its response), and the first 500 characters of its message (for people; paper2frame/status.py classifies by the
    status code or the type only)."""
    code = getattr(exc, "status_code", None)
    if not isinstance(code, int):
        code = getattr(getattr(exc, "response", None), "status_code", None)
    return {"type": type(exc).__name__, "module": type(exc).__module__,
            "status_code": code if isinstance(code, int) and not isinstance(code, bool) else None,
            "message": str(exc)[:500]}


def is_cost_cap(exc):
    """The relay's refusal of a call because the run reached its per-run cost cap (baselines/anthropic_relay.py: HTTP
    400, invalid_request_error, "This run reached its cost cap of ... USD"); retrying cannot succeed."""
    text = str(exc)
    status = getattr(exc, "status_code", None)
    return bool(re.search(r"cost cap", text, re.I)) and (status == 400 or "Error code: 400" in text)


READ_ONLY_TOOLS = {"Read", "Grep", "ListDir"}


def sendable(text):
    """A tool output as text the endpoint accepts: a file name that is not valid UTF-8 comes back from
    the file system with lone surrogates (surrogateescape), which a UTF-8 request body cannot carry (the client
    raises UnicodeEncodeError before sending); they are written as \\udcXX instead."""
    text = text if isinstance(text, str) else str(text)
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-8", "backslashreplace").decode("utf-8")


# the same note for every arm
COMPACT_NOTE = ("Older tool outputs and the contents of older file writes were removed from this conversation to fit "
                "the context window; the files are on disk. Read a file again if you need it.")
# Turns left (this request included) at which the agent is told how many remain: the stage's toolbox.turn_notice(left)
# gives the line (paper2frame/pipeline.py Run.stage: the same wording for every arm), added to the newest tool result
# or user message before the request.
TURN_NOTICES = (25, 10)
# A stage may set toolbox.notice_turns to its own (the map stages, paper2frame/pipeline.py MAP_NOTICES), and
# toolbox.turn_hook (below).


def compaction_limits(endpoint):
    """(limit, trigger, target, protect) in prompt tokens: the conversation is kept under `limit` = min(window -
    max_tokens - margin, CONTEXT_BUDGET); a compaction starts above TRIGGER of it and goes down to TARGET, keeping the
    newest PROTECT of it whole."""
    limit = min(CONTEXT_TOKENS - endpoint.max_tokens - CONTEXT_MARGIN, CONTEXT_BUDGET)
    return limit, int(COMPACT_TRIGGER * limit), int(COMPACT_TARGET * limit), int(COMPACT_PROTECT * limit)


def run_agent(*, name, system, user, toolbox, endpoint: ModelEndpoint, transcript: Path,
              max_turns=60, max_input_tokens=None, max_output_tokens=None, verbose=True, deliverables="",
              max_truncations=3, max_no_tool=3, hints=True, compaction=True, phase_compaction=True) -> AgentResult:
    # hints=False (the direct arm): a turn without a tool call gets only the neutral sentence.
    # compaction: on for every arm, the same token-aware mechanism and thresholds (compaction_limits); compaction=False
    # leaves the conversation unedited until the model's own window is full (then it stops with "context_window").
    # phase_compaction: the extra compaction when a Paper2Frame phase opens (toolbox.compact_now); it belongs to
    # Paper2Frame's phases, so the direct and port arms run without it.
    max_input_tokens = max_input_tokens or MAX_INPUT_TOKENS
    max_output_tokens = max_output_tokens or MAX_OUTPUT_TOKENS
    # `deliverables` is kept for call compatibility only; no message urges the model to produce outputs.
    client = endpoint.client()
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    result = AgentResult(False, "", 0)
    started = time.time()
    transcript.parent.mkdir(parents=True, exist_ok=True)
    log = transcript.open("a")

    def write(event, **data):
        log.write(json.dumps({"t": round(time.time() - started, 2), "agent": name, "event": event, **data},
                             default=str) + "\n")
        log.flush()

    settings = request_kwargs(endpoint, model=endpoint.model, temperature=endpoint.temperature,
                              max_tokens=endpoint.max_tokens)
    reasoning = reasoning_sent(endpoint, settings)  # what is sent, never what was asked for
    settings.pop("reasoning_effort", None)
    settings.pop("extra_body", None)
    settings.pop("thinking_budget", None)
    if endpoint.provider == "anthropic":  # what the adapter sends (core/anthropic_chat.py)
        settings["thinking"] = reasoning["thinking"]
        settings["effort"] = reasoning["effort"]
    else:
        settings["reasoning_effort"] = reasoning["reasoning_effort"]
        settings["chat_template_kwargs"] = reasoning["chat_template_kwargs"]
        settings["reasoning"] = reasoning["effective"]
    write("start", system=system, user=user,
          request=dict(settings, provider=endpoint.provider, base_url=endpoint.base_url,
                       context_tokens=CONTEXT_TOKENS, compaction=compaction, phase_compaction=phase_compaction,
                       max_turns=max_turns, max_input_tokens=max_input_tokens, max_output_tokens=max_output_tokens),
          context=dict(zip(("limit", "trigger", "target", "protect"), compaction_limits(endpoint)),
                       budget=CONTEXT_BUDGET, margin=CONTEXT_MARGIN))
    nudged = 0
    scale = 1.0  # provider's prompt tokens per estimated token (tool schemas included), measured on every turn
    limit, trigger, target, protect = compaction_limits(endpoint)  # room for the reply and a margin

    def sizes(schemas):  # (visible part of the prompt in estimated tokens, before `scale`; thinking tokens)
        vis = (len(json.dumps(schemas)) + sum(_size(m) for m in messages)) / CHARS_PER_TOKEN
        return vis, sum(m.get("_think_tokens", 0) for m in messages if _has_thinking(m))
    for turn in range(max_turns):
        result.turns = turn + 1
        schemas = toolbox.schemas()
        vis, think = sizes(schemas)
        est = vis * scale + think
        removed = compaction and _compact(messages, est, trigger, target, protect=protect, scale=scale)
        if removed:
            write("compact", removed=removed, est_tokens_before=int(est), scale=round(scale, 2))
            messages.append({"role": "user", "content": COMPACT_NOTE})
        left = max_turns - turn
        notice = (toolbox.turn_notice(left) if left in getattr(toolbox, "notice_turns", TURN_NOTICES)
                  and getattr(toolbox, "turn_notice", None) else None)
        # a stage may also set toolbox.turn_hook(left), called once before every request, for a notice that depends
        # on the stage's own state (paper2frame/pipeline.py phased_setup: the phase-length fact)
        hook = getattr(toolbox, "turn_hook", None)
        extra = hook(left) if hook else None
        notice = "\n\n".join(n for n in (notice, extra) if n) or None
        if notice:  # a harness fact, appended to the newest tool result or user message
            if messages[-1]["role"] in ("tool", "user") and isinstance(messages[-1].get("content"), str):
                messages[-1]["content"] += "\n\n" + notice
            else:
                messages.append({"role": "user", "content": notice})
            write("turn_notice", content=notice, turns_left=left)
        sent = sizes(schemas)
        kwargs = request_kwargs(endpoint, model=endpoint.model, messages=messages, tools=schemas,
                                temperature=endpoint.temperature, max_tokens=endpoint.max_tokens)
        resp, failure = None, None
        for attempt in range(5):
            try:
                resp = client.chat.completions.create(**kwargs)
                break
            except Exception as exc:  # transient endpoint failures are retried, then surfaced
                write("api_error", error=repr(exc), attempt=attempt)
                failure = exc
                if is_cost_cap(exc):  # the relay refuses every further call of this run: stop at once
                    result.stop_reason = "cost_cap"
                    break
                if isinstance(exc, openai.APITimeoutError):  # the OpenAI SDK has already retried the timed-out
                    # request twice (REQUEST_RETRIES), as a baseline's SDK does; no further attempt here.
                    # (The Claude adapter raises anthropic's own error types, which are retried below.)
                    break
                overflow = "maximum context length" in str(exc) or "prompt is too long" in str(exc)
                if overflow and not compaction:
                    result.stop_reason = "context_window"
                    break
                if overflow:  # compact hard, retry
                    vis, think = sizes(schemas)
                    removed = _compact(messages, max(vis * scale + think, limit + 1), 0, int(0.4 * limit),
                                       protect=int(0.1 * limit), scale=scale)
                    write("compact", removed=removed, reason="context overflow")
                    sent = sizes(schemas)
                    kwargs["messages"] = messages
                    continue
                if attempt == 4:
                    break
                # a retry sends the same request; sampling settings stay fixed
                time.sleep(10 * (attempt + 1))
        if resp is None:  # every attempt failed (an overflow on the last attempt included): stop, never reuse an
            # earlier turn's response
            result.stop_reason = result.stop_reason or f"api_error: {failure!r}"
            if failure is not None:  # what paper2frame/status.py classifies (never the message text)
                result.extra["api_error"] = api_error_record(failure)
            result.seconds = time.time() - started
            write("end", **result.usage(), stop_reason=result.stop_reason, finished=False)
            log.close()
            return result
        usage = getattr(resp, "usage", None)
        if usage and usage.prompt_tokens and sent[0] > 0:
            scale = min(6.0, max(0.5, (usage.prompt_tokens - sent[1]) / sent[0]))
        if usage:
            result.prompt_tokens += usage.prompt_tokens or 0
            result.completion_tokens += usage.completion_tokens or 0
            units, read_now, write_now = input_units(usage)  # one rule for every provider
            result.cached_tokens += read_now
            result.cache_write_tokens += write_now
            result.billed_input += units
        msg = resp.choices[0].message
        calls = msg.tool_calls or []
        assistant = {"role": "assistant", "content": msg.content or ""}
        if getattr(msg, "_anthropic_content", None) is not None:  # sent back unchanged (thinking keeps its signature)
            assistant["_anthropic_content"] = msg._anthropic_content
            if usage and _has_thinking(assistant):  # output tokens not visible as text or tool calls = thinking
                chars = len(msg.content or "") + sum(len(c.function.arguments or "") for c in calls)
                visible = chars / CHARS_PER_TOKEN * scale
                assistant["_think_tokens"] = max(0, (usage.completion_tokens or 0) - visible)
        if endpoint.return_reasoning:  # opt-in: the server gets this turn's reasoning back next time
            said = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
            if said:
                assistant["reasoning"] = said
        if calls:
            assistant["tool_calls"] = [{"id": c.id, "type": "function",
                                        "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                       for c in calls]
        messages.append(assistant)
        write("assistant", content=msg.content, tool_calls=assistant.get("tool_calls"),
              reasoning=getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None),
              usage=usage.model_dump() if usage else None)
        if verbose:
            names = ",".join(c.function.name for c in calls) or "-"
            print(f"[{name}] turn {turn + 1} tools={names} tokens={result.prompt_tokens}+{result.completion_tokens}",
                  flush=True)
        if not calls and getattr(resp.choices[0], "finish_reason", None) == "length":
            # cut off at max_tokens (often by long reasoning): not a refusal to use tools; ask again, briefly
            truncated = getattr(result, "_truncated", 0) + 1
            result._truncated = truncated
            if truncated <= max_truncations:
                messages.append({"role": "user", "content": "Your previous response was cut off at the length limit "
                                 "before any tool call, so nothing was executed. Continue with shorter reasoning."})
                write("nudge", content="truncated response", count=truncated)
                continue
        if not calls:  # a tool call written as plain JSON text (output-format slip): run it if it fits exactly one tool
            text = (msg.content or "").strip()
            if text.startswith("```"):
                text = (text.strip("`").split("\n", 1)[-1] if "\n" in text else text.strip("`")).strip()
            parsed = None
            if text.startswith("{") and text.endswith("}"):
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    parsed = None
            if isinstance(parsed, dict) and parsed:
                fits = [sc["function"]["name"] for sc in toolbox.schemas()
                        if set(sc["function"]["parameters"].get("required", [])) <= set(parsed)
                        and set(parsed) <= set(sc["function"]["parameters"]["properties"])]
                if len(fits) == 1:
                    out = sendable(toolbox.execute(fits[0], parsed))
                    if toolbox.after_tool:
                        extra = toolbox.after_tool(fits[0], parsed, out)
                        if extra:
                            out = out + "\n\n" + extra
                    write("tool", tool=fits[0], args=dict(parsed, from_text=True), output=out[:20000])
                    result.tool_calls += 1
                    if toolbox.finished:
                        result.finished = True
                        result.summary = toolbox.finish_summary
                        result.stop_reason = "finish"
                        break
                    messages.append({"role": "user", "content": f"(Your message was taken as a {fits[0]} call.) {out}"})
                    nudged = 0
                    continue
        # only a message that is exactly "Finish" or "Finish." (or "Finished" / "Finished." in any case) counts,
        # never a line starting with it
        said_text = (msg.content or "").strip()
        said_finish = said_text in ("Finish", "Finish.") or said_text.lower() in ("finished", "finished.")
        if not calls and said_finish and "Finish" in {sc["function"]["name"] for sc in toolbox.schemas()}:
            # the model wrote the word "Finish" instead of calling the tool: treat it as the call, so that it gets the
            # tool's own answer (finished, or why not yet) instead of "no tool was called" (a harness recovery applied
            # to every arm)
            out = sendable(toolbox.execute("Finish", {"summary": (msg.content or "")[:500]}))
            write("tool", tool="Finish", args={"summary": (msg.content or "")[:500], "from_text": True}, output=out)
            if toolbox.finished:
                result.finished = True
                result.summary = toolbox.finish_summary
                result.stop_reason = "finish"
                break
            quoted = "Finish" if said_text in ("Finish", "Finish.") else said_text  # "Finish." is quoted as "Finish"
            messages.append({"role": "user", "content": f"(Your message '{quoted}' was taken as a Finish call.) {out}"})
            continue
        if not calls:
            nudged = (nudged or 0) + 1
            if nudged > max_no_tool:
                result.stop_reason = "no_tool_call"
                break
            # a toolbox may say what is still open (Paper2Frame phases 1-2, paper2frame/pipeline.py phased_setup);
            # a toolbox without pending_note gets the default sentence
            pending = getattr(toolbox, "pending_note", None)
            pending = pending() if callable(pending) else None
            note = "No tool was called. " + (pending or "If the task is complete, call Finish.")
            if hints and len(msg.content or "") > 1500:
                note += " (Text in a message is not saved to any file; files are written only with the file tools.)"
            # only paths inside this agent's readable roots (its toolbox, set up by the run)
            absent = sorted({m for m in re.findall(r"(?<![\w.~-])(/[^\s`'\")\]]+\.(?:md|py|json))", msg.content or "")
                             if absent_readable(toolbox, m)})
            if hints and absent:
                note += " Not on disk: " + ", ".join(absent[:3]) + "."
            messages.append({"role": "user", "content": note})
            write("note", content=note)
            continue
        nudged = 0
        for c in calls:
            result.tool_calls += 1
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError as exc:
                output = (f"ERROR: arguments are not valid JSON ({exc}); nothing was written. Resend the call; for a long "
                          "file, write a first part with Write and the rest with Append.")
            else:
                tool_name = c.function.name.split("<|")[0].strip()  # e.g. "Edit<|channel|>commentary" (format leak)
                output = toolbox.execute(tool_name, args)
                if toolbox.after_tool:
                    extra_note = toolbox.after_tool(tool_name, args, output)
                    if extra_note:
                        output = output + "\n\n" + extra_note
                output = sendable(output)
            write("tool", tool=c.function.name, args=args if isinstance(args, dict) else None, output=output[:20000])
            messages.append({"role": "tool", "tool_call_id": c.id, "content": output})
            if toolbox.finished:
                result.finished = True
                result.summary = toolbox.finish_summary
        if result.finished:
            result.stop_reason = "finish"
            break
        if phase_compaction and getattr(toolbox, "compact_now", False):  # a new phase opened: earlier tool outputs are no longer needed in
            toolbox.compact_now = False            # the conversation (the files they produced stay on disk)
            removed = _compact(messages, 10 ** 9, 0, 0, keep_last=2)
            if removed:
                write("compact", removed=removed, reason="phase boundary")
                messages.append({"role": "user", "content": COMPACT_NOTE})
        if result.billed_input > max_input_tokens:
            result.stop_reason = "input_token_budget"
            break
        if result.completion_tokens > max_output_tokens:
            result.stop_reason = "output_token_budget"
            break
    else:
        result.stop_reason = "turn_budget"
    result.seconds = time.time() - started
    write("end", **result.usage(), stop_reason=result.stop_reason, finished=result.finished)
    log.close()
    return result
