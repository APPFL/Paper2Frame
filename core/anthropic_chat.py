"""Native Claude Messages API behind the small part of the OpenAI chat-completions interface the agent loop uses.

The native API is used because Anthropic's OpenAI-compatible endpoint has no prompt caching and does not return
thinking. Here:
  - prompt caching with explicit breakpoints on the system prompt, the last block of the last assistant turn and the
    last block of the request, so each turn reads the whole earlier conversation from the cache (the top-level
    automatic breakpoint alone does not cache the conversation when a request ends with tool results);
  - preserved thinking: the agent loop's compaction edits earlier turns, which the API can reject while thinking
    blocks follow the edit; on that error the adapter switches to dropping such blocks
    (`prefix_mismatch_behavior: drop_block`) for the rest of the conversation instead of failing;
  - adaptive thinking with `output_config.effort` from `reasoning_effort`, or, when the launcher gives a thinking
    budget (PAPER2FRAME_<prefix>_THINKING_BUDGET), thinking {"type": "enabled", "budget_tokens": N} and no effort;
  - assistant turns are sent back exactly as the API returned them (thinking blocks keep their signatures), stored
    on the agent's message dict under "_anthropic_content";
  - consecutive tool results (and any harness note that follows them) become one user turn;
  - temperature is not sent (some models reject non-default sampling parameters);
  - streaming is used so that long responses do not hit the SDK's non-streaming time limit.
Usage is reported like OpenAI's: prompt_tokens = uncached + cache writes + cache reads, with
prompt_tokens_details.cached_tokens = cache reads and cache_write_tokens = cache writes.
"""
import json
import re
from types import SimpleNamespace

CACHE = {"type": "ephemeral"}
THINKING = ("thinking", "redacted_thinking")
BINDING_BETA = "thinking-binding-controls-2026-08-01"
BINDING_ERROR = re.compile(r"binding|prefix.?mismatch", re.I)


def _tool_schema(t):
    f = t["function"]
    return {"name": f["name"], "description": f.get("description", ""),
            "input_schema": f.get("parameters") or {"type": "object", "properties": {}}}


def _assistant_blocks(m):
    raw = m.get("_anthropic_content")
    if raw:
        return raw
    blocks = []
    if m.get("content"):
        blocks.append({"type": "text", "text": m["content"]})
    for c in m.get("tool_calls") or []:
        try:
            args = json.loads(c["function"].get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {"_unparsed_arguments": c["function"].get("arguments")}
        blocks.append({"type": "tool_use", "id": c["id"], "name": c["function"]["name"], "input": args})
    return blocks or [{"type": "text", "text": "(no content)"}]


def to_anthropic(messages):
    """OpenAI-style message list -> (system text, Anthropic messages with alternating roles)."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system" and m.get("content"))
    out = []

    def push(role, blocks):
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})
    for m in messages:
        if m["role"] == "system":
            continue
        if m["role"] == "assistant":
            push("assistant", _assistant_blocks(m))
        elif m["role"] == "tool":
            push("user", [{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": str(m.get("content") or "")}])
        else:  # user text (task message, harness notes)
            push("user", [{"type": "text", "text": str(m.get("content") or "")}])
    # tool_result blocks must come first in a user turn that answers tool calls
    for msg in out:
        if msg["role"] == "user":
            msg["content"].sort(key=lambda b: 0 if b["type"] == "tool_result" else 1)
    return system, out


def mark_cache(msgs):
    """Cache breakpoints on the last block of the last assistant turn and on the last block of the request (3 of the 4
    allowed, with the system prompt's). Marked blocks are copies: the agent keeps the API's blocks unchanged."""
    last_assistant = next((m for m in reversed(msgs) if m["role"] == "assistant"), None)
    for m in ([last_assistant] if last_assistant is not None else []) + ([msgs[-1]] if msgs else []):
        for i in range(len(m["content"]) - 1, -1, -1):
            if m["content"][i].get("type") not in THINKING:  # thinking blocks cannot carry a breakpoint
                m["content"][i] = dict(m["content"][i], cache_control=CACHE)
                break
    return msgs


class _Completions:
    def __init__(self, client):
        self._client = client
        self._drop_block = False  # set after the API rejected a thinking block that follows an edited turn

    def create(self, model, messages, tools=None, max_tokens=16000, reasoning_effort=None, temperature=None,
               thinking_budget=None, **_):
        system, msgs = to_anthropic(messages)
        req = dict(model=model, max_tokens=max_tokens, messages=mark_cache(msgs), cache_control=CACHE)
        if system:
            req["system"] = [{"type": "text", "text": system, "cache_control": CACHE}]
        if tools:
            req["tools"] = [_tool_schema(t) for t in tools]
        if thinking_budget:  # models that take a thinking budget instead of effort levels
            req["thinking"] = {"type": "enabled", "budget_tokens": int(thinking_budget)}
        elif reasoning_effort:
            req["output_config"] = {"effort": reasoning_effort}
        final = self._stream(req)
        raw = [b.model_dump(exclude_none=True) for b in final.content]
        text = "".join(b.get("text", "") for b in raw if b.get("type") == "text")
        thinking = "\n".join(b.get("thinking", "") for b in raw if b.get("type") == "thinking")
        calls = [SimpleNamespace(id=b["id"], type="function",
                                 function=SimpleNamespace(name=b["name"], arguments=json.dumps(b.get("input") or {})))
                 for b in raw if b.get("type") == "tool_use"]
        msg = SimpleNamespace(content=text, tool_calls=calls or None, reasoning=thinking or None,
                              _anthropic_content=raw)
        u = final.usage
        cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
        prompt = (u.input_tokens or 0) + cache_read + cache_write
        usage = SimpleNamespace(prompt_tokens=prompt, completion_tokens=u.output_tokens or 0,
                                prompt_tokens_details=SimpleNamespace(cached_tokens=cache_read),
                                cache_write_tokens=cache_write,
                                model_dump=lambda: {"prompt_tokens": prompt, "completion_tokens": u.output_tokens or 0,
                                                    "input_tokens": u.input_tokens, "cache_read": cache_read,
                                                    "cache_write": cache_write, "stop_reason": final.stop_reason})
        finish = {"tool_use": "tool_calls", "max_tokens": "length"}.get(final.stop_reason, "stop")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish)], usage=usage)


    def _stream(self, req):
        import anthropic
        for attempt in range(2):
            if self._drop_block:
                req["thinking"] = dict(req.get("thinking") or {"type": "adaptive"},
                                       block_binding={"prefix_mismatch_behavior": "drop_block"})
                req["extra_headers"] = {"anthropic-beta": BINDING_BETA}
            try:
                with self._client.messages.stream(**req) as stream:
                    return stream.get_final_message()
            except anthropic.BadRequestError as exc:
                if attempt or self._drop_block or not BINDING_ERROR.search(str(exc)):
                    raise
                self._drop_block = True


class AnthropicChat:
    """client.chat.completions.create(...) on top of anthropic.Anthropic().messages.stream(...)."""
    def __init__(self, api_key, base_url=None, timeout=1800):
        import anthropic
        kw = dict(timeout=timeout, max_retries=5)
        if api_key:  # otherwise the SDK takes ANTHROPIC_API_KEY or a bearer ANTHROPIC_AUTH_TOKEN (e.g. OpenRouter)
            kw["api_key"] = api_key
        if base_url:
            kw["base_url"] = base_url
        self.chat = SimpleNamespace(completions=_Completions(anthropic.Anthropic(**kw)))
