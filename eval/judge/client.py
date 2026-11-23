"""The judge's model client (model, provider, effort, prices: a profile of config/judge.json). It reuses
core/anthropic_chat.py's adapter by subclassing and adds, for evaluation only: `strict: true` on the named tools
(submit_grade, submit_tags, submit_rubric, submit_failure), and a full log of every request body as sent to the SDK and every response (content blocks, stop reason, usage with
cache reads and writes) to a JSONL file. Requests go through our relay (baselines/anthropic_relay.py) with a per-run
key, so the relay's own log also has the cost of every call.
"""
import copy
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

V3 = Path(__file__).resolve().parents[2]
if str(V3 / "core") not in sys.path:
    sys.path.insert(0, str(V3 / "core"))
import agent as A  # noqa: E402
import anthropic_chat as AC  # noqa: E402

# The judge model and its settings come from a profile of config/judge.json (nothing model-specific in the code):
# PAPER2FRAME_JUDGE_PROFILE names the profile (default: the file's "default"), PAPER2FRAME_JUDGE_CONFIG another file.
# The relay sets exactly these model / effort / max_tokens (start it from the same
# profile). Only provider "anthropic" (the Messages API behind baselines/anthropic_relay.py) is implemented.
CONFIG = Path(__file__).resolve().parent / "config" / "judge.json"
SUPPORTED_PROVIDERS = ("anthropic",)


def load_profile(name=None, path=None):
    """(profile name, profile dict) from the judge config; fails clearly on a missing profile, a missing field or an
    unsupported provider."""
    import os
    path = Path(path or os.environ.get("PAPER2FRAME_JUDGE_CONFIG") or CONFIG)
    cfg = json.loads(path.read_text())
    name = name or os.environ.get("PAPER2FRAME_JUDGE_PROFILE") or cfg["default"]
    if name not in cfg.get("profiles", {}):
        raise SystemExit(f"judge profile {name!r} is not in {path} (profiles: {sorted(cfg.get('profiles', {}))})")
    prof = cfg["profiles"][name]
    missing = [k for k in ("model", "provider", "effort", "max_tokens", "price_usd_per_mtok") if k not in prof]
    missing += [f"price_usd_per_mtok.{k}" for k in ("input", "output", "cache_read", "cache_write")
                if k not in prof.get("price_usd_per_mtok", {})]
    if missing:
        raise SystemExit(f"judge profile {name!r} in {path} lacks {missing}")
    if prof["provider"] not in SUPPORTED_PROVIDERS:
        raise SystemExit(f"judge profile {name!r}: provider {prof['provider']!r} is not supported by eval/judge/client.py "
                         f"(supported: {', '.join(SUPPORTED_PROVIDERS)})")
    return name, prof


JUDGE_PROFILE, _PROF = load_profile()
JUDGE_MODEL = _PROF["model"]
JUDGE_PROVIDER = _PROF["provider"]
JUDGE_EFFORT = _PROF["effort"]
JUDGE_MAX_TOKENS = int(_PROF["max_tokens"])
# USD per million tokens of the profile (cache writes: 5-minute TTL)
PRICE = {k: float(_PROF["price_usd_per_mtok"][k]) for k in ("input", "output", "cache_read", "cache_write")}
# optional second rate card above a prompt length (long_prompt_above_tokens), applied per request
PRICE_LONG = ({k: float(_PROF["price_long_usd_per_mtok"][k]) for k in ("input", "output", "cache_read", "cache_write")}
              if _PROF.get("price_long_usd_per_mtok") else None)
LONG_ABOVE = int(_PROF.get("long_prompt_above_tokens") or 0)


def request_usd(u):
    """USD of one request's usage with the profile's rate card for its prompt length."""
    prompt = sum(u.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
    p = PRICE_LONG if PRICE_LONG and LONG_ABOVE and prompt > LONG_ABOVE else PRICE
    return ((u.get("input_tokens") or 0) * p["input"] + (u.get("output_tokens") or 0) * p["output"]
            + (u.get("cache_read_input_tokens") or 0) * p["cache_read"]
            + (u.get("cache_creation_input_tokens") or 0) * p["cache_write"]) / 1e6


def settings():
    """What a record keeps about the judge model (profile, model, provider, effort, max_tokens, prices)."""
    return {"profile": JUDGE_PROFILE, "model": JUDGE_MODEL, "provider": JUDGE_PROVIDER, "effort": JUDGE_EFFORT,
            "max_tokens": JUDGE_MAX_TOKENS, "price_usd_per_mtok": dict(PRICE),
            "price_long_usd_per_mtok": PRICE_LONG, "long_prompt_above_tokens": LONG_ABOVE or None}


class LoggingCompletions(AC._Completions):
    def __init__(self, client, log_path, strict_tools):
        super().__init__(client)
        self.log_path = Path(log_path)
        self.strict = set(strict_tools)
        self.n = 0

    def _write(self, rec):
        with self.log_path.open("a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

    def _stream(self, req):
        for t in req.get("tools") or []:
            if t.get("name") in self.strict:
                t["strict"] = True
        self.n += 1
        t0 = time.time()
        self._write({"t": round(t0, 3), "event": "request", "n": self.n, "body": copy.deepcopy(req)})
        try:
            final = super()._stream(req)
        except Exception as exc:
            self._write({"t": round(time.time(), 3), "event": "error", "n": self.n, "error": repr(exc)[:2000],
                         "status_code": getattr(exc, "status_code", None)})
            raise
        u = final.usage
        self._write({"t": round(time.time(), 3), "event": "response", "n": self.n, "seconds": round(time.time() - t0, 2),
                     "id": getattr(final, "id", None), "model": getattr(final, "model", None),
                     "stop_reason": final.stop_reason,
                     "content": [b.model_dump(exclude_none=True) for b in final.content],
                     "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                               "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
                               "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0}})
        return final


class LoggingChat:
    def __init__(self, api_key, base_url, log_path, strict_tools, timeout=1800):
        import anthropic
        kw = dict(timeout=timeout, max_retries=5)
        if api_key:
            kw["api_key"] = api_key
        if base_url:
            kw["base_url"] = base_url
        from types import SimpleNamespace
        self.chat = SimpleNamespace(completions=LoggingCompletions(anthropic.Anthropic(**kw), log_path, strict_tools))


@dataclass
class JudgeEndpoint(A.ModelEndpoint):
    """A ModelEndpoint whose client logs everything and marks the submit tools strict (evaluation only)."""
    log_path: str = ""
    strict_tools: list = field(default_factory=list)

    def client(self):
        return LoggingChat(self.api_key, self.base_url, self.log_path, self.strict_tools)


def endpoint(base_url, run_key, log_path, strict_tools):
    return JudgeEndpoint(base_url=base_url, model=JUDGE_MODEL, api_key=run_key, temperature=0.0,
                         max_tokens=JUDGE_MAX_TOKENS, reasoning_effort=JUDGE_EFFORT, provider=JUDGE_PROVIDER,
                         log_path=str(log_path), strict_tools=list(strict_tools))


def usage_from_log(log_path):
    """Totals over the logged responses: calls, input, output, cache reads, cache writes."""
    tot = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
           "cache_creation_input_tokens": 0, "errors": 0, "usd": 0.0, "long_calls": 0, "max_prompt_tokens": 0}
    p = Path(log_path)
    if not p.is_file():
        return tot
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r["event"] == "response":
            tot["calls"] += 1
            for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                tot[k] += r["usage"].get(k) or 0
            prompt = sum(r["usage"].get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens",
                                                          "cache_creation_input_tokens"))
            tot["usd"] += request_usd(r["usage"])
            tot["max_prompt_tokens"] = max(tot["max_prompt_tokens"], prompt)
            tot["long_calls"] += bool(LONG_ABOVE and prompt > LONG_ABOVE)
        elif r["event"] == "error":
            tot["errors"] += 1
    return tot


def relay_spent(usage_log):
    """USD spent so far according to a relay usage log (baselines/anthropic_relay.py rows; the relay's own price
    table via its row_cost). 0 when the log does not exist."""
    p = Path(usage_log)
    if not p.is_file():
        return 0.0
    if str(V3 / "baselines") not in sys.path:
        sys.path.insert(0, str(V3 / "baselines"))
    import anthropic_relay as AR
    total = 0.0
    for line in p.read_text(errors="ignore").splitlines():
        try:
            total += AR.row_cost(json.loads(line)) or 0.0
        except (ValueError, TypeError):
            continue
    return round(total, 4)


def usd(tot):
    if "usd" in tot:  # per-request rate cards (usage_from_log totals and their sums)
        return round(tot["usd"], 4)
    return round((tot["input_tokens"] * PRICE["input"] + tot["output_tokens"] * PRICE["output"]
                  + tot["cache_read_input_tokens"] * PRICE["cache_read"]
                  + tot["cache_creation_input_tokens"] * PRICE["cache_write"]) / 1e6, 4)


if __name__ == "__main__":
    # `python eval/judge/client.py --shell`: the active profile as shell assignments, for the relay start in
    # eval/judge/README.md (the relay then forces exactly this model, effort and max_tokens)
    if sys.argv[1:] == ["--shell"]:
        import shlex
        for k, v in (("JUDGE_PROFILE", JUDGE_PROFILE), ("MODEL", JUDGE_MODEL), ("EFFORT", JUDGE_EFFORT),
                     ("MAX_TOKENS", JUDGE_MAX_TOKENS), ("JUDGE_PROVIDER", JUDGE_PROVIDER)):
            print(f"{k}={shlex.quote(str(v))}")
    else:
        print(json.dumps(settings(), indent=1))
