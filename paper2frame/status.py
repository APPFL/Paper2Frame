"""Run status classes from harness evidence only: one rule for every consumer (queues, eval/prepare.py, reports).

  python paper2frame/status.py <out_path> [--kind pipeline|baseline]

prints "<class>\t<status>\t<reason>" for the run at <out_path> (the run directory, as given to pipeline.py --out or
run_baseline.py --out). The report is <out>.harness/report.json when the run has a harness directory, else
<out>/report.json; the wall-clock cap's TIMEOUT marker and the harness's own records of a run are read from the same
place. Exit code: 0 done, 1 harness_failure, 2 running, 3 usage error.

classify(report, kind, extra) -> "done" | "harness_failure" | "running"

Only what the harness itself wrote counts as evidence: the report (written by pipeline.py or run_baseline.py, outside
the system's reach), the TIMEOUT marker, and two files in <run>.harness/ written by run_baseline.py or a launcher:
  sandbox_error.txt     the sandbox could not be set up (non-empty: the harness's message)
  harness_events.json   {"oom_kill": int, "harness_signal": str|null, "setup_complete": bool}: kills by the sandbox's
                        memory limit (the scope's memory.events oom_kill), a signal the harness (not the system) sent,
                        other than the cap's, and whether the sandbox setup completed.
Never the system's own output: an exit code the system can choose itself (97, 137, 143, ...) does not make a run a
harness failure. Baselines' relay usage (report["usage"], written by run_baseline.py from the relay's log): requests,
upstream_errors (requests the relay answered with its own 502 or an upstream error) and last_status (the relay's
status of the last request).

  running          the run's recorded process (report pid/pid_start) is alive, whatever the report says (the report
                   is saved with its status before the harness's post-processing ends; pipeline.py saves a report
                   without a status the moment it starts); no report yet (and no TIMEOUT marker).
  done             the system itself finished or failed: status "finished"; "timeout" (the cap; for a baseline also
                   with zero completed relay requests: a call may have been in flight); "stopped:
                   cost_cap", "stopped: context_window", "stopped: no_tool_call", "stopped: turn_budget",
                   "stopped: input_token_budget" / "stopped: output_token_budget" (also "stopped: token_budget");
                   an OOM kill by the sandbox's memory limit (harness_events.json oom_kill > 0, not "timeout"): the
                   system's own memory use, a system failure;
                   "stopped: killed" when the cap's TIMEOUT marker is there (the cap's SIGTERM came early);
                   "stopped: api_error: ..." whose recorded HTTP status is a 4xx other than 401/403/404/408/409/429
                   (the endpoint refused the request for its content; from report["api_error"] status_code, or for
                   reports without it the status code of the exception type, never the message text);
                   a baseline's "exited N" (any N) when the system made at least one relay request, not all of them
                   failed upstream, the last one did not fail upstream, and the harness recorded no
                   signal of its own; a baseline that ended by itself ("finished" / "exited N") after its sandbox
                   setup completed with zero relay requests when an earlier attempt of the cell
                   (<runs>/_attempts/<system>/<cell>__*) also made zero requests: a system failure, reason
                   "no model call"; no report (or one without a status) but the cap's TIMEOUT marker.
  harness_failure  the harness could not run the system: "map_not_ready"; sandbox_error.txt; harness_events.json with
                   a harness_signal (unless the status is "timeout");
                   "stopped: killed" without a TIMEOUT marker (a kill from outside); "stopped: api_error: ..." with a
                   5xx or 401/403/404/408/409/429 status, a connection/timeout exception type, or an exception without
                   any HTTP status (e.g. IndexError in the harness's client: not a refusal by the endpoint); a baseline
                   whose relay requests all failed upstream (usage.upstream_errors == requests > 0) or whose last
                   request failed upstream (usage.last_status 5xx) before it ended: the endpoint was down; a baseline
                   with zero relay requests that ended by itself after its setup, the first time (it is
                   retried once; see done); zero relay requests otherwise (or "exited N" with unknown relay usage); a
                   report without a top-level "status" whose process is gone or unknown (a crash); no report and the
                   process gone; any status this module does not know.

Only the TOP-LEVEL "status" key counts (the review stage's status is report["review"]["review_status"]).

extra (all optional): {"timeout_marker": bool, "alive": bool|None, "requests": int|None, "sandbox_error": str|None,
"harness_events": dict|None, "earlier_attempts": [{"attempt", "status", "requests", "setup_complete",
"sandbox_error"}]}; the CLI fills them from disk (alive from the report's pid/pid_start when the run wrote them, else
unknown; earlier_attempts for a baseline with zero requests).
"""
import glob
import json
import os
import re
import stat
import sys
from pathlib import Path

DONE, HARNESS, RUNNING = "done", "harness_failure", "running"
SYSTEM_STOPS = {"cost_cap", "context_window", "no_tool_call", "turn_budget", "token_budget", "input_token_budget",
                "output_token_budget"}
HARNESS_STOPS = {"killed"}
# A pipeline arm's "stopped: api_error" is classified by the recorded HTTP status code or exception type, never by a
# regex over the message text. The report's "api_error" (core/agent.py api_error_record: type, module, status_code)
# is used when present; otherwise the leading exception type of the stop reason is taken (TYPE_STATUS gives the
# status code its class always has).
HARNESS_HTTP = {401, 403, 404, 408, 409, 429}  # auth, not found, timeout, conflict, rate limit: the endpoint's side
TYPE_STATUS = {"BadRequestError": 400, "AuthenticationError": 401, "PermissionDeniedError": 403, "NotFoundError": 404,
               "ConflictError": 409, "UnprocessableEntityError": 422, "RateLimitError": 429,
               "InternalServerError": 500, "ServiceUnavailableError": 503, "OverloadedError": 529,
               "DeadlineExceededError": 504}
CONNECTION_TYPES = {"APIConnectionError", "APITimeoutError", "APIResponseValidationError", "ConnectError",
                    "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout", "ReadError", "WriteError",
                    "RemoteProtocolError", "LocalProtocolError", "TimeoutException", "NetworkError", "TransportError",
                    "ConnectionError", "ConnectionResetError", "ConnectionRefusedError", "ConnectionAbortedError",
                    "BrokenPipeError", "TimeoutError", "ServerDisconnectedError", "ClientConnectorError",
                    "ClientOSError", "IncompleteRead", "ProtocolError"}
SANDBOX_ERROR_FILE = "sandbox_error.txt"      # <run>.harness/, written by the harness
HARNESS_EVENTS_FILE = "harness_events.json"   # <run>.harness/, {"oom_kill": int, "harness_signal": str|null, ...}
HARNESS_FILE_LIMIT = 64 << 10


def _requests(report, extra):
    if "requests" in extra:
        return extra["requests"]
    usage = report.get("usage")
    if not isinstance(usage, dict) or "requests" not in usage:
        return None
    return usage.get("requests")


def _harness_evidence(extra, status, kind="baseline"):
    """(reason) when the harness's own records show it failed the run (sandbox setup, its own signal), else
    None. A run that reached the cap ("timeout") is the cap's, whatever else happened."""
    err = extra.get("sandbox_error")
    if isinstance(err, str) and err.strip():
        return "sandbox setup failed (harness record: " + err.strip().splitlines()[0][:200] + ")"
    if status == "timeout":
        return None
    ev = extra.get("harness_events")
    if isinstance(ev, dict):
        sig = ev.get("harness_signal")
        if isinstance(sig, str) and sig.strip():
            return f"stopped by the harness (harness record: signal {sig.strip()[:40]})"
    return None


def _oom_kills(extra):
    """The sandbox's OOM kills the harness recorded (harness_events.json oom_kill), else 0."""
    ev = extra.get("harness_events")
    oom = ev.get("oom_kill") if isinstance(ev, dict) else None
    return oom if isinstance(oom, int) and not isinstance(oom, bool) and oom > 0 else 0


def api_error_class(report, status):
    """(class, reason) of a pipeline run that stopped with "stopped: api_error": by the HTTP status code
    the report records (report["api_error"]["status_code"]) or the exception type, never the message text."""
    rec = report.get("api_error") if isinstance(report.get("api_error"), dict) else None
    if rec is not None:
        typ = str(rec.get("type") or "")
        code = rec.get("status_code")
        how = "recorded"
    else:  # no api_error record: "stopped: api_error: <Type>(...)" - the exception type only
        m = re.match(r"stopped: api_error: ([A-Za-z_][\w.]*)\(", status)
        typ = m.group(1).rsplit(".", 1)[-1] if m else ""
        code = TYPE_STATUS.get(typ)
        how = "legacy record: exception type only"
    if isinstance(code, int) and not isinstance(code, bool):
        if code >= 500 or code in HARNESS_HTTP:
            return HARNESS, f"endpoint/relay failure (HTTP {code}, {typ or 'type unknown'}; {how})"
        if 400 <= code < 500:
            return DONE, f"the endpoint refused the system's request (HTTP {code}, {typ or 'type unknown'}; {how})"
        return HARNESS, f"unexpected HTTP status {code} ({typ or 'type unknown'}; {how})"
    if typ in CONNECTION_TYPES:
        return HARNESS, f"endpoint unreachable or no valid response ({typ}, no HTTP status; {how})"
    if not typ:
        return HARNESS, f"api_error without a recorded exception type ({how})"
    return HARNESS, (f"the harness's model client raised {typ} with no HTTP status ({how}): not a refusal of the "
                     "system's request by the endpoint")


def upstream_failed(last_status):
    """The relay's status of a request that failed upstream (baselines' usage.last_status): an HTTP
    status >= 500 (the relay's own 502 included) or a status text naming an upstream error."""
    if isinstance(last_status, bool):
        return False
    if isinstance(last_status, int):
        return last_status >= 500
    return isinstance(last_status, str) and ("upstream" in last_status.lower() or
                                             bool(re.fullmatch(r"5\d\d", last_status.strip())))


def _zero_request_earlier(extra):
    """The earlier attempts of the cell (extra["earlier_attempts"], from <runs>/_attempts/<system>/<cell>__*) that also
    made zero relay requests and whose sandbox setup did not fail."""
    rows = extra.get("earlier_attempts") or []
    return [a for a in rows if isinstance(a, dict) and a.get("requests") == 0 and a.get("status") != "timeout"
            and not a.get("sandbox_error") and a.get("setup_complete") is not False]


def explain(report, kind, extra=None):
    """(class, reason) for a run; see the module docstring."""
    extra = dict(extra or {})
    if kind not in ("pipeline", "baseline"):
        raise ValueError(f"kind must be 'pipeline' or 'baseline', not {kind!r}")
    if extra.get("alive") is True:  # a live process is a running run, whatever its report says so far
        return RUNNING, "the run's process is alive"
    if report is None:
        if extra.get("timeout_marker"):
            return DONE, "no report; TIMEOUT marker (the wall-clock cap)"
        if extra.get("alive") is False:
            return HARNESS, "no report and the run's process is gone"
        return RUNNING, "no report yet"
    if not isinstance(report, dict):
        return HARNESS, "report is not a JSON object"
    status = report.get("status")
    if not isinstance(status, str) or not status:
        if extra.get("timeout_marker"):
            return DONE, "report without a status; TIMEOUT marker (the wall-clock cap)"
        if extra.get("alive") is False:
            return HARNESS, "report without a top-level status and its process is gone (crash)"
        return HARNESS, "report without a top-level status and no live process recorded (crash)"
    if status == "map_not_ready":
        return HARNESS, "the framework map was not READY"
    evidence = _harness_evidence(extra, status, kind)
    if evidence:
        return HARNESS, evidence
    oom = _oom_kills(extra)
    if oom and status != "timeout":  # the system's own memory use (same memory limit for every system)
        return DONE, f"killed by the sandbox's memory limit (harness record: oom_kill {oom}): a system failure"
    if kind == "baseline":
        reqs = _requests(report, extra)
        usage = report.get("usage") if isinstance(report.get("usage"), dict) else {}
        if status == "timeout":  # the cap's, also with zero completed requests (one may be in flight)
            return DONE, "timeout" + (" (no relay request completed before the cap)" if reqs == 0 else "")
        m = re.fullmatch(r"exited (-?\d+)", status)
        exited = bool(m) or status == "finished"
        up = usage.get("upstream_errors")
        if (isinstance(up, int) and isinstance(reqs, int) and not isinstance(up, bool) and reqs > 0 and up >= reqs
                and status != "stopped: cost_cap"):
            return HARNESS, f"endpoint down: all {reqs} relay requests failed upstream (upstream_errors {up})"
        if exited and upstream_failed(usage.get("last_status")):
            return HARNESS, (f"endpoint down: the last relay request failed upstream (status {usage.get('last_status')})"
                             f" before the system ended ({status})")
        if reqs == 0:
            ev = extra.get("harness_events") if isinstance(extra.get("harness_events"), dict) else {}
            if exited and ev.get("setup_complete") is True:
                earlier = _zero_request_earlier(extra)
                if earlier:
                    return DONE, (f"no model call: the system ended ({status}) after the sandbox setup with zero relay "
                                  f"requests, as its earlier attempt {earlier[-1].get('attempt')} did (a system failure)")
                return HARNESS, (f"zero relay requests: the system ended ({status}) after the sandbox setup without a "
                                 "model call; retried once")
            return HARNESS, "zero relay requests" + ("" if ev.get("setup_complete") is True else
                                                     " (the sandbox setup is not recorded as complete)")
        if m or (status == "stopped: cost_cap" and re.fullmatch(r"exited (-?\d+)", str(report.get("exit_status")))):
            code = int((m or re.fullmatch(r"exited (-?\d+)", str(report.get("exit_status")))).group(1))
            if status == "stopped: cost_cap":
                return DONE, "the relay's cost cap"
            if reqs is None:
                return HARNESS, f"exited {code} with unknown relay usage (cannot show the system ran)"
            # any exit code is the system's own (it can choose 137 or 143 itself); a kill by the
            # harness shows in harness_events.json, a sandbox that did not start in sandbox_error.txt
            return DONE, f"the system exited {code} after {reqs} relay requests"
    if status in ("finished", "timeout"):
        return DONE, status
    if status.startswith("stopped: "):
        reason = status[len("stopped: "):]
        if reason in SYSTEM_STOPS:
            return DONE, reason
        if reason in HARNESS_STOPS:
            if extra.get("timeout_marker"):
                return DONE, "killed by the wall-clock cap (TIMEOUT marker)"
            return HARNESS, reason
        if reason.startswith("api_error"):
            return api_error_class(report, status)
    return HARNESS, f"unknown status {status!r}"


def classify(report, kind, extra=None):
    """'done' | 'harness_failure' | 'running' (module docstring)."""
    return explain(report, kind, extra)[0]


def harness_of(out):
    """<out>.harness when the run has one (a directory or a link to one), else <out> itself."""
    out = Path(out)
    h = out.parent / (out.name + ".harness")
    return h if (h.exists() or h.is_symlink()) else out


def _alive(report):
    """True/False when the report names its process (pid, pid_start), None when it does not."""
    pid, started = report.get("pid"), report.get("pid_start")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        ticks = int(fields[19])
        btime = next(int(l.split()[1]) for l in Path("/proc/stat").read_text().splitlines() if l.startswith("btime "))
    except (OSError, ValueError, IndexError, StopIteration):
        return False
    if fields[0] in ("Z", "X"):
        return False
    try:
        return started is None or abs(btime + ticks / os.sysconf("SC_CLK_TCK") - float(started)) < 5
    except (TypeError, ValueError):
        return False


def _read_small(path, limit=HARNESS_FILE_LIMIT):
    """A regular file's text (at most `limit` bytes; never through a link, never blocking on a pipe), or None."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as fh:
        if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            return None
        return fh.read(limit).decode("utf-8", "replace")


def read_run(out, kind=None):
    """(report or None, kind, extra) for the run at out, from disk: the report, the TIMEOUT marker and the harness's
    own records, all in the harness directory (harness_of); nothing the system wrote."""
    out = Path(out)
    h = harness_of(out)
    report = None
    text = _read_small(h / "report.json", 64 << 20)
    if text is not None:
        try:
            report = json.loads(text)
        except ValueError:
            report = {"status": None, "_unreadable": True}
    if kind is None:
        kind = "baseline" if (report or {}).get("exit_code", "-") != "-" or (out / "command.json").exists() \
            else "pipeline"
    extra = {"timeout_marker": (h / "TIMEOUT").exists()}
    if isinstance(report, dict):
        extra["alive"] = _alive(report)
    if h != out:  # without a harness-only directory nothing there is harness evidence
        extra.update(_harness_files(h))
    if kind == "baseline" and isinstance(report, dict) and _requests(report, {}) == 0:
        extra["earlier_attempts"] = earlier_attempts(out)
    return report, kind, extra


def _harness_files(h):
    """sandbox_error and harness_events from a harness directory (only the keys found)."""
    out = {}
    err = _read_small(h / SANDBOX_ERROR_FILE)
    if err is not None:
        out["sandbox_error"] = err
    ev = _read_small(h / HARNESS_EVENTS_FILE)
    if ev is not None:
        try:
            out["harness_events"] = json.loads(ev)
        except ValueError:
            out["harness_events"] = None
    return out


def earlier_attempts(out):
    """The cell's earlier attempts, moved aside by the queue to <runs>/_attempts/<system>/<cell>__<old relay run id>:
    [{"attempt", "status", "requests", "setup_complete", "sandbox_error"}], from each attempt's own harness directory
    (for the retry-once rule of zero-request exits)."""
    out = Path(out)
    att = out.parent.parent / "_attempts" / out.parent.name
    rows = []
    try:
        cands = sorted(att.glob(glob.escape(out.name) + "__*")) if att.is_dir() else []
    except OSError:
        return rows
    for a in cands:
        if a.name.endswith((".harness", ".observations", ".log")):
            continue
        h = harness_of(a)
        text = _read_small(h / "report.json", 64 << 20)
        try:
            rep = json.loads(text) if text else None
        except ValueError:
            rep = None
        rep = rep if isinstance(rep, dict) else {}
        files = _harness_files(h) if h != a else {}
        ev = files.get("harness_events") if isinstance(files.get("harness_events"), dict) else {}
        rows.append({"attempt": a.name, "status": rep.get("status"), "requests": _requests(rep, {}),
                     "setup_complete": ev.get("setup_complete"),
                     "sandbox_error": bool((files.get("sandbox_error") or "").strip())})
    return rows


def main(argv):
    args = [a for a in argv if not a.startswith("--kind")]
    kind = None
    for i, a in enumerate(argv):
        if a.startswith("--kind="):
            kind = a.split("=", 1)[1]
        elif a == "--kind" and i + 1 < len(argv):
            kind = argv[i + 1]
            args.remove(kind)
    if len(args) != 1 or kind not in (None, "pipeline", "baseline"):
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 3
    report, kind, extra = read_run(args[0], kind)
    cls, reason = explain(report, kind, extra)
    status = (report or {}).get("status") if isinstance(report, dict) else None
    print(f"{cls}\t{status if status else ('TIMEOUT marker' if extra.get('timeout_marker') else '-')}\t{reason}")
    return {DONE: 0, HARNESS: 1, RUNNING: 2}[cls]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
