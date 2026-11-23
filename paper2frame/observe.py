"""Harness side of the run observer: merge the per-process event files of one RunPython call and summarise
what the framework actually sent, received and loaded (facts for the evaluation only; the agents never see them).

Trust: the events are written by the observer inside the processes of the code under test, into a directory that
code can write, so the code can forge, change or delete them. Every summary says so ("trust" in the facts, the first
line of the text); pipeline.run_python_tool adds, under "harness", what the harness itself saw outside the sandbox
(entry script, exit code, wall time, import path, the event files it found). Observer events only corroborate what
the code shows."""
import json
import math
import os
import stat
from pathlib import Path

OBSERVER_DIR = Path(__file__).resolve().parent / "observer"
# the observer files copied into a run's scratch and bound into the sandbox: sitecustomize.py and every obs_*.py
# (nothing else in OBSERVER_DIR is visible inside); the observer is installed in the evaluation's sandbox only
# (pipeline.run_python_tool)
OBSERVER_FILES = ("sitecustomize.py",) + tuple(sorted(f.name for f in OBSERVER_DIR.glob("obs_*.py") if f.is_file()))
TRUST = "untrusted: written in-process by the code under test"
# What the harness reads of the event files (written by the code under test, so their size and content are not under
# the harness's control): at most MAX_FILE_BYTES of each file and MAX_TOTAL_BYTES of all files together (whole lines
# only), at most MAX_EVENTS events. A file read only in part, or not at all, is marked in events_files()
# ("truncated", "bytes_read").
MAX_FILE_BYTES, MAX_TOTAL_BYTES, MAX_EVENTS = 64 << 20, 256 << 20, 1_000_000


def _files(obs_dir):
    return [f for f in sorted(Path(obs_dir).glob("events_*.jsonl")) if f.is_file() and not f.is_symlink()]


def _read_all(obs_dir):
    """[(file, text read, bytes read, bytes on disk, truncated)] within the limits above; a file that is not (or no longer) a
    regular file is skipped (opened without following links, never blocking)."""
    out, budget = [], MAX_TOTAL_BYTES
    for f in _files(obs_dir):
        try:
            fd = os.open(f, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            continue
        with os.fdopen(fd, "rb") as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode):
                continue
            cap = max(0, min(MAX_FILE_BYTES, budget))
            data = fh.read(cap + 1) if cap else b""
        cut = st.st_size > cap or len(data) > cap
        if cut:  # whole lines only
            data = data[:cap]
            data = data[:data.rfind(b"\n") + 1]
        budget -= len(data)
        out.append((f, data.decode(errors="ignore"), len(data), st.st_size, cut))
    return out


def _scalar(v):
    """A value usable as a set member or dict key: JSON scalars as they are, anything else (list, dict) as str()."""
    return v if isinstance(v, (str, int, float, bool, type(None))) else str(v)


def _t(e):
    """Sort key of an event: its time "t" when that is a finite number, else 0."""
    t = e.get("t", 0)
    if isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t):
        return t
    return 0


def _parse(text):
    for line in text.splitlines():
        try:
            e = json.loads(line)
        except (json.JSONDecodeError, RecursionError, ValueError):
            continue
        if isinstance(e, dict):  # anything else is not an event
            yield e


def events_files(obs_dir):
    """The event files in the observer's scratch as the harness finds them: name, size, lines, the pid in the name
    and the pids inside (what was written there; the writer is not attested), and whether the harness read the file
    only in part (the read limits above)."""
    rows = []
    for f, text, nread, size, cut in _read_all(obs_dir):
        lines = text.splitlines()
        pids = {_scalar(e.get("pid")) for e in _parse(text)}
        name_pid = f.stem[len("events_"):]
        rows.append({"file": f.name, "bytes": size, "lines": len(lines),
                     "pid_in_name": int(name_pid) if name_pid.isascii() and name_pid.isdigit() else name_pid,
                     "pids_in_events": sorted(pids, key=str), "bytes_read": nread, "truncated": cut})
    return {"count": len(rows), "files": rows,
            "read_limits": {"per_file_bytes": MAX_FILE_BYTES, "total_bytes": MAX_TOTAL_BYTES, "events": MAX_EVENTS}}


def load_events(obs_dir):
    """The events (JSON objects, one per line) of every event file, within the read limits, ordered by "t"."""
    events = []
    for _, text, _, _, _ in _read_all(obs_dir):
        for e in _parse(text):
            if len(events) >= MAX_EVENTS:
                break
            events.append(e)
    events.sort(key=_t)
    return events


def _size(n):
    if not isinstance(n, (int, float)) or isinstance(n, bool):
        return "size ?"
    return f"{n} B" if n < 2048 else f"{n / 1024:.1f} KB"


def _payload(p):
    if not isinstance(p, dict):
        return "?"
    t = p.get("type")
    if t == "collection":
        return "collection(" + ", ".join(f"{k}: {v.get('data_kind')} {_payload(v)}" for k, v in p.get("parts", {}).items()) + ")"
    if "bytes_len" in p:
        return f"{t}({p['bytes_len']} bytes)"
    if "dtype" in p:
        return f"{t}({p['dtype']}, {p.get('values')} values)"
    if t == "dict":
        dt = ", ".join(f"{k} x{v}" for k, v in (p.get("dtypes") or {}).items())
        s = f"dict({p.get('n_keys')} keys: {p.get('tensors')} tensors, {p.get('values')} values{', ' + dt if dt else ''}"
        if p.get("nested"):
            s += "; nested " + ", ".join(f"{k}: {_payload(v)}" for k, v in p["nested"].items())
        if p.get("other"):
            s += "; other " + ", ".join(f"{k}={v}" for k, v in list(p["other"].items())[:5])
        return s + ")"
    if t in ("list", "tuple"):
        return f"{t}[{p.get('len')}]"
    return t or "?"


def _meta(m):
    if not isinstance(m, dict) or not m.get("n_keys"):
        return "none"
    return ", ".join(m.get("keys", []))


def _load(c):
    if not isinstance(c, dict) or not c.get("comparable"):
        return "not comparable" + (f" ({c.get('why')})" if isinstance(c, dict) and c.get("why") else "")
    s = f"{c['common_keys']}/{c['sent_keys']} sent keys loaded, max |model - sent| = "
    s += "n/a" if c.get("max_abs_diff") is None else f"{c['max_abs_diff']:.3g}"
    if c.get("not_loaded"):
        s += f"; not in the model: {', '.join(c['not_loaded'][:4])}"
    if c.get("shape_or_type_mismatch"):
        s += f"; shape/type mismatch: {', '.join(c['shape_or_type_mismatch'][:4])}"
    return s


def summarize(events, limit=3500):
    """Return (text, facts). Rounds come from the server's model versions (APPFL) or the task header (NVFLARE).
    Events are untrusted input (module docstring): anything that is not a JSON object is ignored, a missing or
    malformed field never raises, and a round whose events cannot be described says so in the text."""
    events = [e for e in events if isinstance(e, dict)]
    errors = [e for e in events if e.get("event") == "observer_error"]
    rounds = {}
    for e in events:
        if e.get("event") == "observer_error":
            continue
        r = _scalar(e.get("round"))
        rounds.setdefault(r if r is not None else "?", []).append(e)
    facts = {"trust": TRUST, "events": len(events), "observer_errors": len(errors), "rounds": []}
    lines = ["--- framework observation (recorded inside the framework's own send/receive/load calls, not printed by "
             f"the code; {TRUST})"]
    if not events:
        lines.append("no framework send/receive/load call was observed in this run")
    keys = sorted((k for k in rounds if k != "?"), key=lambda x: (str(type(x)), x)) + (["?"] if "?" in rounds else [])
    for r in keys:
        evs = rounds[r]
        sends = [e for e in evs if e.get("event") == "server_send"]
        recv = [e for e in evs if e.get("event") == "server_receive"]
        part = sorted({str(e.get("client")) for e in recv})
        n = next((e.get("num_clients") for e in sends + recv if e.get("num_clients") is not None), None)
        facts["rounds"].append({"round": r, "server_sends": len(sends), "participants": part, "num_clients": n,
                                "loads": [{"client": e.get("client"), **_obj(e.get("compare"), "compare")}
                                          for e in evs if e.get("event") == "client_load"],
                                "uploads": [{"client": e.get("client"), "payload": e.get("payload"),
                                             "bytes": e.get("bytes"), "meta": e.get("meta")}
                                            for e in evs if e.get("event") == "client_upload"]})
        try:
            lines += _round_lines(r, evs, sends, recv, part, n)
        except Exception as exc:  # a malformed field of a (possibly forged) event
            lines.append(f"round {r}: the events of this round could not be described ({exc!r})")
    if errors:
        lines.append(f"observer errors: {len(errors)} (first: {errors[0].get('where')}: {errors[0].get('error')})")
    text = "\n".join(lines)
    if len(text) > limit:
        keep = lines[:1] + lines[1:limit // 200] + [f"... ({len(lines)} lines in total; the full record is in the run record)"]
        text = "\n".join(keep)[:limit]
    return text, facts


def _obj(v, name):
    """A dict to merge into a fact row: v itself when it is a dict, else nothing (or {name: v} for a non-empty value)."""
    return v if isinstance(v, dict) else ({name: v} if v else {})


def _round_lines(r, evs, sends, recv, part, n):
    """The text lines of one round (summarize)."""
    lines = []
    head = f"round {r}:"
    if sends:
        digests = {_scalar(e.get("digest")) for e in sends}
        to = sorted({str(e.get("client") or e.get("to")) for e in sends if (e.get("client") or e.get("to"))})
        kind = sends[0].get("data_kind")
        head += (f" server sent {_payload(sends[0].get('payload'))}, {_size(sends[0].get('bytes'))}"
                 f"{f' (data kind {kind})' if kind else ''}"
                 f", metadata: {_meta(sends[0].get('meta'))}"
                 f"{' to ' + ', '.join(to) if to else ''}"
                 f"{'' if len(digests) <= 1 else f' ({len(digests)} different models)'}")
    head += f"; server received from: {', '.join(part) if part else 'nobody'}"
    if n is not None:
        head += f" (clients known to the server: {n})"
    lines.append(head)
    clients = sorted({str(e.get("client")) for e in evs if e.get("event") in ("client_load", "client_upload",
                                                                               "client_receive")})
    for c in clients:
        ce = [e for e in evs if str(e.get("client")) == c]
        loads = [e for e in ce if e.get("event") == "client_load"]
        ups = [e for e in ce if e.get("event") == "client_upload"]
        row = f"  {c}:"
        if loads:
            first = loads[0]
            where = f" into {first['module']}" if first.get("module") else ""
            row += f" load{where}: {_load(first.get('compare'))}"
            if len(loads) > 1:
                row += f" (+{len(loads) - 1} more loads)"
        elif any(e.get("event") == "client_receive" for e in ce):
            row += " received the task; no model load observed"
        for u in ups[:1]:
            row += f" | upload: {_payload(u.get('payload'))}, {_size(u.get('bytes'))}, metadata: {_meta(u.get('meta'))}"
        lines.append(row)
    return lines
