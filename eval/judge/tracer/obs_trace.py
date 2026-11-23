"""Evaluation-only execution tracer. Loaded by the sandbox's sitecustomize only when
PAPER2FRAME_EVAL_TRACE names its config file (eval/judge/trace_hook.py sets it for eval/eval_run.py --trace; generation
never sets it). It is not part of the code being run and never changes what that code does: callbacks only record.

Python 3.14 sys.monitoring, tool id TOOL_ID:
  - PY_START on every code object once: a code object of a submission file (by path under a submission root, or by
    the SHA-256 of its file's content: a framework may copy job code into its workspace, and framework_patch files run from
    the framework overlay) gets local LINE events (each line recorded the first time, then DISABLE) and keeps
    PY_START for up to SUB_CALL_CAP calls, on each of which the thread's call stack is walked for the configured
    framework round-driver functions; a framework code object keeps PY_START for up to FW_CALL_CAP calls, recording
    which submission function called it; anything else is DISABLEd at its first call.
  - Records are appended to $OBS_EVENTS_DIR/trace_<pid>.jsonl immediately (os.write on an O_APPEND descriptor; a new
    file after fork), so child processes and killed processes keep what they wrote.
Record kinds ("k"): proc, file, fn (first execution of a submission function), L (first execution of a line), call
(a new combination of a submission code object and the set of drivers on its stack; b=1: a module or class body), fwfile (first framework file
executed), fwcall (a framework function called directly from a submission function), driver (a driver function
started), exit (atexit: rusage), err (a tracer error; tracing goes on).
Round and failure signals (config "round_points", "failure_calls", "job_entry_points" from
config/<framework>.json, evaluation-only):
  round    a configured round point (a server-side aggregation or global-model update of the framework, or a function
           of that name the framework calls from its round loop) returned normally with a result that passes the point's
           check (and, with self_bases, whose self derives from a named framework class; PY_RETURN, set on that code
           object only); p = point id, n = completions of that point in this process;
  jobfail  the framework reported or suffered a fatal job failure: how = "called" (a configured failure function was
           called, e.g. NVFLARE's system_panic; arg = its first string argument), "raised" (a configured job entry point
           exited by an exception; PY_UNWIND, global but filtered by code object) or "status" (a job entry point returned a
           status outside its ok_returns);
  uncaught an exception nobody caught ended a thread (threading.excepthook) or the main thread (sys.excepthook); fw =
           framework files on its traceback (the original hooks still run afterwards).
"""
import atexit
import hashlib
import json
import os
import sys
import threading
import time

TOOL_ID = 3  # not DEBUGGER_ID (0), COVERAGE_ID (1), PROFILER_ID (2) or OPTIMIZER_ID (5)
SUB_CALL_CAP = 50
FW_CALL_CAP = 500
HASH_LIMIT = 8 << 20  # bytes of a file hashed to recognise a copied submission file
ROUND_EMIT_CAP = 5000  # round events written per point and process (the count in the last one stays exact up to here)
FAIL_EMIT_CAP = 50     # jobfail / uncaught events written per process
CO_NEWLOCALS = 0x2  # set on function code objects; module and class bodies ("b": 1 in the records) do not have it

_state = {"fd": None, "pid": None}
_local = threading.local()


def _open():
    out = os.environ.get("OBS_EVENTS_DIR")
    if not out:
        return None
    try:
        fd = os.open(os.path.join(out, f"trace_{os.getpid()}.jsonl"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    except OSError:
        fd = None
    _state.update(fd=fd, pid=os.getpid())
    return fd


def emit(k, **fields):
    try:
        if _state["pid"] != os.getpid():
            _open()
        fd = _state["fd"]
        if fd is None:
            return
        fields["k"] = k
        os.write(fd, (json.dumps(fields, default=str, separators=(",", ":")) + "\n").encode())
    except Exception:
        pass


class Tracer:
    def __init__(self, cfg, fw_roots):
        self.sub_roots = [os.path.normpath(r) for r in cfg.get("submission_roots", [])]
        self.fw_roots = sorted({os.path.normpath(r) for r in fw_roots if r}, key=len, reverse=True)
        self.manifest = cfg.get("manifest", {})  # sha256 -> path relative to the submission
        self.drivers = {(d["file"], d["qualname"]) for d in cfg.get("drivers", [])}
        self.fw_package = cfg.get("framework")  # the framework's top-level package name
        self.obs_dir = os.path.normpath(os.path.dirname(os.path.abspath(__file__)))  # the observer's wrappers live here
        self.skip_prefixes = tuple(sorted({os.path.normpath(p) + os.sep for p in
                                           (sys.prefix, sys.base_prefix, sys.exec_prefix, self.obs_dir)
                                           if p}, key=len, reverse=True))
        self.files = {}   # co_filename -> (kind, rel, file id, framework rel of a framework_patch file or None)
        self.codes = {}   # (code, co_filename) -> the same
        self.calls = {}   # (code, co_filename) -> number of PY_START seen
        self.seen_fn, self.seen_line, self.seen_combo, self.seen_fw, self.seen_fwcall = set(), set(), set(), set(), set()
        self.next_id = 0
        # round / failure signals (config round_points, failure_calls, job_entry_points)
        self.round_points = [p for p in cfg.get("round_points", []) if p.get("id")]
        self.fail_calls = {(d["file"], d["qualname"]): d.get("id") or d["qualname"] for d in cfg.get("failure_calls", [])}
        self.entries = {(d["file"], d["qualname"]): d for d in cfg.get("job_entry_points", [])}
        self.special = {}      # (code, co_filename) -> (round points, entry point or None, failure id or None)
        self.ret_watch = {}    # (code, co_filename) -> (round points, entry point or None): PY_RETURN set on it
        self.unwind_watch = {} # (code, co_filename) -> entry point: an exception leaving it is recorded
        self.round_counts = {}
        self.n_fail = 0

    # ---------------------------------------------------------------- classification
    def _under(self, path, roots):
        for r in roots:
            if path == r or path.startswith(r + os.sep):
                return r
        return None

    def _sha(self, path):
        try:
            if os.path.getsize(path) > HASH_LIMIT:
                return None
            with open(path, "rb") as fh:
                return hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            return None

    def patch_rel(self, rel):
        """framework_patch/[...]/<package>/x.py -> <package>/x.py (the framework module the patch file stands for)."""
        parts = rel.split(os.sep)
        if not parts or parts[0] != "framework_patch" or not self.fw_package or self.fw_package not in parts[1:]:
            return None
        return os.sep.join(parts[parts.index(self.fw_package, 1):])

    def classify_file(self, filename):
        hit = self.files.get(filename)
        if hit is not None:
            return hit
        kind, rel, how = "other", None, None
        if filename and not filename.startswith("<"):
            path = os.path.normpath(os.path.abspath(filename))
            if os.path.dirname(path) == self.obs_dir:
                kind = "obs"
            root = None if kind == "obs" else self._under(path, self.sub_roots)
            if root is not None:
                kind, rel, how = "sub", os.path.relpath(path, root), "path"
            elif kind == "obs":
                pass
            elif not path.startswith(self.skip_prefixes) and path.endswith(".py"):
                rel = self.manifest.get(self._sha(path)) if self.manifest else None
                if rel is not None:
                    kind, how = "sub", "sha256"
            if kind == "other":
                root = self._under(path, self.fw_roots)
                if root is not None:
                    kind, rel = "fw", os.path.relpath(path, root)
        fid, fwrel = None, None
        if kind == "sub":
            fid = self.next_id
            self.next_id += 1
            fwrel = self.patch_rel(rel)
            emit("file", id=fid, rel=rel, how=how, path=filename, fwrel=fwrel)
        if (kind == "fw" or fwrel) and (rel if kind == "fw" else fwrel) not in self.seen_fw:
            self.seen_fw.add(rel if kind == "fw" else fwrel)
            emit("fwfile", rel=rel if kind == "fw" else fwrel, patched=bool(fwrel))
        hit = (kind, rel, fid, fwrel)
        self.files[filename] = hit
        return hit

    def classify(self, code):
        # keyed by (code, filename): code objects compare equal regardless of co_filename, so a framework's copy of a
        # submission file (e.g. written to a temp file, imported, deleted) would otherwise share the original's cache
        # entry, its file would not be classified while it still exists, and its functions (run after the copy was
        # deleted) could no longer be recognised by content
        key = (code, code.co_filename)
        hit = self.codes.get(key)
        if hit is None:
            hit = self.classify_file(code.co_filename)
            self.codes[key] = hit
        return hit

    # ---------------------------------------------------------------- callbacks
    def py_start(self, code, offset):
        if getattr(_local, "busy", False):
            return None
        _local.busy = True
        try:
            kind, rel, fid, fwrel = self.classify(code)
            if kind in ("other", "obs"):
                return sys.monitoring.DISABLE
            ckey = (code, code.co_filename)
            n = self.calls.get(ckey, 0) + 1
            self.calls[ckey] = n
            frame = sys._getframe(1)
            if n == 1:
                self.setup_special(code, ckey, kind, rel if kind == "fw" else fwrel)
            sp = self.special.get(ckey)
            if sp is not None and sp[2] is not None:
                self.fail_called(sp[2], code, frame)
            if kind == "sub":
                if n == 1:
                    sys.monitoring.set_local_events(TOOL_ID, code, sys.monitoring.get_local_events(TOOL_ID, code)
                                                    | sys.monitoring.events.LINE)
                    key = (fid, code.co_qualname, code.co_firstlineno)
                    if key not in self.seen_fn:
                        self.seen_fn.add(key)
                        emit("fn", f=fid, q=code.co_qualname, l=code.co_firstlineno,
                             b=0 if code.co_flags & CO_NEWLOCALS else 1)
                drivers = self.drivers_on_stack(frame.f_back)
                combo = (code, code.co_filename, drivers)
                if combo not in self.seen_combo:
                    self.seen_combo.add(combo)
                    emit("call", f=fid, q=code.co_qualname, l=code.co_firstlineno, drv=sorted(drivers),
                         th=threading.current_thread().name, b=0 if code.co_flags & CO_NEWLOCALS else 1)
                if fwrel is None:
                    return sys.monitoring.DISABLE if n >= SUB_CALL_CAP else None
                rel = fwrel  # a framework_patch file: also the framework module it stands for (drivers, components)
            # framework code (or a framework_patch file standing for it)
            if (rel, code.co_qualname) in self.drivers and n == 1:
                emit("driver", rel=rel, q=code.co_qualname, th=threading.current_thread().name, patched=fwrel is not None)
            caller = frame.f_back
            while caller is not None and self.classify(caller.f_code)[0] == "obs":  # the observer's wrapper: see through
                caller = caller.f_back
            if caller is not None:
                ck, crel, cfid, cfw = self.classify(caller.f_code)
                if ck == "sub" and cfw is None:  # called by the submission's own code, not by a patched framework file
                    key = (code, code.co_filename, caller.f_code, caller.f_code.co_filename)
                    if key not in self.seen_fwcall:
                        self.seen_fwcall.add(key)
                        emit("fwcall", rel=rel, q=code.co_qualname, f=cfid, cq=caller.f_code.co_qualname)
            return sys.monitoring.DISABLE if n >= (SUB_CALL_CAP if kind == "sub" else FW_CALL_CAP) else None
        except Exception as exc:
            emit("err", where="py_start", error=repr(exc)[:200])
            return None
        finally:
            _local.busy = False

    def line(self, code, lineno):
        try:
            kind, rel, fid, _ = self.classify(code)
            if kind == "sub":
                key = (fid, lineno)
                if key not in self.seen_line:
                    self.seen_line.add(key)
                    emit("L", f=fid, l=lineno)
        except Exception as exc:
            emit("err", where="line", error=repr(exc)[:200])
        return sys.monitoring.DISABLE

    # ---------------------------------------------------------------- round and failure signals
    def setup_special(self, code, ckey, kind, eff):
        """At the first call of a submission or framework code object: which round points, job entry point and
        failure function it is (eff = its framework path, or that of the framework file a framework_patch file stands
        for; None for plain submission code). Watched code objects get local PY_RETURN events."""
        q, name = code.co_qualname, code.co_name
        rps = []
        for p in self.round_points:
            if "file" in p:
                hit = eff is not None and (eff, q) == (p["file"], p["qualname"])
            elif "prefix" in p:
                hit = eff is not None and eff.startswith(p["prefix"]) and name == p.get("name")
            elif "caller_prefix" in p:
                hit = name == p.get("name")  # any code of that name; the caller is checked when it returns
            else:
                hit = False
            if hit:
                rps.append(p)
        entry = self.entries.get((eff, q)) if eff is not None else None
        fail = self.fail_calls.get((eff, q)) if eff is not None else None
        if not rps and entry is None and fail is None:
            return
        self.special[ckey] = (rps, entry, fail)
        if rps or entry is not None:
            self.ret_watch[ckey] = (rps, entry)
            M = sys.monitoring
            M.set_local_events(TOOL_ID, code, M.get_local_events(TOOL_ID, code) | M.events.PY_RETURN)
        if entry is not None:
            self.unwind_watch[ckey] = entry

    def _caller(self, frame):
        """The first caller frame that is not the observer's wrapper."""
        caller = frame.f_back if frame is not None else None
        while caller is not None and self.classify(caller.f_code)[0] == "obs":
            caller = caller.f_back
        return caller

    def _eff(self, code):
        kind, rel, _, fwrel = self.classify(code)
        return kind, (rel if kind == "fw" else fwrel)

    @staticmethod
    def result_ok(check, rv):
        if check in (None, "any"):
            return True
        if check == "not_none":
            return rv is not None
        if check == "first_not_none":
            if isinstance(rv, (tuple, list)):
                return len(rv) > 0 and rv[0] is not None
            return rv is not None
        if check in ("nonempty", "nonempty_ok"):
            if rv is None or not hasattr(rv, "__len__") or isinstance(rv, (str, bytes)):
                return False
            if len(rv) == 0:
                return False
            if check == "nonempty":
                return True
            for m in (rv.values() if isinstance(rv, dict) else rv):
                he = getattr(m, "has_error", None)
                if he is None or not (he() if callable(he) else he):
                    return True
            return False
        return False

    def py_return(self, code, offset, retval):
        if getattr(_local, "busy", False):
            return None
        ckey = (code, code.co_filename)
        watch = self.ret_watch.get(ckey)
        if watch is None:
            return sys.monitoring.DISABLE
        _local.busy = True
        try:
            rps, entry = watch
            frame = sys._getframe(1)
            caller_eff = None
            for p in rps:
                if "caller_prefix" in p or p.get("caller") == "submission":
                    if caller_eff is None:
                        caller = self._caller(frame)
                        caller_eff = self._eff(caller.f_code) + (caller.f_code.co_qualname,) if caller else ("", None, "")
                    ck, ceff, cq = caller_eff
                    if "caller_prefix" in p and not (ceff is not None and ceff.startswith(p["caller_prefix"])
                                                     and (not p.get("caller_qualname") or cq == p["caller_qualname"])):
                        continue
                    if p.get("caller") == "submission" and not (ck == "sub" and ceff is None):
                        continue
                if p.get("self_bases") and not self.self_is(code, frame, p["self_bases"]):
                    continue
                try:
                    ok = self.result_ok(p.get("result"), retval)
                except Exception:
                    ok = False
                if not ok:
                    continue
                c = self.round_counts.get(p["id"], 0) + 1
                self.round_counts[p["id"]] = c
                if c <= ROUND_EMIT_CAP:
                    emit("round", p=p["id"], n=c, q=code.co_qualname, th=threading.current_thread().name)
            if entry is not None and "ok_returns" in entry:
                okv = entry["ok_returns"]
                bad = not (retval is None and None in okv) and not (
                    isinstance(retval, (int, float, bool)) and retval in [v for v in okv if v is not None])
                if bad:
                    self.job_fail(how="status", p=entry.get("id") or entry["qualname"], value=repr(retval)[:120])
        except Exception as exc:
            emit("err", where="py_return", error=repr(exc)[:200])
        finally:
            _local.busy = False
        return None

    @staticmethod
    def self_is(code, frame, bases):
        """True when the returning method's first argument (self) is an instance of a class named in `bases`
        ("module.QualName", e.g. a framework's server base class), found on its class's MRO by name (no import)."""
        try:
            if code.co_argcount < 1:
                return False
            obj = frame.f_locals.get(code.co_varnames[0])
            return any(f"{c.__module__}.{c.__qualname__}" in bases for c in type(obj).__mro__)
        except Exception:
            return False

    def py_unwind(self, code, offset, exc):
        try:
            entry = self.unwind_watch.get((code, code.co_filename))
            if entry is not None:
                self.job_fail(how="raised", p=entry.get("id") or entry["qualname"], exc=type(exc).__name__,
                              msg=str(exc)[:300])
        except Exception as e:
            emit("err", where="py_unwind", error=repr(e)[:200])
        return None

    def fail_called(self, fid, code, frame):
        arg = None
        try:
            for v in code.co_varnames[:code.co_argcount]:
                x = frame.f_locals.get(v)
                if isinstance(x, str):
                    arg = x[:300]
                    break
        except Exception:
            pass
        self.job_fail(how="called", p=fid, q=code.co_qualname, arg=arg)

    def job_fail(self, **fields):
        self.n_fail += 1
        if self.n_fail <= FAIL_EMIT_CAP:
            emit("jobfail", th=threading.current_thread().name, **fields)

    def uncaught(self, where, exc_type, exc, tb, thread_name):
        try:
            fw, sub = [], []
            while tb is not None:
                kind, eff = self._eff(tb.tb_frame.f_code)
                if eff is not None and eff not in fw:
                    fw.append(eff)
                elif kind == "sub":
                    r = self.classify(tb.tb_frame.f_code)[1]
                    if r not in sub:
                        sub.append(r)
                tb = tb.tb_next
            self.n_fail += 1
            if self.n_fail <= FAIL_EMIT_CAP:
                emit("uncaught", where=where, th=thread_name, exc=getattr(exc_type, "__name__", str(exc_type)),
                     msg=str(exc)[:300], fw=fw[:12], sub=sub[:12])
        except Exception as e:
            emit("err", where="uncaught", error=repr(e)[:200])

    def drivers_on_stack(self, frame):
        found = set()
        while frame is not None:
            kind, rel, _, fwrel = self.classify(frame.f_code)
            eff = rel if kind == "fw" else fwrel
            if eff is not None and (eff, frame.f_code.co_qualname) in self.drivers:
                found.add(f"{eff}:{frame.f_code.co_qualname}")
            frame = frame.f_back
        return frozenset(found)


def _exit():
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF)
        emit("exit", t=round(time.time(), 3), cpu_user=round(ru.ru_utime, 3), cpu_sys=round(ru.ru_stime, 3),
             maxrss_kb=ru.ru_maxrss)
    except Exception:
        pass


def install():
    cfg_path = os.environ.get("PAPER2FRAME_EVAL_TRACE")
    if not cfg_path or not hasattr(sys, "monitoring"):
        return
    with open(cfg_path) as fh:
        cfg = json.load(fh)
    fw_roots = [r for r in os.environ.get("PAPER2FRAME_EVAL_TRACE_FW", "").split(os.pathsep) if r]
    tracer = Tracer(cfg, fw_roots)
    _open()
    emit("proc", pid=os.getpid(), ppid=os.getppid(), t=round(time.time(), 3), argv=list(sys.argv)[:6],
         cwd=os.getcwd(), version=cfg.get("version"))
    def after_fork():  # a new file for the child; the file ids it inherited are written into it again
        _open()
        emit("proc", pid=os.getpid(), ppid=os.getppid(), t=round(time.time(), 3), forked=True)
        for filename, (kind, rel, fid, fwrel) in list(tracer.files.items()):
            if kind == "sub":
                emit("file", id=fid, rel=rel, how="inherited", path=filename, fwrel=fwrel)
    os.register_at_fork(after_in_child=after_fork)
    atexit.register(_exit)
    M = sys.monitoring
    M.use_tool_id(TOOL_ID, "paper2frame-eval-trace")
    M.register_callback(TOOL_ID, M.events.PY_START, tracer.py_start)
    M.register_callback(TOOL_ID, M.events.LINE, tracer.line)
    M.register_callback(TOOL_ID, M.events.PY_RETURN, tracer.py_return)
    events = M.events.PY_START
    if tracer.entries:  # an exception leaving a job entry point (PY_UNWIND has no local form)
        M.register_callback(TOOL_ID, M.events.PY_UNWIND, tracer.py_unwind)
        events |= M.events.PY_UNWIND
    M.set_events(TOOL_ID, events)
    _hook_uncaught(tracer)


def _hook_uncaught(tracer):
    """Record exceptions that end a thread or the main thread uncaught, then call the hook that was there."""
    orig_thread, orig_sys = threading.excepthook, sys.excepthook

    def thread_hook(args):
        tracer.uncaught("thread", args.exc_type, args.exc_value, args.exc_traceback,
                        getattr(args.thread, "name", None))
        return orig_thread(args)

    def sys_hook(exc_type, exc, tb):
        tracer.uncaught("main", exc_type, exc, tb, threading.current_thread().name)
        return orig_sys(exc_type, exc, tb)
    threading.excepthook, sys.excepthook = thread_hook, sys_hook
