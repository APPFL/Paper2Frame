"""Evidence summary of one traced evaluation run and the mechanical F2 category.

  build(entry, record_dir, trace_dir, obs_dir, framework, harness_extra) -> dict (written as evidence.json)

Inputs: the run's record.json (harness facts: exit code, time) and the tracer's trace_<pid>.jsonl files
(tracer/obs_trace.py). Paths in the summary are relative to the submission (the bundle step, stage.py, relies on that).
The in-process observer's events are not part of the summary: the observer covers only some frameworks, so its counts
would make the evidence differ by framework; the tracer is the evidence, the same for every framework.

F2 rule (evaluation-only):
  framework_runner               a submission function (not a module/class body, not a dunder method) executed while a configured
                                 framework driver (config/<framework>.json "drivers") was on that thread's call stack;
                                 or, for client-API designs (config/<framework>.json "client_api"), one process's
                                 submission code called a configured client_api receive AND send function while a
                                 configured server driver ran somewhere in the run;
                                 or (config "official_loop_api", e.g. APPFL's serial loop) one process's
                                 submission code called a configured client function AND server function of the
                                 framework's documented public round loop (official_loop);
  own_loop_framework_components  not the above, and submission code directly called at least one non-constructor
                                 framework function under the configured component_prefixes (agents, aggregators,
                                 executors, controllers, ...): the submission's own loop drives framework parts;
  own_loop_own_comm              not the above, but framework code executed (imports, utilities only);
  no_framework                   no framework code executed at all;
  unknown                        no trace files (the tracer did not run).
A failed run reports the category of what executed before the failure ("partial": true); scoring.py then uses the
judge's F2 reading instead (a failed run is graded as the items say).

Round and failure signals (config/<framework>.json round_points, failure_calls, job_entry_points; evaluation-only):
  rounds_completed  completions of the most-hit configured round point (a server-side aggregation or global-model
                    update that returned normally with a usable result; see the config's round_points_note), summed
                    over processes; about one per round (more when a round aggregates several models). None when the
                    trace has no round records (tracer version without them) or the run is framework-free.
  framework_errors  {"fatal": bool, "errors": [...]}: each error is a configured failure function that was called
                    (e.g. NVFLARE's system_panic), a configured job entry point that exited by an exception or returned
                    a status outside its ok_returns, or an exception that ended a thread (or the main thread) uncaught;
                    all are fatal except an uncaught exception with no framework code on its traceback (recorded with
                    "fatal": false). None like rounds_completed.
"""
import ast
import collections
import hashlib
import json
import os
import re
from pathlib import Path

CATEGORIES = ("framework_runner", "own_loop_framework_components", "own_loop_own_comm", "no_framework", "unknown")
MAX_LINES_PER_FILE = 2_000_000


def ranges(nums):
    """'1-5,7,9-12' from a set of ints."""
    out, nums = [], sorted(set(nums))
    i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}" if i == j else f"{nums[i]}-{nums[j]}")
        i = j + 1
    return ",".join(out)


def parse_ranges(text, strict=False):
    """Line numbers of '1-5,7, L9–12' (hyphen, en/em dash, 'L' prefixes, a leading 'file:' part ignored). With
    strict=True, None when any part cannot be parsed."""
    out = set()
    text = re.sub(r"[\u2010-\u2015]", "-", str(text or ""))
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if ":" in part:
            part = part.rsplit(":", 1)[1].strip()
        part = re.sub(r"(?i)\bl(?=\d)", "", part).replace(" ", "")
        if not part:
            continue
        a, _, b = part.partition("-")
        try:
            lo, hi = int(a), int(b or a)
        except ValueError:
            if strict:
                return None
            continue
        out.update(range(lo, hi + 1))
    return out


def code_lines(path):
    """Line numbers that hold executable code (from the compiled code objects), or None if the file does not compile."""
    try:
        src = Path(path).read_bytes()
        top = compile(src, str(path), "exec", dont_inherit=True)
    except (SyntaxError, ValueError, OSError):
        return None
    out, stack = set(), [top]
    while stack:
        c = stack.pop()
        out.update(l for _, _, l in c.co_lines() if l)  # line 0 is the module's RESUME, not a source line
        stack.extend(k for k in c.co_consts if hasattr(k, "co_lines"))
    return out


# ------------------------------------------------------------------------------------------------ static reachability
CONFIG_SUFFIXES = (".json", ".yaml", ".yml", ".toml", ".cfg", ".ini")
NAME_RX = re.compile(r"^[A-Za-z_][\w]*(?:\.[A-Za-z_]\w*)*$")


def _py_files(sub):
    out = []
    for d, dirs, names in os.walk(sub, followlinks=False):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__" and not x.startswith("."))
        out += [str((Path(d) / n).relative_to(sub)) for n in sorted(names) if n.endswith(".py")]
    return out


def _resolve(name, roots, sub, files):
    """Submission files a dotted module name resolves to from the given roots (module.py, pkg/__init__.py and the
    __init__.py of every parent package on the way)."""
    parts = [p for p in name.split(".") if p]
    hits = []
    for r in roots:
        for k in range(1, len(parts) + 1):  # parent packages are imported too
            base = Path(r).joinpath(*parts[:k])
            for cand in (base.with_suffix(".py"), base / "__init__.py"):
                try:
                    rel = str(cand.resolve().relative_to(sub))
                except (ValueError, OSError):
                    continue
                if rel in files:
                    hits.append(rel)
    return hits


def _imports(tree, here, roots):
    """(module name, search roots) of every import statement anywhere in the file (inside functions too)."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(a.name, roots) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = here
                for _ in range(node.level - 1):
                    base = base.parent
                search = [base]
            else:
                search = roots
            mod = node.module or ""
            out.append((mod, search))
            out += [((mod + "." if mod else "") + a.name, search) for a in node.names if a.name != "*"]
    return out


LINE_IMPORT = re.compile(r"^[ \t]*(?:from[ \t]+(\.*)([\w.]*)[ \t]+import[ \t]+\(?([\w, \t]+)|import[ \t]+([\w., \t]+))",
                         re.M)
LINE_STRING = re.compile(r"""(?:'([^'\n]{1,299})'|"([^"\n]{1,299})")""")


def _imports_fallback(path, here, roots):
    """Imports and string literals of a file that does not parse, line by line (no statement spans lines here)."""
    try:
        text = Path(path).read_text(errors="ignore")
    except OSError:
        return [], []
    out = []
    for dots, mod, names, plain in LINE_IMPORT.findall(text):
        if plain:
            out += [(n.strip().split(" as ")[0].strip(), roots) for n in plain.split(",") if n.strip()]
            continue
        search = roots
        if dots:
            base = here
            for _ in range(len(dots) - 1):
                base = base.parent
            search = [base]
        out.append((mod, search))
        out += [((mod + "." if mod else "") + n.strip().split(" as ")[0].strip(), search)
                for n in names.split(",") if n.strip() and n.strip() != "*"]
    return out, [a or b for a, b in LINE_STRING.findall(text)]


def _strings(tree):
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and 0 < len(n.value) < 300]


def _config_strings(path):
    """Every string (values and keys) of a JSON/YAML config file; [] when it cannot be parsed."""
    try:
        text = Path(path).read_text(errors="ignore")
        if path.suffix == ".json":
            data = json.loads(text)
        else:
            try:
                import yaml
                data = yaml.safe_load(text)
            except Exception:
                return re.findall(r"[\w./-]+", text)
    except (OSError, ValueError):
        return []
    out, stack = [], [data]
    while stack:
        x = stack.pop()
        if isinstance(x, str):
            out.append(x)
        elif isinstance(x, dict):
            stack += list(x.keys()) + list(x.values())
        elif isinstance(x, list):
            stack += x
    return [s for s in out if isinstance(s, str) and 0 < len(s) < 300]


def reachable(sub, entry_rel):
    """Submission .py files reachable from the entry script (ast-based):
      - every import statement anywhere in a reached file (functions included), absolute imports resolved against the
        entry's directory, the submission root, submission/components and the directories of reached files (scripts
        put their own directory on sys.path), relative imports against the importing file's package; parent packages'
        __init__.py are reached too;
      - string literals of reached files and every string of config files (JSON/YAML) they name or that lie next to
        them: a string naming a submission .py path, a submission directory (that directory becomes a search root:
        e.g. "components_dir": "components") or a dotted module name ("pkg.mod.Class") resolving to a submission file.
    Files loaded otherwise at runtime are covered by the executed files of the trace."""
    sub = Path(sub).resolve()
    files = set(_py_files(sub))
    if not entry_rel or entry_rel not in files:
        return []
    roots = [sub / Path(entry_rel).parent, sub, sub / "components"]
    seen, todo, configs_done = set(), [entry_rel], set()

    def add_strings(strings, here):
        found = []
        for st in strings:
            st = st.strip()
            if st in ("", ".", "..", "./") or "\n" in st:
                continue
            for base in (here, sub / Path(entry_rel).parent, sub):
                cand = (base / st)
                try:
                    cand = cand.resolve()
                    rel = str(cand.relative_to(sub))
                except (ValueError, OSError):
                    continue
                if rel in files:
                    found.append(rel)
                elif cand.is_dir() and cand != sub and cand not in roots:
                    roots.append(cand)
                    found += [f for f in files if Path(f).parent == Path(rel)]  # a named code directory
                elif cand.suffix in CONFIG_SUFFIXES and cand.is_file() and cand not in configs_done:
                    configs_done.add(cand)
                    found += add_strings(_config_strings(cand), cand.parent)
            if NAME_RX.match(st) and len(st) > 2:
                found += _resolve(st, roots, sub, files)
        return found

    # config files beside the entry script count as named by it (runner configs)
    entry_dir = sub / Path(entry_rel).parent
    pending_cfg = [f for f in sorted(entry_dir.iterdir()) if f.suffix in CONFIG_SUFFIXES and f.is_file()]
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        here = (sub / rel).parent
        if here not in roots:
            roots.append(here)
        targets = []
        if pending_cfg:
            for c in pending_cfg:
                if c.resolve() not in configs_done:
                    configs_done.add(c.resolve())
                    targets += add_strings(_config_strings(c), c.parent)
            pending_cfg = []
        try:
            tree = ast.parse((sub / rel).read_bytes())
            imports, strings = _imports(tree, here, roots), _strings(tree)
        except (SyntaxError, ValueError, OSError):  # a broken file (a failed run): line-wise fallback
            imports, strings = _imports_fallback(sub / rel, here, roots)
        for name, search in imports:
            targets += _resolve(name, search, sub, files)
        targets += add_strings(strings, here)
        todo += [t for t in targets if t not in seen]
    return sorted(seen)


SUPERSEDED_NOTE = ("all submission code files except superseded copies: of files with the same name, or the same "
                   "content, only the one written last (file_order rank) is kept")


def scope_all_but_superseded(sub, file_order):
    """(files in scope, superseded files) for a run that did not exit 0 or has no trace: every submission .py file,
    except older copies (same base name or identical content; the latest by file_order rank stays)."""
    sub = Path(sub)
    files = _py_files(sub)
    rank = {f: (file_order or {}).get(f, 0) for f in files}
    superseded = set()
    by_name, by_hash = collections.defaultdict(list), collections.defaultdict(list)
    for f in files:
        if Path(f).name != "__init__.py":
            by_name[Path(f).name].append(f)
        try:
            by_hash[hashlib.sha256((sub / f).read_bytes()).hexdigest()].append(f)
        except OSError:
            pass
    for group in list(by_name.values()) + list(by_hash.values()):
        if len(group) > 1:
            keep = max(group, key=lambda f: (rank[f], -len(Path(f).parts), f))
            superseded |= set(group) - {keep}
    return sorted(set(files) - superseded), sorted(superseded)


# ------------------------------------------------------------------------------------------------ trace merge
def read_trace(trace_dir):
    """Merged trace: {"pids": {pid: {...}}, "files": {fid key: rel}, ...} from all trace_<pid>.jsonl."""
    procs = {}
    lines = collections.defaultdict(set)      # rel -> lines
    fns = collections.defaultdict(set)        # rel -> {(qualname, firstline)}
    calls = []                                # (pid, rel, qualname, firstline, drivers)
    fwcalls = []                              # (pid, fw rel, fw qualname, sub rel, sub qualname)
    fwfiles, drivers, errors, how, patched = set(), [], [], {}, {}
    rounds = collections.Counter()            # round point id -> completions (all processes)
    failures = []                             # jobfail / uncaught records (with pid)
    versions = set()
    paths_seen = collections.defaultdict(set)
    for f in sorted(Path(trace_dir).glob("trace_*.jsonl")) if trace_dir and Path(trace_dir).is_dir() else []:
        fid_rel = {}
        pid = None
        for raw in f.read_text(errors="ignore").splitlines():
            try:
                r = json.loads(raw)
            except ValueError:
                continue
            k = r.get("k")
            if k == "proc":
                pid = r.get("pid")
                if r.get("version"):
                    versions.add(r.get("version"))
                procs.setdefault(pid, {"pid": pid, "ppid": r.get("ppid"), "forked": bool(r.get("forked")),
                                       "argv": r.get("argv"), "exit": None})
            elif k == "file":
                fid_rel[r["id"]] = r["rel"]
                if r.get("fwrel"):
                    patched[r["rel"]] = r["fwrel"]
                if r.get("how") != "inherited":
                    how[r["rel"]] = r.get("how")
                paths_seen[r["rel"]].add(r.get("path"))
            elif k == "fn":
                rel = fid_rel.get(r.get("f"))
                if rel is not None:
                    fns[rel].add((r.get("q"), r.get("l")))
            elif k == "L":
                rel = fid_rel.get(r.get("f"))
                if rel is not None and len(lines[rel]) < MAX_LINES_PER_FILE:
                    lines[rel].add(r.get("l"))
            elif k == "call":
                rel = fid_rel.get(r.get("f"))
                if rel is not None:
                    q = r.get("q")
                    if r.get("b"):  # a module or class body (executed at import), never a call of the algorithm
                        q = "<module>" if q == "<module>" else f"<body {q}>"
                    calls.append((pid, rel, q, r.get("l"), tuple(r.get("drv") or ())))
            elif k == "fwcall":
                fwcalls.append((pid, r.get("rel"), r.get("q"), fid_rel.get(r.get("f")), r.get("cq")))
            elif k == "fwfile":
                fwfiles.add(r.get("rel"))
            elif k == "driver":
                drivers.append((pid, r.get("rel"), r.get("q")))
            elif k == "exit":
                if pid in procs:
                    procs[pid]["exit"] = {x: r.get(x) for x in ("cpu_user", "cpu_sys", "maxrss_kb")}
            elif k == "err":
                errors.append(r.get("error"))
            elif k == "round":
                rounds[r.get("p")] += 1
            elif k in ("jobfail", "uncaught"):
                failures.append({"kind": k, "pid": pid, **{x: v for x, v in r.items() if x != "k"}})
    return {"rounds": dict(rounds), "failures": failures, "versions": sorted(versions), "procs": procs, "lines": lines, "fns": fns, "calls": calls, "fwcalls": fwcalls, "fwfiles": fwfiles,
            "drivers": drivers, "errors": errors, "how": how, "patched": patched,
            "copies": {rel: sorted(p for p in ps if p) for rel, ps in paths_seen.items()}}


def _key(d):
    return (d["file"], d["qualname"])


def counts_as_call(q):
    """A submission code object whose execution under a driver means the driver ran the algorithm: a function that is
    not a module or class body and not a dunder method (constructors and the like also run when a framework merely
    loads job code, e.g. a framework's client worker building the client app)."""
    parts = [x for x in (q or "").split(".") if x != "<locals>"]
    if not parts or (q or "").startswith("<") or parts[-1].startswith("<"):  # bodies, genexpr/lambda/comprehensions
        return False
    return not any(x.startswith("__") and x.endswith("__") for x in parts)  # dunders and code nested in them


def is_component(rel, q, cfg):
    """A framework function counted as a component (config component_prefixes, minus component_exclude_prefixes,
    any */utils/* module and constructors/dunders)."""
    excl = re.compile(cfg.get("component_exclude_qualname_regex") or r"(?!)")
    return (rel.startswith(tuple(cfg.get("component_prefixes", [])))
            and not rel.startswith(tuple(cfg.get("component_exclude_prefixes", [])))
            and "/utils/" not in rel and not excl.search(q or ""))


def official_loop(tr, cfg):
    """(pids, other component calls) when, in one process, submission code itself called a client
    function AND a server function of config "official_loop_api" (a framework's documented public round loop, e.g.
    APPFL's serial ClientAgent.train / ServerAgent.global_update loop); else None. Other component functions the
    submission called directly are returned for a flag (not scored), leaving out the loop's public calls (public
    methods under official_loop_api.public_prefixes, the functions in also_public) and a subclass method calling the
    parent method of the same name (super().train() in an overriding train is the framework's extension, not a call
    around the agent)."""
    api = cfg.get("official_loop_api") or {}
    client, server = {_key(d) for d in api.get("client", [])}, {_key(d) for d in api.get("server", [])}
    if not client or not server:
        return None
    per_pid = collections.defaultdict(set)
    for pid, rel, q, srel, _ in tr["fwcalls"]:
        if srel is not None:
            per_pid[pid].add((rel, q))
    pids = sorted(pid for pid, st in per_pid.items() if st & client and st & server)
    if not pids:
        return None
    public = {_key(d) for d in api.get("also_public", [])} | client | server
    prefixes = tuple(api.get("public_prefixes", []))
    others = set()
    for pid, rel, q, srel, cq in tr["fwcalls"]:
        if pid not in pids or srel is None or not is_component(rel, q, cfg) or (rel, q) in public:
            continue
        name = (q or "").split(".")[-1]
        if prefixes and rel.startswith(prefixes) and not name.startswith("_"):
            continue
        if cq and "." in cq and cq.split(".")[-1] == name:  # an override calling its parent's method
            continue
        others.add((rel, q))
    return pids, sorted(others)


def f2_category(tr, cfg, entry_rel=None):
    """(category, why, flags) by the rule in the module docstring. Flags (reported, not used for scoring):
    driver_partial: framework_runner, but some submission functions outside the entry script ran only outside any
    driver (part of the algorithm may run in an own loop); under_driver_only_patched: the only submission code under
    a driver is framework_patch code."""
    if tr is None:
        return "unknown", "no trace", []
    driver_files = {d["file"] for d in cfg.get("drivers", [])}
    patched = tr.get("patched", {})
    # functions of a framework_patch copy of a driver module are framework code here, not the submission's algorithm
    algo = [(rel, q, drv) for _, rel, q, _, drv in tr["calls"]
            if counts_as_call(q) and patched.get(rel) not in driver_files]
    under = sorted({(rel, q, drv) for rel, q, drv in algo if drv})
    flags = []
    if under:
        under_fns = {(rel, q) for rel, q, _ in under}
        outside = sorted({(rel, q) for rel, q, drv in algo if not drv and rel != entry_rel} - under_fns)
        if outside:
            flags.append("driver_partial: " + ", ".join(f"{r}:{q}" for r, q in outside[:6])
                         + " ran only outside any framework driver")
        if all(rel in patched for rel, _ in under_fns):
            flags.append("under_driver_only_patched: the only submission code run under a driver is framework_patch "
                         "code")
        rel, q, drv = under[0]
        return "framework_runner", f"{len(under)} submission function(s) ran under a framework driver, e.g. {rel}:{q} " \
                                   f"under {', '.join(drv)}", flags
    ca = cfg.get("client_api") or {}
    recv, send = {_key(d) for d in ca.get("receive", [])}, {_key(d) for d in ca.get("send", [])}
    server = {_key(d) for d in cfg.get("server_drivers", [])}
    server_ran = any((rel, q) in server for _, rel, q in tr["drivers"])
    per_pid = collections.defaultdict(set)
    for pid, rel, q, srel, _ in tr["fwcalls"]:
        if srel is not None:
            per_pid[pid].add((rel, q))
    api_pids = [pid for pid, st in per_pid.items() if st & recv and st & send]
    if api_pids and server_ran:
        return "framework_runner", f"client-API process(es) {api_pids[:5]} received and sent through the framework " \
                                   f"while a server driver ran", flags
    official = official_loop(tr, cfg)
    if official:
        pids, others = official
        if others:
            flags.append("official_loop_other_component_calls: " + ", ".join(f"{r}:{q}" for r, q in others[:6])
                         + " called directly by submission code besides the official loop's public calls")
        return "framework_runner", f"process(es) {pids[:5]}: submission code drove rounds through the framework's " \
                                   f"official public loop API (config official_loop_api)", flags
    comps = sorted({(rel, q) for _, rel, q, srel, _ in tr["fwcalls"] if srel is not None and is_component(rel, q, cfg)})
    if comps:
        return "own_loop_framework_components", f"no submission function ran under a driver; submission code called " \
                                                f"{len(comps)} framework component function(s), e.g. " \
                                                + ", ".join(f"{r}:{q}" for r, q in comps[:4]), flags
    if tr["fwfiles"]:
        return "own_loop_own_comm", f"framework code executed ({len(tr['fwfiles'])} files) but no driver ran the " \
                                    f"submission and no component function was called from it", flags
    return "no_framework", "no framework code executed", flags


ROUND_TRACER_VERSIONS = ("t3",)  # tracer versions that record round points and failures


def round_signals(tr, cfg):
    """(rounds_completed, completions by point, framework_errors) from a merged trace; (None, {}, None) when the trace
    has no round/failure records (a tracer version without them, a framework-free run without round points)."""
    if tr is None or not (cfg.get("round_points") or cfg.get("job_entry_points") or cfg.get("failure_calls")):
        return None, {}, None
    if not any(v in ROUND_TRACER_VERSIONS for v in tr.get("versions", [])):
        return None, {}, None
    by_point = dict(sorted((tr.get("rounds") or {}).items()))
    rounds = max(by_point.values()) if by_point else 0
    errs = []
    for f in tr.get("failures") or []:
        if f["kind"] == "jobfail":
            how = f.get("how")
            what = {"called": "the framework reported a fatal failure", "raised": "a job entry point raised",
                    "status": "a job entry point returned a failure status"}.get(how, how)
            detail = f.get("arg") or (f"{f.get('exc')}: {f.get('msg')}" if how == "raised" else f.get("value"))
            errs.append({"fatal": True, "kind": how, "point": f.get("p"), "what": what, "detail": detail,
                         "pid": f.get("pid"), "thread": f.get("th")})
        else:
            errs.append({"fatal": bool(f.get("fw")), "kind": "uncaught_" + str(f.get("where")), "point": None,
                         "what": "an exception ended a thread uncaught" if f.get("where") == "thread"
                         else "an exception ended the main thread uncaught",
                         "detail": f"{f.get('exc')}: {f.get('msg')}", "framework_frames": f.get("fw"),
                         "submission_frames": f.get("sub"), "pid": f.get("pid"), "thread": f.get("th")})
    fatal = [e for e in errs if e["fatal"]]
    return rounds, by_point, {"fatal": bool(fatal), "n_fatal": len(fatal), "n_errors": len(errs), "errors": errs[:40]}


def grading_scope(sub, reach, executed, run_ok):
    """{"grading_scope": [...], "scope_rule": ..., "superseded_copies": [...]}: a successful traced run: the files
    reachable from the entry or executed; otherwise (failed run, timeout, no trace) every submission code file except
    superseded copies (scope_all_but_superseded), so that a failed run's implementation is never out of scope."""
    if run_ok:
        return {"grading_scope": sorted(set(reach) | set(executed)), "superseded_copies": [],
                "scope_rule": "the run succeeded: files reachable from the entry script (imports, names in code and "
                              "configs) or executed in the run"}
    order = Path(sub).parent / "file_order.json"
    try:
        ranks = json.loads(order.read_text()).get("ranks") or {}
    except (OSError, ValueError):
        ranks = {}
    keep, sup = scope_all_but_superseded(sub, ranks)
    return {"grading_scope": keep, "superseded_copies": sup,
            "scope_rule": "the run did not succeed (or has no trace): " + SUPERSEDED_NOTE}


def build(sub, record, trace_dir, obs_dir, framework, cfg, harness_extra=None):
    """The compact evidence summary (paths relative to the submission). obs_dir is not used (no observer
    counts in the evidence); the parameter stays for the caller (eval/eval_run.py)."""
    sub = Path(sub)
    tr = read_trace(trace_dir) if trace_dir and Path(trace_dir).is_dir() else None
    entry = record.get("script", "")
    entry_rel = entry.split("submission/", 1)[1] if "submission/" in entry else entry
    files = {}
    if tr:
        for rel in sorted(set(tr["lines"]) | set(tr["fns"])):
            total = code_lines(sub / rel) if (sub / rel).is_file() else None
            ex = tr["lines"].get(rel, set())
            files[rel] = {"executed_lines": ranges(ex), "n_executed": len(ex),
                          "n_code_lines": len(total) if total is not None else None,
                          "functions": sorted(f"{q}@{l}" for q, l in tr["fns"].get(rel, set()))[:400],
                          "matched_by": tr["how"].get(rel)}
    all_py = _py_files(sub)
    reach = reachable(sub, entry_rel)
    executed = sorted(files)
    cat, why, f2_flags = f2_category(tr, cfg, entry_rel)
    exit_ok = record.get("exit_code") == 0 and not record.get("timed_out")
    drv_facts = {}
    if tr:
        under = collections.defaultdict(set)
        without, not_counted = set(), set()
        for _, rel, q, l, drv in tr["calls"]:
            if drv and not counts_as_call(q):
                not_counted.add(f"{rel}:{q}")
            elif drv:
                under[f"{rel}:{q}"].update(drv)
            elif not q.startswith("<"):
                without.add(f"{rel}:{q}")
        drv_facts = {
            "drivers_executed": sorted({f"{rel}:{q}" for _, rel, q in tr["drivers"]}),
            "submission_functions_under_driver": {k: sorted(v) for k, v in sorted(under.items())},
            "submission_functions_without_driver": sorted(without)[:300],
            "under_driver_not_counted (bodies, dunder methods)": sorted(not_counted)[:100],
            "framework_functions_called_from_submission": sorted(
                {f"{rel}:{q} <- {srel}:{sq}" for _, rel, q, srel, sq in tr["fwcalls"] if srel})[:300],
        }
    procs = list(tr["procs"].values()) if tr else []
    cpu = [p["exit"] for p in procs if p.get("exit")]
    rounds, by_point, fw_errors = round_signals(tr, cfg)
    out = {
        "evidence_version": "e3",  # e3: includes round signals and framework errors
        "framework": framework,
        "trust": "harness: exit code, times, load (outside the sandbox); trace: written in-process by the evaluation's "
                 "tracer (not adversarially hardened)",
        "entry_script": entry_rel,
        "exit_code": record.get("exit_code"), "timed_out": record.get("timed_out"), "exit_ok": exit_ok,
        "wall_s": record.get("seconds"),
        **(harness_extra or {}),
        "processes": {"count": len(procs), "forked": sum(1 for p in procs if p.get("forked")),
                      "with_exit_record": len(cpu),
                      "cpu_s_traced": round(sum((c.get("cpu_user") or 0) + (c.get("cpu_sys") or 0) for c in cpu), 2)},
        "trace_present": tr is not None,
        "files_executed": files,
        "copies_executed_elsewhere": {rel: len(ps) for rel, ps in (tr["copies"].items() if tr else [])
                                      if tr["how"].get(rel) == "sha256"},
        "submission_py_files": len(all_py),
        "reachable_from_entry_static": reach,
        "reachable_or_executed": sorted(set(reach) | set(executed)),
        "not_reached_not_executed": sorted(set(all_py) - set(reach) - set(executed))[:500],
        **grading_scope(sub, reach, executed, exit_ok and tr is not None),
        "driver_facts": drv_facts,
        "f2": {"category": cat, "why": why, "partial": not exit_ok, "flags": f2_flags,
               "rule": "eval/judge/evidence.py"},
        "rounds_completed": rounds,
        "round_completions_by_point": by_point,
        "framework_errors": fw_errors,
        "round_rule": "rounds_completed: completions of the most-hit configured round point (config/<framework>.json "
                      "round_points: server-side aggregation or global-model update returning a usable result); "
                      "framework_errors: configured failure functions called, job entry points that raised or returned a "
                      "failure status, uncaught thread exceptions through framework code (eval/judge/evidence.py, DRAFT)",
        "framework_files_executed": len(tr["fwfiles"]) if tr else None,
        "tracer_errors": (tr["errors"][:10] if tr else []),
    }
    return out


def executed_lines(evidence):
    """{rel: set(lines)} from an evidence summary."""
    return {rel: parse_ranges(v.get("executed_lines")) for rel, v in (evidence.get("files_executed") or {}).items()}
