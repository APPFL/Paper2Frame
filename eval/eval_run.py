"""Run one script of an anonymised submission the same way for every submission, in the generation-time sandbox
(pipeline.run_python_tool: the framework's Python environment, the framework source with the submission's
framework_patch laid over it, CPU only, no network, at most 8 threads per math library, the evaluation observer, a
time limit). The time limit is fixed at 1800 s for every submission. Records go to <entry>/records/run_NNN and the
observer's account of what the framework actually sent, received and loaded to <entry>.observations/run_NNN.

  python eval/eval_run.py --entry eval/<tag>/<cell>/<id> --framework appfl [--script <path in submission/>] \
      [--ro DATA_DIR ...] [--trace]

Every run works on a fresh copy of the submission: the harness copies <entry>/submission (directories, regular files,
links as links, never following a link) to <entry>.harness/runpython/copies/run_NNN and binds that copy at
<entry>/submission inside the sandbox, writable. The submission itself is never changed, and no run sees what an
earlier run wrote (record.json "sandbox" -> "fresh_copy").
A script that needs command-line arguments is run through a small shim the grader writes next to it (_eval_entry.py,
setting sys.argv and calling runpy.run_path; SHIM); submission files are never edited. Each run record holds the
SHA-256 of the shim when present ("eval_shim"), the directories given with --ro ("sandbox" -> "extra_ro"), and no
RECORD lines (record_lines=False: graders read the records).
Files under submission/framework_patch/<path> (the convention every system is given for a framework file that must
change) are laid over a copy of the framework checkout, <entry>.harness/runpython/fw_<framework>, by the same function
generation uses (paper2frame/fwpatch.py); two patch files with different contents for the same framework file stop the
run with an error. --ro makes a directory the script needs (e.g. a local dataset copy) readable inside the sandbox.
The grader's own files in the entry directory (grade.json, meta.json, and any other regular file directly in it;
GRADER_FILES) are protected: read-only inside the sandbox when they exist, and anything the code under evaluation
leaves in their place is undone after the run.
The entry directory itself is read-only inside the sandbox: only the fresh copy bound at <entry>/submission (and the
script's HOME/TMPDIR) is writable, so the code under evaluation cannot create a file next to the ones graders read.
After every run the harness lists what is new in the entry directory outside submission/ and records/ (normally
nothing): new entries are deleted (never following a link), except a regular grade.json or meta.json, which only a
grader writes; the run record lists both ("entry_new_removed", "entry_new_kept").
When the sandbox ends, the harness restores the process owner's access to its own files (pipeline.reset_permissions:
u+rwX, no link followed) in the fresh copy and the scratch before reading anything there, and post-processing starts
with the same reset of the entry directory ("entry_permissions_reset" in the record when anything changed).
"""
import os
import re
import json
import resource
import shutil
import stat
import argparse
import sys
from pathlib import Path

V3 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(V3 / "core"), str(V3 / "paper2frame")]
import fwpatch  # noqa: E402
import pipeline as P  # noqa: E402


GRADER_FILES = ("grade.json", "meta.json")
NONE = "none"  # --framework none: a framework-free run (standalone_mode)
STANDALONE_ENV = "appfl"  # the Python environment of a framework-free run: the same one baselines/run_baseline.py uses


def standalone_mode():
    """--framework none runs the script in the same RunPython sandbox with NO framework, for the published
    baselines' framework-free outputs (run once per paper; baselines/run_baseline.py --framework none). In this process
    only: the interpreter is STANDALONE_ENV's (torch and the usual scientific packages, as in run_baseline.py's
    framework-free sandbox); no framework source is mounted (v3/frameworks leaves the sandbox's read-only list) or put
    on PYTHONPATH; framework_patch/ is not laid over anything (there is no framework). pipeline.py itself is unchanged."""
    P.PY[NONE] = P.PY[STANDALONE_ENV]
    fw_dir = (V3 / "frameworks").resolve()
    P.KEEP[:] = [k for k in P.KEEP if Path(k).resolve() != fw_dir]
    orig_overlay, orig_env = fwpatch.build_overlay, P.run_env

    def build_overlay(code_root, framework, dest, base=None):
        if framework != NONE:
            return orig_overlay(code_root, framework, dest, base=base)
        return {"import_path": "", "checkout": None, "overlay": None, "placements": [], "warnings": []}

    def run_env(framework, workdir, import_path, home, tmp, obs):
        env = orig_env(framework, workdir, import_path, home, tmp, obs)
        if framework == NONE:  # no framework import root on PYTHONPATH (the empty entry would mean the cwd)
            env["PYTHONPATH"] = os.pathsep.join(x for x in env["PYTHONPATH"].split(os.pathsep) if x)
        return env
    fwpatch.build_overlay, P.run_env = build_overlay, run_env
TIMEOUT = 1800  # seconds, the same for every submission (no override)
SHIM = "_eval_entry.py"


def grader_files(entry):
    """The files in the entry directory that only the grader writes: GRADER_FILES (existing or not) and every other
    regular file directly in the entry directory (not submission/, records/ or other directories)."""
    found = {f.name for f in entry.iterdir() if f.is_file() and not f.is_symlink()} if entry.is_dir() else set()
    return [entry / n for n in sorted(set(GRADER_FILES) | found)]


HARNESS_DIRS = ("submission", "records")  # written by the harness (records) or never on the host (submission)


def entry_listing(entry):
    """Every path in the entry directory outside HARNESS_DIRS, relative, without following links."""
    out = set()
    for d, dirs, names in os.walk(entry, followlinks=False):
        rel = Path(d).relative_to(entry)
        if rel == Path("."):
            dirs[:] = [x for x in dirs if x not in HARNESS_DIRS]
        out |= {str(rel / n) for n in dirs + names}
    return out


def clear_new(entry, before):
    """Delete what is in the entry directory now and was not before the run, except a regular
    GRADER_FILES file directly in it (a grader's own); {"entry_new_removed": [...], "entry_new_kept": [...]}."""
    removed, kept = [], []
    for rel in sorted(entry_listing(entry) - before, key=lambda r: len(Path(r).parts)):
        f = entry / rel
        try:
            st = os.lstat(f)
        except FileNotFoundError:
            continue  # inside a directory removed above
        if rel in GRADER_FILES and stat.S_ISREG(st.st_mode):
            kept.append(rel)
            continue
        if stat.S_ISDIR(st.st_mode):
            shutil.rmtree(f)
        else:
            os.unlink(f)
        removed.append(rel)
    return {"entry_new_removed": removed, "entry_new_kept": kept}


def shim_facts(sub):
    """{"eval_shim": {"path", "sha256"}} for the grader's shim in the submission, or {"eval_shim": None}."""
    shim = sub / SHIM
    if not shim.is_file() or shim.is_symlink():
        return {"eval_shim": None if not shim.is_symlink() else {"path": SHIM, "error": "a symbolic link"}}
    try:
        return {"eval_shim": {"path": SHIM, "sha256": P.file_sha256(shim)[0]}}
    except OSError as exc:
        return {"eval_shim": {"path": SHIM, "error": repr(exc)}}


def default_script(sub):
    """The script a run starts with no --script: submission/run.py; else the one run.py below
    submission/ when there is exactly one (outside framework_patch/ and hidden directories: e.g. a system that keeps
    its code in a subfolder); else None (no run.py: the run failed). A fixed rule, the same for every system."""
    if (sub / "run.py").is_file():
        return "run.py"
    found = [p for p in sub.rglob("run.py") if p.is_file() and not p.is_symlink()
             and not any(part == "framework_patch" or part.startswith(".") for part in p.relative_to(sub).parts[:-1])]
    return str(found[0].relative_to(sub)) if len(found) == 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry", required=True, help="eval/<tag>/<cell>/<id> (holds submission/)")
    ap.add_argument("--framework", required=True, choices=sorted(P.FRAMEWORKS) + [NONE],
                    help="none: framework-free (the published baselines' outputs; standalone_mode)")
    ap.add_argument("--script", default=None, help="path relative to submission/ (default: run.py, which the task "
                    "statement asks every system for, when the submission has it)")
    ap.add_argument("--ro", action="append", default=[], help="a directory the script may read (repeatable)")
    ap.add_argument("--trace", action="store_true", help="evaluation-only execution tracer (eval/judge"
                    "): coverage of submission files and framework-driver facts; writes records/run_NNN/evidence.json "
                    "(off by default; generation never uses it)")
    a = ap.parse_args()
    entry = Path(a.entry).resolve()
    sub = entry / "submission"
    if a.script is None:
        a.script = default_script(sub)
        if a.script is None:
            sys.exit(f"ERROR: {sub} has no run.py at its top and not exactly one run.py below it (outside "
                     "framework_patch/); the run counts as failed (\"no run.py\")")
    if a.framework == NONE:
        standalone_mode()
        rows, errors = [], []
    else:
        try:  # where each patch file goes (the run itself rebuilds the same copy and records the placements)
            rows, errors = fwpatch.plan(sub, a.framework)
        except OSError as exc:
            rows, errors = [], [repr(exc)]
    if errors:
        print("ERROR: framework_patch: " + "; ".join(errors))
        sys.exit(2)
    before = entry_listing(entry)
    cleared = {}

    def extra():  # called by the harness after the run, before the record is written
        perms = P.reset_permissions(entry)  # post-processing starts with owner access restored
        cleared.update(clear_new(entry, before))
        return {**shim_facts(sub), **cleared,
                **({"entry_permissions_reset": perms} if perms["changed"] or perms["errors"] else {})}
    hook = None
    if a.trace:  # eval/judge/trace_hook.py wraps this process's pipeline functions only
        sys.path.insert(0, str(V3 / "eval"))
        from judge import trace_hook
        hook = trace_hook.install(P, a.framework, sub, P.harness_dir(entry) / "judge_trace")
        load_before, ru_before = os.getloadavg(), resource.getrusage(resource.RUSAGE_CHILDREN)
    run_python = P.run_python_tool(a.framework, entry, code_root=sub, max_timeout=TIMEOUT, extra_ro=a.ro,
                                   protect=grader_files(entry), fresh_copy=True, record_extra=extra,
                                   record_lines=False, workdir_ro=True)[1][0]
    out = run_python(str(sub / a.script), timeout=TIMEOUT)
    if not cleared:  # nothing was run (or the record could not be written): clean up all the same
        try:
            P.reset_permissions(entry)
            cleared.update(clear_new(entry, before))
        except OSError as exc:
            print(f"ERROR: cleaning the entry directory: {exc!r}")
    if cleared.get("entry_new_removed"):
        print("Removed from the entry directory after the run (new, not written by the harness): "
              + ", ".join(cleared["entry_new_removed"]))
    print(out)
    if hook is not None:
        ru_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        harness_extra = {"cpu_s_harness": round(ru_after.ru_utime + ru_after.ru_stime - ru_before.ru_utime
                                                - ru_before.ru_stime, 2),
                         "load_before": [round(x, 2) for x in load_before],
                         "load_after": [round(x, 2) for x in os.getloadavg()]}
        write_evidence(entry, sub, a.framework, out, hook, harness_extra)
    sys.exit(0 if out.startswith(("run ", "framework_patch:")) else 2)


def write_evidence(entry, sub, framework, out, hook, harness_extra):
    """--trace: the tracer's files go to <entry>.observations/run_NNN/trace/ and the evidence summary
    (eval/judge/evidence.py) to the run's record directory as evidence.json."""
    from judge import evidence as EV
    m = re.search(r"Record \(kept by the harness\): (\S+) \(code hash", out)
    if not m or not hook.runs:
        print("TRACE: no record or no trace was collected; no evidence written")
        return
    rec_dir = Path(m.group(1))
    record = json.loads((rec_dir / "record.json").read_text())
    got = hook.runs[-1]
    obs_dir = P.observations_dir(entry) / rec_dir.name
    trace_dir = None
    if got.get("trace_dir"):
        trace_dir = obs_dir / "trace"
        if trace_dir.exists():
            shutil.rmtree(trace_dir)
        shutil.move(got["trace_dir"], trace_dir)
    ev = EV.build(sub, record, trace_dir, obs_dir, framework, hook.cfg,
                  {**harness_extra, "trace_collection": {k: v for k, v in got.items() if k != "trace_dir"},
                   "framework_import_path_kind": "overlay" if record.get("framework_patch") else "checkout"})
    P.harness_write(rec_dir / "evidence.json", json.dumps(ev, indent=1), rec_dir.parent)
    print(f"TRACE: evidence {rec_dir / 'evidence.json'}; F2 {ev['f2']['category']} ({ev['f2']['why']}); "
          f"{len(ev['files_executed'])} submission files executed")


if __name__ == "__main__":
    main()
