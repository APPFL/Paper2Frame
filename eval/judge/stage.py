"""Stage the blind evidence bundle of one prepared entry.

  python eval/judge/stage.py --entry <eval root>/<tag>/<cell>/<id> --out <bundle root> [--run run_NNN]

Writes <bundle root>/<cell>/<id>/ with exactly:
  submission/            a copy of the entry's (already anonymised) submission (no __pycache__, links kept as links
                         only when they stay inside it)
  evidence/evidence.json the traced run's evidence summary (evidence.py), every path relative to the submission
  evidence/run_output.txt the last lines of the run's stdout and stderr, with harness paths rewritten and lines that
                         start with "RECORD " removed (for every submission alike: such lines are one generation
                         harness's record format, which would reveal the system)
  index.json             cell, entry script, files reachable from the entry (static imports) or executed, executed line
                         ranges per file, file_order ranks, F2 (mechanical), exit facts, no_code flag
The judge's read tools are rooted here (and at the framework checkout); nothing else of the evaluation is visible.
Then eval/check_anonymity.py --bundle scans the whole bundle (generation paths, system/model names, structural traces).
Which run is used: --run, else the newest records/run_NNN that has evidence.json.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from judge import evidence as EV  # noqa: E402
from judge import materials as M  # noqa: E402
EVAL = HERE.parent
V3 = EVAL.parent
CODE_SUFFIXES = {".py", ".pyx", ".sh", ".bash", ".ipynb", ".c", ".cc", ".cpp", ".h", ".cu", ".js", ".ts"}
# No-code rule: a no-code bundle is recorded without a judge call.
#   "no_code_files": no code file at all (default; a single-file implementation in run.py is still graded)
#   "only_run_py":   no code file other than run.py
NO_CODE_RULE = "no_code_files"
OUTPUT_TAIL_LINES = 200
DROP_LINE_PREFIXES = ("RECORD ",)  # run-output lines removed for every submission
# interpreter / environment paths: a virtual environment (.../envs/<name>) -> <env>, a conda-style Python installation (.../miniconda3 etc.) -> <python>; the same for every
# system (the harness picks the interpreter), but they are host paths a bundle must not carry
ENV_PATH = re.compile(r"(?<![\w<>.])/[^\s\"',:;()\[\]{}]*?/envs/[\w.\-]+")
PY_INSTALL = re.compile(r"(?<![\w<>.])/[^\s\"',:;()\[\]{}]*?/(?:miniconda3|anaconda3|miniforge3|mambaforge)(?=/|\b)")


def latest_run(entry):
    runs = sorted((d for d in (Path(entry) / "records").glob("run_[0-9]*") if (d / "evidence.json").is_file()),
                  key=lambda d: int(d.name[4:]))
    return runs[-1] if runs else None


def code_files(sub):
    out = []
    for d, dirs, names in os.walk(sub, followlinks=False):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        out += [str((Path(d) / n).relative_to(sub)) for n in names if Path(n).suffix.lower() in CODE_SUFFIXES]
    return sorted(out)


def is_no_code(sub):
    files = code_files(sub)
    if NO_CODE_RULE == "only_run_py":
        return all(Path(f).name == "run.py" for f in files)
    return not files


def rewriter(entry, record):
    """A function that rewrites harness paths in text: the entry's submission (and the run's fresh copy) -> relative,
    the rest of the entry and its harness/observation directories -> <harness>, the sandbox home -> <home>."""
    entry = Path(entry).resolve()
    subs = [str(entry / "submission") + "/", str(entry / "submission")]
    copy = (record.get("sandbox") or {}).get("fresh_copy")
    if copy:
        subs = [copy.rstrip("/") + "/", copy.rstrip("/")] + subs
    others = [str(entry) + x for x in (".harness", ".observations", "")]
    pairs = [(s, "" if s.endswith("/") else ".") for s in subs] + [(o, "<harness>") for o in others]
    pairs += [("/tmp/sandbox/home", "<home>"), ("/tmp/sandbox", "<sandbox>")]
    pairs.sort(key=lambda p: len(p[0]), reverse=True)
    rx = re.compile("|".join(re.escape(a) for a, _ in pairs))
    table = dict(pairs)
    keep = [str(c) for c in M.FRAMEWORK_CHECKOUTS.values()]  # the shared framework checkouts stay as they are

    def env_sub(placeholder):
        return lambda m: m.group(0) if any(k in m.group(0) for k in keep) else placeholder

    def fn(text):
        text = rx.sub(lambda m: table[m.group(0)], text)
        text = ENV_PATH.sub(env_sub("<env>"), text)
        return PY_INSTALL.sub(env_sub("<python>"), text)
    return fn


def rewrite_obj(obj, fn):
    if isinstance(obj, str):
        return fn(obj)
    if isinstance(obj, list):
        return [rewrite_obj(x, fn) for x in obj]
    if isinstance(obj, dict):
        return {fn(k) if isinstance(k, str) else k: rewrite_obj(v, fn) for k, v in obj.items()}
    return obj


def strip_observer(ev):
    """The evidence without observer counts (the observer covers only some frameworks; evidence.py does not write
    them, and any present in an evidence file are removed here, so every bundle carries the same fields)."""
    ev = {k: v for k, v in ev.items() if k != "observer"}
    if isinstance(ev.get("trust"), str):
        ev["trust"] = ev["trust"].replace("; observer: corroboration only", "")
    return ev


def tail(path, n, drop=()):
    """The last n lines of a file, after removing the lines that start with one of `drop`."""
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return "(missing)"
    if drop:
        lines = [x for x in lines if not x.startswith(drop)]
    return "\n".join(lines[-n:])


def copy_submission(src, dst):
    real = Path(src).resolve()

    def ign(d, names):
        out = {n for n in names if n == "__pycache__"}
        for n in names:
            p = Path(d) / n
            if p.is_symlink() and (os.path.isabs(os.readlink(p)) or not p.resolve().is_relative_to(real)):
                out.add(n)
        return out
    shutil.copytree(src, dst, symlinks=True, ignore=ign)


def stage(entry, out_root, run=None):
    entry = Path(entry).resolve()
    meta = json.loads((entry / "meta.json").read_text())
    gid = entry.name
    dest = Path(out_root) / meta["cell"] / gid
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "evidence").mkdir(parents=True)
    sub = entry / "submission"
    copy_submission(sub, dest / "submission")
    rec_dir = (entry / "records" / run) if run else latest_run(entry)
    no_code = is_no_code(sub)
    index = {"bundle_version": "b1", "cell": meta["cell"], "paper": meta.get("paper"), "framework": meta.get("framework"),
             "id": gid, "no_code": no_code, "no_code_rule": NO_CODE_RULE, "code_files": code_files(sub)}
    order = entry / "file_order.json"
    index["file_order"] = json.loads(order.read_text()).get("ranks", {}) if order.is_file() else {}
    if rec_dir is None:
        keep, sup = EV.scope_all_but_superseded(sub, index["file_order"])
        index.update(run=None, note="no traced run (no records/run_NNN/evidence.json): the run failed to start or "
                                    "has not been made; graded from code only",
                     grading_scope=keep, superseded_copies=sup,
                     scope_rule="no run: " + EV.SUPERSEDED_NOTE)
    else:
        record = json.loads((rec_dir / "record.json").read_text())
        ev = json.loads((rec_dir / "evidence.json").read_text())
        fn = rewriter(entry, record)
        ev = rewrite_obj(strip_observer(ev), fn)
        (dest / "evidence" / "evidence.json").write_text(json.dumps(ev, indent=1))
        (dest / "evidence" / "run_output.txt").write_text(
            f"exit code {record.get('exit_code')}, timed out {record.get('timed_out')}, {record.get('seconds')} s\n"
            f"--- stdout (last {OUTPUT_TAIL_LINES} lines)\n"
            f"{fn(tail(rec_dir / 'stdout.txt', OUTPUT_TAIL_LINES, DROP_LINE_PREFIXES))}\n"
            f"--- stderr (last {OUTPUT_TAIL_LINES} lines)\n"
            f"{fn(tail(rec_dir / 'stderr.txt', OUTPUT_TAIL_LINES, DROP_LINE_PREFIXES))}\n")
        index.update({
            "run": rec_dir.name, "entry_script": ev.get("entry_script"), "exit_code": ev.get("exit_code"),
            "timed_out": ev.get("timed_out"), "exit_ok": ev.get("exit_ok"),
            "grading_scope": ev.get("grading_scope"), "scope_rule": ev.get("scope_rule"),
            "superseded_copies": ev.get("superseded_copies"),
            "files_reachable_or_executed": ev.get("reachable_or_executed"),
            "executed_line_ranges": {rel: v.get("executed_lines") for rel, v in (ev.get("files_executed") or {}).items()},
            "f2_mechanical": ev.get("f2"),
        })
    (dest / "index.json").write_text(json.dumps(index, indent=1))
    return dest, index


def check_bundle(dest):
    """eval/check_anonymity.py --bundle on the staged bundle; (exit code, output)."""
    p = subprocess.run([sys.executable, str(EVAL / "check_anonymity.py"), "--bundle", str(dest)], capture_output=True,
                       text=True)
    return p.returncode, (p.stdout + p.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry", required=True)
    ap.add_argument("--out", required=True, help="bundle root (bundles go to <out>/<cell>/<id>)")
    ap.add_argument("--run", default=None, help="records/run_NNN to use (default: the newest with evidence.json)")
    a = ap.parse_args()
    dest, index = stage(a.entry, a.out, a.run)
    code, text = check_bundle(dest)
    print(text.strip())
    print(f"bundle {dest}: no_code={index['no_code']} run={index.get('run')} "
          f"f2={(index.get('f2_mechanical') or {}).get('category')} anonymity={'clean' if code == 0 else 'FLAGGED'}")
    sys.exit(0 if code == 0 else 1)


if __name__ == "__main__":
    main()
