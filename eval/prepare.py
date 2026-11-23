"""Anonymised copies of finished submissions for grading.

  python eval/prepare.py --tag gptoss_120b --systems paper2frame direct [--papers scaffold moon] [--refresh]
      [--runs-root RUNS_ROOT] [--eval-root EVAL_ROOT] [--work-root DIR ...] [--maps-root DIR ...]
      [--include-standalone]

Campaign roots: runs are read from <runs root>/<tag>/ (--runs-root, else RUNS_ROOT, else runs_local/) and copies go
to <eval root>/<tag>/ (--eval-root, else EVAL_ROOT, else eval/). An existing <eval root>/<tag>/mapping.json is added
to only when the eval root is named explicitly (--eval-root or EVAL_ROOT); otherwise prepare.py stops, so a fresh
campaign is never merged into an earlier campaign's mapping by default. A named runs root (--runs-root or RUNS_ROOT)
needs a named eval root too.

For every finished run of the given systems under runs_local/<tag>/<system>/<paper>_<framework>/ (or <paper>/: a
framework-free cell of a published baseline, run once per paper, whose meta.json has framework "none"), the produced
code (submission/; for baselines, the code the runner collected) is copied to
eval/<tag>/<paper>_<framework>/<id>/submission with a random id, and meta.json holds only the cell. The map from id
to system stays in eval/<tag>/mapping.json, which graders are not given. Harness files (cards, plans, decisions,
records, transcripts) are not copied: graders judge the code and a uniform re-run of it (eval/eval_run.py).
Framework-free cells: only the final output of baseline + porting (the code on a framework, port_<b>/<paper>_<fw>)
is graded; a framework-free baseline output (<system>/<paper>) is not copied by default. --include-standalone (or
GRADE_STANDALONE=1) copies it (not part of the main evaluation).

Anonymisation: run artefacts that are not code and that name the system, the model or the generation path are left
out (logs, pickled run statistics, model weights, output, log, smoke-test and data folders without code); the code
itself is copied unchanged. In the copied non-code text files (TEXT_SUFFIXES: outputs a system wrote) every
generation-side path is replaced by the placeholder <gen> (the rest of the path is kept): the source run directory
(its runs_local/<tag>/<system>/<cell> name and the neutral work/<hex> directory it resolves to), any other runs_local
path, the framework-map directories (framework_maps*, maps/<hex>), and every configured campaign root (the runs root,
CAMPAIGN_ROOT, MAPS_BASE, WORK_ROOT and MAPS_ROOT from the environment or --work-root/--maps-root, as named and as
resolved). Code and config files are never edited (that could change what a re-run does); such paths in them are only
reported (printed, and listed in mapping.json). eval/check_anonymity.py scans the prepared copies for what is left.
Copies are made in a shuffled order and every copied file gets one fixed timestamp, so neither the write order nor
file times reveal the system. Structural traces in the code itself (file layout, file names chosen by a system)
cannot be removed without changing the code; they are a known limit.

Which runs are graded: paper2frame/status.py classify(), one rule for every consumer. Only runs classed "done" are
copied (the system itself finished or failed, the wall-clock cap included: graded as they stand); "harness_failure"
runs (map_not_ready, killed, endpoint/relay failures, harness exit codes, crashes) are listed (HARNESS FAILURE lines)
and never graded; "running" runs are skipped.
Graders get, per entry, submission/, meta.json (the cell only: cell, paper, framework) and file_order.json, which ranks
the submission's files by when the system last wrote them (rank 1 = earliest; equal ranks = the same time; ranks only,
no times), so the final version among several can be told apart although every copied file has one fixed timestamp.
When each run finished (source_finished) is kept only in mapping.json. A run with a harness directory (<run>.harness)
has its report and TIMEOUT marker there and nowhere else (never read from <run>/, which the agents or the system could
write); runs without one have them in <run>/. A run directory may be a symlink to its neutral work/<hex> directory, but
its submission/ must be a directory: a submission that is a symbolic link is not copied and is reported (SKIP). Inside
a submission only regular files, directories and links that stay inside it are copied; pipes, sockets and devices are
left out (listed in mapping.json). mapping.json is rewritten atomically after every entry, and an entry whose copy
fails is removed again and reported, so no copy is left without its mapping line.

A run that finished again after its copy was made (a re-run) is reported as stale; with --refresh it gets a new id
and the old entry is marked superseded in mapping.json (its grade, if any, is then out of date).

Every run is classified and copied inside its own try: an error of one run (a PermissionError from a file a system
made unreadable, a shutil.Error of the copy, ...) prints an UNREADABLE line, is listed in
<eval root>/<tag>/mapping_notes.json ("unreadable"; with the harness failures and the runs not copied, all keyed by
system/cell; graders get neither file) and never stops the tag. A dangling run link, and a run without a report whose
queue process (<runs>/<system>/.pids/<cell>.pid) is not alive (a dead run), get a HARNESS FAILURE line. A SKIP_DIRS
directory (workspace*, logs, records, ...) that holds .py files is still left out, but reported (SKIPPED WITH CODE)
and listed in mapping.json ("skipped_dirs_with_code"). When the runs root is <campaign>/runs, the campaign's work/,
mapstore/ and maps/ are anonymised without being named (campaign_roots; eval/check_anonymity.py does the same).
"""
import argparse
import fnmatch
import sys
import json
import os
import random
import re
import secrets
import shutil
import time
from pathlib import Path

V3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V3 / "paper2frame"))
import status as S  # noqa: E402  (paper2frame/status.py: done / harness_failure / running)

PIPELINE_SYSTEMS = ("paper2frame", "direct")  # and port_<system>; everything else is a baseline (run_baseline.py)
ORDER_FILE = "file_order.json"
FIXED_TIME = 1767225600  # 2026-01-01T00:00:00Z
# directories never copied (matched against directory names only)
SKIP_DIRS = ["__pycache__", "_workspace*", "workspace*", ".home", "records", ".obs", "*.egg-info", "save_stats", "logs",
             "smoke_data", ".fw_*", ".git"]
# directories copied only if they hold code (.py) somewhere inside: outputs, logs, smoke tests, data, checkpoints
# (e.g. output_smoke, smoke_out, out_smoke, check_out, client_logs); configuration folders without code (config,
# configs, sample_configs, docs) are kept
CODE_ONLY_DIRS = ["output*", "*_output*", "out", "out_*", "*_out", "*results*", "result", "data", "*_data", "dataset",
                  "datasets", "runs", "*_runs", "checkpoints", "ckpt*", "*_ckpt*", "wandb", "smoke*", "*_smoke*",
                  "*logs", "*_models", "tmp*", "cache", ".cache"]
# code: never edited, generation paths in it are only reported; everything else that decodes as text and has one of
# TEXT_SUFFIXES gets the paths replaced; other files are reported only
# configs (.json, .yaml, .toml, .ini, .cfg, ...) can be read by the code, so like code they are only reported
# (rewriting a path in a config would change what a re-run reads)
TEXT_SUFFIXES = {".txt", ".csv", ".tsv", ".md", ".rst", ".out", ".err", ".html", ".xml"}
PLACEHOLDER = "<gen>"
SKIP_FILES = ["*.pyc", "*.log", "*.pkl", "*.pt", "*.pth", "*.ckpt", "*.npz", "*.npy", "*.tar.gz", "*.zip", "*.jsonl",
              "events.out.tfevents*"]


def _has_code(d):
    """Whether a directory holds a .py file somewhere below it (no link followed; an unreadable part counts as code,
    so that it is reported rather than silently dropped)."""
    errors = []
    for dirpath, dirs, names in os.walk(d, followlinks=False, onerror=errors.append):
        if errors or any(n.endswith(".py") for n in names):
            return True
    return bool(errors)


def ignore_for(root, dropped, skipped_code=None):
    """ignore() plus: a symbolic link that leaves the submission (absolute, or resolving outside `root`) is not copied
    (it would hand a grader a file of the host) and its path relative to `root` is added to `dropped`; links inside the
    submission are kept. `skipped_code`: a list that gets every SKIP_DIRS directory left out although it
    holds code (.py), relative to `root`."""
    real = Path(root).resolve()

    def ign(src, names):
        out = ignore(src, names)
        if skipped_code is not None:
            for n in sorted(out):
                p = Path(src) / n
                if (not p.is_symlink() and p.is_dir() and any(fnmatch.fnmatch(n, g) for g in SKIP_DIRS)
                        and n != "__pycache__"):
                    try:
                        code = _has_code(p)
                    except OSError:
                        code = True
                    if code:
                        skipped_code.append(str(p.relative_to(root)))
        for n in names:
            p = Path(src) / n
            if p.is_symlink() and (os.path.isabs(os.readlink(p)) or not p.resolve().is_relative_to(real)):
                out.add(n)
                dropped.append(str(p.relative_to(root)))
            elif not p.is_symlink() and not (p.is_dir() or p.is_file()):
                dropped.append(str(p.relative_to(root)) + " (not a regular file)")
        return out
    return ign


def ignore(src, names):
    out = set()
    for n in names:
        p = Path(src) / n
        if p.is_symlink():
            continue  # decided in ignore_for
        if not (p.is_dir() or p.is_file()):  # a pipe, socket or device: never copied (copying a pipe blocks or fails)
            out.add(n)
            continue
        if p.is_dir():
            if any(fnmatch.fnmatch(n, g) for g in SKIP_DIRS):
                out.add(n)
            elif any(fnmatch.fnmatch(n, g) for g in CODE_ONLY_DIRS) and not _has_code(p):
                out.add(n)
        elif any(fnmatch.fnmatch(n, g) for g in SKIP_FILES):
            out.add(n)
    return out


def env_roots(name):
    """Directories named in an environment variable (':'-separated)."""
    return [Path(x) for x in os.environ.get(name, "").split(":") if x.strip()]


def campaign_of(runs_root):
    """The campaign directory of a runs root: its parent when it is named runs/ (RUNS_ROOT = $CAMPAIGN_ROOT/runs),
    else None."""
    return Path(runs_root).parent if runs_root and Path(runs_root).name == "runs" else None


def campaign_roots(runs_root=None, work_roots=(), maps_roots=()):
    """{"runs": [...], "work": [...], "maps": [...]}: the configured campaign roots, each as named and as resolved,
    without duplicates: the runs root, CAMPAIGN_ROOT and MAPS_BASE (any path below them), WORK_ROOT (+ --work-root,
    + v3/work) and MAPS_ROOT (+ --maps-root, + v3/maps; <hex> directories below them). When the runs root is
    <campaign>/runs, the campaign's own work/ (WORK_ROOT), mapstore/ (MAPS_ROOT) and maps/ (MAPS_BASE) are added
    without being named."""
    camp = campaign_of(runs_root)
    if camp is not None:
        work_roots = [*work_roots, camp / "work"]
        maps_roots = [*maps_roots, camp / "mapstore"]
    def both(paths):
        out = []
        for x in paths:
            for y in (Path(x), Path(x).resolve()):
                if str(y) not in out and str(y) != "/":
                    out.append(str(y))
        return out
    return {"runs": both(([runs_root] if runs_root else []) + ([camp / "maps"] if camp is not None else [])
                         + env_roots("CAMPAIGN_ROOT") + env_roots("MAPS_BASE")),
            "work": both([V3 / "work", *env_roots("WORK_ROOT"), *work_roots]),
            "maps": both([V3 / "maps", *env_roots("MAPS_ROOT"), *maps_roots])}


def generation_paths(v3, run, roots=None):
    """A regex for every generation-side path prefix of `run`: the run path as named and as resolved (work/<hex>), any
    runs_local path down to the cell, the neutral <work root>/<hex> and <maps root>/<hex> directories of every
    configured root (campaign_roots), any path under the runs root, and the framework_maps* directories."""
    v3s = re.escape(str(v3))
    roots = roots or campaign_roots()
    alts = sorted({re.escape(str(run)), re.escape(str(Path(run).resolve()))}, key=len, reverse=True)
    # (?![\w.\-]): a root ends at a component boundary (<campaign>/maps must not match <campaign>/mapstore)
    alts += [re.escape(r) + r"(?![\w.\-])(?:/[\w.\-]+){0,3}" for r in sorted(roots["runs"], key=len, reverse=True)]
    alts += [r"(?:[\w.\-/]*/)?runs_local(?:/[\w.\-]+){0,3}"]
    alts += [re.escape(r) + r"/[0-9a-f]{12}(?:\.observations|\.harness)?" for r in sorted(roots["work"], key=len, reverse=True)]
    alts += [re.escape(r) + r"/[0-9a-f]{12}" for r in sorted(roots["maps"], key=len, reverse=True)]
    alts += [v3s + r"/framework_maps[\w.\-]*"]
    return re.compile("|".join(f"(?:{a})" for a in alts))


def anonymise(root, pattern):
    """Replace generation paths in the non-code text files under root (copied submission); returns (replaced: list of
    (relative path, count)), (reported: code or other files with such paths, left unchanged)."""
    replaced, reported = [], []
    for dirpath, _, filenames in os.walk(root):
        for n in filenames:
            f = Path(dirpath) / n
            if f.is_symlink() or not f.is_file():
                continue
            try:
                text = f.read_text()
            except (UnicodeDecodeError, OSError):
                continue  # binary
            hits = len(pattern.findall(text))
            if not hits:
                continue
            rel = str(f.relative_to(root))
            if f.suffix.lower() in TEXT_SUFFIXES:
                f.write_text(pattern.sub(PLACEHOLDER, text))
                replaced.append((rel, hits))
            else:
                reported.append((rel, hits))
    return replaced, reported


def harness_of(run):
    """Where the harness keeps the run's report and TIMEOUT marker: <run>.harness when the run has one (a directory or
    a link to one), else the run directory itself."""
    h = run.parent / (run.name + ".harness")
    return h if (h.exists() or h.is_symlink()) else run


def report_file(run):
    """The run's report.json (harness_of)."""
    return harness_of(run) / "report.json"


def timeout_marker(run):
    """The run's TIMEOUT marker, left by the wall-clock cap (harness_of)."""
    return harness_of(run) / "TIMEOUT"


def finished_at(run):
    """mtime of the run's report (recorded as source_finished), or of its TIMEOUT marker when the
    cap stopped it before it wrote one; None if neither."""
    f = next((f for f in (report_file(run), timeout_marker(run)) if f.exists()), None)
    return f.stat().st_mtime if f else None


def write_mapping(path, mapping):
    """mapping.json, written to a new file and renamed over the old one (never half-written)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(mapping, indent=1))
    os.replace(tmp, path)


def roots_of(a):
    """(runs root, eval root, eval root named explicitly) from --runs-root/--eval-root, RUNS_ROOT/EVAL_ROOT, defaults
    (the same rule in check_anonymity.py)."""
    runs = getattr(a, "runs_root", None) or os.environ.get("RUNS_ROOT") or str(V3 / "runs_local")
    named = getattr(a, "eval_root", None) or os.environ.get("EVAL_ROOT")
    return Path(runs), Path(named or V3 / "eval"), bool(named)


def runs_root_named(a):
    """Whether the runs root was named (--runs-root or RUNS_ROOT)."""
    return bool(getattr(a, "runs_root", None) or os.environ.get("RUNS_ROOT"))


def split_cell(cell):
    """(paper, framework) of a cell: <paper>_<framework>, or <paper> alone for a framework-free cell (framework "none":
    the published baselines run once per paper; the same rule as eval/judge/materials.py split_cell).
    Paper names hold no underscore."""
    paper, _, fw = cell.rpartition("_")
    return (paper, fw) if paper else (fw, "none")


def kind_of(system):
    return "pipeline" if system in PIPELINE_SYSTEMS or system.startswith("port") else "baseline"


def file_order(src, copied):
    """{relative path: rank} for every regular file of the copied submission, ranked by the original file's mtime in
    the run's submission (dense ranks from 1 = earliest; files with the same mtime share a rank). Only ranks, never
    times (graders must not see when a run happened)."""
    times = {}
    for dirpath, _, names in os.walk(copied):
        for n in names:
            f = Path(dirpath) / n
            if f.is_symlink() or not f.is_file():
                continue
            rel = f.relative_to(copied)
            try:
                times[str(rel)] = os.lstat(Path(src) / rel).st_mtime_ns
            except OSError:
                continue
    ranks = {t: i for i, t in enumerate(sorted(set(times.values())), 1)}
    return {rel: ranks[t] for rel, t in sorted(times.items())}


def stamp(root):
    for p in [root, *root.rglob("*")]:
        try:
            os.utime(p, (FIXED_TIME, FIXED_TIME), follow_symlinks=False)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--papers", nargs="+", default=None,
                    help="only these papers (e.g. those whose cells are final; a failed run awaiting a re-run is not)")
    ap.add_argument("--refresh", action="store_true", help="re-copy runs that finished again after their copy")
    ap.add_argument("--include-standalone", action="store_true",
                    default=os.environ.get("GRADE_STANDALONE") == "1",
                    help="also copy framework-free cells <system>/<paper> (off by default, not part of "
                         "the main evaluation; GRADE_STANDALONE=1 turns it on)")
    ap.add_argument("--runs-root", default=None, help="the campaign's runs root (holds <tag>/); default: RUNS_ROOT, "
                    "else runs_local/")
    ap.add_argument("--eval-root", default=None, help="where the copies go (<eval root>/<tag>/); default: EVAL_ROOT, "
                    "else eval/. An existing mapping.json there is added to only when this (or EVAL_ROOT) names it")
    ap.add_argument("--work-root", action="append", default=[], help="a further run-directory root to anonymise "
                    "(besides WORK_ROOT and v3/work)")
    ap.add_argument("--maps-root", action="append", default=[], help="a further map root to anonymise (besides "
                    "MAPS_ROOT and v3/maps)")
    a = ap.parse_args()
    runs_root, eval_root, explicit = roots_of(a)
    runs, out = runs_root / a.tag, eval_root / a.tag
    mapping_file = out / "mapping.json"
    if runs_root_named(a) and not explicit:  # a campaign of its own never writes into the default eval/
        sys.exit(f"the runs root is named ({runs_root}) but the eval root is not: give --eval-root (or EVAL_ROOT) for "
                 f"this campaign's copies")
    if mapping_file.exists() and not explicit:
        sys.exit(f"{mapping_file} exists: prepare.py adds to an existing mapping only when the eval root is named "
                 f"(--eval-root {eval_root} or EVAL_ROOT); for a fresh campaign give a new --eval-root")
    out.mkdir(parents=True, exist_ok=True)
    mapping = json.loads(mapping_file.read_text()) if mapping_file.exists() else {}
    roots = campaign_roots(runs_root, a.work_root, a.maps_root)
    live = {(m["system"], m["cell"]): gid for gid, m in mapping.items() if not m.get("superseded")}
    todo, stale, harness_failures, unreadable = [], [], [], []
    n_standalone = 0
    for system in a.systems:
        try:
            cand = sorted((runs / system).glob("*"))  # <paper>_<fw>, or <paper> (framework-free)
        except OSError as exc:  # one unreadable system directory never stops the tag
            print(f"UNREADABLE: {system}: {type(exc).__name__}: {str(exc)[:200]}; not graded")
            unreadable.append((system, "*", f"{type(exc).__name__}: {str(exc)[:300]}"))
            continue
        for run in cand:
            if not a.include_standalone and split_cell(run.name)[1] == "none" and run.is_dir() \
                    and not run.name.startswith("."):
                n_standalone += 1  # framework-free output, not graded in the main evaluation
                continue
            try:
                row = classify_run(system, run, a.papers)
            except Exception as exc:  # a per-run error is listed (UNREADABLE), never a crash of the tag
                print(f"UNREADABLE: {system}/{run.name}: {type(exc).__name__}: {str(exc)[:200]}; not graded")
                unreadable.append((system, run.name, f"{type(exc).__name__}: {str(exc)[:300]}"))
                continue
            if row is None:
                continue
            cls, why, status = row
            if cls == S.HARNESS:
                print(f"HARNESS FAILURE: {system}/{run.name}: {status or '-'} ({why}); not graded")
                harness_failures.append((system, run.name, status, why))
                continue
            status = status or "timeout"  # done without a status: the cap's TIMEOUT marker
            try:
                done_t = finished_at(run)
                gid = live.get((system, run.name))
                if gid:
                    meta = out / run.name / gid / "meta.json"
                    prev = mapping[gid].get("source_finished")
                    if prev is None and meta.exists():  # older entries have it in meta.json only
                        prev = json.loads(meta.read_text()).get("source_finished")
                    if meta.exists() and prev is None and done_t > meta.stat().st_mtime and \
                            meta.stat().st_mtime != FIXED_TIME:
                        stale.append((system, run.name, gid))
                        if not a.refresh:
                            continue
                    elif prev not in (None, done_t):
                        stale.append((system, run.name, gid))
                        if not a.refresh:
                            continue
                    else:
                        continue
            except Exception as exc:
                print(f"UNREADABLE: {system}/{run.name}: {type(exc).__name__}: {str(exc)[:200]}; not graded")
                unreadable.append((system, run.name, f"{type(exc).__name__}: {str(exc)[:300]}"))
                continue
            todo.append((system, run, status, done_t, gid))  # gid: the entry a successful copy supersedes
    random.shuffle(todo)  # the copy order must not reveal the system
    added, failed = 0, []
    for system, run, status, done_t, old in todo:
        src = run / "submission"
        if src.is_symlink():  # e.g. a link to another run's submission: never followed
            print(f"SKIP: {system}/{run.name}: submission is a symbolic link (to {os.readlink(src)}); not copied")
            failed.append((system, run.name, "submission is a symbolic link"))
            continue
        anon = secrets.token_hex(3)
        while anon in mapping:
            anon = secrets.token_hex(3)
        dest = out / run.name / anon
        dropped, skipped_code = [], []
        try:
            dest.mkdir(parents=True)
            if src.is_dir():
                shutil.copytree(src, dest / "submission", ignore=ignore_for(src, dropped, skipped_code), symlinks=True)
            else:
                (dest / "submission").mkdir()
            replaced, reported = anonymise(dest / "submission", generation_paths(V3, run, roots))
            paper, framework = split_cell(run.name)
            (dest / "meta.json").write_text(json.dumps({"cell": run.name, "paper": paper, "framework": framework}))
            (dest / ORDER_FILE).write_text(json.dumps({
                "note": "rank of each file by when the system last wrote it: 1 = earliest, equal ranks = the same time",
                "ranks": file_order(src, dest / "submission") if src.is_dir() else {}}, indent=1))
            stamp(dest)
        except Exception as exc:  # leave nothing behind without a mapping line
            shutil.rmtree(dest, ignore_errors=True)
            try:
                dest.parent.rmdir()  # the cell folder, if this entry was its only one
            except OSError:
                pass
            # listed as UNREADABLE (a PermissionError, a shutil.Error of unreadable files, ...)
            print(f"UNREADABLE: {system}/{run.name}: {type(exc).__name__}: {str(exc)[:300]}; nothing copied")
            unreadable.append((system, run.name, f"{type(exc).__name__}: {str(exc)[:300]}"))
            continue
        if old:  # a re-run copied again (--refresh): its earlier entry is out of date
            mapping[old]["superseded"] = True
        mapping[anon] = {"system": system, "cell": run.name, "source": str(run), "source_dir": str(run.resolve()),
                         "status": status, "source_finished": done_t}
        if replaced or reported:
            mapping[anon]["anonymised"] = {"replaced": replaced, "code_with_paths_unchanged": reported}
        if dropped:
            mapping[anon]["links_not_copied"] = dropped
            print(f"LINKS {run.name}/{anon}: not copied (they leave the submission or are not regular files): "
                  f"{mapping[anon]['links_not_copied']}")
        if skipped_code:  # never silent
            mapping[anon]["skipped_dirs_with_code"] = skipped_code
            print(f"SKIPPED WITH CODE {run.name}/{anon}: directories left out by SKIP_DIRS although they hold .py "
                  f"files: {skipped_code}")
        write_mapping(mapping_file, mapping)
        added += 1
        for rel, n in replaced:
            print(f"ANON {run.name}/{anon}: {rel}: {n} generation path(s) replaced by {PLACEHOLDER}")
        for rel, n in reported:
            print(f"ANON {run.name}/{anon}: {rel}: {n} generation path(s) in code, left unchanged")
    write_mapping(mapping_file, mapping)
    for system, cell, gid in stale:
        print(f"STALE: {cell} {gid} was copied before its run finished again"
              + (" -> superseded, re-copied" if a.refresh else " (use --refresh)"))
    for system, cell, why in failed:
        print(f"NOT ADDED: {system}/{cell}: {why}")
    for system, cell, st, why in harness_failures:
        print(f"NOT GRADED (harness failure): {system}/{cell}: {st or '-'} ({why})")
    for system, cell, why in unreadable:
        print(f"NOT GRADED (UNREADABLE): {system}/{cell}: {why}")
    write_notes(out / NOTES_FILE, harness_failures, unreadable, failed)
    if n_standalone:
        print(f"SKIPPED: {n_standalone} framework-free cell(s) (not graded in the main evaluation; "
              f"--include-standalone / GRADE_STANDALONE=1 to copy them)")
    print(f"{added} submissions added ({len(failed) + len(unreadable)} not); {len(mapping)} in {mapping_file}")


NOTES_FILE = "mapping_notes.json"  # beside mapping.json; graders get neither


def write_notes(path, harness_failures, unreadable, failed):
    """mapping_notes.json: the runs of the latest prepare.py call that were not copied, by reason
    ("unreadable": UNREADABLE, "harness_failures", "not_copied"), keyed by system and cell; a cell that was copied
    later is dropped from it. Rewritten atomically."""
    try:
        notes = json.loads(path.read_text()) if path.exists() else {}
    except ValueError:
        notes = {}
    t = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for key, rows in (("unreadable", [(s, c, w) for s, c, w in unreadable]),
                      ("harness_failures", [(s, c, f"{st or '-'} ({w})") for s, c, st, w in harness_failures]),
                      ("not_copied", list(failed))):
        notes[key] = {f"{s}/{c}": {"reason": w, "t": t} for s, c, w in rows}
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(notes, indent=1))
    os.replace(tmp, path)


def pid_alive(path):
    """Whether a pid file ("PID STARTTIME") names a live process."""
    try:
        pid, start = Path(path).read_text().split()[:2]
        rest = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, ValueError, IndexError):
        return False
    return rest[0] != "Z" and rest[19] == start


def classify_run(system, run, papers=None):
    """(class, reason, status) of one run of the runs directory, or None when it is not a run to consider (a sibling
    file or directory, a paper not asked for, a live run). A dangling run link and a run with no report whose queue
    process (<system>/.pids/<cell>.pid) is not alive are harness failures."""
    if run.name.endswith((".observations", ".harness", ".log")):
        return None
    if run.name.startswith(".") or (papers and split_cell(run.name)[0] not in papers):
        return None
    if run.is_symlink() and not run.exists():
        return S.HARNESS, f"dangling run link (to {os.readlink(run)})", None
    if not run.is_dir():
        return None
    report, kind, extra = S.read_run(run, kind_of(system))
    cls, why = S.explain(report, kind, extra)
    status = (report or {}).get("status") if isinstance(report, dict) else None
    if cls == S.RUNNING:
        if why == "no report yet" and not pid_alive(run.parent / ".pids" / f"{run.name}.pid"):
            return S.HARNESS, "no report and no live queue process (dead run)", status
        return None  # still running (or never started)
    return cls, why, status


if __name__ == "__main__":
    main()
