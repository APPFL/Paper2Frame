"""Scan prepared submissions (eval/<tag>/<cell>/<id>/submission and meta.json, what graders get) for anything that
can reveal the system or the model: generation paths (runs_local/..., work/<hex> run directories, framework-map
directories), system names and model names/tags. Read only.

  python eval/check_anonymity.py --tag gptoss_120b [--eval-root EVAL_ROOT] [--runs-root RUNS_ROOT] [--all] [--quiet]
  python eval/check_anonymity.py --bundle <judge bundle> [--bundle ...]

Roots: entries are read from <eval root>/<tag>/ (--eval-root, else EVAL_ROOT, else eval/). The campaign roots (runs
root: --runs-root, else RUNS_ROOT, else runs_local/; WORK_ROOT and MAPS_ROOT from the environment, as in
eval/prepare.py campaign_roots) are also searched for as generation paths ("campaign root path").

Structural check (per entry): traces a system's harness, not the code's author, leaves in a submission, which a
grader can recognise without reading any path:
  names       harness-chosen file or directory names anywhere in the submission: run_skeleton.py, runner_config.json,
              framework_map*, skeleton*;
  markers     map-check marker strings in a submission file (SKELETON_OK, PROBE C<digit>) and harness record lines
              (RECORD A<digits>; report only, since the judge bundle drops run-output lines starting with "RECORD ",
              eval/judge/stage.py);
  file_order  clustering in file_order.json: three or more files tied at one rank (written in the same instant, as by
              a bulk copy), or the same set of earliest-ranked files (ranks 1-3) recurring in three or more entries.
Each flagged entry gets a STRUCT line; totals count flagged entries per check and, from mapping.json (which graders
never get), per system.

Prints one line per offending file (entry id, file, kind as eval/prepare.py classifies files: text = a suffix in
prepare.TEXT_SUFFIXES, where prepare.py replaces generation paths, so a hit there is unexpected; code = a code suffix
or none; config = any other suffix (json, yaml, toml, ...); code and config are left unchanged by prepare.py and only
reported), the categories found and a count per category; then totals per category and kind. Exits 1 if anything is
found. Superseded entries are skipped unless --all. Matches of "Paper2Frame" inside the shared framework path
(/Paper2Frame/v3/frameworks/..., the same for every system) are not counted, nor anything inside grading-side paths
(the entry's own eval/<tag>/<cell>/<id> folder, graders' scratchpad folders), which a re-run during grading writes.
"""
import argparse
import collections
import json
import os
import re
import sys
from pathlib import Path

EVAL = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL))
from prepare import TEXT_SUFFIXES, campaign_roots, roots_of  # noqa: E402  (same file classification and roots
#                                                                           as prepare.py)
CODE_SUFFIXES = {".py", ".pyx", ".pyi", ".sh", ".bash", ".ipynb", ".c", ".cc", ".cpp", ".h", ".cu", ".js", ".ts"}
PATTERNS = {
    "runs_local path": r"runs_local/[\w.\-]+",
    "work/<hex> run dir": r"/work/[0-9a-f]{12}",
    "map dir": r"/(?:framework_maps[\w.\-]*|maps/[0-9a-f]{12})",
    "system name": r"(?i)(?:paper2frame(?![\w.\-]*/)|paper2code|papercoder|deepcode|deepcode_lab|autoreproduce|hiras|reproagent"
                   r"|port_(?:paper2code|deepcode|autoreproduce))",
    "model tag": r"(?i)(?:gptoss_120b|claude_sonnet55|qwen38_27b|gemma4_31b|gpt56_terra|gemini35_flash)",
    "model name": r"(?i)(?:gpt-oss|claude-sonnet|sonnet[ -]?5|qwen3|gemma-?4|gpt-?5\.6|\bterra\b|gemini-?3)",
}
COMPILED = {k: re.compile(v) for k, v in PATTERNS.items()}
# structural traces: harness-chosen names (any path component), map-check markers
HARNESS_NAMES = re.compile(r"^(?:run_skeleton\.py|runner_config\.json|framework_map.*|skeleton.*)$", re.I)
MARKERS = re.compile(r"SKELETON_OK|PROBE C\d|RECORD A\d+")
TIE_CLUSTER = 3       # files tied at one rank
EARLY_RANKS = 3       # the earliest ranks whose file set is compared across entries
SIGNATURE_REPEAT = 3  # entries sharing the same earliest files


def structural(entry):
    """{"names": [...], "markers": {file: count}, "tie": (rank, files) or None, "early": [...]} of one entry."""
    sub = entry / "submission"
    names, markers = [], {}
    for dirpath, dirs, files in os.walk(sub, followlinks=False):
        rel = Path(dirpath).relative_to(sub)
        for n in dirs + files:
            if HARNESS_NAMES.match(n):
                names.append(str(rel / n))
        for n in files:
            f = Path(dirpath) / n
            if f.is_symlink() or not f.is_file():
                continue
            try:
                text = f.read_text(errors="ignore")
            except OSError:
                continue
            k = len(MARKERS.findall(text))
            if k:
                markers[str(rel / n)] = k
    tie, early = None, []
    order = entry / "file_order.json"
    if order.is_file():
        try:
            ranks = json.loads(order.read_text()).get("ranks") or {}
        except (ValueError, AttributeError):
            ranks = {}
        by = collections.defaultdict(list)
        for f, r in ranks.items():
            by[r].append(f)
        big = max(by.items(), key=lambda kv: (len(kv[1]), -kv[0]), default=None)
        if big and len(big[1]) >= TIE_CLUSTER:
            tie = (big[0], sorted(big[1]))
        early = sorted(f for f, r in ranks.items() if r <= EARLY_RANKS)
    return {"names": sorted(names), "markers": markers, "tie": tie, "early": early,
            "has_order": order.is_file()}


# grading-side paths: the entry's own folder eval/<tag>/<cell>/<id> (it names the model, which graders know anyway)
# and graders' scratch folders, written by a re-run during grading
GRADER_PATHS = re.compile(r"[^\s\"',]*/eval/[\w.\-]+/[\w.\-]+/[0-9a-f]{6}[^\s\"',]*|[^\s\"',]*/scratchpad/[^\s\"',]*")


def file_kind(f):
    """text (prepare.py replaces generation paths in it), code (code suffix or none) or config (anything else: left
    unchanged by prepare.py, reported only), as prepare.anonymise decides."""
    if f.name in ("meta.json", "file_order.json") and f.parent.name != "submission":
        return "meta"
    suffix = f.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return "text"
    return "code" if (suffix in CODE_SUFFIXES or not suffix) else "config"


def root_pattern(roots):
    """The configured campaign roots (prepare.campaign_roots) followed by a path component, or None."""
    alts = [re.escape(r) + r"/[\w.\-]+" for k in ("runs", "work", "maps") for r in sorted(roots[k], key=len, reverse=True)]
    return re.compile("|".join(alts)) if alts else None


def scan_file(f, extra=None):
    try:
        text = f.read_text()
    except (UnicodeDecodeError, OSError):
        return {}
    text = GRADER_PATHS.sub("", text)
    hits = {k: len(rx.findall(text)) for k, rx in COMPILED.items() if rx.search(text)}
    if extra is not None and extra.search(text):
        hits["campaign root path"] = len(extra.findall(text))
    return hits


# judge bundles: any absolute host path is a finding, except the shared framework checkout (the same for every system;
# the judge reads it) and placeholders written by staging (<harness>, <home>, <sandbox>, <gen>)
HOST_PATH = re.compile(r"(?<![\w<>.])/(?:data|home|tmp|mnt|scratch|var|opt|run)/[\w.\-/]+")


def _allowed_host():
    """The shared framework checkouts (from the framework registry in eval/judge/materials.py) and the sandbox
    root."""
    from judge import materials as M
    base = M.V3.parent.parent  # matched from the project folder on (/Paper2Frame/v3/frameworks/<fw>)
    alts = [r"/" + re.escape(str(c.relative_to(base) if c.is_relative_to(base) else c).lstrip("/")) + r"(?:/|$)"
            for c in sorted(M.FRAMEWORK_CHECKOUTS.values(), key=str)]
    return re.compile("|".join(alts + [r"^/tmp/sandbox(?:/|$)"]))


ALLOWED_HOST = _allowed_host()


def scan_bundles(a):
    """Scan staged judge bundles: every file under each bundle with the PATTERNS above (without the
    grading-path exemption: a bundle must not contain eval/<tag>/... paths at all), absolute host paths (HOST_PATH,
    except ALLOWED_HOST), the campaign roots, and the structural check of the submission (names, markers; file_order
    ties from index.json). Exit code 1 when anything is found."""
    runs_root, _, _ = roots_of(a)
    extra = root_pattern(campaign_roots(runs_root))
    found = 0
    for b in a.bundle:
        b = Path(b)
        for dirpath, _, names in os.walk(b, followlinks=False):
            for n in sorted(names):
                f = Path(dirpath) / n
                if f.is_symlink() or not f.is_file():
                    continue
                try:
                    text = f.read_text()
                except (UnicodeDecodeError, OSError):
                    continue
                hits = {k: len(rx.findall(text)) for k, rx in COMPILED.items() if rx.search(text)}
                if extra is not None and extra.search(text):
                    hits["campaign root path"] = len(extra.findall(text))
                host = [m for m in HOST_PATH.findall(text) if not ALLOWED_HOST.search(m)]
                if host:
                    hits["host path"] = len(host)
                if hits:
                    found += 1
                    print(f"{b.name} {f.relative_to(b)} " + ", ".join(f"{k} x{v}" for k, v in sorted(hits.items()))
                          + (f" (e.g. {host[0][:120]})" if host else ""))
        st = structural(b)
        why = []
        if st["names"]:
            why.append(f"harness-chosen names {st['names'][:6]}")
        if st["markers"]:
            why.append("map-check markers in " + ", ".join(f"{f} x{k}" for f, k in sorted(st["markers"].items())[:4]))
        try:
            ranks = json.loads((b / "index.json").read_text()).get("file_order") or {}
        except (OSError, ValueError):
            ranks = {}
        by = collections.Counter(ranks.values())
        if by and max(by.values()) >= TIE_CLUSTER:
            why.append(f"file_order: {max(by.values())} files tied at one rank")
        if why:
            found += 1
            print(f"STRUCT {b.name}: " + "; ".join(why))
    print(f"bundles scanned: {len(a.bundle)}; findings: {found}")
    return 1 if found else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="required unless --bundle is given")
    ap.add_argument("--bundle", action="append", default=[], help="scan a staged judge bundle "
                    "(eval/judge/stage.py: submission/, evidence/, index.json) instead of a tag; repeatable")
    ap.add_argument("--eval-root", default=None, help="default: EVAL_ROOT, else eval/")
    ap.add_argument("--runs-root", default=None, help="the campaign's runs root (default: RUNS_ROOT, else runs_local/)")
    ap.add_argument("--all", action="store_true", help="also superseded entries")
    ap.add_argument("--quiet", action="store_true", help="totals only")
    a = ap.parse_args()
    if a.bundle:
        sys.exit(scan_bundles(a))
    if not a.tag:
        ap.error("--tag is required (or --bundle)")
    runs_root, eval_root, _ = roots_of(a)
    root = eval_root / a.tag
    extra = root_pattern(campaign_roots(runs_root))
    mapping = json.loads((root / "mapping.json").read_text()) if (root / "mapping.json").exists() else {}
    totals = collections.Counter()
    entries_hit = collections.defaultdict(set)
    files_hit = 0
    entries = 0
    structs = {}
    for gid, m in sorted(mapping.items(), key=lambda kv: (kv[1]["cell"], kv[0])):
        if m.get("superseded") and not a.all:
            continue
        d = root / m["cell"] / gid
        if not d.is_dir():
            continue
        entries += 1
        structs[gid] = structural(d)
        targets = [d / "meta.json", d / "file_order.json"]  # file_order.json holds file names only
        for dirpath, _, filenames in os.walk(d / "submission"):
            targets += [Path(dirpath) / n for n in filenames]
        for f in targets:
            if f.is_symlink() or not f.is_file():
                continue
            hits = scan_file(f, extra)
            if not hits:
                continue
            files_hit += 1
            kind = file_kind(f)
            for k, n in hits.items():
                totals[(k, kind)] += n
                entries_hit[k].add(gid)
            if not a.quiet:
                print(f"{m['cell']}/{gid} {f.relative_to(d)} [{kind}] "
                      + ", ".join(f"{k} x{n}" for k, n in sorted(hits.items())))
    # structural check
    sigs = collections.Counter(tuple(st["early"]) for st in structs.values() if st["early"])
    flagged = collections.defaultdict(set)
    for gid, st in sorted(structs.items(), key=lambda kv: (mapping[kv[0]]["cell"], kv[0])):
        why = []
        if st["names"]:
            flagged["names"].add(gid)
            why.append(f"harness-chosen names {st['names'][:6]}")
        if st["markers"]:
            flagged["markers"].add(gid)
            why.append("map-check markers in " + ", ".join(f"{f} x{k}" for f, k in sorted(st["markers"].items())[:4]))
        if st["tie"]:
            flagged["file_order"].add(gid)
            why.append(f"file_order: {len(st['tie'][1])} files tied at rank {st['tie'][0]} ({st['tie'][1][:5]})")
        if st["early"] and sigs[tuple(st["early"])] >= SIGNATURE_REPEAT:
            flagged["file_order"].add(gid)
            why.append(f"file_order: earliest files {st['early'][:5]} recur in {sigs[tuple(st['early'])]} entries")
        if why and not a.quiet:
            print(f"STRUCT {mapping[gid]['cell']}/{gid}: " + "; ".join(why))
    any_flag = set().union(*flagged.values()) if flagged else set()
    print(f"\n{a.tag}: {entries} entries scanned, {files_hit} files with matches")
    no_order = sum(1 for st in structs.values() if not st["has_order"])
    print(f"  structural: {len(any_flag)} of {entries} entries flagged; names {len(flagged['names'])}, "
          f"markers {len(flagged['markers'])}, file_order {len(flagged['file_order'])}"
          + (f" ({no_order} entries have no file_order.json, not checked)" if no_order else ""))
    if any_flag:
        per = collections.Counter(mapping[g]["system"] for g in any_flag)
        tot = collections.Counter(mapping[g]["system"] for g in structs)
        print("  flagged per system (from mapping.json; not for graders): "
              + ", ".join(f"{s} {per[s]}/{tot[s]}" for s in sorted(tot)))
    for k in [*PATTERNS, "campaign root path"]:
        n = {kind: totals[(k, kind)] for kind in ("code", "config", "text", "meta")}
        if any(n.values()):
            print(f"  {k:34s} entries {len(entries_hit[k]):3d}   matches in code {n['code']:5d}   in config "
                  f"{n['config']:5d}   in text {n['text']:5d}" + (f"   in meta.json {n['meta']:3d}" if n["meta"] else ""))
    sys.exit(1 if files_hit or any_flag else 0)


if __name__ == "__main__":
    main()
