"""Scores from a judge grade, the checklist labels, the framework rubric and the run evidence. Code only, no model.
Three numbers are reported separately: run success, algorithm score, framework score. There is no composite.

Algorithm score:
  n/a is a verdict only for items whose checklist entry or label has "na_allowed": true; any other n/a counts as
  missing.
  units = the checklist's required items that are not strict, with each any_one_of group counted as one unit whose
  verdict is the best verdict among its members (correct > partial > wrong > missing); n/a units leave the denominator.
  score = (correct + 0.5 * partial) / units; the same over algorithm_specific units only ("specific"); strict items
  are scored the same way in a separate table and never enter the required score.
  executed (per item): an item whose cited lines include at least one line the traced run executed is "executed";
  all cites parsed and none executed: False; no citation, no trace or an unparseable cite: None.
  "Correct and confirmed by execution" is reported only for runs that succeeded, as a ratio over the required
  (non-strict) items.
Run success: exit code 0 and not timed out (code executability only). F2, rounds_completed and framework errors
  (evidence.py) are recorded but do not decide it. F2 is the mechanical category from the trace when the run exited 0;
  for a failed run (partial trace) the judge's F2 verdict from the code is used.
Framework score, computed on 0-5 and reported on 0-1 (divided by 5; framework_score_5 keeps the 0-5 value):
  0 (not on top of the framework) when any of: F2 no_framework; F2 own_loop_own_comm; the submission changes or
    deletes existing lines of the framework code and the judge's core check says core_damaged (F4). Changed lines are
    found mechanically: each framework_patch/ file that replaces an existing framework file is compared line by line
    with the original (trailing whitespace ignored); a file that only adds lines keeps every original line and is not
    counted here. New files are never a modification.
  Otherwise 5 minus one per issue minus the F3 loss, at least 1:
    issues: F2 own_loop_framework_components; each F1 framework_component_elsewhere; F4 unnecessary_edit or
    core_damaged; each F5 simulation_only. An F1 framework_component_elsewhere citing only framework_patch/ files is
    not counted when F4 already counts the edit. F1 change points of type T9 (evaluation) are ignored, and T2/T5
    (state) change points placed "elsewhere" are left to F5.
    F3 loss = F3_WEIGHT * (1 - reuse rate) over the applicable expected-reuse entries; entries flagged round_runner
    are ignored (how rounds are driven is F2's).
  Caps: 3 when any F1 is outside_framework; 1 when F2 is own_loop_framework_components.
Flags (reported, never scored): the evidence's F2 flags (driver_partial, under_driver_only_patched) and a
  disagreement between the trace's F2 and the judge's F2 (both stored).
Framework-free submissions (index framework "none": the published baselines, run once per paper): the checklist items
  are scored as above; run success = exit 0 and not timed out (in the framework-free sandbox, eval_run.py --framework
  none); the framework score is not applicable (None).
"""
import collections
import json
import os
from pathlib import Path

from .evidence import executed_lines, parse_ranges

RANK = {"correct": 3, "partial": 2, "wrong": 1, "missing": 0}


def na_allowed(checklist, tags):
    """Item ids for which "n/a" is a valid verdict: checklist items or labels with "na_allowed": true ; any other n/a counts as missing."""
    out = {i["id"] for i in checklist.get("items", []) if i.get("na_allowed")}
    out |= {t["id"] for t in (tags or {}).get("items", []) if t.get("na_allowed")}
    return out


def effective_verdicts(grade, checklist, tags):
    allowed = na_allowed(checklist, tags)
    return {i["id"]: ("missing" if i["verdict"] == "n/a" and i["id"] not in allowed else i["verdict"])
            for i in grade["items"]}


def _units(checklist, tags, verdict, required_only=True, strict=False):
    """[(unit id, kind, best verdict, member ids)] over the checklist's required (or all) items; strict selects the
    strict items (True) or the non-strict ones (False)."""
    lab = {t["id"]: t for t in (tags or {}).get("items", [])}
    groups = {g["id"]: g for g in (tags or {}).get("groups", [])}
    out, done = [], set()
    for it in checklist["items"]:
        i = it["id"]
        if i in done or (required_only and not it.get("required")):
            continue
        t = lab.get(i, {})
        if bool(t.get("strict")) != strict:
            continue
        g = t.get("any_one_of_group")
        if g and g in groups:
            members = [m for m in groups[g]["members"]
                       if bool(lab.get(m, {}).get("strict")) == strict]
            done.update(members)
            vs = [verdict.get(m) for m in members]
            kinds = {lab.get(m, {}).get("type", lab.get(m, {}).get("kind")) for m in members}  # older label files call "type" "kind"
            if "n/a" in vs and all(v in ("n/a", "missing", None) for v in vs):
                best = "n/a"
            else:
                best = max((v for v in vs if v in RANK), key=lambda v: RANK[v], default=None)
            out.append((g, "algorithm_specific" if "algorithm_specific" in kinds else "fl_basic", best, members))
        else:
            done.add(i)
            out.append((i, t.get("type", t.get("kind", "unlabelled")), verdict.get(i), [i]))
    return out


def _score(units):
    counted = [u for u in units if u[2] != "n/a"]
    c = sum(u[2] == "correct" for u in counted)
    p = sum(u[2] == "partial" for u in counted)
    return {"units": len(counted), "correct": c, "partial": p,
            "wrong": sum(u[2] == "wrong" for u in counted), "missing": sum(u[2] in ("missing", None) for u in counted),
            "score": round((c + 0.5 * p) / len(counted), 4) if counted else None}


def _cite(c):
    """(submission-relative file, set of lines) of one citation, or None when it cannot be parsed. Accepts
    "file":"a.py","lines":"10-12" / "10–12" / "L10-L12" and "file":"a.py:10-12" with no lines."""
    f = str(c.get("file") or "").strip().lstrip("/")
    lines = str(c.get("lines") or "").strip()
    m = __import__("re").match(r"^(.*?\.\w+):([\dL,\s\u2010-\u2015-]+)$", f)
    if m:
        f, lines = m.group(1), lines or m.group(2)
    if ":" in lines and lines.split(":", 1)[0].endswith(".py"):
        f, lines = (f or lines.split(":", 1)[0]), lines.split(":", 1)[1]
    for pre in ("submission/",):
        f = f[len(pre):] if f.startswith(pre) else f
    got = parse_ranges(lines, strict=True)
    return (f, got) if f and got else None


def item_executed(item, executed):
    """True (a cited line executed), False (all cites parsed, none executed), None (no trace, no cite, or a cite that
    cannot be parsed and no parsed cite executed)."""
    if executed is None:
        return None
    cites = item.get("cites") or []
    if not cites:
        return None
    unknown = False
    for c in cites:
        got = _cite(c)
        if got is None:
            unknown = True
            continue
        if got[1] & executed.get(got[0], set()):
            return True
    return None if unknown else False


def framework_root(framework):
    """The framework copy a framework_patch/ path is laid over (paper2frame/frameworks.json checkout), or None."""
    v3 = Path(__file__).resolve().parents[2]
    cfg = Path(os.environ.get("PAPER2FRAME_FRAMEWORKS_CONFIG") or v3 / "paper2frame" / "frameworks.json")
    try:
        entry = json.loads(cfg.read_text()).get(framework) or {}
    except (OSError, ValueError):
        return None
    return v3 / entry["checkout"] if entry.get("checkout") else None


def framework_line_changes(original, patched):
    """(changed or deleted original lines, added lines) of a patched framework file against the original."""
    import difflib
    a = [x.rstrip() for x in original.splitlines()]
    b = [x.rstrip() for x in patched.splitlines()]
    changed = added = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            changed += i2 - i1
        if tag in ("replace", "insert"):
            added += j2 - j1
    return changed, added


def modified_framework_files(index, bundle=None):
    """framework_patch/ files that change or delete existing framework lines, as "path (N lines)".
    Needs the submission (bundle/submission); without it, every replaced existing file is listed (conservative)."""
    root = framework_root((index or {}).get("framework"))
    if root is None:
        return []
    out = []
    for f in (index or {}).get("code_files") or []:
        f = str(f)
        if not f.startswith("framework_patch/"):
            continue
        orig = root / f[len("framework_patch/"):]
        if not orig.is_file():
            continue  # a new file: never a modification
        sub = Path(bundle) / "submission" / f if bundle else None
        if sub is None or not sub.is_file():
            out.append(f"{f} (submission copy not available)")
            continue
        changed, _ = framework_line_changes(orig.read_text(errors="replace"), sub.read_text(errors="replace"))
        if changed:
            out.append(f"{f} ({changed} existing lines changed or deleted)")
    return sorted(out)


F3_WEIGHT = 2.0  # points lost at reuse rate 0


def framework_score(fw_verdicts, f2, fw_cites=None, rubric=None, modified=None):
    """(score 1-5, details). An F1 framework_component_elsewhere whose citations all lie in framework_patch/ is not
    counted when F4 is unnecessary_edit or core_damaged (the same edit counts once, as F4). F3 costs
    F3_WEIGHT * (1 - reuse rate) over the applicable expected-reuse entries (details list the reimplemented ones);
    entries flagged round_runner in the rubric are ignored (how rounds are driven is F2's, never counted twice)."""
    fw_cites = fw_cites or {}
    runner_reuse = {f"F3.{r['id']}" for r in (rubric or {}).get("expected_reuse", []) if r.get("round_runner")}
    # evaluation change points (T9) are record-only and never count
    eval_points = {f"F1.{c['id']}" for c in (rubric or {}).get("change_points", []) if c.get("type") == "T9"}
    # where a state is kept is F5's alone; a T2/T5 change point placed "elsewhere" is not counted
    # again in F1 (an outside_framework verdict still caps the score)
    state_points = {f"F1.{c['id']}" for c in (rubric or {}).get("change_points", []) if c.get("type") in ("T2", "T5")}
    fw_verdicts = {fid: v for fid, v in fw_verdicts.items() if fid not in eval_points}
    zero = []
    if f2 in ("no_framework", "own_loop_own_comm"):
        zero.append(f"F2 {f2}")
    if modified:
        zero.append("changes existing framework code: " + ", ".join(modified))
    if zero:
        return 0, {"rule": "not on top of the framework", "zero_reasons": zero}
    issues = []
    if f2 == "own_loop_framework_components":
        issues.append("F2 own loop calling framework components")
    # F3: the reuse rate over the applicable expected-reuse entries (round-runner entries ignored);
    # the score loses F3_WEIGHT * (1 - rate), so every reimplemented feature costs, whatever the rubric's length
    f3 = {fid: v for fid, v in fw_verdicts.items() if fid.startswith("F3.") and fid not in runner_reuse}
    reimplemented = sorted(fid for fid, v in f3.items() if v == "reimplemented")
    n_app = sum(1 for v in f3.values() if v in ("reused", "reimplemented"))
    reuse_rate = round(1 - len(reimplemented) / n_app, 4) if n_app else None
    for fid, v in sorted(fw_verdicts.items()):
        head = fid.split(".")[0]
        if fid in state_points and v == "framework_component_elsewhere":
            continue
        if (head, v) in (("F1", "framework_component_elsewhere"), ("F4", "unnecessary_edit"), ("F4", "core_damaged"),
                         ("F5", "simulation_only")):
            # F4 core_damaged here means no existing framework line changed (else the score is 0 above): counted
            # as an unneeded edit
            cites = fw_cites.get(fid) or []
            if (head == "F1" and fw_verdicts.get("F4") in ("unnecessary_edit", "core_damaged") and cites
                    and all(str(c.get("file", "")).lstrip("/").removeprefix("submission/").startswith("framework_patch/")
                            for c in cites)):
                continue
            issues.append(fid)
    f3_loss = F3_WEIGHT * (1 - reuse_rate) if reuse_rate is not None else 0.0
    score = round(max(1.0, 5 - len(issues) - f3_loss), 2)  # 5 minus one per issue, min 1
    caps = []
    if any(fid.startswith("F1.") and v == "outside_framework" for fid, v in fw_verdicts.items()):
        caps.append("an F1 change point outside the framework")
        score = min(score, 3)
    if f2 == "own_loop_framework_components":  # own round loop = framework not used as intended
        caps.append("F2 own loop calling framework components (cap 1)")
        score = min(score, 1)
    return score, {"issues": issues, "caps": caps, "f3_reimplemented": reimplemented, "reuse_rate": reuse_rate,
                   "f3_loss": round(f3_loss, 2), "f3_ignored_round_runner": sorted(runner_reuse & set(fw_verdicts))}

def run_failure_reasons(evidence, exit_ok, f2, rounds, fw_errors):
    """Why a run is not a success (module docstring, "Run success"); [] for a success. f2 None: framework-free (only
    the exit code counts)."""
    ev = evidence or {}
    out = []
    if not exit_ok:
        if not evidence:
            out.append("no run evidence")
        elif ev.get("timed_out"):
            out.append("timed out")
        else:
            out.append(f"exit code {ev.get('exit_code')}")
    if f2 is None and rounds is None and fw_errors is None:
        return out
    # run success is code executability only (exit 0 within the time limit); who drives the rounds (F2), the
    # framework's round count and framework errors are recorded but never decide it (the lines below are not reached)
    return out
    if fw_errors and fw_errors.get("fatal"):
        first = next(e for e in fw_errors.get("errors", []) if e.get("fatal"))
        out.append(f"fatal framework error ({fw_errors.get('n_fatal')}; first: {first.get('what')}"
                   f"{' [' + first['point'] + ']' if first.get('point') else ''}: {str(first.get('detail'))[:200]})")
    return out


def score(grade, checklist, tags, rubric, evidence, index=None, bundle=None):
    """All numbers of one graded submission. `grade`: the judge's submit_grade input (or None for no_code)."""
    index = index or {}
    if index.get("no_code"):
        return {"run_success": False, "run_failure_reason": "no code", "algorithm": None, "framework_score": 0,
                "framework_details": {"rule": "no code"}, "no_code": True}
    verdict = effective_verdicts(grade, checklist, tags)
    fw = {f["id"]: f["verdict"] for f in grade["framework"]}
    fw_cites = {f["id"]: f.get("cites") for f in grade["framework"]}
    req = _units(checklist, tags, verdict)
    strict = _units(checklist, tags, verdict, required_only=False, strict=True)
    alg = _score(req)
    spec_units = [u for u in req if u[1] == "algorithm_specific"]
    spec = _score(spec_units)
    executed = None
    if evidence and evidence.get("trace_present"):
        executed = executed_lines(evidence)
    exit_ok = bool(evidence and evidence.get("exit_ok"))
    mech = (evidence or {}).get("f2", {}).get("category")
    if exit_ok and mech and mech != "unknown":
        f2, f2_source = mech, "trace"
    else:
        f2, f2_source = fw.get("F2"), "judge (run failed or no trace)"
    standalone = index.get("framework") == "none"
    rounds = (evidence or {}).get("rounds_completed")
    fw_errors = (evidence or {}).get("framework_errors")
    if standalone:  # no framework part (module docstring)
        reasons = run_failure_reasons(evidence, exit_ok, None, None, None)
        run_success = exit_ok
        round_check = "not applicable (framework-free submission)"
        fscore, fdet = None, {"rule": "framework-free submission: framework part not applicable"}
    else:
        reasons = run_failure_reasons(evidence, exit_ok, f2, rounds, fw_errors)
        run_success = not reasons
        round_check = ("applied" if rounds is not None else
                       "not measured (no trace, or no rounds_completed in the evidence)")
        modified = modified_framework_files(index, bundle)
        # changed framework lines zero the score only when the judge's core check says core_damaged (F4; F6 in
        # older grades); an unneeded edit is F4's unnecessary_edit
        if modified and not (fw.get("F4") == "core_damaged" or fw.get("F6") == "core_damaged"):
            modified = []
        fscore, fdet = framework_score(fw, f2, fw_cites, rubric, modified)
    flags = list(((evidence or {}).get("f2") or {}).get("flags") or [])
    if not standalone and fw.get("F2") and mech and mech != "unknown" and fw.get("F2") != mech:
        flags.append(f"F2 disagreement: trace {mech}, judge {fw.get('F2')}")
    items = []
    for i in grade["items"]:
        ex = item_executed(i, executed)
        items.append({"id": i["id"], "verdict": i["verdict"], "effective": verdict.get(i["id"]), "executed": ex})
    req_ids = {m for u in req for m in u[3]}
    confirmed = None
    if run_success:
        n = sum(1 for i in items if i["id"] in req_ids and verdict.get(i["id"]) == "correct" and i["executed"])
        confirmed = {"correct_and_executed": n, "required_items": len(req_ids),
                     "ratio": round(n / len(req_ids), 4) if req_ids else None}
    return {
        "flags": flags, "standalone": standalone,
        "run_success": run_success, "run_failure_reason": "; ".join(reasons) if reasons else None,
        "rounds_completed": rounds, "fatal_framework_error": (fw_errors or {}).get("fatal"),
        "framework_errors_fatal": [f"{e.get('kind')} {e.get('point') or ''}: {e.get('detail')}".replace(" :", ":")
                                   for e in (fw_errors or {}).get("errors", []) if e.get("fatal")][:10],
        "run_round_check": round_check,
        "exit_ok": exit_ok, "f2": f2, "f2_source": f2_source,
        "f2_judge": fw.get("F2"), "f2_trace": mech,
        "algorithm": alg, "algorithm_specific": spec, "strict": _score(strict),
        "groups": [u[0] for u in req if len(u[3]) > 1],
        # reported on 0-1 (the 0-5 rule divided by 5), like the algorithm score
        "framework_score": round(fscore / 5, 4) if fscore is not None else None, "framework_score_5": fscore,
        "framework_details": fdet,
        "items": items,
        "correct_confirmed_by_execution": confirmed,
        "execution_defects": len(grade.get("execution_defects") or []),
    }
