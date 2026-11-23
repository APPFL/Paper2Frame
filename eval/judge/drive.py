"""Evaluation driver for one campaign (dry-run grading by default).

  python eval/judge/drive.py --runs-root <campaign>/runs --tag <model tag> --systems paper2frame direct ... \
      --eval-root <dir> --bundles <dir> --grades <dir> [--papers ...] [--skip-prepare] [--rerun] \
      [--live --relay-url U --relay-secret S] [--rubrics DIR --tags DIR --checklists DIR]

Steps, the same for every submission:
  1. eval/prepare.py (anonymised copies, mapping.json kept away from graders) unless --skip-prepare;
  2. eval/eval_run.py --trace on each live entry (run.py rule of eval_run.default_script; 1800 s; CPU sandbox), unless
     it already has a traced record (--rerun forces a new run); entries run one after another (load is recorded);
     an entry without run.py is recorded as "no run.py" (run failed); a traced run that timed out is run once more
     (for every system), both records are kept and the second is used;
  3. stage.py: the blind bundle under <bundles>/<cell>/<id> (use a neutral directory without model tag or system
     name) + check_anonymity --bundle;
  4. judge_agent.py: dry run by default (writes the prompts it would send); --live grades through the judge relay.
     Grading order: cells in sorted order, entries of a cell in a seeded shuffled order and back to back (the cell's
     prompt prefix stays in the API cache).
     Resume: a final grade is skipped, except one whose attempts all failed on API errors (api_failed: graded again);
     --api-outage-stop (3) such grades in a row stop the drive (exit 4); a grade made by another judge model/effort
     than the active profile (client.py, config/judge.json) is never resumed over (error row: use another --grades).
     --budget-usd with --usage-log stops grading once the relay log reaches the budget (exit 3).
Cells: paper2frame, direct and port_<baseline> per (paper, framework) (<system>/<paper>_<fw>); the published baselines
once per paper, framework-free (<system>/<paper>: cell <paper>, framework "none": traced run with eval_run.py
--framework none, graded on the checklist only, scoring.py).
Framework-free cells are not graded by default (only the final output of baseline + porting, the code on a framework,
is graded): prepare.py does not copy them and entries of framework "none" already in a mapping are left out.
--grade-standalone (or GRADE_STANDALONE=1) includes them; they are not part of the main evaluation.
Writes <grades>/<tag>/drive_summary.json (with the system per entry, from mapping.json; not for graders).
"""
import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
V3 = EVAL.parent
sys.path.insert(0, str(EVAL))
from judge import client as C  # noqa: E402
from judge import judge_agent as J  # noqa: E402
from judge import materials as M  # noqa: E402
from judge import stage as ST  # noqa: E402

PY = sys.executable
ORDER_SEED = 20261014
FINAL = ("complete", "no_code", "incomplete_after_retries")  # grade states a resumed drive does not redo ...
API_OUTAGE_STOP = 3  # ... except an API-failed grade (api_failed); this many API-failed grades in a row stop the drive


def scores_of(rec):
    """The three reported numbers of a grade."""
    s = (rec or {}).get("score") or {}
    return {"run_success": s.get("run_success"), "algorithm": (s.get("algorithm") or {}).get("score"),
            "framework": s.get("framework_score")}


def api_failed(rec):
    """True when a grade never reached the model: incomplete_after_retries and EVERY attempt ended on an API error
    (credit exhausted (400), rate limit (429), 5xx, connection; core/agent.py stop_reason "api_error: ...", after its
    own retries). Such a grade says nothing about the submission: a resumed drive grades it again.
    A relay per-run cost cap ("cost_cap"), a turn cap or a bad submission is a real outcome and stays final."""
    att = rec.get("attempts") or []
    return (rec.get("status") == "incomplete_after_retries" and bool(att)
            and all(str(a.get("stop_reason") or "").startswith("api_error") for a in att))


def is_final(rec):
    return rec.get("status") in FINAL and not api_failed(rec)


def other_judge(rec):
    """A description of the judge that made an existing grade when it is not the active profile's model/effort, else
    None (a resumed drive never mixes two judges' grades in one grades root)."""
    if rec.get("status") == "no_code":
        return None
    if (rec.get("model"), rec.get("effort")) != (C.JUDGE_MODEL, C.JUDGE_EFFORT):
        return f"{rec.get('model')}/{rec.get('effort')}"
    return None


def traced(entry):
    return ST.latest_run(entry) is not None


def traced_records(entry):
    """[(run dir, record)] of the entry's traced runs, oldest first."""
    out = []
    for d in sorted((Path(entry) / "records").glob("run_[0-9]*"), key=lambda d: int(d.name[4:])):
        if (d / "evidence.json").is_file():
            out.append((d, json.loads((d / "record.json").read_text())))
    return out


def run_traced(entry, fw):
    p = subprocess.run([PY, str(EVAL / "eval_run.py"), "--entry", str(entry), "--framework", fw, "--trace"],
                       capture_output=True, text=True)
    return p, [l for l in p.stdout.splitlines() if l.startswith(("run ", "TRACE"))][-2:]


def grade_all(summary, a, grade=None):
    """Grade the staged rows of `summary` in place (cells sorted, a seeded shuffle inside each cell, back to back);
    returns why grading stopped (budget, API outage) or None. `grade` defaults to judge_agent.grade_bundle (a fake can be
    passed)."""
    grade = grade or J.grade_bundle
    rng = random.Random(ORDER_SEED)
    by_cell = {}
    for r in summary:
        by_cell.setdefault(r["cell"], []).append(r)
    stopped = None
    api_streak = 0
    for cell in sorted(by_cell):
        rows = by_cell[cell]
        rng.shuffle(rows)
        for r in rows:
            out = Path(a.grades) / a.tag / cell / r["id"]
            prev = out / "grade.json"
            if prev.is_file() and not a.regrade:
                old = json.loads(prev.read_text())
                other = other_judge(old) if a.live else None
                if other:  # never resume over (or mix with) another judge's grades: use another --grades root
                    r["grade_status"] = (f"error: graded by another judge ({other}; active profile "
                                         f"{C.JUDGE_PROFILE}: {C.JUDGE_MODEL}/{C.JUDGE_EFFORT}); use another --grades root")
                    continue
                if is_final(old):  # resumable: a final grade is never redone (nor paid for) again
                    r.update(grade_status=old["status"], scores=scores_of(old),
                             usd_est=old.get("usd_est_total"), skipped="already graded")
                    continue
                if api_failed(old):
                    r["regraded_after_api_failure"] = [str(x.get("stop_reason"))[:120] for x in old["attempts"]]
            if stopped:
                r["grade_status"] = f"not graded ({stopped})"
                continue
            if a.live and a.budget_usd and a.usage_log:
                spent = C.relay_spent(a.usage_log)
                if spent >= a.budget_usd:
                    stopped = f"budget: judge relay log ${spent:.2f} >= ${a.budget_usd:.2f}"
                    print(f"BUDGET STOP before {cell}/{r['id']}: {stopped}")
                    r["grade_status"] = f"not graded ({stopped})"
                    continue
            try:
                rec = grade(r["bundle"], out, a.relay_url, a.relay_secret, a.rubrics, a.tags,
                            checklist_root=a.checklists, dry_run=not a.live,
                            force=True)  # here: --regrade, or no final grade (a dry run, an interrupted attempt or
                                         # an API-failed grade is cleared; its relay usage stays in the relay log)
            except SystemExit as exc:  # e.g. missing grading material for this cell: listed, the others go on
                r["grade_status"] = f"error: {exc}"
                continue
            r["grade_status"] = rec["status"]
            r["scores"] = scores_of(rec)
            r["usd_est"] = rec.get("usd_est_total")
            # outage guard: consecutive grades that never reached the model (credit exhausted, rate
            # limit, 5xx, connection) mean the API is down for us; stop instead of burning through every submission
            # (each such grade is re-graded by the next run)
            api_streak = api_streak + 1 if api_failed(rec) else 0
            if api_streak >= a.api_outage_stop > 0:
                stopped = (f"API outage: {api_streak} grades in a row failed on API errors only (last: "
                           f"{str(rec['attempts'][-1].get('stop_reason'))[:160]})")
                print(f"API STOP after {cell}/{r['id']}: {stopped}")
    return stopped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--papers", nargs="+", default=None)
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--bundles", required=True)
    ap.add_argument("--grades", required=True)
    ap.add_argument("--skip-prepare", action="store_true")
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--relay-url", default="")
    ap.add_argument("--relay-secret", default="")
    ap.add_argument("--rubrics", default=None)
    ap.add_argument("--tags", default=None)
    ap.add_argument("--checklists", default=None, help="checklist directory (default eval/checklists)")
    ap.add_argument("--budget-usd", type=float, default=0.0, help="stop before the next submission once the judge "
                    "relay usage log (--usage-log) totals this much (0 = no guard)")
    ap.add_argument("--usage-log", default="")
    ap.add_argument("--regrade", action="store_true", help="grade again submissions that already have a final grade "
                    "(clears them); default: skip them (resumable)")
    ap.add_argument("--grade-standalone", action="store_true", default=os.environ.get("GRADE_STANDALONE") == "1",
                    help="also prepare, run and grade framework-free cells <system>/<paper> (off by "
                         "default, not part of the main evaluation; GRADE_STANDALONE=1 turns it on)")
    ap.add_argument("--api-outage-stop", type=int, default=API_OUTAGE_STOP, help="stop the drive after this many "
                    "consecutive grades that failed on API errors only (0 = never); they are re-graded on the next run")
    a = ap.parse_args()
    if a.live and not (a.relay_url and a.relay_secret):
        ap.error("--live needs --relay-url and --relay-secret")
    if not a.skip_prepare:
        cmd = [PY, str(EVAL / "prepare.py"), "--tag", a.tag, "--systems", *a.systems, "--runs-root", a.runs_root,
               "--eval-root", a.eval_root] + (["--papers", *a.papers] if a.papers else []) \
            + (["--include-standalone"] if a.grade_standalone else [])
        out = subprocess.run(cmd, capture_output=True, text=True).stdout.strip().splitlines()
        for line in [x for x in out[:-1] if x.startswith("SKIPPED: ")] + out[-1:]:  # skipped cells too
            print(line)
    root = Path(a.eval_root) / a.tag
    mapping = json.loads((root / "mapping.json").read_text())
    entries = sorted(((m["cell"], gid) for gid, m in mapping.items() if not m.get("superseded")
                      and (not a.papers or M.split_cell(m["cell"])[0] in a.papers)
                      and (a.grade_standalone or M.split_cell(m["cell"])[1] != M.STANDALONE)))
    summary = []
    for cell, gid in entries:
        entry = root / cell / gid
        fw = M.split_cell(cell)[1]  # "none": a framework-free cell, run by eval_run.py --framework none
        row = {"cell": cell, "id": gid, "system": mapping[gid]["system"]}
        if a.rerun or not traced(entry):
            p, tail = run_traced(entry, fw)
            row["eval_run_exit"] = p.returncode
            if "no run.py" in (p.stdout + p.stderr):
                row["run"] = "no run.py"
            row["eval_run"] = tail
        # timeout rule (the same for every system): a traced run that timed out is
        # run once more (load is recorded in both); both records are kept and the second one is used
        recs = traced_records(entry)
        timeouts = [d.name for d, r in recs if r.get("timed_out")]
        if recs and recs[-1][1].get("timed_out") and len(timeouts) == 1:
            p, tail = run_traced(entry, fw)
            row["timeout_rerun"] = {"first": timeouts[0], "second": tail}
        elif len(timeouts) >= 1 and len(recs) >= 2:
            row["timeout_rerun"] = {"first": timeouts[0], "used": recs[-1][0].name}
        # bundles live under a neutral directory (no model tag, no system name): <bundles>/<cell>/<id>
        dest, index = ST.stage(entry, Path(a.bundles))
        code, text = ST.check_bundle(dest)
        row.update(bundle=str(dest), anonymity="clean" if code == 0 else text.strip().splitlines()[:3],
                   exit_code=index.get("exit_code"), f2=(index.get("f2_mechanical") or {}).get("category"),
                   no_code=index["no_code"])
        summary.append(row)
    stopped = grade_all(summary, a)
    sp = Path(a.grades) / a.tag / "drive_summary.json"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(summary, indent=1))
    for r in summary:
        print(f"{r['cell']:18s} {r['id']} {r['system']:14s} exit={r.get('exit_code')} f2={r.get('f2')} "
              f"anon={'clean' if r['anonymity'] == 'clean' else 'FLAGGED'} grade={r.get('grade_status')} "
              f"scores={r.get('scores')}")
    print(f"summary: {sp}")
    if stopped and stopped.startswith("API outage"):
        sys.exit(4)
    if stopped:
        sys.exit(3)


if __name__ == "__main__":
    main()
