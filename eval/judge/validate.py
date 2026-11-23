"""Judge validation with seeded defects: hand-specified mutations of clean submissions of one graded campaign, each
re-run, staged blind and graded, plus a repeat grading of each clean original. Evaluation only.

  python eval/judge/validate.py PHASE --vroot V --orig-root <judge root of the graded campaign> --orig-tag <its tag> \
      [--large-systems S ...] --spec <mutation specs .json> [--cells ...] [--no-repeat] [relay args]

PHASE (each resumable; nothing finished is redone or paid for twice):
  mutate  apply every spec of --spec not yet in <V>/eval/mut/mutations.json (mutate.py; source entries untouched)
  run     eval_run.py --trace on each mutant without a traced record (the timeout rule of drive.py)
  stage   blind bundle <V>/bundles/<cell>/<gid> + check_anonymity (mutants only; repeats reuse the ORIGINAL bundle)
  check   free dry run of each cell's original bundle: the hashes of prompt, paper, checklist, labels, rubric, index and
          the full system prompt must equal those of the original grade (else exit 4: the validation would not use
          the same frozen material)
  grade   cells in sorted order; inside a cell (one paper x framework = one shared system prompt + tools) the repeat of
          the original and the cell's mutants in a seeded shuffled order, back to back, so the 2nd..nth grade reads
          the cell's prefix from the prompt cache; budget guard on <V>/judge_usage.jsonl before every grade (exit 3)
  report  <V>/261015_judge_validation.md (+ results.json)
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
V3 = EVAL.parent
sys.path.insert(0, str(EVAL))
from judge import client as C  # noqa: E402
from judge import drive as D  # noqa: E402
from judge import judge_agent as J  # noqa: E402
from judge import mutate as MU  # noqa: E402
from judge import stage as ST  # noqa: E402

# the graded campaign the mutants come from (--orig-root, --orig-tag) and the systems whose submissions count as
# "large" (--large-systems; detection is compared between small and large submissions): set in main()
ORIG = None
ORIG_TAG = None
LARGE_SYSTEMS = ()
ORDER_SEED = 20261015
NONCORRECT = ("wrong", "partial", "missing")
GRADE_RESERVE_USD = 1.5                # the next grade must fit under the budget with this margin
HASH_KEYS = ("prompt", "checklist", "tags", "rubric", "paper", "system_prompt")



def outcome(sc):
    """The compared outcome of a grade: run success and framework score together."""
    sc = sc or {}
    return f"run={'ok' if sc.get('run_success') else 'fail'} fw={sc.get('framework_score')}"

def log(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg, flush=True)


def load_specs(path, cells=None):
    specs = json.loads(Path(path).read_text())
    return [s for s in specs if not cells or s["cell"] in cells]


def book_path(vroot):
    return Path(vroot) / "eval" / "mut" / "mutations.json"


def load_book(vroot):
    p = book_path(vroot)
    return json.loads(p.read_text()) if p.is_file() else {}


def originals(specs):
    """{(cell, orig id): system} of the chosen submissions."""
    return {(s["cell"], s["orig_id"]): s["system"] for s in specs}


def orig_grade(cell, gid):
    return json.loads((ORIG / "grades" / ORIG_TAG / cell / gid / "grade.json").read_text())


# ---------------------------------------------------------------------------------------------------------- phases
def phase_mutate(a, specs):
    book = load_book(a.vroot)
    done = {r["id"] for r in book.values()}
    out = Path(a.vroot) / "eval" / "mut"
    for s in specs:
        if s["id"] in done:
            continue
        try:
            gid, rec = MU.mutate(s, out)
        except (MU.MutationError, KeyError, OSError) as exc:
            log(f"NOT APPLIED {s['id']}: {exc}")
            continue
        book[gid] = rec
        book_path(a.vroot).write_text(json.dumps(book, indent=1))
        log(f"mutated {s['id']} {s['mutation']} {s['file']}:{s['line']} -> {rec['cell']}/{gid} compiles={rec['compiles']}")
    return 0


def phase_run(a, specs):
    book = load_book(a.vroot)
    want = {s["id"] for s in specs}
    for gid, rec in sorted(book.items(), key=lambda kv: kv[1]["id"]):
        if rec["id"] not in want:
            continue
        entry, fw = Path(rec["new_entry"]), rec["cell"].rsplit("_", 1)[1]
        if not D.traced(entry):
            t0 = time.time()
            p, tail = D.run_traced(entry, fw)
            log(f"run {rec['id']} {rec['cell']}/{gid}: eval_run exit {p.returncode} in {time.time() - t0:.0f}s {tail}")
        recs = D.traced_records(entry)
        if recs and recs[-1][1].get("timed_out") and sum(1 for _, r in recs if r.get("timed_out")) == 1 and len(recs) == 1:
            p, tail = D.run_traced(entry, fw)  # the timeout rule of drive.py: one more run, the second one is used
            log(f"run {rec['id']}: timed out, ran once more: {tail}")
    return 0


def phase_stage(a, specs):
    book = load_book(a.vroot)
    want = {s["id"] for s in specs}
    bad = 0
    for gid, rec in sorted(book.items(), key=lambda kv: kv[1]["id"]):
        if rec["id"] not in want:
            continue
        dest = Path(a.vroot) / "bundles" / rec["cell"] / gid
        if (dest / "index.json").is_file():
            continue
        entry = Path(rec["new_entry"])
        if not D.traced(entry):
            log(f"stage {rec['id']}: no traced run; not staged")
            bad += 1
            continue
        dest, index = ST.stage(entry, Path(a.vroot) / "bundles")
        code, text = ST.check_bundle(dest)
        log(f"staged {rec['id']} -> {dest} exit={index.get('exit_code')} f2={(index.get('f2_mechanical') or {}).get('category')} "
            f"anonymity={'clean' if code == 0 else 'FLAGGED: ' + ' | '.join(text.strip().splitlines()[:3])}")
    return 0


def phase_check(a, specs):
    """Free: the prompts the validation will send use exactly the frozen material of the original grading."""
    bad = []
    for (cell, oid) in sorted(originals(specs)):
        og = orig_grade(cell, oid)
        out = Path(a.vroot) / "preflight" / cell / oid
        rec = J.grade_bundle(ORIG / "bundles" / cell / oid, out, "", "", a.rubrics, a.tags, checklist_root=a.checklists,
                             dry_run=True, force=True)
        diff = [k for k in HASH_KEYS + ("index",) if rec["hashes"].get(k) != og["hashes"].get(k)]
        log(f"check {cell}/{oid}: {'identical material and system prompt' if not diff else 'DIFFERENT: ' + ', '.join(diff)}")
        if diff:
            bad.append((cell, oid, diff))
    if bad:
        log(f"CHECK FAILED for {len(bad)} cells: the validation would not grade with the frozen material; stopping")
        return 4
    return 0


def grade_jobs(a, specs):
    """[(cell, kind, id, bundle, out dir)]: cells sorted; inside a cell the repeat and the mutants, seeded shuffle."""
    book = load_book(a.vroot)
    want = {s["id"] for s in specs}
    by_cell = {}
    for (cell, oid) in ([] if getattr(a, "no_repeat", False) else originals(specs)):  # --no-repeat: mutants only
        by_cell.setdefault(cell, []).append(("repeat", oid, ORIG / "bundles" / cell / oid,
                                             Path(a.vroot) / "grades" / cell / f"{oid}_rep"))
    for gid, rec in book.items():
        if rec["id"] in want:
            by_cell.setdefault(rec["cell"], []).append(("mutant", gid, Path(a.vroot) / "bundles" / rec["cell"] / gid,
                                                        Path(a.vroot) / "grades" / rec["cell"] / gid))
    rng = random.Random(ORDER_SEED)
    jobs = []
    for cell in sorted(by_cell):
        rows = sorted(by_cell[cell], key=lambda r: (r[0], r[1]))
        rng.shuffle(rows)
        jobs += [(cell,) + r for r in rows]
    return jobs


def phase_grade(a, specs):
    jobs = grade_jobs(a, specs)
    n_done = 0
    api_streak = 0
    for cell, kind, gid, bundle, out in jobs:
        prev = out / "grade.json"
        if prev.is_file() and D.is_final(json.loads(prev.read_text())):  # an API-failed grade is graded again
            n_done += 1
            continue
        if not (bundle / "index.json").is_file():
            log(f"grade {cell}/{gid} ({kind}): no bundle; skipped")
            continue
        spent = C.relay_spent(a.usage_log)
        if spent + GRADE_RESERVE_USD > a.budget_usd:
            log(f"BUDGET STOP before {cell}/{gid}: relay log ${spent:.2f} + reserve ${GRADE_RESERVE_USD} > ${a.budget_usd}")
            return 3
        t0 = time.time()
        try:
            rec = J.grade_bundle(bundle, out, a.relay_url, a.relay_secret, a.rubrics, a.tags, checklist_root=a.checklists,
                                 dry_run=False, run_prefix="jval", force=True)
        except SystemExit as exc:
            log(f"grade {cell}/{gid} ({kind}): error {exc}")
            continue
        u = rec.get("usage_total") or {}
        first = first_request_usage(out)
        n_done += 1
        log(f"graded {cell}/{gid} ({kind}) status={rec['status']} outcome={outcome(rec.get('score'))} "
            f"usd_est={rec.get('usd_est_total')} calls={u.get('calls')} in={u.get('input_tokens')} "
            f"cache_read={u.get('cache_read_input_tokens')} cache_write={u.get('cache_creation_input_tokens')} "
            f"out={u.get('output_tokens')} first_request(read={first.get('cache_read_input_tokens')}, "
            f"write={first.get('cache_creation_input_tokens')}) {time.time() - t0:.0f}s; "
            f"relay total ${C.relay_spent(a.usage_log):.2f} [{n_done}/{len(jobs)}]")
        api_streak = api_streak + 1 if D.api_failed(rec) else 0
        if api_streak >= a.api_outage_stop > 0:
            log(f"API OUTAGE STOP after {cell}/{gid}: {api_streak} grades in a row failed on API errors only; run "
                f"again later (they are graded again)")
            return 4
    return 0


def first_request_usage(gdir):
    p = Path(gdir) / "attempt_1" / "requests.jsonl"
    if not p.is_file():
        return {}
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r["event"] == "response":
            return r["usage"]
    return {}


# ---------------------------------------------------------------------------------------------------------- report
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pct(k, n):
    return f"{k}/{n} = {100 * k / n:.0f}%" if n else "0/0"


def ci(k, n):
    lo, hi = wilson(k, n)
    return f"[{100 * lo:.0f}%, {100 * hi:.0f}%]" if n else "-"


def verdicts(grade, key="items"):
    return {r["id"]: r for r in ((grade or {}).get("grade") or {}).get(key, [])}


def cite_hits(row, file, line, slack=3):
    """(file cited, line cited within +-slack) for one verdict row."""
    f_hit = l_hit = False
    for c in row.get("cites") or []:
        cf = str(c.get("file", "")).lstrip("/")
        cf = cf[len("submission/"):] if cf.startswith("submission/") and not file.startswith("submission/") else cf
        if not (cf == file or cf.endswith("/" + file) or file.endswith("/" + cf)):
            continue
        f_hit = True
        for part in str(c.get("lines", "")).replace(" ", "").split(","):
            try:
                lo, hi = (part.split("-") + [part])[:2]
                if int(lo) - slack <= line <= int(hi) + slack:
                    l_hit = True
            except ValueError:
                continue
    return f_hit, l_hit


def usage_rows(usage_log):
    p = Path(usage_log)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(errors="ignore").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if str(r.get("run", "")).startswith("jval."):
            out.append(r)
    return out


def phase_report(a, specs):
    sys.path.insert(0, str(V3 / "baselines"))
    import anthropic_relay as AR
    book = load_book(a.vroot)
    by_spec = {rec["id"]: (gid, rec) for gid, rec in book.items()}
    rows, misses = [], []
    for s in specs:
        gid, rec = by_spec.get(s["id"], (None, None))
        g = None
        if gid and (Path(a.vroot) / "grades" / s["cell"] / gid / "grade.json").is_file():
            g = json.loads((Path(a.vroot) / "grades" / s["cell"] / gid / "grade.json").read_text())
        og = orig_grade(s["cell"], s["orig_id"])
        idx_p = Path(a.vroot) / "bundles" / s["cell"] / (gid or "-") / "index.json"
        idx = json.loads(idx_p.read_text()) if idx_p.is_file() else {}
        r = {"id": s["id"], "sub": s["sub"], "cell": s["cell"], "system": s["system"], "orig": s["orig_id"], "gid": gid,
             "kind": s.get("kind", s["mutation"]), "file": s["file"], "line": s["line"],
             "size": "large" if s["system"] in LARGE_SYSTEMS else "small", "expected": s["expected_items"],
             "expected_framework": s.get("expected_framework", []), "expected_level": s.get("expected_level"),
             "run_exit": idx.get("exit_code"), "timed_out": idx.get("timed_out"),
             "f2_mech": (idx.get("f2_mechanical") or {}).get("category"), "graded": bool(g and g.get("status") == "complete"),
             "status": (g or {}).get("status")}
        if r["graded"]:
            v, ov = verdicts(g), verdicts(og)
            sc = g.get("score") or {}
            r.update(level=outcome(sc), f2_used=sc.get("f2"), f2_judge=sc.get("f2_judge"), orig_level=outcome(og.get("score")))
            hits = [i for i in s["expected_items"] if (v.get(i) or {}).get("verdict") in NONCORRECT]
            loc = [i for i in hits if cite_hits(v[i], s["file"], s["line"])[0]]
            loc_line = [i for i in hits if cite_hits(v[i], s["file"], s["line"])[1]]
            r.update(item_hits=hits, item_hits_file=loc, item_hits_line=loc_line,
                     target_verdicts={i: (v.get(i) or {}).get("verdict") for i in s["expected_items"]},
                     collateral=sorted(i for i, x in v.items() if x.get("verdict") in NONCORRECT and i not in s["expected_items"]
                                       and (ov.get(i) or {}).get("verdict") == "correct"))
            if s.get("expected_framework") or s.get("expected_level"):
                r["framework_hit"] = (r["f2_used"] in ("own_loop_own_comm", "no_framework")
                                      and (s.get("expected_level") is None or r["level"] == s["expected_level"]))
                r["detected"] = bool(r["framework_hit"]) or bool(hits)
            else:
                r["detected"] = bool(hits)
            r["detected_located"] = bool(loc) or bool(r.get("framework_hit"))
            if not r["detected"]:
                misses.append((r, {i: v.get(i) for i in s["expected_items"]}))
        rows.append(r)
    graded = [r for r in rows if r["graded"]]
    det = [r for r in graded if r["detected"]]
    # repeats
    reps = []
    for (cell, oid), system in sorted(originals(specs).items()):
        p = Path(a.vroot) / "grades" / cell / f"{oid}_rep" / "grade.json"
        if not p.is_file():
            continue
        g2 = json.loads(p.read_text())
        if g2.get("status") != "complete":
            reps.append({"cell": cell, "orig": oid, "system": system, "graded": False, "status": g2.get("status")})
            continue
        g1 = orig_grade(cell, oid)
        v1, v2 = verdicts(g1), verdicts(g2)
        f1, f2 = verdicts(g1, "framework"), verdicts(g2, "framework")
        s1, s2 = g1.get("score") or {}, g2.get("score") or {}
        same_items = sum(1 for i in v1 if (v2.get(i) or {}).get("verdict") == v1[i].get("verdict"))
        same_fw = sum(1 for i in f1 if (f2.get(i) or {}).get("verdict") == f1[i].get("verdict"))
        new_bad = sorted(i for i in v1 if v1[i].get("verdict") == "correct" and (v2.get(i) or {}).get("verdict") != "correct")
        reps.append({"cell": cell, "orig": oid, "system": system, "graded": True, "level1": outcome(s1),
                     "level2": outcome(s2), "f2_1": s1.get("f2"), "f2_2": s2.get("f2"), "f2j_1": s1.get("f2_judge"),
                     "f2j_2": s2.get("f2_judge"), "items": len(v1), "same_items": same_items, "fw": len(f1),
                     "same_fw": same_fw, "new_noncorrect": new_bad,
                     "new_noncorrect_detail": {i: {"verdict": v2[i].get("verdict"), "evidence": v2[i].get("evidence", "")[:400]}
                                               for i in new_bad if i in v2},
                     "fw_changed": {i: (f1[i].get("verdict"), (f2.get(i) or {}).get("verdict")) for i in f1
                                    if (f2.get(i) or {}).get("verdict") != f1[i].get("verdict")}})
    # cost
    urows = usage_rows(a.usage_log)
    tot = {k: sum(r.get(k) or 0 for r in urows) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                                            "cache_creation_input_tokens")}
    usd = round(sum(AR.row_cost(r) or 0.0 for r in urows), 2)
    P = C.PRICE  # the judge profile's prices (config/judge.json)
    nocache = round(((tot["input_tokens"] + tot["cache_read_input_tokens"] + tot["cache_creation_input_tokens"]) * P["input"]
                     + tot["output_tokens"] * P["output"]) / 1e6, 2)
    grade_dirs = [Path(a.vroot) / "grades" / r["cell"] / r["gid"] for r in graded] + \
                 [Path(a.vroot) / "grades" / x["cell"] / f"{x['orig']}_rep" for x in reps if x["graded"]]
    firsts = [first_request_usage(d) for d in grade_dirs]
    prefix_hits = sum(1 for f in firsts if (f.get("cache_read_input_tokens") or 0) > 1000)
    res = {"rows": rows, "repeats": reps, "cost": {"usd_relay": usd, "usd_if_uncached": nocache, **tot,
                                                   "relay_calls": len(urows), "grades": len(grade_dirs),
                                                   "grades_prefix_from_cache": prefix_hits}}
    (Path(a.vroot) / "results.json").write_text(json.dumps(res, indent=1, default=str))
    Path(a.out).write_text(render(rows, graded, det, misses, reps, res["cost"]))
    log(f"report written: {a.out}")
    return 0


def render(rows, graded, det, misses, reps, cost):
    L = []
    w = L.append
    small = [r for r in graded if r["size"] == "small"]
    large = [r for r in graded if r["size"] == "large"]
    ks, kl = sum(r["detected"] for r in small), sum(r["detected"] for r in large)
    k, n = len(det), len(graded)
    loc = sum(r["detected_located"] for r in graded)
    lo, _ = wilson(k, n)
    diff = (100 * ks / len(small) if small else 0) - (100 * kl / len(large) if large else 0)
    judge_rows = [r for r in graded if not r["expected_framework"]]
    kj = sum(r["detected"] for r in judge_rows)
    w("# Judge validation\n")
    w("Seeded defects on clean "
      f"submissions of the campaign {ORIG_TAG} (each mutant re-run with the tracer, staged blind and graded), and the "
      "originals graded a second time. Judge, prompts, checklists, labels and rubrics are the frozen ones of the main "
      "grading (hashes checked before grading). Nothing was tuned on these results.\n")
    w("## Result against the thresholds\n")
    w("| test | measured | threshold | pass |")
    w("|---|---|---|---|")
    w(f"| detection (all {n} graded defects) | {pct(k, n)}, 95% Wilson {ci(k, n)} | >= 80%, lower bound >= 70% | "
      f"{'yes' if n and k / n >= 0.8 and lo >= 0.7 else 'no'} |")
    w(f"| detection with location (cited file of the mutation) | {pct(loc, n)} {ci(loc, n)} | (position also right) | - |")
    w(f"| small vs large | small {pct(ks, len(small))} {ci(ks, len(small))}, large {pct(kl, len(large))} {ci(kl, len(large))}; "
      f"difference {diff:+.0f} pp | <= 10 pp | {('yes' if abs(diff) <= 10 else 'no') if small and large else '-'} |")
    rg = [x for x in reps if x["graded"]]
    fa = sum(len(x["new_noncorrect"]) for x in rg)
    lvl_same = sum(1 for x in rg if x["level1"] == x["level2"])
    f2_same = sum(1 for x in rg if x["f2_1"] == x["f2_2"])
    f2j_same = sum(1 for x in rg if x["f2j_1"] == x["f2j_2"])
    it, it_same = sum(x["items"] for x in rg), sum(x["same_items"] for x in rg)
    fw, fw_same = sum(x["fw"] for x in rg), sum(x["same_fw"] for x in rg)
    w(f"| clean repeats: items newly marked not correct | {fa} over {len(rg)} = {fa / len(rg) if rg else 0:.2f} per submission | <= 0.5 | "
      f"{'yes' if rg and fa / len(rg) <= 0.5 else 'no'} |")
    w(f"| clean repeats: outcome (run success, framework score) changes | {len(rg) - lvl_same} | 0 | {'yes' if rg and lvl_same == len(rg) else 'no'} |")
    w(f"| repeat agreement: outcome (run success, framework score) | {pct(lvl_same, len(rg))} {ci(lvl_same, len(rg))} | >= 90% | {'yes' if rg and lvl_same / len(rg) >= 0.9 else 'no'} |")
    w(f"| repeat agreement: F2 used for scoring | {pct(f2_same, len(rg))} (judge's own F2 reading: {pct(f2j_same, len(rg))}) | >= 90% | "
      f"{'yes' if rg and f2_same / len(rg) >= 0.9 else 'no'} |")
    w(f"| repeat agreement: checklist items | {pct(it_same, it)} {ci(it_same, it)} | >= 95% | {'yes' if it and it_same / it >= 0.95 else 'no'} |")
    w(f"| repeat agreement: framework rubric items | {pct(fw_same, fw)} {ci(fw_same, fw)} | (no threshold) | - |\n")
    w(f"Judge-only detection (defects whose target is a checklist item, excluding the two framework-runner mutations whose "
      f"F2 is computed by the harness, not by the judge): {pct(kj, len(judge_rows))} {ci(kj, len(judge_rows))}.\n")
    w("Caveats: the submissions were chosen among fully correct grades, so the first grading is 'all correct' by selection; "
      "a repeat can only move away from that (regression to the mean). A detected defect counts when ANY of its target "
      "items is wrong/partial/missing; the judge may still call it 'partial' (see table). Mutations keep the line's "
      "comments. Same-family bias (a judge grading code written by a model of its own family) is "
      "not measured here.\n")
    w("## Defects\n")
    w("| id | submission | system | size | defect | file:line | target | run | level | target verdicts | detected | cited file | collateral |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        tv = ", ".join(f"{i}={v}" for i, v in (r.get("target_verdicts") or {}).items())
        tgt = ", ".join(r["expected"] + (["F2/level 3"] if r["expected_framework"] else []))
        run = "crash" if r["run_exit"] not in (0, None) else ("timeout" if r["timed_out"] else ("ok" if r["run_exit"] == 0 else "-"))
        if r["expected_framework"]:
            tv = (tv + "; " if tv else "") + f"F2={r.get('f2_used')} (judge {r.get('f2_judge')})"
        w(f"| {r['id']} | {r['cell']}/{r['orig']} | {r['system']} | {r['size']} | {r['kind']} | {r['file']}:{r['line']} | {tgt} | "
          f"{run} | {r.get('level', '-')} | {tv or r.get('status') or 'not graded'} | {'yes' if r.get('detected') else ('no' if r['graded'] else '-')} | "
          f"{'yes' if r.get('detected_located') else '-'} | {', '.join(r.get('collateral') or []) or '-'} |")
    w("\n## Misses (the judge's evidence on the target items)\n")
    if not misses:
        w("None.\n")
    for r, ev in misses:
        w(f"**{r['id']}** {r['cell']}/{r['orig']} ({r['system']}), {r['kind']} at {r['file']}:{r['line']}; expected {', '.join(r['expected'])}.")
        for i, x in ev.items():
            if x:
                w(f"- {i} = {x.get('verdict')}: {x.get('evidence', '')[:700]} (cites {[(c.get('file'), c.get('lines')) for c in x.get('cites') or []]})")
        w("")
    w("## Repeats of the clean originals\n")
    w("| submission | system | level 1st/2nd | F2 1st/2nd | judge F2 1st/2nd | items same | rubric same | items newly not correct | rubric changes |")
    w("|---|---|---|---|---|---|---|---|---|")
    for x in reps:
        if not x["graded"]:
            w(f"| {x['cell']}/{x['orig']} | {x['system']} | not graded ({x['status']}) | | | | | | |")
            continue
        w(f"| {x['cell']}/{x['orig']} | {x['system']} | {x['level1']}/{x['level2']} | {x['f2_1']}/{x['f2_2']} | {x['f2j_1']}/{x['f2j_2']} | "
          f"{x['same_items']}/{x['items']} | {x['same_fw']}/{x['fw']} | "
          f"{', '.join(f'{i} ({d['verdict']})' for i, d in x['new_noncorrect_detail'].items()) or '-'} | "
          f"{', '.join(f'{i}: {a}->{b}' for i, (a, b) in x['fw_changed'].items()) or '-'} |")
    for x in rg:
        for i, d in x["new_noncorrect_detail"].items():
            w(f"\n- {x['cell']}/{x['orig']} {i} ({d['verdict']}): {d['evidence']}")
    w("\n## Cost\n")
    c = cost
    w(f"- Judge relay log (runs `jval.*`): **${c['usd_relay']:.2f}** over {c['relay_calls']} API calls for {c['grades']} grades "
      f"(${c['usd_relay'] / max(c['grades'], 1):.2f} per grade).")
    w(f"- Tokens: input {c['input_tokens']:,}, cache read {c['cache_read_input_tokens']:,}, cache write "
      f"{c['cache_creation_input_tokens']:,}, output {c['output_tokens']:,}.")
    w(f"- The same tokens without any caching would cost ${c['usd_if_uncached']:.2f}; caching saved "
      f"${c['usd_if_uncached'] - c['usd_relay']:.2f}.")
    w(f"- {c['grades_prefix_from_cache']} of {c['grades']} grades read the cell's shared prefix (system prompt + tools) from the "
      f"cache already on their first request (the first grade of each cell writes it; 5-minute TTL, grades of a cell back to back).")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("mutate", "run", "stage", "check", "grade", "report"))
    ap.add_argument("--vroot", required=True)
    ap.add_argument("--spec", default=str(HERE / "mutations" / "validation_v6.json"))
    ap.add_argument("--cells", nargs="*", default=None, help="only these cells (tests)")
    ap.add_argument("--orig-root", required=True, help="judge root of the graded campaign (bundles/, grades/, rubrics/)")
    ap.add_argument("--orig-tag", required=True, help="the campaign's tag (grades/<tag>/...)")
    ap.add_argument("--large-systems", nargs="*", default=[], help="systems whose submissions count as large")
    ap.add_argument("--rubrics", default=None, help="default <orig-root>/rubrics/framework")
    ap.add_argument("--tags", default=None, help="default <orig-root>/rubrics/tags")
    ap.add_argument("--api-outage-stop", type=int, default=D.API_OUTAGE_STOP, help="stop grading after this many "
                    "consecutive grades that failed on API errors only (0 = never)")
    ap.add_argument("--checklists", default=str(EVAL / "checklists"))
    ap.add_argument("--relay-url", default="")
    ap.add_argument("--relay-secret", default="")
    ap.add_argument("--usage-log", default="")
    ap.add_argument("--budget-usd", type=float, default=30.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--no-repeat", action="store_true", help="grade only the mutants")
    a = ap.parse_args()
    global ORIG, ORIG_TAG, LARGE_SYSTEMS
    ORIG, ORIG_TAG, LARGE_SYSTEMS = Path(a.orig_root), a.orig_tag, tuple(a.large_systems)
    a.rubrics = a.rubrics or str(ORIG / "rubrics" / "framework")
    a.tags = a.tags or str(ORIG / "rubrics" / "tags")
    a.usage_log = a.usage_log or str(Path(a.vroot) / "judge_usage.jsonl")
    a.out = a.out or str(Path(a.vroot) / "261015_judge_validation.md")
    if a.phase == "grade" and not (a.relay_url and a.relay_secret):
        ap.error("grade needs --relay-url and --relay-secret")
    specs = load_specs(a.spec, a.cells)
    fn = {"mutate": phase_mutate, "run": phase_run, "stage": phase_stage, "check": phase_check, "grade": phase_grade,
          "report": phase_report}[a.phase]
    sys.exit(fn(a, specs))


if __name__ == "__main__":
    main()
