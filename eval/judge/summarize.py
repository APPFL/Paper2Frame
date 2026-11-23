"""SUMMARY.md of a judged campaign.

  python eval/judge/summarize.py --eval-root <judge root>/eval --grades <judge root>/grades --tag <tag> \
      --judge-usage <judge root>/judge_usage.jsonl --gen-usage <campaign>/runs/<tag>/proxy_usage.jsonl --out SUMMARY.md \
      [--papers ...] [--skipped FILE] [--map-attempts FILE] [--grade-standalone]

Per system x framework (framework-bound systems: paper2frame, direct, port_<baseline>) and a "baseline + porting" view
per baseline and framework (the port's grade and the generation cost of both stages: baseline run + porting run):
graded count, run success rate, mean algorithm score, mean algorithm-specific score, mean framework score (0-1, the 0-5
rule divided by 5; 0 = not on top of the framework) and how many scored 0; the F2 distribution (as scored: the trace's
category for runs that exited 0, else the judge's); total judge cost (judge relay usage log); generation cost per
system (the campaign's relay usage log, by run id <tag>__<system>__<cell>__...; framework maps listed apart); failed /
incomplete / ungraded submissions. The system names come from mapping.json (this file is never for graders).
Framework-free baseline outputs (framework "none") are not graded in the main evaluation and are left out here;
--grade-standalone (or GRADE_STANDALONE=1) adds a "per system (framework-free)" table and a stage-1 algorithm column to
"baseline + porting" (not part of the main evaluation).
Framework maps are reported apart as one-time setup per model x framework (USD and attempt count: map_attempts.jsonl
rows with result != budget, --map-attempts or beside --skipped; else distinct map run ids in --gen-usage), never added
to a system's generation cost; paper2frame cells skipped as map_failed are listed as "framework map never built after N
attempts" and stay out of the means.
"""
import argparse
import collections
import json
import os
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from judge import client as C  # noqa: E402
from judge import materials as M  # noqa: E402


def mean(xs):
    xs = [x for x in xs if x is not None]
    return f"{statistics.mean(xs):.3f}" if xs else "-"


def gen_costs(path):
    """{system: {"usd", "calls", "by_framework": {fw: usd}}} from a generation relay log."""
    out = collections.defaultdict(lambda: {"usd": 0.0, "calls": 0, "by_framework": collections.Counter()})
    p = Path(path) if path else None
    if not p or not p.is_file():
        return {}
    sys.path.insert(0, str(HERE.parents[1] / "baselines"))
    import anthropic_relay as AR
    for line in p.read_text(errors="ignore").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        parts = str(r.get("run", "-")).split("__")
        system = parts[1] if len(parts) > 2 else "(other)"
        if len(parts) <= 2:
            fw = "-"
        elif system == "maps":
            fw = parts[2]
        else:  # <paper>_<fw> or <paper>-<fw> (port runs), or <paper> alone (framework-free)
            fw = re.split(r"[_-]", parts[2])[-1] if re.search(r"[_-]", parts[2]) else M.STANDALONE
        cell = parts[2] if len(parts) > 2 else "-"
        out[system].setdefault("by_cell", collections.Counter())[cell.replace("-", "_")] += AR.row_cost(r) or 0.0
        c = AR.row_cost(r) or 0.0
        out[system]["usd"] += c
        out[system]["calls"] += 1
        out[system]["by_framework"][fw] += c
        if system == "maps":  # distinct map-build run ids per framework (fallback attempt count)
            out[system].setdefault("runs_by_framework", collections.defaultdict(set))[fw].add(r.get("run"))
    return out


def map_attempts(path, gc):
    """({framework: attempts}, source) of the framework map builds: rows of <runs>/<tag>/map_attempts.jsonl with a
    result other than "budget" (an attempt the budget guard did not start), else the distinct map run ids per framework
    in the generation relay log."""
    p = Path(path) if path else None
    if p and p.is_file():
        n = collections.Counter()
        for line in p.read_text(errors="ignore").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict) and r.get("framework") and r.get("result") != "budget":
                n[r["framework"]] += 1
        return dict(n), p.name
    runs = (gc.get("maps") or {}).get("runs_by_framework") or {}
    return {fw: len(ids) for fw, ids in runs.items()}, "distinct map run ids in the generation relay log"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--grades", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--judge-usage", default="")
    ap.add_argument("--gen-usage", default="")
    ap.add_argument("--papers", nargs="*", default=None)
    ap.add_argument("--skipped", default="", help="the campaign's <runs>/<tag>/skipped_cells.jsonl: cells never run "
                    "(map_failed, stage1_no_code, budget, ...), listed apart (never in the means above)")
    ap.add_argument("--map-attempts", default="", help="the campaign's <runs>/<tag>/map_attempts.jsonl (one row per "
                    "framework map build attempt); default: beside --skipped; else counted from --gen-usage")
    ap.add_argument("--grade-standalone", action="store_true", default=os.environ.get("GRADE_STANDALONE") == "1",
                    help="framework-free outputs were graded too (off by default, not part of the main "
                         "evaluation): add their table and the stage-1 grade column")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not a.map_attempts and a.skipped:
        a.map_attempts = str(Path(a.skipped).parent / "map_attempts.jsonl")
    mapping = json.loads((Path(a.eval_root) / a.tag / "mapping.json").read_text())
    rows, problems = [], []
    for gid, m in sorted(mapping.items(), key=lambda kv: (kv[1]["cell"], kv[1]["system"])):
        if m.get("superseded") or (a.papers and M.split_cell(m["cell"])[0] not in a.papers):
            continue
        if not a.grade_standalone and M.split_cell(m["cell"])[1] == M.STANDALONE:
            continue  # framework-free outputs are not graded in the main evaluation
        g = Path(a.grades) / a.tag / m["cell"] / gid / "grade.json"
        rec = json.loads(g.read_text()) if g.is_file() else None
        status = rec.get("status") if rec else "not graded"
        if status not in ("complete", "no_code"):
            problems.append(f"{m['system']} {m['cell']} ({gid}): {status}")
            continue
        s = rec.get("score") or {}
        paper, framework = M.split_cell(m["cell"])
        rows.append({"system": m["system"], "framework": framework, "paper": paper, "cell": m["cell"],
                     "alg": (s.get("algorithm") or {}).get("score"),
                     "spec": (s.get("algorithm_specific") or {}).get("score"), "fw": s.get("framework_score"),
                     "run": s.get("run_success"), "f2": s.get("f2") or "no code",
                     "usd": rec.get("usd_est_total") or 0.0, "flags": s.get("flags") or []})
    def stats(rs):
        return (f"{len(rs)} | {sum(1 for r in rs if r['run'])}/{len(rs)} | "
                f"{mean(r['alg'] for r in rs)} | {mean(r['spec'] for r in rs)}")
    def fwcol(rs):
        return f"{mean(r['fw'] for r in rs)} | {sum(1 for r in rs if r['fw'] == 0)}/{len(rs)}"
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["system"], r["framework"])].append(r)
    bound = {k: v for k, v in groups.items() if k[1] != M.STANDALONE}
    alone = {k: v for k, v in groups.items() if k[1] == M.STANDALONE}
    L = [f"# Judge summary ({a.tag})", "",
         f"{len(rows)} submissions graded; {len(problems)} not graded or incomplete.", "",
         "## Per system x framework (framework-bound systems)", "",
         "| system | framework | n | run success | algorithm | algorithm-specific | framework (0-1) | framework 0 (not on the framework) |",
         "|---|---|---|---|---|---|---|---|"]
    for (sy, fw), rs in sorted(bound.items()):
        L.append(f"| {sy} | {fw} | {stats(rs)} | {fwcol(rs)} |")
    if a.grade_standalone:  # off by default
        L += ["", "## Per system (published baselines, framework-free, once per paper; NOT part of the main evaluation)",
              "", "Framework part not applicable; run success = run.py exits 0 in the framework-free sandbox.", "",
              "| system | n | run success | algorithm | algorithm-specific |",
              "|---|---|---|---|---|"]
        for (sy, fw), rs in sorted(alone.items()):
            L.append(f"| {sy} | {stats(rs)} |")
        if not alone:
            L.append("| (none graded) | | | | |")
    gc = gen_costs(a.gen_usage)
    # baseline + porting: the graded result is the port (stage 2, the code on the framework); stage 1 =
    # the baseline's framework-free run, counted in the generation cost only (graded only with --grade-standalone)
    s1col = a.grade_standalone
    L += ["", "## Baseline + porting, per framework", "",
          "The port_<baseline> cell (the code on the framework) is the graded result; generation USD = stage 1 (the "
          "baseline's framework-free run of the same paper) + stage 2 (the porting run). Papers counted where the port "
          "was graded.", "",
          "| baseline | framework | n | " + ("stage-1 algorithm (same papers; not main evaluation) | " if s1col else "")
          + "port run success | port algorithm | port algorithm-specific | port framework (0-1) | port framework 0 | "
          "generation USD stage 1 + port = total |",
          "|---|---|---|" + ("---|" if s1col else "") + "---|---|---|---|---|---|"]
    base_rows = {(r["system"], r["paper"]): r for rs in alone.values() for r in rs}
    any_port = False
    for (sy, fw), rs in sorted(bound.items()):
        if not sy.startswith("port_"):
            continue
        any_port = True
        b = sy[len("port_"):]
        s1 = [base_rows.get((b, r["paper"])) for r in rs]
        usd1 = sum(gc.get(b, {}).get("by_cell", {}).get(r["paper"], 0.0) for r in rs) if gc else None
        usd2 = sum(gc.get(sy, {}).get("by_cell", {}).get(f"{r['paper']}_{fw}", 0.0) for r in rs) if gc else None
        L.append(f"| {b} | {fw} | {len(rs)} | "
                 + (f"{mean(x['alg'] for x in s1 if x)} ({sum(1 for x in s1 if x)} graded) | " if s1col else "")
                 + f"{sum(1 for r in rs if r['run'])}/{len(rs)} | "
                 f"{mean(r['alg'] for r in rs)} | {mean(r['spec'] for r in rs)} | {fwcol(rs)} | "
                 + (f"{usd1:.2f} + {usd2:.2f} = {usd1 + usd2:.2f}" if gc else "-") + " |")
    if not any_port:
        L.append("| (no porting cell graded) |" + " |" * (9 if s1col else 8))
    L += ["", "## F2 (how rounds were driven; as scored)", "", "| system | framework | F2 counts |", "|---|---|---|"]
    for (sy, fw), rs in sorted(groups.items()):
        c = collections.Counter(r["f2"] for r in rs)
        L.append(f"| {sy} | {fw} | " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) + " |")
    judge_usd = C.relay_spent(a.judge_usage) if a.judge_usage else None
    L += ["", "## Cost", "",
          f"- Judge (relay log, all calls incl. checklists, labels, rubrics, retries): "
          + (f"${judge_usd:.2f}" if judge_usd is not None else "unknown"),
          f"- Judge, grading only (sum of the graded submissions' estimates): ${sum(r['usd'] for r in rows):.2f}"]
    attempts, attempts_src = map_attempts(a.map_attempts, gc)
    if gc:
        L += ["", "| generation: system | calls | USD | by framework |", "|---|---|---|---|"]
        for sy, d in sorted(gc.items()):
            if sy == "maps":  # reported apart below: one-time setup, not a system's generation cost
                continue
            L.append(f"| {sy} | {d['calls']} | {d['usd']:.2f} | "
                     + ", ".join(f"{k} {v:.2f}" for k, v in sorted(d["by_framework"].items())) + " |")
    maps = gc.get("maps") if gc else None
    if maps or attempts:
        maps = maps or {"calls": 0, "usd": 0.0, "by_framework": {}}
        L += ["", f"Framework maps (one-time setup per model x framework, {a.tag}; NOT added to any system's or paper's "
              f"generation cost above; attempts from {attempts_src}):", "",
              "| framework | attempts | USD (all attempts) |", "|---|---|---|"]
        for fw in sorted(set(maps["by_framework"]) | set(attempts)):
            L.append(f"| {fw} | {attempts.get(fw, 0)} | {maps['by_framework'].get(fw, 0.0):.2f} |")
        L.append(f"| all | {sum(attempts.values())} | {maps['usd']:.2f} |")
    flagged = [(r["system"], r["cell"], f) for r in rows for f in r["flags"]]
    L += ["", "## Not graded / incomplete", ""] + ([f"- {p}" for p in problems] or ["- none"])
    if a.skipped and Path(a.skipped).is_file():  # cells that never ran are not in the tables above
        latest = {}
        for line in Path(a.skipped).read_text(errors="ignore").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if a.papers and r.get("paper") not in a.papers:
                continue
            latest[(r.get("system"), r.get("cell"))] = r.get("reason")
        done = {(m["system"], m["cell"]) for m in mapping.values() if not m.get("superseded")}
        left = {k: v for k, v in latest.items() if k not in done}
        mapf = {k: v for k, v in left.items() if k[0] == "paper2frame" and v == "map_failed"}
        other = {k: v for k, v in left.items() if k not in mapf}
        cnt = collections.Counter((s_, M.split_cell(c)[1], why) for (s_, c), why in other.items())
        L += ["", "## Cells never run (skip records; not in the means above)", ""]
        if mapf:  # listed apart, with the number of map attempts per framework
            mcnt = collections.Counter(M.split_cell(c)[1] for (_, c) in mapf)
            L += ["paper2frame cells whose framework map was never built (a Paper2Frame result; excluded from the means "
                  "above; how to count them in the comparison is a reporting decision):", "",
                  "| system | framework | reason | cells |", "|---|---|---|---|"]
            L += [f"| paper2frame | {fw} | framework map never built after {attempts.get(fw, 0)} attempts | {n} |"
                  for fw, n in sorted(mcnt.items())]
            L += ["", "Other cells never run:", ""]
        L += ["| system | framework | reason | cells |", "|---|---|---|---|"]
        L += [f"| {s_} | {fw} | {why} | {n} |" for (s_, fw, why), n in sorted(cnt.items())] or ["| - | - | - | 0 |"]
    L += ["", "## Flags (reported, not scored)", ""] + ([f"- {s} {c}: {f}" for s, c, f in flagged] or ["- none"])
    Path(a.out).write_text("\n".join(L) + "\n")
    print(f"wrote {a.out}: {len(rows)} graded, {len(problems)} problems")


if __name__ == "__main__":
    main()
