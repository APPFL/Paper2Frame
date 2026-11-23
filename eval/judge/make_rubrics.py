"""Make the frozen grading material (the judge map) with the judge model. Dry run by default.

  python eval/judge/make_rubrics.py checklist [--papers P ...] [--checklists-root DIR] [--live --relay-url U --relay-secret S]
  python eval/judge/make_rubrics.py tags      [--papers P ...]                    [--live --relay-url U --relay-secret S]
  python eval/judge/make_rubrics.py rubric    [--papers P ...] [--frameworks F ...] [--live --relay-url U --relay-secret S]
  python eval/judge/make_rubrics.py core      [--frameworks F ...]                [--live ...]
  (default papers: every checklist in the checklist directory, eval/checklists; default frameworks: every framework
  of the registry, paper2frame/frameworks.json)

checklist: one call per paper: prompts/checklist_api.md + paper.md (line-numbered); no tools but `submit_checklist`
        (strict). Output <checklists root>/<paper>.json; item ids use the paper's prefix from
        config/checklist_prefixes.json.
tags:   one call per paper: prompts/checklist_tagging.md + paper.md (line-numbered) + checklists/<paper>.json; no
        tools but `submit_tags` (strict). Output rubrics/tags/<paper>.json = the labels + _meta.
core:   one agent per framework: prompts/framework_core.md; read-only ListDir/Read/Grep on /framework (the checkout);
        `submit_core`. Output rubrics/core/<framework>.json: the framework-integrity criteria used for the F6 check
        of framework edits.
rubric: one agent per paper x framework: prompts/framework_rubric.md + the checklist with its labels (tags must
        exist first) + the framework's core criteria when present; read-only ListDir/Read/Grep on /framework;
        `submit_rubric` (strict). Output rubrics/framework/<paper>_<framework>.json + _meta. round_runner is context
        for the grader only.
All: the judge profile's model and effort (client.py, config/judge.json), through the judge relay, validated by code
(every checklist id exactly once, groups' members exist, rubric ids unique), one re-ask, at most MAX_REGRADES full
retries; every request/response logged under rubrics/_logs/. Existing outputs are never overwritten (--force to
rebuild one; a rebuilt file changes its hash, which means re-grading everything). --budget-usd with --usage-log stops
before a call once the relay log reaches the budget.
Dry run: writes the exact system/user prompts that would be sent to rubrics/_dryrun/ and prints size and cost
estimates; no network.
"""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from judge import client as C  # noqa: E402
from judge import judge_agent as J  # noqa: E402
from judge import materials as M  # noqa: E402

A = J.A
PAPERS = sorted(p.stem for p in M.CHECKLISTS.glob("*.json"))
TAG_TURNS = 4
RUBRIC_TURNS = 80
CHARS_PER_TOKEN = 3.0  # estimate only (code/LaTeX-heavy text); the real count comes from the API usage


def validate_tags(args, ids):
    out = []
    got = [r.get("id") for r in args.get("items", []) if isinstance(r, dict)]
    missing = [i for i in ids if i not in got]
    if missing:
        out.append(f"missing ids {missing}")
    dup = sorted({i for i in got if got.count(i) > 1})
    if dup:
        out.append(f"ids given more than once {dup}")
    unknown = sorted({str(i) for i in got if i not in ids})
    if unknown:
        out.append(f"unknown ids {unknown}")
    groups = {g.get("id"): g for g in args.get("groups", []) if isinstance(g, dict)}
    for r in args.get("items", []):
        g = r.get("any_one_of_group")
        if g and g not in groups:
            out.append(f"{r.get('id')}: group {g} is not in groups")
        if r.get("strict") and not r.get("strict_reason"):
            out.append(f"{r.get('id')}: strict without strict_reason")
        if r.get("strict") and r.get("paper_options"):
            out.append(f"{r.get('id')}: an item with paper_options is not strict (it stays required; any option counts)")
    for gid, g in groups.items():
        bad = [m for m in g.get("members", []) if m not in ids]
        if bad or len(g.get("members", [])) < 2:
            out.append(f"group {gid}: needs two or more checklist ids (bad: {bad})")
    return out


def validate_rubric(args):
    out = []
    for key in ("change_points", "expected_reuse", "states"):
        ids = [r.get("id") for r in args.get(key, []) if isinstance(r, dict)]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            out.append(f"{key}: ids given more than once {dup}")
        if any(not i or not re.fullmatch(r"[A-Za-z0-9_]+", str(i)) for i in ids):
            out.append(f"{key}: every id must be a short word (letters, digits, _)")
    for c in args.get("change_points", []):
        if not c.get("acceptable_extension_points"):
            out.append(f"{c.get('id')}: no acceptable_extension_points")
    return out


def validate_checklist(args, paper):
    """Problems of a submit_checklist input: the paper name, ids <prefix>1.. unique, 8-25 items, categories (the
    schema's enum, checked again here), every field filled."""
    out = []
    prefix = M.CHECKLIST_PREFIX.get(paper)
    if args.get("paper") != paper:
        out.append(f"paper must be {paper!r}")
    items = [r for r in args.get("items", []) if isinstance(r, dict)]
    if not 8 <= len(items) <= 25:
        out.append(f"{len(items)} items; give 8-25")
    ids = [r.get("id") for r in items]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        out.append(f"ids given more than once {dup}")
    bad = [i for i in ids if not re.fullmatch(rf"{re.escape(prefix)}\d+", str(i))] if prefix else []
    if bad:
        out.append(f"ids must be {prefix}1, {prefix}2, ...: {bad}")
    for r in items:
        if r.get("category") not in M.CATEGORIES:
            out.append(f"{r.get('id')}: category {r.get('category')!r} is not one of the fixed list")
        if not str(r.get("statement", "")).strip() or not str(r.get("paper_lines", "")).strip():
            out.append(f"{r.get('id')}: statement and paper_lines are needed")
    if not str(args.get("main_algorithm", "")).strip():
        out.append("main_algorithm is empty")
    return out


def build_checklist(paper):
    text, pinfo = M.prompt("checklist_api")
    prefix = M.CHECKLIST_PREFIX[paper]
    text = text.replace("<paper>", paper).replace("<prefix>", prefix)
    paper_text, paper_sha = M.paper_md(paper)
    system = text + "\n\n# Paper (paper.md, line-numbered)\n\n" + M.numbered(paper_text)
    user = f"Build the grading checklist for the paper '{paper}' (item ids {prefix}1, {prefix}2, ...) and call submit_checklist."
    src = M.EVAL / "CHECKLIST_PROMPT.md"
    meta = {"prompt": pinfo, "paper_sha256": paper_sha, "made_by": "api (eval/judge/make_rubrics.py checklist)",
            "source_prompt": {"file": "eval/CHECKLIST_PROMPT.md", "sha256": M.sha256_file(src)},
            "note": "made by one API call with eval/CHECKLIST_PROMPT.md, changed only in mechanics (prompts/checklist_api.md)"}
    return system, user, meta


def budget_left(a):
    """None when no budget is set; else (spent, ok)."""
    if not a.budget_usd or not a.usage_log:
        return None
    spent = C.relay_spent(a.usage_log)
    return spent, spent < a.budget_usd


def build_tags(paper, checklists_root=None):
    text, pinfo = M.prompt("checklist_tagging")
    ck, ck_sha = M.checklist(paper, checklists_root)
    paper_text, paper_sha = M.paper_md(paper)
    system = text + "\n\n# Paper (paper.md, line-numbered)\n\n" + M.numbered(paper_text)
    user = ("Checklist to label (do not change its items):\n" + json.dumps(ck, indent=1)
            + f"\n\nCall submit_tags with one entry per item id: {', '.join(i['id'] for i in ck['items'])}.")
    meta = {"prompt": pinfo, "checklist_sha256": ck_sha, "paper_sha256": paper_sha}
    return system, user, [i["id"] for i in ck["items"]], meta


def build_rubric(paper, framework, tags_root=None, checklists_root=None):
    text, pinfo = M.prompt("framework_rubric")
    ck, ck_sha = M.checklist(paper, checklists_root)
    tg, tg_sha = M.tags(paper, tags_root)
    paper_text, paper_sha = M.paper_md(paper)
    # framework faithfulness needs no paper text: checklist with labels, the framework's core criteria and its source
    core, core_sha = M.core_criteria(framework)
    system = text + "\n\n# Checklist with labels\n\n" + json.dumps(J.merged_checklist(ck, tg), indent=1)
    if core is not None:
        system += ("\n\n# Framework-integrity criteria (" + framework + ")\n\n"
                   + json.dumps({k: v for k, v in core.items() if k != "_meta"}, indent=1))
    user = (f"Framework: {framework}. Its source checkout is readable at /framework (read-only). Write the rubric and "
            f"call submit_rubric.")
    meta = {"prompt": pinfo, "checklist_sha256": ck_sha, "tags_sha256": tg_sha, "paper_sha256": paper_sha,
            "core_sha256": core_sha, "framework": framework}
    return system, user, meta, tg is not None


def build_core(framework):
    """The framework's core criteria, once per framework, for the F6 check of framework edits."""
    text, pinfo = M.prompt("framework_core")
    user = (f"Framework: {framework}. Its source checkout is readable at /framework (read-only). Write the core criteria "
            f"and call submit_core.")
    return text, user, {"prompt": pinfo, "framework": framework}


def run_one(kind, name, system, user, toolbox, out_file, meta, relay_url, secret, max_turns, logs):
    record = {"attempts": []}
    final = None
    for attempt in range(1, J.MAX_REGRADES + 2):
        adir = logs / f"{name}.a{attempt}"
        if adir.exists():  # a rebuild (--force): the old attempt's log goes, so its usage is never counted again
            shutil.rmtree(adir)
        adir.mkdir(parents=True)
        tb = toolbox()
        run = f"rubric.{kind}.{name}.a{attempt}"
        ep = C.endpoint(relay_url, J.run_key(secret, run), adir / "requests.jsonl", [tb.submit_name])
        res = A.run_agent(name=f"{kind}-maker", system=system, user=user, toolbox=tb, endpoint=ep,
                          transcript=adir / "transcript.jsonl", max_turns=max_turns, max_input_tokens=J.MAX_INPUT_TOKENS,
                          verbose=False, hints=False, compaction=False, phase_compaction=False)
        usage = C.usage_from_log(adir / "requests.jsonl")
        status = tb.status or f"stopped: {res.stop_reason}"
        record["attempts"].append({"attempt": attempt, "run_id": run, "status": status, "turns": res.turns,
                                   "usage": usage, "usd_est": C.usd(usage), "reads": tb.reads})
        if status == "complete":
            final = tb.grade
            break
    if final is None:
        print(f"FAILED {kind} {name}: {[a['status'] for a in record['attempts']]}")
        return None
    out = dict(final, _meta={**meta, "model": C.JUDGE_MODEL, "effort": C.JUDGE_EFFORT, "judge": C.settings(),
                             "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "attempts": record["attempts"]})
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(out, indent=1))
    print(f"wrote {out_file} (${sum(a['usd_est'] for a in record['attempts']):.2f} est.)")
    return out


def estimate(system, user, turns_read=0, growth=0):
    """(input tokens of the first request, rough USD for the call/agent): the first request writes the cache, every
    later turn reads it and adds `growth` tokens of tool output; output ~3K tokens per turn incl. thinking."""
    first = (len(system) + len(user)) / CHARS_PER_TOKEN
    turns = max(1, turns_read)
    cache_read = sum(first + growth * k for k in range(1, turns))
    new = first + growth * turns
    usd = (new * C.PRICE["cache_write"] + cache_read * C.PRICE["cache_read"] + turns * 3000 * C.PRICE["output"]) / 1e6
    return int(first), round(usd, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["checklist", "tags", "rubric", "core"])
    ap.add_argument("--papers", nargs="+", default=PAPERS)
    ap.add_argument("--frameworks", nargs="+", default=sorted(M.FRAMEWORK_SRC),
                    help="default: every registered framework (paper2frame/frameworks.json)")
    ap.add_argument("--out", default=str(M.RUBRICS), help="rubric root (tags/, framework/, _logs/, _dryrun/)")
    ap.add_argument("--tags-root", default=None, help="labels to use for 'rubric' (default <out>/tags)")
    ap.add_argument("--live", action="store_true", help="really call the model (spends money through the relay)")
    ap.add_argument("--relay-url", default="")
    ap.add_argument("--relay-secret", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--checklists-root", default=None, help="checklist directory (default eval/checklists; the "
                    "'checklist' mode writes there)")
    ap.add_argument("--budget-usd", type=float, default=0.0, help="stop before a call once the relay usage log "
                    "(--usage-log) totals this much (0 = no guard)")
    ap.add_argument("--usage-log", default="", help="the judge relay's usage log (for --budget-usd)")
    a = ap.parse_args()
    out = Path(a.out)
    if a.live and not (a.relay_url and a.relay_secret):
        ap.error("--live needs --relay-url and --relay-secret (the judge relay)")
    total, failed = 0.0, []
    for paper in (a.papers if a.what != "core" else ["(per framework)"]):
        jobs = []
        if a.what == "core":
            for fw in a.frameworks:
                system, user, meta = build_core(fw)
                dest = out / "core" / f"{fw}.json"
                tb = lambda fw=fw: J.JudgeToolBox({"/framework": M.FRAMEWORK_SRC[fw]}, [], [], submit_name="submit_core",
                                                  submit_schema=M.CORE_SCHEMA, validator=lambda x: [],
                                                  submit_description="Submit the framework's core criteria.")
                jobs.append((fw, system, user, tb, dest, meta, RUBRIC_TURNS, estimate(system, user, 30, 2500)))
        elif a.what == "checklist":
            if paper not in M.CHECKLIST_PREFIX:
                print(f"SKIP {paper}: no id prefix assigned (materials.CHECKLIST_PREFIX)")
                continue
            system, user, meta = build_checklist(paper)
            dest = Path(a.checklists_root or M.CHECKLISTS) / f"{paper}.json"
            tb = lambda paper=paper: J.JudgeToolBox({}, [], [], submit_name="submit_checklist",
                                                    submit_schema=M.CHECKLIST_SCHEMA,
                                                    validator=lambda x, p=paper: validate_checklist(x, p),
                                                    read_tools=False, submit_description="Submit the checklist.")
            jobs.append((paper, system, user, tb, dest, meta, TAG_TURNS, estimate(system, user, 1)))
        elif a.what == "tags":
            if not (Path(a.checklists_root or M.CHECKLISTS) / f"{paper}.json").is_file():
                print(f"SKIP tags {paper}: no checklist yet (run 'checklist' first)")
                continue
            system, user, ids, meta = build_tags(paper, a.checklists_root)
            dest = out / "tags" / f"{paper}.json"
            tb = lambda ids=ids: J.JudgeToolBox({}, ids, [], submit_name="submit_tags", submit_schema=M.TAG_SCHEMA,
                                                validator=lambda x, ids=ids: validate_tags(x, ids), read_tools=False,
                                                submit_description="Submit the labels of every checklist item.")
            jobs.append((paper, system, user, tb, dest, meta, TAG_TURNS, estimate(system, user, 1)))
        else:
            for fw in a.frameworks:
                if not (Path(a.checklists_root or M.CHECKLISTS) / f"{paper}.json").is_file():
                    print(f"SKIP {paper}_{fw}: no checklist yet")
                    continue
                system, user, meta, have_tags = build_rubric(paper, fw, a.tags_root or out / "tags", a.checklists_root)
                if not have_tags and a.live:
                    print(f"SKIP {paper}_{fw}: no labels yet (run 'tags' first)")
                    continue
                dest = out / "framework" / f"{paper}_{fw}.json"
                tb = lambda fw=fw: J.JudgeToolBox({"/framework": M.FRAMEWORK_SRC[fw]}, [], [],
                                                  submit_name="submit_rubric", submit_schema=M.RUBRIC_SCHEMA,
                                                  validator=validate_rubric,
                                                  submit_description="Submit the framework rubric.")
                jobs.append((f"{paper}_{fw}", system, user, tb, dest, meta, RUBRIC_TURNS,
                             estimate(system, user, 30, 2500)))
        for name, system, user, tb, dest, meta, turns, (tok, usd) in jobs:
            total += usd
            if dest.exists() and not a.force:
                print(f"exists {dest} (not rebuilt; --force to rebuild)")
                continue
            if not a.live:
                d = out / "_dryrun" / a.what
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{name}.system.md").write_text(system)
                (d / f"{name}.user.md").write_text(user)
                print(f"DRY {a.what} {name}: first request ~{tok} tokens, est. ${usd} -> {dest}")
                continue
            b = budget_left(a)
            if b is not None and not b[1]:
                print(f"BUDGET STOP: the judge relay log totals ${b[0]:.2f} >= ${a.budget_usd:.2f}; {name} not started")
                sys.exit(3)
            if run_one(a.what, name, system, user, tb, dest, meta, a.relay_url, a.relay_secret, turns,
                       out / "_logs") is None:
                failed.append(name)
    print(f"{'estimated' if not a.live else 'budgeted'} total: ${total:.2f} ({a.what}, {len(a.papers)} papers)")
    if failed:
        print(f"FAILED: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
