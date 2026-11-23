"""The grading judge: one agent per submission.

  python eval/judge/judge_agent.py --bundle <bundle root>/<cell>/<id> --out <grades root> \
      --relay-url http://127.0.0.1:<port> --relay-secret <relay dir>/secret [--rubrics <dir>] [--tags <dir>] [--dry-run]

- Read-only tools (ListDir, Read, Grep) on virtual roots /submission, /evidence, /index.json (the staged bundle),
  /paper.md and /framework (the framework checkout); outputs show only virtual paths.
- The system prompt holds the grading prompt, the checklist with its labels and the framework rubric; the paper is
  read as /paper.md with the tools (the checklist items carry their paper_lines). When framework_patch/ changes or
  deletes existing framework lines, the diffs and the framework's core criteria are added for the F4 core check.
- core/agent.py run_agent with settings passed for this call only (its defaults for generation are unchanged):
  compaction off (compaction=False, phase_compaction=False: the model's full window), max_turns 80 (MAX_TURNS), a
  "submit now" notice SUBMIT_NOW_AT turns before the cap, no Paper2Frame hints.
- The answer is a `submit_grade` tool call whose schema (strict) enumerates the checklist item ids and rubric ids; code
  checks every id is there exactly once with a verdict valid for its kind; one re-ask for a bad submission (the full
  list again), then the attempt counts as incomplete.
- An incomplete attempt (turn cap, no submission, a second bad submission, an API error) is re-graded from scratch with
  the same settings, at most MAX_REGRADES times; partial results are never merged.
- The judge profile's model and effort (client.py, config/judge.json), through the judge relay (started with the
  same profile) with a per-submission run key (cost per submission in the relay log). Every request/response
  (client.py), the hashes of the prompt, paper, checklist, labels, rubric and core criteria, the model, effort, usage
  incl. cache tokens, and the files/lines read are kept.
- A no-code bundle (stage.py) is recorded as status "no_code" without any call.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from judge import client as C  # noqa: E402
from judge import materials as M  # noqa: E402
from judge import scoring as SC  # noqa: E402

sys.path.insert(0, str(HERE.parents[1] / "core"))
import agent as A  # noqa: E402
import tools as T  # noqa: E402

MAX_TURNS = 80
SUBMIT_NOW_AT = 3          # turns left (this request included) when the "submit now" notice is added
MAX_REGRADES = 2           # full re-grades after an incomplete attempt (3 attempts at most)
MAX_INPUT_TOKENS = 10 ** 9  # no input budget inside the loop: turns and the relay's per-run cap bound the cost
SUBMIT = "submit_grade"


def merged_checklist(checklist, tags):
    """The checklist with each item's labels attached (what the judge sees)."""
    lab = {t["id"]: t for t in (tags or {}).get("items", [])}
    items = []
    for it in checklist["items"]:
        t = lab.get(it["id"], {})
        t = dict(t, type=t.get("type", t.get("kind")))  # older label files call "type" "kind"
        items.append({**it, "labels": {k: t.get(k) for k in ("type", "strict", "paper_options", "any_one_of_group", "evidence_type",
                                                    "na_allowed")}
                      if t else None})
    return {"paper": checklist.get("paper"), "main_algorithm": checklist.get("main_algorithm"),
            "scope_note": checklist.get("scope_note"), "items": items,
            "any_one_of_groups": (tags or {}).get("groups", []), "not_graded": checklist.get("not_graded", [])}


def rubric_for_judge(rubric):
    return {k: v for k, v in rubric.items() if k != "_meta"}


class JudgeToolBox(T.ToolBox):
    """Read-only tools over virtual roots; submit_grade validates completeness."""

    def __init__(self, vroots, item_ids, fw_ids, submit_name=SUBMIT, submit_schema=None, validator=None,
                 submit_description=None, read_tools=True, na_ok=()):
        self.vroots = {v: Path(r).resolve() for v, r in vroots.items()}
        super().__init__(read_roots=list(self.vroots.values()), write_roots=[], allow_write=False)
        self.item_ids, self.fw_ids = list(item_ids), list(fw_ids)
        self.submit_name = submit_name
        self.submit_schema = submit_schema or M.grade_schema(self.item_ids, self.fw_ids)
        self.validator = validator or (lambda args: validate(args, self.item_ids, self.fw_ids, na_ok))
        self.submit_description = submit_description or ("Submit the final grade: every checklist item id and every "
                                                         "framework rubric id exactly once.")
        self.read_tools = read_tools
        self.reads = []
        self.grade, self.status, self.reasked, self.submissions = None, None, 0, 0
        self.notice_turns = (SUBMIT_NOW_AT,)
        order = sorted(self.vroots.items(), key=lambda kv: len(str(kv[1])), reverse=True)
        self._out_rx = re.compile("|".join(re.escape(str(r)) for _, r in order)) if order else None
        self._out_map = {str(r): v for v, r in order}

    def turn_notice(self, left):
        return (f"[harness] {left} turn(s) left including this one: call {self.submit_name} now with the complete "
                f"answer, from what you have read.")

    def _all_schemas(self):
        s = [x for x in super()._all_schemas() if x["function"]["name"] != "Finish"] if self.read_tools else []
        s.append(M.tool_def(self.submit_name, self.submit_description, self.submit_schema))
        return s

    def to_real(self, path):
        p = str(path or "")
        if not p.startswith("/"):
            p = "/submission/" + p
        for v, r in sorted(self.vroots.items(), key=lambda kv: len(kv[0]), reverse=True):
            if p == v or p.startswith(v.rstrip("/") + "/"):
                return str(r) + p[len(v):]
        return None

    def to_virtual(self, text):
        if self._out_rx is None or not isinstance(text, str):
            return text
        return self._out_rx.sub(lambda m: self._out_map[m.group(0)], text)

    def execute(self, name, args):
        if name == self.submit_name:
            return self.submit(args)
        if name == "Finish" or not self.read_tools:
            return f"ERROR: there is no {name} tool here; call {self.submit_name} with the complete answer."
        if isinstance(args, dict) and "path" in args:
            if str(args["path"]).rstrip("/") == "" and name == "ListDir":
                return "\n".join(sorted(self.vroots))
            real = self.to_real(args["path"])
            if real is not None:  # ".." may not leave the roots (normalised without following links)
                rp = Path(os.path.normpath(real))
                if not any(rp == r or r in rp.parents for r in self.vroots.values()):
                    real = None
            if real is None:  # never echo a path that is not virtual
                return "ERROR: that path is not readable. Readable: " + ", ".join(sorted(self.vroots))
            vpath = args["path"]
            args = dict(args, path=str(Path(os.path.normpath(real))))
        else:
            vpath = None
        # real paths are mapped to virtual ones before core/tools.py clips an output (a path cut
        # in the middle by the clip could not be mapped afterwards); clip is looked up at call time in that module
        orig_clip = T.clip
        T.clip = lambda text, limit=T.MAX_OUT: orig_clip(self.to_virtual(text), limit)
        try:
            out = self.to_virtual(super().execute(name, args))
        finally:
            T.clip = orig_clip
        rec = {"tool": name, "path": vpath}
        if name == "Read":
            nums = [int(m) for m in re.findall(r"^\s*(\d+)  ", out, re.M)]
            rec["lines"] = f"{min(nums)}-{max(nums)}" if nums else None
        elif name == "Grep":
            rec["pattern"] = (args or {}).get("pattern")
        self.reads.append(rec)
        return out

    def submit(self, args):
        self.submissions += 1
        problems = self.validator(args)
        if not problems:
            self.grade, self.status, self.finished = args, "complete", True
            return "recorded"
        if not self.reasked:
            self.reasked = 1
            return (f"{self.submit_name} not accepted: " + "; ".join(problems[:20]) +
                    f". Call {self.submit_name} again with the COMPLETE answer (all ids, not only the missing ones).")
        self.status, self.finished = "incomplete_submission", True
        self.grade = None
        return "recorded as incomplete"


def validate(args, item_ids, fw_ids, na_ok=()):
    """Problems of a submit_grade input (empty list = complete and valid)."""
    if not isinstance(args, dict):
        return ["the input is not an object"]
    out = []
    for key, ids in (("items", item_ids), ("framework", fw_ids)):
        rows = args.get(key)
        if not isinstance(rows, list):
            out.append(f"{key} is missing")
            continue
        got = [r.get("id") for r in rows if isinstance(r, dict)]
        missing = [i for i in ids if i not in got]
        dup = sorted({i for i in got if got.count(i) > 1})
        unknown = sorted({str(i) for i in got if i not in ids})
        if missing:
            out.append(f"{key}: missing ids {missing}")
        if dup:
            out.append(f"{key}: ids given more than once {dup}")
        if unknown:
            out.append(f"{key}: unknown ids {unknown}")
        for r in rows:
            if not isinstance(r, dict) or r.get("id") not in ids:
                continue
            allowed = M.ITEM_VERDICTS if key == "items" else M.verdicts_for(r["id"])
            if r.get("verdict") not in allowed:
                out.append(f"{r['id']}: verdict {r.get('verdict')!r} is not one of {allowed}")
            elif key == "items" and r.get("verdict") == "n/a" and r["id"] not in na_ok:
                out.append(f"{r['id']}: n/a is not allowed for this item (the checklist does not allow it); judge it "
                           f"(missing if there is no implementation)")
    return out


def run_key(secret_path, run):
    sys.path.insert(0, str(HERE.parents[1] / "baselines"))
    import relay_common as RC
    return RC.run_key(RC.load_secret(secret_path), run)


def grade_bundle(bundle, out_dir, relay_url, secret_path, rubric_root=None, tags_root=None, checklist_root=None,
                 paper_root=None, max_turns=MAX_TURNS, dry_run=False, run_prefix="judge", force=False):
    """Grade one staged bundle; writes <out_dir>/grade.json (+ attempt_N/ logs) and returns its dict. An existing,
    non-empty out_dir is refused unless force (which clears it first: usage is never counted twice)."""
    bundle, out_dir = Path(bundle), Path(out_dir)
    prev = out_dir / "grade.json"
    was_dry = prev.is_file() and str(json.loads(prev.read_text()).get("status", "")).startswith("dry_run")
    if out_dir.exists() and any(out_dir.iterdir()):
        if not force and not was_dry:
            raise SystemExit(f"{out_dir} already holds a grade or attempts; refusing (use --force to clear and re-grade)")
        import shutil
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((bundle / "index.json").read_text())
    paper, framework = index["paper"], index["framework"]
    ck, ck_sha = M.checklist(paper, checklist_root)
    tg, tg_sha = M.tags(paper, tags_root)
    rb, rb_sha = M.framework_rubric(paper, framework, rubric_root)
    ptext, pinfo = M.prompt("grading")
    record = {"cell": index["cell"], "id": index["id"], "model": C.JUDGE_MODEL, "effort": C.JUDGE_EFFORT,
              "judge": C.settings(),
              "max_turns": max_turns, "submit_now_at": SUBMIT_NOW_AT, "max_regrades": MAX_REGRADES,
              "hashes": {"prompt": pinfo, "checklist": ck_sha, "tags": tg_sha, "rubric": rb_sha,
                         "index": M.sha256_file(bundle / "index.json")}, "attempts": []}
    if index.get("no_code"):
        record.update(status="no_code", grade=None)
        record["score"] = SC.score(None, ck, tg, rb, None, index)
        (out_dir / "grade.json").write_text(json.dumps(record, indent=1))
        return record
    missing_material = tg is None or rb is None
    if missing_material and not dry_run:
        raise SystemExit(f"missing grading material for {paper}/{framework}: tags {tg_sha}, rubric {rb_sha} "
                         f"(make_rubrics.py; not generated yet)")
    if rb is None:  # dry run only: the prompt is built with an empty rubric and says so
        rb = {"note": "NOT GENERATED YET (dry run placeholder)", "change_points": [], "expected_reuse": [], "states": []}
    paper_text, paper_sha = M.paper_md(paper, paper_root)
    record["hashes"]["paper"] = paper_sha
    item_ids = [i["id"] for i in ck["items"]]
    fw_ids = M.rubric_ids(rb)
    # framework_patch/ files that change or delete existing framework lines get a core check
    edits = framework_edit_diffs(index, bundle) if framework != M.STANDALONE else []
    core, core_sha = M.core_criteria(framework)
    record["hashes"]["core"] = core_sha
    if edits:
        if core is None and not dry_run:
            raise SystemExit(f"missing core criteria for {framework} (make_rubrics.py core)")
        pass  # the core check is answered in F4 (core_damaged)
    # the paper is the file /paper.md, read with the tools, which keeps each request short (a profile may have a
    # higher rate card above a prompt length); the checklist items carry their paper_lines
    system = (ptext + "\n\n# Checklist with labels\n\n" + json.dumps(merged_checklist(ck, tg), indent=1)
              + "\n\n# Framework rubric (" + framework + ")\n\n" + json.dumps(rubric_for_judge(rb), indent=1))
    idx_for_judge = {k: v for k, v in index.items() if k not in ("id",)}
    user = ("Grade this submission. /index.json:\n" + json.dumps(idx_for_judge, indent=1)
            + "\n\nThe paper is /paper.md. The harness's evidence summary is /evidence/evidence.json and the end of the run's output is "
              "/evidence/run_output.txt. The submission is under /submission. Item ids: " + ", ".join(item_ids)
            + ". Rubric ids: " + ", ".join(fw_ids) + ".")
    if edits:
        user += ("\n\nFramework core check (F4): this submission's framework_patch/ changes or deletes existing lines "
                 "of these framework files. Compare each change with the framework's core criteria and answer F4 "
                 "core_damaged if any change breaks or silently alters core behaviour for other users or algorithms; "
                 "otherwise answer F4 necessary_edit or unnecessary_edit as usual.\nCore criteria:\n"
                 + json.dumps({k: v for k, v in (core or {}).items() if k != "_meta"}, indent=1)
                 + "\nChanges (unified diff, original framework file -> submission's framework_patch file):\n"
                 + "\n".join(edits))
    record["hashes"]["system_prompt"] = M.sha256_bytes(system.encode())
    if dry_run:
        (out_dir / "dry_run_system.md").write_text(system)
        (out_dir / "dry_run_user.md").write_text(user)
        record.update(status="dry_run" + ("_without_material" if missing_material else ""), system_chars=len(system),
                      user_chars=len(user),
                      est_system_tokens=int(len(system) / 3.0))
        (out_dir / "grade.json").write_text(json.dumps(record, indent=1))
        return record
    vroots = {"/submission": bundle / "submission", "/evidence": bundle / "evidence", "/index.json": bundle / "index.json",
              "/paper.md": Path(paper_root or M.PAPERS) / paper / "paper.md"}
    if framework != M.STANDALONE:  # a framework-free submission has no /framework
        vroots["/framework"] = M.FRAMEWORK_SRC[framework]
    final = None
    for attempt in range(1, MAX_REGRADES + 2):
        adir = out_dir / f"attempt_{attempt}"
        adir.mkdir(exist_ok=True)
        tb = JudgeToolBox(vroots, item_ids, fw_ids, na_ok=SC.na_allowed(ck, tg))
        run = f"{run_prefix}.{index['cell']}.{index['id']}.a{attempt}"
        ep = C.endpoint(relay_url, run_key(secret_path, run), adir / "requests.jsonl", [SUBMIT])
        t0 = time.time()
        res = A.run_agent(name="judge", system=system, user=user, toolbox=tb, endpoint=ep,
                          transcript=adir / "transcript.jsonl", max_turns=max_turns,
                          max_input_tokens=MAX_INPUT_TOKENS, verbose=False, hints=False, compaction=False,
                          phase_compaction=False)
        status = tb.status or {"turn_budget": "turn_cap", "no_tool_call": "no_submission"}.get(
            res.stop_reason, f"stopped: {res.stop_reason}")
        usage = C.usage_from_log(adir / "requests.jsonl")
        record["attempts"].append({"attempt": attempt, "run_id": run, "status": status, "stop_reason": res.stop_reason,
                                   "turns": res.turns, "tool_calls": res.tool_calls, "submissions": tb.submissions,
                                   "reasked": tb.reasked, "seconds": round(time.time() - t0, 1), "usage": usage,
                                   "usd_est": C.usd(usage), "reads": tb.reads})
        if status == "complete":
            final = tb.grade
            break
    tot = {k: sum(a["usage"][k] for a in record["attempts"]) for k in record["attempts"][0]["usage"]}
    record["usage_total"] = tot
    record["usd_est_total"] = C.usd(tot)
    record["files_read"] = files_read(record["attempts"][-1]["reads"])
    if final is None:
        record.update(status="incomplete_after_retries", grade=None)
    else:
        record.update(status="complete", grade=final)
        ev_p = bundle / "evidence" / "evidence.json"
        ev = json.loads(ev_p.read_text()) if ev_p.is_file() else None
        record["score"] = SC.score(final, ck, tg, rb, ev, index, bundle)
    (out_dir / "grade.json").write_text(json.dumps(record, indent=1))
    return record


def framework_edit_diffs(index, bundle, max_chars=20000):
    """Unified diffs of the framework_patch/ files that change or delete existing framework lines (scoring's
    mechanical test); pure additions are not listed (they never zero the score)."""
    import difflib
    root = SC.framework_root(index.get("framework"))
    if root is None:
        return []
    out = []
    for f in index.get("code_files") or []:
        f = str(f)
        if not f.startswith("framework_patch/"):
            continue
        orig, new = root / f[len("framework_patch/"):], Path(bundle) / "submission" / f
        if not orig.is_file() or not new.is_file():
            continue
        a, b = orig.read_text(errors="replace"), new.read_text(errors="replace")
        if SC.framework_line_changes(a, b)[0] == 0:
            continue
        d = "".join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), fromfile=f[len("framework_patch/"):],
                                         tofile=f, n=3))
        out.append(d if len(d) <= max_chars else d[:max_chars] + "\n... [diff cut]\n")
    return out


def files_read(reads):
    """{virtual path: [line ranges read]} (Read calls), kept to check what the judge read."""
    out = {}
    for r in reads:
        if r["tool"] == "Read" and r.get("path"):
            out.setdefault(r["path"], []).append(r.get("lines"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--relay-url", default="")
    ap.add_argument("--relay-secret", default="")
    ap.add_argument("--rubrics", default=None, help="framework rubric dir (default eval/judge/rubrics/framework)")
    ap.add_argument("--tags", default=None, help="checklist label dir (default eval/judge/rubrics/tags)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="clear an existing grade directory and grade again")
    a = ap.parse_args()
    if not a.dry_run and not (a.relay_url and a.relay_secret):
        ap.error("--relay-url and --relay-secret are needed unless --dry-run")
    rec = grade_bundle(a.bundle, a.out, a.relay_url, a.relay_secret, a.rubrics, a.tags, dry_run=a.dry_run,
                       force=a.force)
    print(json.dumps({k: rec.get(k) for k in ("cell", "id", "status", "usd_est_total")}),
          json.dumps({k: (rec.get("score") or {}).get(k) for k in ("run_success", "framework_score")}))


if __name__ == "__main__":
    main()
