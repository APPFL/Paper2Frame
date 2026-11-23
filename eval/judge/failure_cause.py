"""Failure-cause classification: interface only, not wired into grading.

A separate, non-blind call per submission that did not fully succeed (run failed, a required checklist item not
correct, or no framework use), made only after the blind grade is frozen.
It needs the generation record (Paper2Frame/direct/port: the conversation transcript in <run>.harness/; baselines: the
system's own log and intermediate files), which names the system, so its output is kept apart from the grade and
never feeds back into scores.

  build_request(grade_record, bundle, generation_files) -> {"system", "user", "tool", "meta"}
  python eval/judge/failure_cause.py --grade <grade.json> --bundle <bundle> --gen <file> [--gen <file> ...]
      writes the request it would send (dry run only; there is no live mode)
Output schema (materials.FAILURE_SCHEMA): failure_type (fixed table), first_wrong_stage, evidence, evidence_source.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from judge import materials as M  # noqa: E402

GEN_TAIL_CHARS = 200_000  # the end of each generation file given inline (the judge also gets read tools in a live mode)


def build_request(grade_record, bundle, generation_files):
    text, pinfo = M.prompt("failure_cause")
    frozen = {k: grade_record.get(k) for k in ("cell", "id", "status", "grade", "score")}
    gens = []
    for f in generation_files:
        t = Path(f).read_text(errors="replace")
        gens.append(f"## {Path(f).name} (last {min(len(t), GEN_TAIL_CHARS)} of {len(t)} characters)\n"
                    + t[-GEN_TAIL_CHARS:])
    user = ("Frozen blind grade:\n" + json.dumps(frozen, indent=1) + "\n\nEvidence bundle: " + str(bundle)
            + " (index.json, evidence/, submission/).\n\nGeneration record:\n" + "\n\n".join(gens))
    tool = M.tool_def("submit_failure", "Submit the failure classification.", M.FAILURE_SCHEMA)
    return {"system": text, "user": user, "tool": tool,
            "meta": {"prompt": pinfo, "grade_sha256": M.sha256_json(frozen),
                     "generation_files": [str(f) for f in generation_files]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grade", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--gen", action="append", default=[])
    ap.add_argument("--out", required=True, help="where the request that would be sent is written")
    a = ap.parse_args()
    rec = json.loads(Path(a.grade).read_text())
    s = rec.get("score") or {}
    if s.get("run_success") and (s.get("algorithm") or {}).get("score") == 1 and (s.get("framework_score") or 0) > 0:
        sys.exit("no failure: run succeeded, every required item correct, on the framework")
    req = build_request(rec, a.bundle, a.gen)
    Path(a.out).write_text(json.dumps(req, indent=1))
    print(f"dry run: request written to {a.out} (prompt {req['meta']['prompt']['version']}); no live mode yet")


if __name__ == "__main__":
    main()
