# eval/judge: FrameJudge

FrameJudge grades code generated for a (paper, framework) cell on three separate numbers: run success, algorithm
accuracy and framework faithfulness. Everything here is evaluation-only; the generation pipeline never imports it.

Use the harness environment (`envs/harness/bin/python`, see the top-level README). Sandboxed runs use the framework
environments (`envs/<framework>`, Python 3.14).

## Steps

| step | command | what it does |
|---|---|---|
| judge map | `eval/judge/make_rubrics.py checklist\|tags\|core\|rubric [--papers ...] [--frameworks ...] [--live --relay-url U --relay-secret S]` | builds the grading material with the judge model (see "Judge map" below); dry run unless `--live` |
| 1 prepare | `eval/prepare.py --tag T --systems ... --runs-root R --eval-root E` | anonymised copies of finished runs under `<E>/<T>/<cell>/<id>/`; `mapping.json` (id -> system) is kept away from graders |
| 2 run + trace | `eval/eval_run.py --entry E --framework F --trace` | runs the submission's `run.py` once in the sandbox (1800 s, CPU only, no network) with the tracer; writes `records/run_NNN/evidence.json` and raw traces under `<entry>.observations/run_NNN/trace/` |
| 3 stage | `eval/judge/stage.py --entry E --out BUNDLES` | blind bundle `submission/`, `evidence/`, `index.json` under `BUNDLES/<cell>/<id>`; then `eval/check_anonymity.py --bundle`. Use a neutral `BUNDLES` directory (no model tag, no system name) |
| 4 grade | `eval/judge/judge_agent.py --bundle B --out G [--rubrics DIR] [--tags DIR] [--dry-run] [--force]` | the grading agent; writes `grade.json` (verdicts, scores, usage, hashes, files read). An existing grade directory is refused unless `--force` |
| 1-4 | `eval/judge/drive.py --runs-root R --tag T --systems ... --eval-root E --bundles B --grades G [--rubrics DIR --tags DIR --checklists DIR] [--live --relay-url U --relay-secret S]` | runs steps 1-4 for a campaign; grading is a dry run (prompts written, no call) unless `--live`; resumable; writes `<G>/<T>/drive_summary.json` |
| summary | `eval/judge/summarize.py --eval-root E --grades G --tag T --judge-usage LOG --gen-usage LOG --out SUMMARY.md` | per system x framework tables, "baseline + porting" view, F2 distribution, judge and generation cost |
| validation | `eval/judge/mutate.py --spec S --out DIR [--source-root DIR]` | seeded defects on copies of prepared entries (`mutations/examples.json` shows the spec format) |
| validation run | `eval/judge/validate.py mutate\|run\|stage\|check\|grade\|report --vroot V --spec S --orig-root R --orig-tag T [--live relay args]` | mutants of clean submissions plus a repeat grading of each original, with a check that the judge map and system prompt are byte-identical to the main grading; each phase is resumable |
| failure cause | `eval/judge/failure_cause.py --grade G --bundle B --gen FILE --out OUT` | interface only (builds the request, dry run); not wired into grading |

## Judge map

`make_rubrics.py` modes, each one call (or one read-only agent) per item, validated by code, with one re-ask and at
most two full retries:

- `checklist`: per paper, the algorithm checklist from the line-numbered `paper.md` (`prompts/checklist_api.md`);
  8-25 items, ids `<prefix>1, <prefix>2, ...` with the paper's prefix from `config/checklist_prefixes.json`. Written
  to `--checklists-root` (default `eval/checklists/<paper>.json`).
- `tags`: per paper, labels for each checklist item (`fl_basic` / `algorithm_specific`, strict, paper options,
  any-one-of groups, `na_allowed`) to `rubrics/tags/<paper>.json`.
- `core`: per framework, the framework-integrity criteria from the framework source (`/framework`, read-only) to
  `rubrics/core/<framework>.json`. The grader reads them from `PAPER2FRAME_CORE_ROOT`, else `eval/judge/rubrics/core`.
- `rubric`: per paper x framework, the algorithm-framework rubric (change points, expected reuse, states) from the
  labelled checklist, the core criteria and the framework source, to `rubrics/framework/<paper>_<framework>.json`.

Order: `checklist` -> `tags` -> `core` -> `rubric`. Existing outputs are never overwritten (`--force` rebuilds one;
a rebuilt file changes its hash, so grades made with the old one are out of date). Every judge record stores the
SHA-256 of each prompt and material file it used.

## Judge model

`config/judge.json` holds named profiles (model, provider, effort, max_tokens, prices in USD per million tokens, and
optionally a second rate card above `long_prompt_above_tokens`). `client.py` uses the profile named by
`PAPER2FRAME_JUDGE_PROFILE`, else the file's `default`; `PAPER2FRAME_JUDGE_CONFIG` points to another file of the same
shape. Only provider `anthropic` is implemented. Every grade, label file and rubric records the profile it was made
with, and `drive.py` refuses to resume over grades made by another model or effort (use a separate `--grades` root per
judge). Set the profile for the judge map and for grading separately if they should differ. The paper builds the judge
map with `sonnet55_high` and grades with `haiku55_high`.

Live calls go through the judge relay (`baselines/anthropic_relay.py`), which holds the API key and forces the
profile's model, effort and max_tokens:

```
python baselines/relay_common.py newsecret RELAY_DIR/secret
eval $(python eval/judge/client.py --shell)        # MODEL, EFFORT, MAX_TOKENS of the active profile
ANTHROPIC_API_KEY=... python baselines/anthropic_relay.py --listen PORT --unix RELAY_DIR/relay.sock \
    --secret-file RELAY_DIR/secret --model "$MODEL" --effort "$EFFORT" --max-tokens "$MAX_TOKENS" \
    --log RELAY_DIR/judge_usage.jsonl --run-cap 15
```

Then pass `--live --relay-url http://127.0.0.1:PORT --relay-secret RELAY_DIR/secret`. Each grading attempt is its own
relay run id (`judge.<cell>.<id>.a<k>`), so the relay log has the cost per submission. `--budget-usd` with
`--usage-log` (in `make_rubrics.py` and `drive.py`) stops before the next call once the relay log reaches the budget
(exit 3); `drive.py` also stops after `--api-outage-stop` (default 3) consecutive grades that failed on API errors
only (exit 4); those grades are graded again on the next run.

## Components

- `tracer/obs_trace.py`: `sys.monitoring` tracer (tool id 3), loaded only for `eval_run.py --trace`. Submission code
  gets line events (first hit only); submission files are recognised by path or by content SHA-256 (framework_patch
  files run from the overlay, framework workspace copies of job code). For submission function calls it records which
  configured framework drivers are on the thread's stack; for framework functions, which submission function called
  them. It also records round points, framework failure calls and uncaught exceptions. One append-only
  `trace_<pid>.jsonl` per process.
- `trace_hook.py`: injects the tracer into one `eval_run.py` process by wrapping `pipeline.observer_copy`,
  `pipeline.run_env` and `observe.load_events` in memory (sets `PAPER2FRAME_EVAL_TRACE`, `PAPER2FRAME_EVAL_TRACE_FW`).
- `config/<framework>.json`: per-framework lists for the tracer and the F2 rule (drivers, server drivers, client API,
  component prefixes, official loop API, round points, failure calls, job entry points), written from each framework
  checkout.
- `evidence.py`: merges traces into the evidence summary (executed line ranges, static reachability from the entry
  script, grading scope, driver facts, framework calls from submission code, processes, CPU, rounds completed,
  framework errors) and computes F2 mechanically: `framework_runner`, `own_loop_framework_components`,
  `own_loop_own_comm`, `no_framework` or `unknown` (rules in its docstring).
- `stage.py`: the blind bundle (paths relative to the submission; harness, sandbox and interpreter paths replaced by
  placeholders; run-output lines starting with `RECORD ` removed) and the no-code flag.
- `materials.py`: prompt loading with versions and hashes, output schemas, loading of checklists, labels, core
  criteria and rubrics; rubric ids `F1.<change point>`, `F2`, `F3.<reuse>`, `F4`, `F5.<state>`.
- `client.py`: the judge profile and model client; strict submit tools; every request and response logged to
  `attempt_N/requests.jsonl`.
- `judge_agent.py`: one agent per submission with read-only ListDir/Read/Grep on `/submission`, `/evidence`,
  `/index.json`, `/paper.md`, `/framework`; answer by `submit_grade` with ids as enums; completeness checked by code;
  at most 80 turns, one re-ask, two full re-grades, never merged.
- `scoring.py`: run success, algorithm score, framework score (rules in its docstring).
- `drive.py`, `summarize.py`, `make_rubrics.py`, `mutate.py`, `validate.py`, `failure_cause.py`: see "Steps".

## Scores (summary of `scoring.py`)

- Run success: exit code 0 within the time limit.
- Algorithm score: (correct + 0.5 x partial) / units over required, non-strict checklist items; an any-one-of group
  counts as one unit with its best member's verdict; `n/a` counts only for items labelled `na_allowed`, else as
  missing. Strict items and algorithm-specific items are also reported separately.
- Framework score (0-1, a 0-5 rule divided by 5): 0 when F2 is `no_framework` or `own_loop_own_comm`, or when the
  submission changes existing framework lines and the judge's core check says `core_damaged`; otherwise 5 minus one
  per issue (F2 own loop with framework components, F1 component elsewhere, F4 unnecessary edit, F5 simulation only)
  minus a reuse loss from F3, at least 1, capped at 3 when a change point is outside the framework and at 1 for an own
  round loop.
- F2 for scoring: the trace's category when the run exited 0, else the judge's reading; a disagreement is a flag.
- Framework-free cells (published baselines, framework `none`) are not graded by default; `GRADE_STANDALONE=1`
  (or `--grade-standalone` / `--include-standalone`) includes them, graded on the checklist only.

## Environment variables

| variable | used by | meaning |
|---|---|---|
| `PAPER2FRAME_JUDGE_PROFILE` | `client.py` | judge profile name in `config/judge.json` (default: the file's `default`) |
| `PAPER2FRAME_JUDGE_CONFIG` | `client.py` | another judge profile file |
| `PAPER2FRAME_CORE_ROOT` | `materials.py` | directory of the framework core criteria (default `eval/judge/rubrics/core`) |
| `PAPER2FRAME_FRAMEWORKS_CONFIG` | `materials.py`, `scoring.py` | framework registry (default `paper2frame/frameworks.json`) |
| `RUNS_ROOT`, `EVAL_ROOT` | `prepare.py`, `check_anonymity.py` | default runs root and eval root |
| `CAMPAIGN_ROOT`, `WORK_ROOT`, `MAPS_ROOT`, `MAPS_BASE` | `prepare.py`, `check_anonymity.py` | further campaign roots anonymised as generation paths |
| `GRADE_STANDALONE` | `prepare.py`, `drive.py`, `summarize.py` | `1` includes framework-free cells |

## Known limits

- A submission that subclasses a framework driver and overrides `run` is not seen as driven by the framework (its own
  `run` is submission code).
- Per-process CPU from the trace misses processes killed by SIGKILL; `cpu_s_harness` (RUSAGE_CHILDREN) is the number
  to report.
- `--trace` depends on the names `pipeline.observer_copy`, `pipeline.run_env` and `observe.load_events`; a rename
  fails with an AttributeError.
- Mutations keep the line's comments (e.g. a flipped sign under the paper's formula in a comment), which can make a
  seeded defect easier to detect.
