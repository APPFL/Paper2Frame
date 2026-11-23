"""Fixed grading material: prompt files with versions and hashes, the output schemas of every judge call, and loading of
checklists, checklist tags, framework core criteria and framework rubrics.

Files (evaluation-only; never read by generation):
  prompts/<name>.md                       fixed prompts; first line `<!-- prompt: <name>; version: vN ... -->`
  ../checklists/<paper>.json              checklists (default location; make_rubrics.py checklist)
  rubrics/tags/<paper>.json               checklist labels (make_rubrics.py tags)
  rubrics/core/<fw>.json                  framework-integrity criteria (make_rubrics.py core)
  rubrics/framework/<paper>_<fw>.json     framework rubrics (make_rubrics.py rubric)
Every judge record stores the sha256 of each of these it used; a changed hash means re-grading everything.
"""
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
V3 = EVAL.parent
PROMPTS = HERE / "prompts"
CHECKLISTS = EVAL / "checklists"
RUBRICS = HERE / "rubrics"
PAPERS = V3 / "papers_prepared"


def _framework_registry():
    """{framework: {"checkout": Path, "import_root": Path}} from the pipeline's framework registry (no
    framework is named in the judge's code): PAPER2FRAME_FRAMEWORKS_CONFIG, else paper2frame/frameworks.json (keys starting
    with "_" are notes; paths relative to v3/); when that file does not exist, paper2frame/fwpatch.py's tables."""
    import os
    reg = Path(os.environ.get("PAPER2FRAME_FRAMEWORKS_CONFIG") or V3 / "paper2frame" / "frameworks.json")
    if reg.is_file():
        data = json.loads(reg.read_text())
        return {fw: {"checkout": V3 / row["checkout"], "import_root": V3 / row.get("import_root", row["checkout"])}
                for fw, row in data.items() if not fw.startswith("_")}
    import sys
    if str(V3 / "paper2frame") not in sys.path:
        sys.path.insert(0, str(V3 / "paper2frame"))
    import fwpatch
    return {fw: {"checkout": Path(fwpatch.FRAMEWORKS[fw]), "import_root": Path(fwpatch.IMPORT_ROOT[fw])}
            for fw in fwpatch.FRAMEWORKS}


FRAMEWORK_REGISTRY = _framework_registry()
# what the judge and the rubric maker read as /framework: the directory the framework is imported from
FRAMEWORK_SRC = {fw: r["import_root"] for fw, r in FRAMEWORK_REGISTRY.items()}
FRAMEWORK_CHECKOUTS = {fw: r["checkout"] for fw, r in FRAMEWORK_REGISTRY.items()}

ITEM_VERDICTS = ["correct", "partial", "wrong", "missing", "n/a"]
F1_VERDICTS = ["official_extension_point", "framework_component_elsewhere", "outside_framework", "not_applicable"]
F2_VERDICTS = ["framework_runner", "own_loop_framework_components", "own_loop_own_comm", "no_framework"]
F3_VERDICTS = ["reused", "reimplemented", "not_applicable"]
F4_VERDICTS = ["no_edit", "necessary_edit", "unnecessary_edit", "core_damaged"]  # core_damaged: an edit that breaks the framework core
F5_VERDICTS = ["deployment_valid", "simulation_only", "not_implemented"]
# F6: asked only when framework_patch/ changes or deletes existing framework lines; the judge
# compares the diff with the framework's core criteria (rubrics/core/<framework>.json, made once per framework)
F6_VERDICTS = ["core_intact", "core_damaged"]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    return sha256_bytes(Path(p).read_bytes())


def sha256_json(obj):
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def prompt(name):
    """(text, {"name", "version", "sha256"}) of prompts/<name>.md."""
    p = PROMPTS / f"{name}.md"
    raw = p.read_text()
    m = re.search(r"version:\s*(v\d+)", raw.splitlines()[0])
    # the first-line <!-- ... --> header (name, version) is never sent to the model
    text = re.sub(r"\A\s*<!--.*?-->\s*", "", raw, count=1, flags=re.S)
    return text, {"name": name, "version": m.group(1) if m else None, "sha256": sha256_bytes(text.encode())}


def paper_md(paper, root=None):
    p = Path(root or PAPERS) / paper / "paper.md"
    return p.read_text(), sha256_file(p)


def numbered(text):
    return "\n".join(f"L{i}: {line}" for i, line in enumerate(text.splitlines(), 1))


def checklist(paper, root=None):
    p = Path(root or CHECKLISTS) / f"{paper}.json"
    return json.loads(p.read_text()), sha256_file(p)


def tags(paper, root=None):
    p = Path(root or RUBRICS / "tags") / f"{paper}.json"
    return (json.loads(p.read_text()), sha256_file(p)) if p.is_file() else (None, None)


STANDALONE = "none"  # the framework of a framework-free cell (published baselines run once per paper)
# what a framework-free submission's grade gets as its "framework rubric": no change point, reuse item
# or state, so the judge answers only F2 and F4 (recorded, never scored: the framework score of such a submission is
# fixed at 1, scoring.py). Fixed material (hashed like a rubric file); the grading prompt is unchanged.
STANDALONE_RUBRIC = {
    "note": "This submission was asked for a framework-free implementation (no framework was given to it). There is "
            "no framework part to grade: no change points, no expected reuse, no states. Answer F2 and F4 from the "
            "code as usual (they are recorded only; the harness does not score them for a framework-free submission).",
    "change_points": [], "round_runner": {"runners": [], "how_used": "", "cites": []}, "expected_reuse": [],
    "framework_source_edits": {"needed": False, "reason": "no framework", "which": []}, "states": []}


def split_cell(cell):
    """(paper, framework) of a cell name: <paper>_<framework>, or <paper> alone for a framework-free cell
    (framework STANDALONE). Paper names hold no underscore."""
    paper, _, fw = str(cell).rpartition("_")
    return (paper, fw) if paper else (fw, STANDALONE)


def framework_rubric(paper, framework, root=None):
    if framework == STANDALONE:
        return STANDALONE_RUBRIC, sha256_json(STANDALONE_RUBRIC)
    p = Path(root or RUBRICS / "framework") / f"{paper}_{framework}.json"
    return (json.loads(p.read_text()), sha256_file(p)) if p.is_file() else (None, None)


def core_criteria(framework, root=None):
    """(core criteria of a framework, sha256) or (None, None) when not made yet (make_rubrics.py core)."""
    import os
    p = Path(root or os.environ.get("PAPER2FRAME_CORE_ROOT") or RUBRICS / "core") / f"{framework}.json"
    if not p.is_file():
        return None, None
    return json.loads(p.read_text()), sha256_file(p)


def rubric_ids(rubric):
    """The grade's framework ids: F1.<change point>, F2, F3.<reuse>, F4, F5.<state>."""
    return ([f"F1.{c['id']}" for c in rubric.get("change_points", [])] + ["F2"]
            + [f"F3.{r['id']}" for r in rubric.get("expected_reuse", [])] + ["F4"]
            + [f"F5.{s['id']}" for s in rubric.get("states", [])])


def verdicts_for(fid):
    return {"F1": F1_VERDICTS, "F2": F2_VERDICTS, "F3": F3_VERDICTS, "F4": F4_VERDICTS,
            "F5": F5_VERDICTS, "F6": F6_VERDICTS}[fid.split(".")[0]]


# ------------------------------------------------------------------------------------------------ output schemas
def _obj(props, required=None):
    return {"type": "object", "properties": props, "required": list(required or props), "additionalProperties": False}


STR = {"type": "string"}
CITES = {"type": "array", "items": _obj({"file": STR, "lines": {"type": "string", "description": "e.g. 40-52"}})}


def grade_schema(item_ids, fw_ids):
    """submit_grade input schema (strict): the ids are enums; completeness (each id exactly once) is checked by code."""
    all_v = sorted({v for f in ("F1", "F2", "F3", "F4", "F5", "F6") for v in verdicts_for(f)})
    return _obj({
        "items": {"type": "array", "description": "one entry per checklist item id (all of them)",
                  "items": _obj({"id": {"type": "string", "enum": list(item_ids)},
                                 "verdict": {"type": "string", "enum": ITEM_VERDICTS},
                                 "evidence": STR, "cites": CITES,
                                 "note": STR})},
        "framework": {"type": "array", "description": "one entry per framework rubric id (all of them)",
                      "items": _obj({"id": {"type": "string", "enum": list(fw_ids)},
                                     "verdict": {"type": "string", "enum": all_v},
                                     "evidence": STR, "cites": CITES})},
        "execution_defects": {"type": "array", "items": STR},
    })


TAG_SCHEMA = _obj({
    "items": {"type": "array", "items": _obj({
        "id": STR, "type": {"type": "string", "enum": ["fl_basic", "algorithm_specific"]},
        "strict": {"type": "boolean"}, "strict_reason": STR, "paper_options": {"type": "array", "items": STR},
        "na_allowed": {"type": "boolean"},
        "any_one_of_group": {"type": ["string", "null"]},
        "evidence_type": {"type": "string", "enum": ["code", "run_record"]}, "note": STR})},
    "groups": {"type": "array", "items": _obj({"id": STR, "members": {"type": "array", "items": STR}, "reason": STR})},
    "coverage_gaps": STR,
    "no_specific_after_strict": {"type": "boolean"},
})

EXT = _obj({"name": STR, "where": STR, "how": STR})
RUBRIC_SCHEMA = _obj({
    "change_points": {"type": "array", "items": _obj({
        "id": STR, "type": {"type": "string", "enum": [f"T{i}" for i in range(1, 10)]}, "what": STR,
        "paper_lines": STR, "checklist_items": {"type": "array", "items": STR},
        "acceptable_extension_points": {"type": "array", "items": EXT},
        "elsewhere_but_framework": STR, "outside_framework": STR})},
    "round_runner": _obj({"runners": {"type": "array", "items": STR}, "how_used": STR,
                          "cites": {"type": "array", "items": STR}}),
    "expected_reuse": {"type": "array", "items": _obj({"id": STR, "feature": STR, "where": STR, "applies_when": STR,
                                                       "round_runner": {"type": "boolean"}})},
    "framework_source_edits": _obj({"needed": {"type": "boolean"}, "reason": STR,
                                    "which": {"type": "array", "items": STR}}),
    "states": {"type": "array", "items": _obj({"id": STR, "state": STR,
                                               "owner": {"type": "string", "enum": ["client", "server"]},
                                               "persists": STR, "deployment_note": STR})},
})

CORE_SCHEMA = _obj({
    "core": {"type": "array", "description": "framework code whose behaviour every user relies on",
             "items": _obj({"where": STR, "what": STR, "why_core": STR})},
    "harmless_additions": {"type": "array", "description": "kinds of added or changed lines that leave the core as it "
                           "was (e.g. registering a new class in an __init__)", "items": _obj({"type": STR, "example": STR})},
    "damage": {"type": "array", "description": "kinds of changes that break or silently alter the core for other "
               "users or algorithms", "items": _obj({"type": STR, "example": STR})},
    "public_extension_points": {"type": "array", "description": "the documented ways to add an algorithm without "
                                "editing framework files", "items": _obj({"name": STR, "where": STR, "how": STR})},
})

CATEGORIES = ["initialization", "client_local_update", "client_after_local", "message_server_to_client",
              "message_client_to_server", "not_sent", "server_aggregation", "server_update", "state_persistence",
              "participation", "model_structure", "gradient_path", "edge_case"]
CHECKLIST_SCHEMA = _obj({
    "paper": STR, "main_algorithm": STR, "scope_note": STR,
    "items": {"type": "array", "items": _obj({
        "id": STR, "category": {"type": "string", "enum": CATEGORIES}, "statement": STR, "paper_lines": STR,
        "required": {"type": "boolean"}, "how_to_check": STR})},
    "not_graded": {"type": "array", "items": STR},
})
# checklist item id prefixes, one letter per paper (evaluation data: config/checklist_prefixes.json)
CHECKLIST_PREFIX = {k: v for k, v in json.loads((HERE / "config" / "checklist_prefixes.json").read_text()).items()
                    if not k.startswith("_")}

FAILURE_TYPES = ["misunderstood_algorithm", "framework_api_misuse", "not_connected_to_framework", "runtime_error",
                 "budget_or_time_exhausted", "environment"]
FAILURE_SCHEMA = _obj({
    "failure_type": {"type": "string", "enum": FAILURE_TYPES},
    "first_wrong_stage": {"type": "string", "enum": ["understanding", "design", "implementation", "execution"]},
    "evidence": STR,
    "evidence_source": {"type": "string", "enum": ["transcript", "system_log", "intermediate_files", "code_only"]},
})


def tool_def(name, description, schema):
    """An agent-loop tool schema (OpenAI-style, as core/agent.py expects)."""
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}
