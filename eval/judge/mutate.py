"""Seeded-defect toolkit for validating the judge: apply one named mutation, specified by hand per submission (file,
line, exact text), to a copy of a prepared entry. The source entry is never changed.

  python eval/judge/mutate.py --spec mutations/examples.json --out <eval root>/<tag> [--source-root DIR] [--only m001]

Spec: a JSON list of
  {"id": "m001", "source_entry": "<eval root>/<tag>/<cell>/<id>" (or "source": {"cell": ..., "system": ...} with
   --source-root), "mutation": "<name>", "file": "<path in submission/>",
   "line": N, ... mutation fields ..., "expected_items": ["S6", ...], "expected_framework": ["F2", ...],
   "expected_effect": "one sentence"}
Mutations (all line-anchored; the line's current text must contain the given text, else nothing is written):
  sign_flip      "old" -> "new" on the line (e.g. "- c_i[n] + c[n]" -> "+ c_i[n] - c[n]")
  detach         wrap "expr" on the line as (expr).detach()
  state_reset    insert "stmt" before the line, at the line's indentation (e.g. resetting a persistent state each round)
  drop_sent      "old" -> "new" on the line, or "delete": true to delete the line (a value no longer sent; with "old",
                 the line must contain it)
  wrong_weights  "old" -> "new" on the line
  own_loop       replace lines line..end_line with "new_text" (re-indented to the first line's indentation), e.g. a
                 framework runner call replaced by a hand-written round loop
No comment or marker is added to the code (a grader must not see which line was seeded). The mutated entry gets a
new random id under <out>/<cell>/ (submission/, meta.json, file_order.json copied from the source with the same
ranks); what was seeded is written only to <out>/mutations.json (graders never get it), with a unified diff and
whether the mutated file still compiles. The mutated entry is then run (eval_run.py --trace), staged and graded like
any other entry.
"""
import argparse
import difflib
import json
import secrets
import shutil
import sys
from pathlib import Path

NAMES = ("sign_flip", "detach", "state_reset", "drop_sent", "wrong_weights", "own_loop")


class MutationError(Exception):
    pass


def indent_of(line):
    return line[:len(line) - len(line.lstrip())]


def apply(lines, spec):
    """New list of lines (each with its newline) after the mutation; raises MutationError when the anchor is wrong."""
    name, i = spec["mutation"], int(spec["line"]) - 1
    if name not in NAMES:
        raise MutationError(f"unknown mutation {name}")
    if not 0 <= i < len(lines):
        raise MutationError(f"line {spec['line']} is outside the file ({len(lines)} lines)")
    cur = lines[i]
    out = list(lines)
    if name in ("sign_flip", "wrong_weights") or (name == "drop_sent" and not spec.get("delete")):
        if spec["old"] not in cur:
            raise MutationError(f"line {spec['line']} does not contain {spec['old']!r}: {cur.rstrip()!r}")
        out[i] = cur.replace(spec["old"], spec["new"], 1)
    elif name == "drop_sent":
        if spec.get("old") and spec["old"] not in cur:  # optional anchor check for a deleted line
            raise MutationError(f"line {spec['line']} does not contain {spec['old']!r}: {cur.rstrip()!r}")
        del out[i]
    elif name == "detach":
        if spec["expr"] not in cur:
            raise MutationError(f"line {spec['line']} does not contain {spec['expr']!r}")
        out[i] = cur.replace(spec["expr"], f"({spec['expr']}).detach()", 1)
    elif name == "state_reset":
        out.insert(i, indent_of(cur) + spec["stmt"].strip() + "\n")
    elif name == "own_loop":
        j = int(spec["end_line"])
        if not i < j <= len(lines):
            raise MutationError("end_line must be after line and inside the file")
        if spec.get("first_line_contains") and spec["first_line_contains"] not in cur:
            raise MutationError(f"line {spec['line']} does not contain {spec['first_line_contains']!r}")
        ind = indent_of(cur)
        new = [ind + l + "\n" if l.strip() else "\n" for l in __import__("textwrap").dedent(spec["new_text"]).splitlines()]
        out[i:j] = new
    if out == lines:
        raise MutationError("the mutation changed nothing")
    return out


def resolve_source(spec, source_root):
    """The source entry: "source_entry" (a path), or "source": {"cell", "system"} looked up in <source_root>/mapping.json
    (the newest entry of that system and cell that is not superseded)."""
    if spec.get("source_entry"):
        return Path(spec["source_entry"]).resolve()
    if not source_root:
        raise MutationError("a 'source' spec needs --source-root (the eval root/<tag> with mapping.json)")
    mapping = json.loads((Path(source_root) / "mapping.json").read_text())
    want = spec["source"]
    hits = [g for g, m in mapping.items() if m["cell"] == want["cell"] and m["system"] == want["system"]
            and not m.get("superseded")]
    if len(hits) != 1:
        raise MutationError(f"{want}: {len(hits)} entries in mapping.json")
    return (Path(source_root) / want["cell"] / hits[0]).resolve()


def mutate(spec, out_root, source_root=None):
    src = resolve_source(spec, source_root)
    meta = json.loads((src / "meta.json").read_text())
    rel = spec["file"]
    f = src / "submission" / rel
    lines = f.read_text().splitlines(keepends=True)
    new = apply(lines, spec)
    gid = secrets.token_hex(3)
    dest = Path(out_root) / meta["cell"] / gid
    while dest.exists():
        gid = secrets.token_hex(3)
        dest = Path(out_root) / meta["cell"] / gid
    dest.mkdir(parents=True)
    shutil.copytree(src / "submission", dest / "submission", symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    (dest / "submission" / rel).write_text("".join(new))
    shutil.copystat(f, dest / "submission" / rel)
    for name in ("meta.json", "file_order.json"):
        if (src / name).is_file():
            shutil.copy2(src / name, dest / name)
    try:
        compile("".join(new), rel, "exec", dont_inherit=True)
        compiles = True
    except SyntaxError as exc:
        compiles = f"SyntaxError: {exc}"
    diff = "".join(difflib.unified_diff(lines, new, f"a/{rel}", f"b/{rel}"))
    return gid, {**spec, "source_entry": str(src), "new_entry": str(dest), "cell": meta["cell"], "diff": diff, "compiles": compiles}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True, help="eval root/<tag> of the mutated entries (mutations.json goes here)")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--source-root", default=None, help="eval root/<tag> with mapping.json, for specs that name a "
                    "source by cell and system")
    a = ap.parse_args()
    specs = [s for s in json.loads(Path(a.spec).read_text()) if not a.only or s["id"] in a.only]
    book_p = Path(a.out) / "mutations.json"
    book = json.loads(book_p.read_text()) if book_p.is_file() else {}
    for s in specs:
        try:
            gid, rec = mutate(s, a.out, a.source_root)
        except (MutationError, KeyError, OSError) as exc:
            print(f"NOT APPLIED {s.get('id')}: {exc}")
            continue
        book[gid] = rec
        book_p.parent.mkdir(parents=True, exist_ok=True)
        book_p.write_text(json.dumps(book, indent=1))
        print(f"{s['id']}: {s['mutation']} {s['file']}:{s['line']} -> {rec['cell']}/{gid} (compiles: {rec['compiles']})")
        print(rec["diff"])


if __name__ == "__main__":
    main()
