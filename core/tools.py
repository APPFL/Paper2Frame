"""Tools with enforced read/write roots.

Reads are allowed under `read_roots`; writes only under `write_roots`. Extra,
stage-specific tools (e.g. RunPython, Decide) are registered as Python callables
with a JSON schema. Every output is clipped so a single call cannot flood the
context.
"""

import fnmatch
import json
import os
import re
from pathlib import Path

MAX_OUT = 12000
# What the harness reads of one file for a tool call (a script can leave a file of any size in the run directory):
# Read shows lines from the first READ_LIMIT bytes, Grep searches the first GREP_FILE_LIMIT bytes of each file and at
# most GREP_TOTAL_LIMIT bytes in all, Edit/EditLines refuse a file larger than EDIT_LIMIT.
READ_LIMIT = 32 << 20
GREP_FILE_LIMIT, GREP_TOTAL_LIMIT = 8 << 20, 256 << 20
EDIT_LIMIT = 8 << 20


def _read_capped(path, limit):
    """(text, truncated): at most `limit` bytes of a regular file, opened without blocking (a pipe is refused)."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as fh:
        import stat as _stat
        if not _stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            raise OSError(f"{path} is not a regular file")
        data = fh.read(limit + 1)
    return data[:limit].decode("utf-8", errors="replace"), len(data) > limit


def clip(text, limit=MAX_OUT):
    text = str(text)
    if len(text) <= limit:
        return text
    head = text[: limit // 2]
    tail = text[-limit // 2:]
    return f"{head}\n... [{len(text) - limit} characters omitted] ...\n{tail}"


# A read-only call repeated with the same arguments gets a note from the REPEAT_NOTE_AT-th time on.
REPEAT_TOOLS = {"Read", "Grep", "ListDir"}
REPEAT_NOTE_AT = 3
# The separator between a line number and the line in Read and EditLines answers. Generation agents (agent_feedback)
# get a tab (cat -n style), so that a model does not count the separator as the line's indentation. The judge gets two
# spaces (eval/judge/judge_agent.py parses them).
NUM_SEP = {False: "  ", True: "\t"}

# Common alternative argument names models use; mapped to this toolbox's names before dispatch.
ALIASES = {
    "Read": {"line_start": "start_line", "start": "start_line", "offset": "start_line", "from_line": "start_line",
             "line": "start_line", "begin_line": "start_line", "lines": "num_lines", "limit": "num_lines",
             "n_lines": "num_lines", "count": "num_lines", "max_lines": "num_lines", "line_count": "num_lines",
             "file": "path", "file_path": "path", "filename": "path", "line_end": "end_line", "end": "end_line",
             "to_line": "end_line"},
    "Grep": {"regex": "pattern", "query": "pattern", "include": "glob", "file_pattern": "glob", "glob_pattern": "glob",
             "dir": "path", "directory": "path", "file": "path", "file_path": "path"},
    "ListDir": {"max_depth": "depth", "dir": "path", "directory": "path"},
    "Write": {"file": "path", "file_path": "path", "text": "content"},
    "Append": {"file": "path", "file_path": "path", "text": "content"},
    "Edit": {"file": "path", "file_path": "path", "old_string": "old", "new_string": "new", "old_text": "old",
             "new_text": "new"},
    "EditLines": {"file": "path", "file_path": "path", "line_start": "start_line", "line_end": "end_line",
                  "start": "start_line", "end": "end_line", "text": "new", "content": "new"},
}


def _norm(line):
    """A line without the spelling differences models make when they recall it: math delimiters, emphasis marks,
    backslash-escapes and spacing."""
    t = str(line)
    for x in ("\\(", "\\)", "\\[", "\\]", "$", "**", "*", "`", "\u202f", "\u00a0"):
        t = t.replace(x, "")
    return re.sub(r"\s+", " ", t).strip()


def _same_line(current, given):
    """first_line check of EditLines: equal after normalisation, or nearly equal (protects against editing a file that
    changed, without failing on a recalled spelling of the same line)."""
    import difflib
    a, b = _norm(current), _norm(given)
    if a == b:
        return True
    return bool(a) and bool(b) and difflib.SequenceMatcher(None, a, b).ratio() >= 0.9


def _schema(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}


class ToolBox:
    def __init__(self, read_roots, write_roots, extra=None, allow_write=True, required=None, agent_feedback=False):
        # agent_feedback: the extra tool answers for generation agents (a note on a repeated read-only call, "does not
        # exist" for a missing Grep/ListDir path, an invalid regular expression searched as plain text). The generation
        # pipeline turns it on (paper2frame/pipeline.py Run.stage, every generation arm); the judge's tool box keeps
        # the default (off).
        self.agent_feedback = agent_feedback
        self.read_roots = [Path(p).resolve() for p in read_roots]
        self.write_roots = [Path(p).resolve() for p in write_roots]
        self.deny_write = []  # paths inside a write root that stay read-only (e.g. harness run records)
        self.extra = extra or {}
        self.allow_write = allow_write
        self.finished = False
        self.finish_summary = ""
        self.writes = []
        # required(): list of output files that must exist before Finish is accepted (existence only)
        self.required = required
        self.after_tool = None  # optional callable(name, args, output) -> extra note for the model
        # optional callable(path, mode) -> sentence explaining why a path is not open yet (phase order, not permission)
        self.path_note = None
        # (root, sentence) pairs: a refused write inside root gets that sentence, the same for every arm
        # (paper2frame/pipeline.py Run.stage: the framework checkout -> the task's framework_patch convention)
        self.write_notes = []

    # ------------------------------------------------------------- policy
    def _inside(self, path, roots):
        p = Path(path).resolve()
        return any(p == r or r in p.parents for r in roots)

    def _writable(self, path):
        return self._inside(path, self.write_roots) and not self._inside(path, self.deny_write)

    def _readable(self, path):
        return self._inside(path, self.read_roots) or self._inside(path, self.write_roots)

    def _denied(self, path, mode):
        roots = self.read_roots + self.write_roots if mode == "read" else self.write_roots
        msg = f"ERROR: {path} is not {'readable' if mode == 'read' else 'writable'} now."
        if mode == "write" and self._inside(path, self.deny_write):
            return msg + " It is kept by the harness (run records and decisions are written only by the harness)."
        shared = [note for root, note in self.write_notes if mode == "write" and self._inside(path, [root])]
        extra = self.path_note(path, mode) if self.path_note else None
        if extra:
            return " ".join([msg, *shared, extra])
        return " ".join([msg, *shared, f"{'Readable' if mode == 'read' else 'Writable'} now: {[str(r) for r in roots]}."])

    # ------------------------------------------------------------- schemas
    def schemas(self):
        return self._all_schemas()

    def _all_schemas(self):
        s = [
            _schema("Read", "Read a text file with line numbers. Use start_line/num_lines for long files.",
                    {"path": {"type": "string"}, "start_line": {"type": "integer"}, "num_lines": {"type": "integer"}},
                    ["path"]),
            _schema("Grep", "Regex search in files under a directory (or one file). Returns path:line: text.",
                    {"pattern": {"type": "string"}, "path": {"type": "string"},
                     "glob": {"type": "string", "description": "file name filter such as *.py"}},
                    ["pattern", "path"]),
            _schema("ListDir", "List a directory (non-recursive unless depth > 1).",
                    {"path": {"type": "string"}, "depth": {"type": "integer"}}, ["path"]),
        ]
        if self.allow_write:
            s += [
                _schema("Write", "Create or overwrite a file (inside the writable directories only).",
                        {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
                _schema("Append", "Append text to the end of a writable file (creates it if missing). Use it to write "
                        "long files in several parts.",
                        {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
                _schema("Edit", "Replace one exact, unique substring in a writable file.",
                        {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                        ["path", "old", "new"]),
                _schema("EditLines", "Replace lines start_line..end_line (1-based, inclusive, as shown by Read) of a "
                        "writable file with new text. first_line must equal the current text of start_line (stripped), "
                        "which protects against editing a file that changed since you read it.",
                        {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"},
                         "first_line": {"type": "string"}, "new": {"type": "string"}},
                        ["path", "start_line", "end_line", "first_line", "new"]),
            ]
        for name, (fn, schema) in self.extra.items():
            s.append(schema)
        s.append(_schema("Finish", "Call once when the task is complete, with a short summary.",
                         {"summary": {"type": "string"}}, ["summary"]))
        return s

    # ------------------------------------------------------------- dispatch
    def _abs(self, path):
        """Relative paths are taken relative to the first writable directory (else the first readable one),
        never to the process working directory."""
        p = Path(str(path)).expanduser()
        if not p.is_absolute():
            base = (self.write_roots or self.read_roots)[0]
            if base.suffix:  # a file root (phase-limited writing): relative to its directory
                base = base.parent
            p = base / p
        return str(p)

    def _normalise(self, name, args):
        """Map alternative argument names; drop unknown optional ones (reported back so the model learns the names)."""
        if not isinstance(args, dict):
            return args, ""
        aliases = ALIASES.get(name, {})
        out = {}
        for k, v in args.items():
            k2 = aliases.get(k, k)
            if k2 not in out:
                out[k2] = v
        if name == "Read" and "end_line" in out:  # a line range: turn the end into a count
            try:
                out.setdefault("num_lines", int(out["end_line"]) - int(out.get("start_line", 1)) + 1)
            except (TypeError, ValueError):
                pass
            out.pop("end_line")
        known = None
        for sch in self._all_schemas():
            if sch["function"]["name"] == name:
                known = set(sch["function"]["parameters"]["properties"])
        dropped = sorted(k for k in out if known is not None and k not in known)
        for k in dropped:
            out.pop(k)
        note = (f"\n(ignored unknown arguments {dropped}; {name} accepts {sorted(known)})" if dropped else "")
        return out, note

    def execute(self, name, args):
        args, note = self._normalise(name, args)
        out = self._execute(name, args)
        if self.agent_feedback and name in REPEAT_TOOLS and isinstance(out, str):  # repeated call
            try:
                key = (name, json.dumps(args, sort_keys=True, default=str))
            except (TypeError, ValueError):
                key = None
            if key is not None:
                seen = getattr(self, "_calls_seen", None)
                if seen is None:
                    seen = self._calls_seen = {}
                # {key: (count, len(self.writes) at the last such call)}; a file tool write at or under
                # the call's path since that call starts the count again (its result may have changed)
                count, mark = seen.get(key, (0, len(self.writes)))
                if count and self._written_since(args.get("path") if isinstance(args, dict) else None, mark):
                    count = 0
                count += 1
                seen[key] = (count, len(self.writes))
                if count >= REPEAT_NOTE_AT:
                    note += (f"\n(This exact {name} call has now been made {count} times in this conversation; "
                             "its result does not change. Use what it returned, or look elsewhere.)")
        return out + note if note and isinstance(out, str) else out

    def _written_since(self, path, mark):
        """Whether a file tool wrote `path`, or a file under it, after the first `mark` entries of self.writes."""
        if path is None:
            return bool(self.writes[mark:])
        try:
            p = Path(self._abs(path)).resolve()
        except (OSError, ValueError, RuntimeError):
            return bool(self.writes[mark:])
        for w in self.writes[mark:]:
            q = Path(w).resolve()
            if q == p or p in q.parents:
                return True
        return False

    def _execute(self, name, args):
        if isinstance(args, dict) and "path" in args:
            args = dict(args, path=self._abs(args["path"]))
        try:
            if name == "Read":
                return self._read(**args)
            if name == "Grep":
                return self._grep(**args)
            if name == "ListDir":
                return self._list(**args)
            if name == "Write" and self.allow_write:
                return self._write(**args)
            if name == "Append" and self.allow_write:
                return self._append(**args)
            if name == "Edit" and self.allow_write:
                return self._edit(**args)
            if name == "EditLines" and self.allow_write:
                return self._edit_lines(**args)
            if name == "Finish":
                missing = self.required() if self.required else []
                if missing:
                    return ("Finish not accepted yet: " + "; ".join(missing) + ".")
                self.finished = True
                self.finish_summary = args.get("summary", "")
                return "finished"
            if name in self.extra:
                return clip(self.extra[name][0](**args))
            return f"ERROR: unknown tool {name}"
        except TypeError as exc:
            accepted = next((sorted(sch["function"]["parameters"]["properties"]) for sch in self._all_schemas()
                             if sch["function"]["name"] == name), [])
            return f"ERROR: bad arguments for {name}: {exc}. {name} accepts {accepted}"
        except Exception as exc:
            return f"ERROR: {type(exc).__name__}: {exc}"

    # ------------------------------------------------------------- tools
    def _read(self, path, start_line=1, num_lines=400):
        if not self._readable(path):
            return self._list(path) if Path(path).is_dir() else self._denied(path, "read")
        p = Path(path)
        if p.is_dir():
            return self._list(path)
        if p.exists() and not p.is_file():  # e.g. a named pipe a script left: reading it would block the harness
            return f"ERROR: {path} is not a regular file"
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".pdf"}:
            return (f"{path} is an image or PDF file, which this model cannot view. Use the figure caption and "
                    "the surrounding text in paper.md instead.")
        text, cut = _read_capped(p, READ_LIMIT)
        lines = text.splitlines()
        if cut and lines:  # the last line may be cut in the middle: drop it
            lines = lines[:-1]
        start = max(1, int(start_line))
        end = min(len(lines), start + max(1, min(int(num_lines), 800)) - 1)
        out, size, last = [], 0, start - 1
        for i in range(start, end + 1):  # whole lines only, never a cut in the middle
            row = f"{i:5d}{NUM_SEP[bool(self.agent_feedback)]}{lines[i - 1]}"
            if out and size + len(row) + 1 > MAX_OUT:
                break
            out.append(row)
            size += len(row) + 1
            last = i
        more = ""
        if last < len(lines):
            more = f"\n[shown lines {start}-{last} of {len(lines)}; continue with start_line={last + 1}]"
        if cut:
            more += (f"\n[the file is larger than {READ_LIMIT} bytes; only its first {len(lines)} lines can be "
                     "read with this tool]")
        return "\n".join(out) + more

    def _roots_below(self, path):
        """Readable roots that lie inside `path` (for a directory that is not readable itself)."""
        p = Path(path).resolve()
        return sorted({r for r in self.read_roots + self.write_roots if p in r.parents}, key=str)

    def _partial(self, path, fn):
        """A search or listing of a directory that is not readable itself: run it on the readable roots beneath it
        only, and say so; a path with no readable root beneath it is denied."""
        below = [r for r in self._roots_below(path) if r.exists()]
        if not below or not Path(path).is_dir():
            return None
        parts = [fn(str(r)) for r in below]
        note = (f"[{path} itself is not readable; only the readable paths under it were searched: "
                + ", ".join(str(r) for r in below) + "]")
        return clip(note + "\n" + "\n".join(x for x in parts if x and x != "no matches") if any(
            x and x != "no matches" for x in parts) else note + "\nno matches")

    def _grep(self, pattern, path, glob=None):
        if not self._readable(path):
            partial = self._partial(path, lambda r: self._grep(pattern, r, glob))
            return partial if partial is not None else self._denied(path, "read")
        root = Path(path)
        literal = ""
        if not self.agent_feedback:  # the judge: an invalid pattern raises
            rx = re.compile(pattern)
        elif not root.exists():  # say so (not "no matches", as for an existing empty directory)
            return f"ERROR: {path} does not exist"
        else:
            try:
                rx = re.compile(pattern)
            except re.error as exc:  # an invalid regular expression is searched as plain text
                rx = re.compile(re.escape(pattern))
                literal = (f"\n[{pattern!r} is not a valid regular expression ({exc}); it was searched as plain "
                           "text. Escape special characters such as ( ) [ ] . * + ? to search for them literally.]")
        if root.is_file():
            files = [root]
        else:  # never follows a symbolic link to a directory; every file is checked where it really is
            files = []
            for d, dirs, names in os.walk(root, followlinks=False):
                dirs[:] = [x for x in dirs if x != "__pycache__"]
                files += [Path(d, n) for n in names]
        hits, budget, skipped, partial = [], GREP_TOTAL_LIMIT, 0, 0
        for f in sorted(files):
            if "__pycache__" in f.parts or f.suffix in {".pyc", ".pt", ".png", ".pdf", ".zip"}:
                continue
            if glob and not fnmatch.fnmatch(f.name, glob):
                continue
            if not self._readable(f) or not f.is_file():  # e.g. a symbolic link to a file outside the readable roots
                continue
            if budget <= 0:
                skipped += 1
                continue
            try:
                text, cut = _read_capped(f, min(GREP_FILE_LIMIT, budget))
                budget -= len(text)
                partial += cut
                for i, line in enumerate(text.splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{f}:{i}: {line.strip()[:200]}")
                        if len(hits) >= 200:
                            return clip("\n".join(hits) + "\n[truncated at 200 matches]")
            except Exception:
                continue
        note = (f"\n[Grep reads at most the first {GREP_FILE_LIMIT} bytes of a file and {GREP_TOTAL_LIMIT} bytes per "
                f"call: {partial} files were searched only in part, {skipped} not at all]" if skipped or partial else "")
        return clip(("\n".join(hits) or "no matches") + note + literal)

    def _list(self, path, depth=1):
        if not self._readable(path):
            partial = self._partial(path, lambda r: self._list(r, depth))
            return partial if partial is not None else self._denied(path, "read")
        root = Path(path)
        if self.agent_feedback and not root.exists():  # say so (not an empty answer)
            return f"ERROR: {path} does not exist"
        if root.is_file():
            return str(root)
        out = []
        for dirpath, dirnames, filenames in os.walk(root):
            level = len(Path(dirpath).relative_to(root).parts)
            dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "__pycache__")
            if level >= int(depth):
                dirnames[:] = []
            for d in dirnames:
                out.append(str(Path(dirpath, d)) + "/")
            for f in sorted(filenames):
                out.append(str(Path(dirpath, f)))
        return clip("\n".join(out))

    def _write(self, path, content):
        if not self._writable(path):
            return self._denied(path, "write")
        p = Path(path)
        if p.exists() and not p.is_file() and not p.is_dir():
            return f"ERROR: {path} is not a regular file"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        self.writes.append(str(p))
        return f"wrote {len(content)} characters to {path}"

    def _append(self, path, content):
        if not self._writable(path):
            return self._denied(path, "write")
        p = Path(path)
        if p.exists() and not p.is_file() and not p.is_dir():
            return f"ERROR: {path} is not a regular file"
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a") as f:
            f.write(content)
        self.writes.append(str(p))
        return f"appended {len(content)} characters to {path} (now {p.stat().st_size} bytes)"

    def _edit_lines(self, path, start_line, end_line, first_line, new):
        if not self._writable(path):
            return self._denied(path, "write")
        p = Path(path)
        if p.exists() and not p.is_file():
            return f"ERROR: {path} is not a regular file"
        if p.exists() and p.stat().st_size > EDIT_LIMIT:
            return f"ERROR: {path} is larger than {EDIT_LIMIT} bytes; rewrite it with Write instead"
        lines = p.read_text().splitlines(keepends=True)
        a, b = int(start_line), int(end_line)
        if not (1 <= a <= b <= len(lines)):
            return f"ERROR: line range {a}-{b} is outside the file ({len(lines)} lines)"
        if not _same_line(lines[a - 1], first_line):
            import difflib
            best = max(((difflib.SequenceMatcher(None, _norm(l), _norm(first_line)).ratio(), i + 1)
                        for i, l in enumerate(lines)), default=(0, 0))
            where = (f" The closest line to the one you gave is line {best[1]}: {lines[best[1] - 1].rstrip()[:160]!r}."
                     if best[0] > 0.6 else "")
            return (f"ERROR: line {a} is currently {lines[a - 1].rstrip()[:200]!r}, not {str(first_line).strip()[:200]!r}."
                    f"{where} Read the file again and use the current line numbers")
        repl = str(new)
        if repl and not repl.endswith("\n"):
            repl += "\n"
        # the replacement goes in as separate lines, so that the "now:" view numbers every line
        new_lines = repl.splitlines(keepends=True)
        lines[a - 1:b] = new_lines
        p.write_text("".join(lines))
        self.writes.append(str(p))
        lo, hi = max(1, a - 2), min(len(lines), a + len(new_lines) + 1)
        sep = NUM_SEP[bool(self.agent_feedback)]
        shown = "".join(f"{i:5d}{sep}{lines[i - 1]}" for i in range(lo, hi + 1)) if lines else ""
        return f"edited {path} lines {a}-{b}; now:\n" + clip(shown, 3000)

    def _edit(self, path, old, new):
        if not self._writable(path):
            return self._denied(path, "write")
        p = Path(path)
        if p.exists() and not p.is_file():
            return f"ERROR: {path} is not a regular file"
        if p.exists() and p.stat().st_size > EDIT_LIMIT:
            return f"ERROR: {path} is larger than {EDIT_LIMIT} bytes; rewrite it with Write instead"
        text = p.read_text()
        n = text.count(old)
        if n != 1:
            msg = f"ERROR: the old string occurs {n} times; it must occur exactly once"
            if n == 0:  # show the closest passage so whitespace/indentation mismatches are visible
                import difflib
                lines = text.splitlines()
                k = max(1, len(old.splitlines()))
                best = max(((difflib.SequenceMatcher(None, "\n".join(lines[i:i + k]), old).ratio(), i)
                            for i in range(0, max(1, len(lines) - k + 1))), default=(0, 0))
                if best[0] > 0.5:
                    i = best[1]
                    msg += (f". Closest text (lines {i + 1}-{i + k}, similarity {best[0]:.2f}); copy it exactly, "
                            "including indentation:\n" + "\n".join(lines[i:i + k]))
            return msg
        p.write_text(text.replace(old, new))
        self.writes.append(str(p))
        return f"edited {path}"


def tool(name, description, properties, required):
    """Decorator-free helper to build an extra tool entry."""
    return lambda fn: (name, (fn, _schema(name, description, properties, required)))
