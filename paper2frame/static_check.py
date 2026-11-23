"""Static executability facts of a submission: nothing from the submission is imported or run.

  <framework env python> static_check.py SUBMISSION_DIR FRAMEWORK_SRC FRAMEWORK_CHECKOUT OUT_JSON

For every .py file: does it compile; for every import: is the module found (submission, framework source, or
the environment's installed packages, located with PathFinder without importing any package), and is each
imported name defined in that module's source (top-level definitions, assignments, imports, __all__, star
imports; a module-level __getattr__ makes the answer "maybe"). Also lists entry points (__main__ blocks).
"""
import ast
import json
import sys
from importlib.machinery import PathFinder
from pathlib import Path


def find_module(name, search):
    """Locate a dotted module by walking packages with PathFinder only; returns (origin, is_package, locations)."""
    if name.split(".")[0] in sys.builtin_module_names:
        return None if "." in name else ("built-in", False, [])
    path, spec = list(search), None
    parts = name.split(".")
    for i in range(len(parts)):
        try:  # a lookup that raises (e.g. a namespace package) counts as not found
            spec = PathFinder.find_spec(".".join(parts[: i + 1]), path)
        except Exception:
            return None
        if spec is None:
            return None
        if i < len(parts) - 1:
            if spec.submodule_search_locations is None:
                return None
            path = list(spec.submodule_search_locations)
    origin = spec.origin if spec.origin not in (None, "namespace") else None
    return origin, spec.submodule_search_locations is not None, list(spec.submodule_search_locations or [])


def top_names(src_path, seen=None, search=()):
    """Names a module defines at top level; 'maybe' if it has a module-level __getattr__."""
    seen = seen if seen is not None else set()
    if src_path is None or src_path in seen or not str(src_path).endswith(".py") or not Path(src_path).exists():
        return set(), False
    seen.add(src_path)
    try:
        tree = ast.parse(Path(src_path).read_text(errors="ignore"))
    except Exception:
        return set(), True
    names, maybe = set(), False
    pkg_dir = Path(src_path).parent

    def visit(body):
        nonlocal maybe
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
                if node.name == "__getattr__":
                    maybe = True
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name):
                            names.add(n.id)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    names.add(a.asname or a.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if a.name == "*":
                        base = pkg_dir if node.level else None
                        if node.level and base is not None:
                            for _ in range(node.level - 1):
                                base = base.parent
                            target = (base / (node.module or "").replace(".", "/"))
                            cand = [target.with_suffix(".py"), target / "__init__.py"]
                            for c in cand:
                                if c.exists():
                                    sub, m = top_names(str(c), seen, search)
                                    names.update(sub)
                                    maybe = maybe or m
                        elif node.module:
                            found = find_module(node.module, search)
                            if found:
                                sub, m = top_names(found[0], seen, search)
                                names.update(sub)
                                maybe = maybe or m
                    else:
                        names.add(a.asname or a.name)
            elif isinstance(node, (ast.If, ast.Try, ast.With)):
                visit(getattr(node, "body", []))
                visit(getattr(node, "orelse", []))
                for h in getattr(node, "handlers", []):
                    visit(h.body)
                visit(getattr(node, "finalbody", []))
    visit(tree.body)
    return names, maybe


def main():
    sub, fw_src, checkout, out = (Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(),
                                  Path(sys.argv[3]).resolve(), Path(sys.argv[4]))
    files = sorted(p for p in sub.rglob("*.py") if "__pycache__" not in p.parts and ".home" not in p.parts)
    py_dirs = sorted({str(p.parent) for p in files})
    env_path = [p for p in sys.path if p and Path(p).exists() and "paper2frame" not in p]
    result = {"submission": str(sub), "python_files": len(files), "syntax_errors": [], "imports_total": 0,
              "unresolved": [], "names_missing": [], "names_maybe": [], "entry_points": [],
              "framework_patch_files": sorted(str(p.relative_to(sub)) for p in (sub / "framework_patch").rglob("*")
                                              if p.is_file() and p.suffix != ".pyc") if (sub / "framework_patch").exists() else []}
    for f in files:
        rel = str(f.relative_to(sub))
        text = f.read_text(errors="ignore")
        try:
            compile(text, str(f), "exec")
            tree = ast.parse(text)
        except SyntaxError as exc:
            result["syntax_errors"].append({"file": rel, "line": exc.lineno, "error": exc.msg})
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and \
                    isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__":
                result["entry_points"].append(rel)
        # absolute imports may come from the file's directory, the submission root, any submission directory
        # that holds Python files (a runner may add it to sys.path), the framework source, or the environment
        search = [str(f.parent), str(sub)] + py_dirs + [str(fw_src)] + env_path
        func_lines = set()  # imports inside a function or method run only when it is called
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func_lines.update(range(fn.lineno, (fn.end_lineno or fn.lineno) + 1))
        patch_rel = Path(rel).relative_to("framework_patch") if rel.startswith("framework_patch/") else None
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [(a.name, [], 0) for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [(node.module or "", [a.name for a in node.names], node.level)]
            for name, imported, level in mods:
                result["imports_total"] += 1
                where = f"{rel}:{node.lineno}"
                in_try = False
                if level:  # relative import: inside the submission, or (framework_patch) inside the framework
                    bases = [f.parent]
                    if patch_rel is not None:  # a patched framework file sits where its original is
                        bases += [checkout / patch_rel.parent, fw_src / patch_rel.parent]
                    found = None
                    for base in bases:
                        for _ in range(level - 1):
                            base = base.parent
                        if not name:
                            found = (str(base / "__init__.py"), True, [str(base)])
                        else:
                            found = find_module(name, [str(base)])
                            target = base / name.replace(".", "/")
                            if found is None and target.is_dir():
                                found = (str(target / "__init__.py"), True, [str(target)])
                        if found is not None and (not name or Path(found[0] or "").exists() or found[2]):
                            break
                else:
                    found = find_module(name, search)
                for parent in ast.walk(tree):
                    if isinstance(parent, ast.Try) and any(n is node for b in parent.body for n in ast.walk(b)):
                        in_try = True
                if found is None:
                    result["unresolved"].append({"at": where, "module": ("." * level) + name, "inside_try": in_try,
                                                 "in_function": node.lineno in func_lines})
                    continue
                if imported and imported != ["*"]:
                    names, maybe = top_names(found[0], search=search)
                    for n in imported:
                        sub_mod = find_module(f"{name}.{n}", search) if name and not level else None
                        if sub_mod is None and found[1]:
                            sub_mod = find_module(n, found[2])
                        if n in names or sub_mod is not None:
                            continue
                        entry = {"at": where, "module": ("." * level) + name, "name": n, "inside_try": in_try,
                                 "in_function": node.lineno in func_lines}
                        (result["names_maybe"] if maybe else result["names_missing"]).append(entry)
    out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
