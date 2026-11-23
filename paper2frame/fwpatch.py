"""framework_patch: files a submission puts under <code root>/framework_patch/<path> are laid over a copy of the
framework checkout, and code that is run (RunPython during generation, eval/eval_run.py in the evaluation) imports the
framework from that copy. One function, build_overlay(), does it for both.

The copy (a directory the caller names, e.g. <run dir>.harness/runpython/fw_<framework>) mirrors the checkout's
directories and links every file to the clean checkout; each patch file replaces the link at its place, or is added
there. Paths are meant relative to the checkout root.
A path that starts elsewhere is placed as follows, and the placement says so:
  - with the checkout's own location in front (frameworks/<fw>/..., <fw>/src/...): that prefix is removed;
  - relative to the import root (<package>/... for <import root>/<package>/...): placed under the import root;
  - relative to the inside of the top-level package (<subpackage>/... for <package>/<subpackage>/...): placed
    inside the package that has that first directory, with a warning;
  - anything else: relative to the checkout root, with a warning that it matches no framework directory.
Two patch files with different contents that land on the same place are an error (nothing is run); identical
copies are placed once, with a warning.
Only regular files count: a symbolic link (to a file or a directory) or any other special file under framework_patch/
is an error (nothing is run), and patch files are read without following links, so a link can never bring a file of
the host into the framework copy. The code root itself must not be a symbolic link either, nor (when the caller gives
the run directory as `base`) any directory between the run directory and it, so another run's submission cannot be
read as this run's. The copy is rebuilt on every call (no reuse stamp a script could plant).
"""
import hashlib
import json
import os
import shutil
import stat
from pathlib import Path

V3 = Path(__file__).resolve().parents[1]
# The framework registry: every framework fact the pipeline uses (checkout, import root, name in the task text,
# runtime environment variables) lives in frameworks.json beside this file (or the file
# PAPER2FRAME_FRAMEWORKS_CONFIG names); no code here or in pipeline.py names a framework.
REGISTRY_FILE = Path(os.environ.get("PAPER2FRAME_FRAMEWORKS_CONFIG") or Path(__file__).resolve().parent / "frameworks.json")


def load_registry(path=REGISTRY_FILE):
    """{framework: {"checkout", "import_root", "name", "run_env"}} from the registry file (keys starting with "_" are
    notes); checkout and import_root relative to the repository root (or absolute)."""
    data = json.loads(Path(path).read_text())
    out = {}
    for fw, row in data.items():
        if fw.startswith("_"):
            continue
        out[fw] = {"checkout": V3 / row["checkout"], "import_root": V3 / row.get("import_root", row["checkout"]),
                   "name": row.get("name", fw),
                   "run_env": {str(k): str(v) for k, v in (row.get("run_env") or {}).items()}}
    return out


REGISTRY = load_registry()
FRAMEWORKS = {fw: r["checkout"] for fw, r in REGISTRY.items()}
# the directory the framework is imported from (what goes on PYTHONPATH)
IMPORT_ROOT = {fw: r["import_root"] for fw, r in REGISTRY.items()}
# the framework's name in the task text (baselines/task_statement.md {framework_name})
FRAMEWORK_NAME = {fw: r["name"] for fw, r in REGISTRY.items()}
# Environment variables a framework's runtime needs inside the sandboxes (RunPython, eval/eval_run.py and the baselines'
# sandbox in baselines/run_baseline.py add them to the script's environment); why each one is there: frameworks.json.
# A script can still set its own values.
RUN_ENV = {fw: dict(r["run_env"]) for fw, r in REGISTRY.items() if r["run_env"]}
SKIP = ("__pycache__", ".git")


class PatchError(Exception):
    pass


def root_problems(code_root, base=None):
    """Why code_root cannot be read as the submission: it is a symbolic link, or (with `base`, the run directory it must
    lie in) it lies outside base, a directory between base and it is a link, or its real path differs from its name."""
    code_root = Path(code_root)
    if base is not None:
        base = Path(base)
        if not (code_root == base or base in code_root.parents):
            return [f"{code_root} is not inside {base}"]
        c = base
        for part in [None, *code_root.relative_to(base).parts]:
            c = c if part is None else c / part
            if os.path.islink(c):
                return [f"{c} is a symbolic link (to {os.readlink(c)}); the code must be a directory of the run itself"]
        if code_root.exists() and os.path.realpath(code_root) != str(code_root):
            return [f"{code_root} resolves to {os.path.realpath(code_root)}"]
    elif os.path.islink(code_root):
        return [f"{code_root} is a symbolic link (to {os.readlink(code_root)}); the code must be a directory"]
    return []


def patch_problems(code_root, base=None):
    """Why <code_root>/framework_patch cannot be used as it is: symbolic links (to files or directories) and special
    files under it, or the directory itself being a link or lying elsewhere, or the code root itself being a link
    (root_problems). Links are never followed."""
    code_root = Path(code_root)
    rooted = root_problems(code_root, base)
    if rooted:
        return rooted
    patch = code_root / "framework_patch"
    if patch.is_symlink():
        return [f"framework_patch is a symbolic link ({os.readlink(patch)}); framework_patch must be a directory of files"]
    if not patch.is_dir():
        return []
    real = patch.resolve()
    if real.parent != code_root.resolve():
        return [f"framework_patch resolves to {real}, outside {code_root}"]
    problems = []
    for d, dirs, names in os.walk(patch, followlinks=False):
        for n in sorted(dirs + names):
            f = Path(d) / n
            rel = f.relative_to(patch)
            if any(p in SKIP for p in rel.parts):
                continue
            mode = os.lstat(f).st_mode
            if stat.S_ISLNK(mode):
                problems.append(f"framework_patch/{rel} is a symbolic link (to {os.readlink(f)}); only regular files "
                                "are laid over the framework")
            elif not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                problems.append(f"framework_patch/{rel} is not a regular file")
            elif real not in f.resolve().parents:
                problems.append(f"framework_patch/{rel} resolves outside framework_patch")
    return problems


def patch_files(code_root):
    """The regular files under <code_root>/framework_patch (bytecode and caches left out), relative to that directory.
    Symbolic links and special files are never listed (patch_problems() reports them)."""
    patch = Path(code_root) / "framework_patch"
    if patch.is_symlink() or not patch.is_dir():
        return patch, []
    files = []
    for d, dirs, names in os.walk(patch, followlinks=False):
        dirs[:] = [x for x in dirs if x not in SKIP and not (Path(d) / x).is_symlink()]
        for n in names:
            f = Path(d) / n
            if f.suffix != ".pyc" and stat.S_ISREG(os.lstat(f).st_mode):
                files.append(f.relative_to(patch))
    return patch, sorted(files)


def read_patch(patch, rel):
    """The bytes of one patch file, read without following a symbolic link (second guard after patch_problems)."""
    f = Path(patch) / rel
    if f.resolve().parent != f.parent.resolve() or Path(patch).resolve() not in f.resolve().parents:
        raise PatchError(f"framework_patch/{rel} resolves outside framework_patch")
    fd = os.open(f, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise PatchError(f"framework_patch/{rel} is not a regular file")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            return fh.read()
    finally:
        os.close(fd)


def top_packages(framework):
    root = IMPORT_ROOT[framework]
    return sorted(d.name for d in root.iterdir() if d.is_dir() and (d / "__init__.py").exists())


def place(rel, framework):
    """Where one patch path goes, relative to the checkout root: (destination, warning or None)."""
    checkout, root = FRAMEWORKS[framework], IMPORT_ROOT[framework]
    pkg = root.relative_to(checkout)  # the import root inside the checkout ("." when it is the checkout)
    parts = list(Path(rel).parts)
    stripped = None
    # the checkout's own location in front: .../frameworks/<fw>/<rest>
    for i in range(len(parts) - 2, -1, -1):
        if parts[i:i + 2] == ["frameworks", framework] and len(parts) > i + 2:
            stripped, parts = "/".join(parts[:i + 2]), parts[i + 2:]
            break
    # <fw>/<rest> where <rest> starts at the checkout root (<fw>/<import root>/<package>/...)
    if stripped is None and len(parts) > 1 and parts[0] == framework and (checkout / parts[1]).exists() \
            and not (checkout / parts[0] / parts[1]).exists():
        stripped, parts = parts[0], parts[1:]
    note = f"the leading '{stripped}/' was taken as the checkout's own location" if stripped else None
    if (checkout / parts[0]).exists():
        return Path(*parts), note
    if str(pkg) != "." and (root / parts[0]).exists():
        return Path(pkg, *parts), note
    owners = [t for t in top_packages(framework) if len(parts) > 1 and (root / t / parts[0]).is_dir()]
    if owners:
        dst = Path(pkg, owners[0], *parts)
        warn = (f"'{rel}' does not start at the checkout root; it was placed inside the package '{owners[0]}' "
                f"({dst}), where '{parts[0]}' exists")
        return dst, warn if not note else f"{note}; {warn}"
    dst = Path(*parts)
    warn = f"'{rel}' matches no existing framework directory; it was placed at the checkout root ({dst})"
    if str(pkg) != "." and len(parts) and not str(dst).startswith(str(pkg) + os.sep):
        warn += f", which is outside the import root {pkg}/ (it cannot be imported as a module from there)"
    return dst, warn if not note else f"{note}; {warn}"


def plan(code_root, framework, base=None):
    """Placements of every patch file: ([{"file", "to", "warning"}], errors). No files are touched."""
    checkout = FRAMEWORKS[framework]
    errors = patch_problems(code_root, base)
    if errors:
        return [], errors
    _, files = patch_files(code_root)
    rows, by_dst = [], {}
    for rel in files:
        dst, warn = place(rel, framework)
        rows.append({"file": str(rel), "to": str(dst), "warning": warn})
        by_dst.setdefault(str(dst), []).append(str(rel))
        target = checkout / dst
        if target.is_dir() and not target.is_symlink():
            errors.append(f"framework_patch/{rel} would replace the framework directory {dst} with a file")
        for parent in list(dst.parents)[:-1]:
            if (checkout / parent).is_file():
                errors.append(f"framework_patch/{rel} would need {parent}, which is a framework file, to be a directory")
                break
    patch, _ = patch_files(code_root)
    for dst, srcs in sorted(by_dst.items()):
        if len(srcs) < 2:
            continue
        named = ", ".join(f"framework_patch/{s}" for s in srcs)
        if len({read_patch(patch, s) for s in srcs}) > 1:
            errors.append(f"framework_patch files {named} all map to the same framework file {dst} with different "
                          "contents; keep only one of them")
        else:  # identical copies: no ambiguity about what the framework file becomes
            for r in rows:
                if r["file"] == srcs[-1]:
                    r["duplicate"] = True
                    r["warning"] = ((r["warning"] + "; ") if r["warning"] else "") + (
                        f"{named} are identical copies of the same framework file {dst}")
    return rows, errors


def _clear(dest):
    """Remove whatever is at dest without following links (a link there is removed, never its target)."""
    if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
        dest.unlink()
    elif dest.exists():
        shutil.rmtree(dest)


def build_overlay(code_root, framework, dest, base=None):
    """Lay <code_root>/framework_patch over a copy of the framework at `dest`, rebuilt from the clean checkout on every
    call (a reuse stamp inside the copy could be planted by a script run earlier).
    Returns {"import_path", "checkout", "overlay", "placements", "warnings"}; with no patch files the clean framework
    (import_path = the clean import root, overlay None; a stale copy at `dest` is removed). Raises PatchError when the
    placements conflict, framework_patch holds symbolic links or special files, or the code root is a link (or, with
    `base`, lies below one)."""
    dest = Path(dest)
    checkout, root = FRAMEWORKS[framework], IMPORT_ROOT[framework]
    rows, errors = plan(code_root, framework, base)
    if errors:
        raise PatchError("; ".join(errors))
    _clear(dest)
    if not rows:
        return {"import_path": root, "checkout": checkout, "overlay": None, "placements": [], "warnings": []}
    for d, dirs, names in os.walk(checkout):
        d = Path(d)
        out = dest / d.relative_to(checkout)
        out.mkdir(parents=True, exist_ok=True)
        for x in list(dirs):
            if x in SKIP or (d / x).is_symlink():
                dirs.remove(x)
                if x != ".git":  # cached bytecode of unchanged modules stays valid (a copy has a new mtime)
                    os.symlink(d / x, out / x)
        for n in names:
            os.symlink(d / n, out / n)
    patch, _ = patch_files(code_root)
    for r in rows:
        if r.get("duplicate"):
            continue
        data = read_patch(patch, r["file"])
        target = dest / r["to"]
        # never write through a link of the copy (a linked directory leads into the clean checkout)
        for parent in [target.parent, *target.parent.parents]:
            if parent == dest or dest not in parent.parents:
                break
            if parent.is_symlink():
                raise PatchError(f"framework_patch/{r['file']} would be written inside {parent.relative_to(dest)}, "
                                 "a linked directory of the framework (bytecode caches and the like)")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() or target.exists():
            target.unlink()
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
    return {"import_path": dest / root.relative_to(checkout), "checkout": dest, "overlay": dest,
            "placements": [{"file": r["file"], "to": r["to"]} for r in rows],
            "warnings": [r["warning"] for r in rows if r["warning"]]}


def describe(info, framework):
    """Short note for a run's output: where each patch file went."""
    if not info.get("overlay"):
        return ""
    lines = [f"framework_patch: {len(info['placements'])} file(s) laid over a copy of the {framework} checkout "
             f"({info['overlay']}); the run imported the framework from {info['import_path']}."]
    lines += [f"  framework_patch/{p['file']} -> {p['to']}" for p in info["placements"]]
    lines += [f"  warning: {w}" for w in info["warnings"]]
    return "\n".join(lines) + "\n"
