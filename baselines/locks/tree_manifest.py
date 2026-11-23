"""File manifest of a directory tree, for checking that a baseline setup is identical to ours (setup_baselines.sh).

  python3 -I tree_manifest.py DIR > manifest       one line per file: "<sha256> <x|-> <path>" (regular files; x when
                                                    any execute bit is set) or "link  <path> -> <target>" (symlinks),
                                                    sorted by path
  python3 -I tree_manifest.py DIR --check MANIFEST  exit 0 when DIR's manifest equals MANIFEST, else print the
                                                    differences (missing, extra, changed) and exit 1
  python3 -I tree_manifest.py DIR --npm-packages    "<dir>\t<name>\t<version>" of every npm package directory under
                                                    DIR (node_modules/<name> or node_modules/@scope/<name>)
  python3 -I tree_manifest.py DIR --npm-extract PACKAGES_TSV PACK_JSON PACK_DIR
                                                    unpack the tarballs that `npm pack --json` wrote to PACK_DIR into
                                                    the package directories PACKAGES_TSV names under DIR (the layout
                                                    npm install made here), as npm does: first path part dropped
  python3 -I tree_manifest.py DIR --links MANIFEST  make the symlinks MANIFEST lists under DIR (npm's bin links) and
                                                    set the execute bit on the files MANIFEST marks x

Left out everywhere: .git, __pycache__, *.pyc, and npm's own bookkeeping (node_modules/.package-lock.json,
node_modules/.bin is kept: those are the links npm makes).
"""
import hashlib
import json
import os
import sys

SKIP_DIRS = {".git", "__pycache__"}
SKIP_FILES = {".package-lock.json"}


def manifest(root):
    rows = []
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
        for name in dirs + files:
            p = os.path.join(d, name)
            rel = os.path.relpath(p, root)
            if os.path.islink(p):
                rows.append((rel, f"link  {rel} -> {os.readlink(p)}"))
            elif name in files and not name.endswith(".pyc") and name not in SKIP_FILES:
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                x = "x" if os.stat(p).st_mode & 0o111 else "-"
                rows.append((rel, f"{h.hexdigest()} {x} {rel}"))
    return [r for _, r in sorted(rows)]


def npm_packages(root):
    out = []
    for d, dirs, files in os.walk(root):
        dirs.sort()
        parent = os.path.basename(os.path.dirname(d))
        grand = os.path.basename(os.path.dirname(os.path.dirname(d)))
        is_pkg = "package.json" in files and (parent == "node_modules" or
                                              (parent.startswith("@") and grand == "node_modules"))
        if is_pkg:
            meta = json.load(open(os.path.join(d, "package.json")))
            out.append(f"{os.path.relpath(d, root)}\t{meta['name']}\t{meta['version']}")
    return sorted(out)


def npm_extract(root, tsv, pack_json, pack_dir):
    import tarfile
    files = {f"{r['name']}@{r['version']}": os.path.join(pack_dir, r["filename"]) for r in json.load(open(pack_json))}
    for line in open(tsv):
        rel, name, version = line.rstrip("\n").split("\t")
        dest = os.path.join(root, rel)
        os.makedirs(dest, exist_ok=True)
        with tarfile.open(files[f"{name}@{version}"]) as t:
            for m in t.getmembers():
                parts = m.name.split("/", 1)
                if len(parts) < 2 or not parts[1] or not (m.isfile() or m.isdir()):
                    continue
                m.name = parts[1]
                m.mode = (0o755 if (m.isdir() or m.mode & 0o111) else 0o644)
                t.extract(m, dest, filter="data")
    return 0


def make_links(root, manifest_file):
    for line in open(manifest_file):
        line = line.rstrip("\n")
        if line.startswith("link  "):
            rel, target = line[6:].split(" -> ", 1)
            p = os.path.join(root, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            if not os.path.lexists(p):
                os.symlink(target, p)
        elif line:
            _, x, rel = line.split(" ", 2)
            p = os.path.join(root, rel)
            if x == "x" and os.path.isfile(p) and not os.path.islink(p):
                os.chmod(p, os.stat(p).st_mode | 0o755)
    return 0


def main():
    root = sys.argv[1]
    if len(sys.argv) > 5 and sys.argv[2] == "--npm-extract":
        return npm_extract(root, *sys.argv[3:6])
    if len(sys.argv) > 3 and sys.argv[2] == "--links":
        return make_links(root, sys.argv[3])
    if len(sys.argv) > 2 and sys.argv[2] == "--npm-packages":
        print("\n".join(npm_packages(root)))
        return 0
    rows = manifest(root)
    if len(sys.argv) > 3 and sys.argv[2] == "--check":
        want = [l.rstrip("\n") for l in open(sys.argv[3]) if l.strip()]
        key = lambda r: r[6:].split(" -> ")[0] if r.startswith("link  ") else r.split(" ", 2)[2]
        have_k, want_k = {key(r): r for r in rows}, {key(r): r for r in want}
        bad = [f"missing  {k}" for k in sorted(set(want_k) - set(have_k))]
        bad += [f"extra    {k}" for k in sorted(set(have_k) - set(want_k))]
        bad += [f"changed  {k}" for k in sorted(set(have_k) & set(want_k)) if have_k[k] != want_k[k]]
        for b in bad[:50]:
            print(b)
        print(f"{root}: {len(rows)} files, {len(bad)} differences from {sys.argv[3]}")
        return 1 if bad else 0
    print("\n".join(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
