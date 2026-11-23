#!/bin/bash
# Builds the three published baselines (Paper2Code, DeepCode, AutoReproduce) exactly as used in our experiments, and
# checks the result file by file. The source trees and environments are not in git; what is in git:
#  - patches/<system>.patch: our changes to the upstream code;
#  - locks/<system>.files.sha256: every file of our patched tree (sha256, execute bit, path; .git and caches left out);
#  - locks/<system>.requirements.txt: the exact package set of our environment (uv pip freeze), Python 3.12.14;
#  - locks/npm-global.packages.tsv and .files.sha256: the two MCP servers DeepCode starts, every npm package at the
#    locked version and in the locked place; locks/tiktoken_cache.files.sha256: the tokenizer files;
#  - locks/tree_manifest.py: makes and checks these manifests.
# Steps per part: if it is already there and identical, it is kept; if it is there but differs, it is moved aside to
# <name>.prev-<time> (never deleted) and built again; then it is checked. Any failed check stops the script (exit 1).
#
#   baselines/setup_baselines.sh           build what is missing or different, then check everything
#   baselines/setup_baselines.sh --check   check only, change nothing
# Settings (env): BL_DIR (where to build; default: this directory), UV (default: uv on PATH).
# Needs: git, uv, curl, tar with xz, python3, internet access (GitHub, PyPI, nodejs.org, the npm registry).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BL=${BL_DIR:-$HERE}
L=$HERE/locks
UV=${UV:-uv}
CHECK_ONLY=; [ "${1:-}" = --check ] && CHECK_ONLY=1
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
PYV=3.12.14
NODEV=v22.23.3
declare -A URL=([paper2code]=https://github.com/going-doer/Paper2Code
                [deepcode]=https://github.com/HKUDS/DeepCode
                [autoreproduce]=https://github.com/AI9Stars/AutoReproduce)
declare -A COMMIT=([paper2code]=ba9169978043d5799c8d4f4a0963e6b66a24c2e1
                   [deepcode]=e6e5dc5aa99ee176151a6f9951b2d60dfe620f31   # tag v1.0.8
                   [autoreproduce]=e1a6c9220fadd9f6fae3b5e891eda7fe18989223)
declare -A NODESHA=([x64]=df450af89261115ef9f9e3830c3eeb2cc9213b63c720b1af623cb5dcbe2e02de
                    [arm64]=a44aeb94849a299b22df10b9e622ec2f605c2183501bc40590705131de7c740f)
SYSTEMS="paper2code deepcode autoreproduce"
FAIL=0
say() { echo "[setup_baselines] $*"; }
manifest_ok() { python3 -I "$L/tree_manifest.py" "$1" --check "$2" > "$TMPD/check.txt" 2>&1; }
aside() {  # PATH: move an existing, differing part out of the way (kept for inspection)
  say "moving $1 aside to $1.prev-$STAMP"; mv "$1" "$1.prev-$STAMP"; }
report() {  # NAME OK?: one result line; a failure is shown with its first differences
  if [ "$2" = 0 ]; then say "OK    $1"; else say "FAIL  $1"; sed 's/^/    /' "$TMPD/check.txt" | tail -20; FAIL=1; fi; }
mkdir -p "$BL"
TMPD=$(mktemp -d "${TMPDIR:-/tmp}/setup_baselines.XXXXXX"); trap 'rm -rf "$TMPD"' EXIT

# 1. Source trees: upstream at the pinned commit + our patch
for s in $SYSTEMS; do
  d=$BL/$s
  if [ -z "$CHECK_ONLY" ]; then
    if [ -e "$d" ] && ! manifest_ok "$d" "$L/$s.files.sha256"; then aside "$d"; fi
    if [ ! -e "$d" ]; then
      say "cloning $s at ${COMMIT[$s]}"
      git clone --quiet "${URL[$s]}" "$d"
      git -C "$d" -c advice.detachedHead=false checkout --quiet "${COMMIT[$s]}"
      git -C "$d" apply "$HERE/patches/$s.patch"
    fi
  fi
  rc=0; [ -e "$d" ] && manifest_ok "$d" "$L/$s.files.sha256" || rc=$?
  [ -e "$d" ] || { echo "missing" > "$TMPD/check.txt"; rc=1; }
  report "source $s (${COMMIT[$s]:0:7} + patches/$s.patch, $(grep -c . "$L/$s.files.sha256") files)" $rc
  [ -e "$d" ] && [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" != "${COMMIT[$s]}" ] && {
    echo "HEAD is $(git -C "$d" rev-parse HEAD 2>/dev/null), not ${COMMIT[$s]}" > "$TMPD/check.txt"; report "commit $s" 1; }
done
[ $FAIL = 0 ] || { say "source check failed; stopping"; exit 1; }

# 2. Python environments: exactly the locked package set (uv pip sync installs the list and removes anything else)
env_ok() {  # SYSTEM
  local py=$BL/envs/$1/bin/python
  [ -x "$py" ] || { echo "no environment" > "$TMPD/check.txt"; return 1; }
  [ "$("$py" -c 'import platform; print(platform.python_version())')" = $PYV ] || {
    echo "python $("$py" -c 'import platform; print(platform.python_version())'), not $PYV" > "$TMPD/check.txt"; return 1; }
  "$UV" pip freeze -p "$py" 2>/dev/null | diff "$L/$1.requirements.txt" - > "$TMPD/check.txt"
}
mkdir -p "$BL/envs"
for s in $SYSTEMS; do
  if [ -z "$CHECK_ONLY" ] && ! env_ok "$s"; then
    [ -e "$BL/envs/$s" ] && aside "$BL/envs/$s"
    say "building envs/$s (Python $PYV, $(grep -c . "$L/$s.requirements.txt") packages)"
    "$UV" venv --quiet -p $PYV "$BL/envs/$s"
    "$UV" pip sync --quiet -p "$BL/envs/$s/bin/python" "$L/$s.requirements.txt"
  fi
  rc=0; env_ok "$s" || rc=$?
  report "envs/$s ($(grep -c . "$L/$s.requirements.txt") packages, Python $PYV)" $rc
done
[ $FAIL = 0 ] || { say "environment check failed; stopping"; exit 1; }

# 3. Node 22 (the official tarball, checked against its published sha256)
case "$(uname -m)" in x86_64) ARCH=x64 ;; aarch64|arm64) ARCH=arm64 ;; *) say "unsupported machine $(uname -m)"; exit 1 ;; esac
node_ok() { [ -x "$BL/tools/node/bin/node" ] && [ "$("$BL/tools/node/bin/node" --version)" = $NODEV ]; }
if [ -z "$CHECK_ONLY" ] && ! node_ok; then
  [ -e "$BL/tools/node" ] && aside "$BL/tools/node"
  f=node-$NODEV-linux-$ARCH.tar.xz
  say "downloading $f"
  curl -fsSL -o "$TMPD/$f" "https://nodejs.org/dist/$NODEV/$f"
  echo "${NODESHA[$ARCH]}  $TMPD/$f" | sha256sum -c --quiet -
  mkdir -p "$BL/tools/node" && tar -xJf "$TMPD/$f" -C "$BL/tools/node" --strip-components=1
fi
rc=0; node_ok || { echo "tools/node/bin/node is not $NODEV" > "$TMPD/check.txt"; rc=1; }
report "tools/node ($NODEV linux-$ARCH)" $rc

# 4. The two MCP servers DeepCode starts: every package at the locked version, in the locked place
#    (npm install -g would resolve the dependencies again and get newer versions)
if [ -z "$CHECK_ONLY" ] && ! manifest_ok "$BL/tools/npm-global" "$L/npm-global.files.sha256"; then
  [ -e "$BL/tools/npm-global" ] && aside "$BL/tools/npm-global"
  say "unpacking $(grep -c . "$L/npm-global.packages.tsv") npm packages at their locked versions"
  mkdir -p "$TMPD/packs"
  cut -f2,3 "$L/npm-global.packages.tsv" | sort -u | tr '\t' '@' > "$TMPD/specs.txt"
  ( cd "$TMPD/packs" && PATH=$BL/tools/node/bin:$PATH xargs "$BL/tools/node/bin/npm" pack --json --silent \
      --pack-destination "$TMPD/packs" < "$TMPD/specs.txt" > "$TMPD/packs.json" )
  "$BL/envs/paper2code/bin/python" -I "$L/tree_manifest.py" "$BL/tools/npm-global" --npm-extract "$L/npm-global.packages.tsv" \
    "$TMPD/packs.json" "$TMPD/packs"
  python3 -I "$L/tree_manifest.py" "$BL/tools/npm-global" --links "$L/npm-global.files.sha256"
fi
rc=0; manifest_ok "$BL/tools/npm-global" "$L/npm-global.files.sha256" || rc=$?
report "tools/npm-global ($(grep -c . "$L/npm-global.packages.tsv") packages, $(grep -c . "$L/npm-global.files.sha256") files)" $rc

# 5. tiktoken encodings (the systems run offline)
if [ -z "$CHECK_ONLY" ] && ! manifest_ok "$BL/tools/tiktoken_cache" "$L/tiktoken_cache.files.sha256"; then
  [ -e "$BL/tools/tiktoken_cache" ] && aside "$BL/tools/tiktoken_cache"
  TIKTOKEN_CACHE_DIR=$BL/tools/tiktoken_cache "$BL/envs/paper2code/bin/python" -c \
    "import tiktoken; [tiktoken.get_encoding(n) for n in ('cl100k_base','o200k_base','p50k_base','r50k_base')]"
fi
rc=0; manifest_ok "$BL/tools/tiktoken_cache" "$L/tiktoken_cache.files.sha256" || rc=$?
report "tools/tiktoken_cache" $rc

if [ $FAIL = 0 ]; then say "ALL OK: Paper2Code, DeepCode, AutoReproduce identical to ours"; else say "SOME CHECKS FAILED"; exit 1; fi
