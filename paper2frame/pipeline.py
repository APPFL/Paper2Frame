"""Paper2Frame generation.

  python pipeline.py --arm paper2frame --paper fedexp --framework appfl --out RUN_DIR

Arms (same model; same task text, RunPython and run records):
  paper2frame  framework map (built beforehand by experiments/api_maps.py, once per framework) -> one implementer
            conversation per paper (card from the paper -> plan on the framework -> independent review ->
            implementation), with Decide
  direct    one agent: paper + framework source
  port      a porting run: another system's implementation (reference/) and the
            framework, without the paper; its own task text (baselines/port_task_statement.md: move that code onto the
            framework, keeping its algorithm as it is) and prompts/port.md; tools, budgets, compaction and harness
            notices as direct

No task contract, no reference implementation, no separate spec/review/repair stage. Generation reads only
the paper, the framework checkout, its map and its own run directory. Run results come from the harness's run
records (records/), never from files the agent writes; the final code is not run again (static check only).
The transcript and the report (report.json: status, usage, stages) are kept in <out>.harness/, beside the run
directory, out of reach of the agents and of the code they run. So is everything else the harness creates
or deletes for RunPython: the observer's scratch, the scripts' HOME/TMPDIR and the framework copy with
framework_patch laid over it live in <out>.harness/runpython/ and are bound into the sandbox (the first two at fixed
paths under /tmp/sandbox), so a script cannot point the harness at another directory by leaving a symbolic link in
the run directory; every path the harness creates, deletes or writes is checked component by component (no links).
A SIGTERM ends the run and writes the report: status "timeout" when the wall-clock cap was reached (the cap's deadline
comes from --cap-seconds or from the PAPER2FRAME_CAP_DEADLINE environment variable), otherwise
"stopped: killed" (exit 143).
"""

import argparse
import fcntl
import hashlib
import json
import locale
import os
import re
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
import agent as A  # noqa: E402
from tools import ToolBox, tool  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import observe  # noqa: E402
import fwpatch  # noqa: E402

V3 = Path(__file__).resolve().parents[1]
PROMPTS = Path(__file__).resolve().parent / "prompts"
FRAMEWORKS = fwpatch.FRAMEWORKS
# Python of each framework's environment (real path: a symlinked envs/ directory is hidden in the sandbox); overridable
PY = {fw: Path(os.environ.get(f"PAPER2FRAME_PY_{fw.upper()}", (V3 / "envs").resolve() / fw / "bin" / "python"))
      for fw in FRAMEWORKS}  # every framework of the registry (paper2frame/frameworks.json via fwpatch)
PREPARED = V3 / "papers_prepared"   # paper_prep output: <paper>/paper.md + images/ (MinerU, from the paper PDF)
MAPS = Path(os.environ.get("PAPER2FRAME_MAPS_DIR", V3 / "framework_maps"))  # map + runnable skeleton per framework
# Turn budget per agent stage. direct and port get Paper2Frame's per-run total:
# implement 200 + reviewer 60 = 260 turns, in their one conversation.
BUDGET = {"map": 140, "map_fix": 60, "implement": 200, "review": 60}
BUDGET["direct"] = BUDGET["implement"] + BUDGET["review"]
BUDGET["port"] = BUDGET["direct"]
# (input, output) token budget per agent stage. Input is counted in core/agent.py input_units, one rule
# for every provider: uncached prompt tokens + 1.25 x cache writes + 0.1 x cache reads, from
# the usage the provider reports. direct and port: Paper2Frame's
# per-run total: input 8M + 2.5M = 10.5M, output 1M + 0.3M = 1.3M.
TOKEN_BUDGET = {"map": (10_000_000, 1_000_000), "map_fix": (10_000_000, 1_000_000),
                "implement": (8_000_000, 1_000_000), "review": (2_500_000, 300_000)}
TOKEN_BUDGET["direct"] = tuple(a + b for a, b in zip(TOKEN_BUDGET["implement"], TOKEN_BUDGET["review"]))
TOKEN_BUDGET["port"] = TOKEN_BUDGET["direct"]


def prompt(name):
    return (PROMPTS / f"{name}.md").read_text()


TASK_STATEMENT = V3 / "baselines" / "task_statement.md"  # the one task text of every arm and every baseline
# the porting run's own task text: port the reference code, no paper
PORT_STATEMENT = V3 / "baselines" / "port_task_statement.md"


def task_text(framework, statement=TASK_STATEMENT):
    return Path(statement).read_text().strip().format(framework_name=FRAMEWORK_NAME[framework],
                                                      framework_path=FRAMEWORKS[framework])


def agent_prompt(name, framework):
    """An agent's system prompt with the task text in place of {task}: the shared one, or the porting run's for
    prompts/port.md."""
    return prompt(name).replace("{task}", task_text(framework, PORT_STATEMENT if name == "port" else TASK_STATEMENT))


GEN_MAX_TOKENS = 32000  # max_tokens of every arm's requests unless PAPER2FRAME_GEN_MAX_TOKENS says otherwise


def generator():
    """The generation model's endpoint, from the launcher's PAPER2FRAME_GEN_* settings (core/agent.py
    ModelEndpoint.from_env). No model is named here; PAPER2FRAME_GEN_MODEL is required and the
    reasoning setting defaults to none (the launcher sets PAPER2FRAME_GEN_REASONING or PAPER2FRAME_GEN_THINKING_BUDGET)."""
    return A.ModelEndpoint.from_env("GEN", "http://127.0.0.1:8000/v1", gen_model_id(), "", max_tokens=GEN_MAX_TOKENS)


FRAMEWORK_PATH = fwpatch.IMPORT_ROOT  # the clean import root of each framework (PYTHONPATH without framework_patch)
FRAMEWORK_NAME = fwpatch.FRAMEWORK_NAME  # the name in the task text (paper2frame/frameworks.json)
# In the RunPython sandbox HIDE is covered by empty file systems; only KEEP (read-only), the run directory (writable,
# except the harness's records), the submission (its own writable mount), the harness's scratch for this run (bound at
# fixed paths) and directories an evaluation names explicitly come back. /tmp is always among HIDE: the fixed paths
# (SANDBOX_FIXED) are made in its fresh tmpfs.
HIDE = [Path(h) for h in os.environ.get("PAPER2FRAME_SANDBOX_HIDE", "/data:/home:/tmp:/run:/var/tmp").split(":") if h]
if Path("/tmp") not in HIDE:
    HIDE.append(Path("/tmp"))
# Inside the sandbox only, under neutral names: home/ (HOME and
# TMPDIR), events/ (the observer's scratch) and observer/ (the observer's code, a copy of observe.OBSERVER_FILES).
SANDBOX_FIXED = Path("/tmp/sandbox")
OBS_INSIDE = SANDBOX_FIXED / "observer"
# Every tmpfs the sandbox mounts where the script can write (the hidden roots, /dev/shm) has this size,
# so a script cannot fill a hidden root with host RAM without bound.
TMPFS_SIZE = os.environ.get("PAPER2FRAME_SANDBOX_TMPFS_SIZE", "2g")
# Memory and task limit of the whole sandbox: RunPython runs inside a transient systemd user scope
# (systemd-run --user --scope) with MemoryMax (tmpfs pages written by the script count too) and TasksMax, when this
# account's systemd manager accepts one (tested once per process); otherwise without it, and the record says so
# ("scope": null). The per-process limits (LIMITS: address space, file size, tasks) apply either way.
SCOPE_LIMITS = {"MemoryMax": os.environ.get("PAPER2FRAME_SANDBOX_MEMORY_MAX", "32G"), "MemorySwapMax": "0",
                "TasksMax": "16384"}
# the framework environments, the frameworks, the observer, and the parts of the base interpreter a virtual
# environment's python points to (its bin/ and lib/) when that lies in a hidden directory
# (the multiprocessing start method is Python's own default)
KEEP = ({str(PY[fw].parent.parent) for fw in PY}
        | {str(V3 / "frameworks")})  # the observer is bound at OBS_INSIDE (sandbox_mounts)
for _fw in PY:
    _base = PY[_fw].resolve().parents[1]
    if any(h == _base or h in _base.parents for h in HIDE):
        KEEP |= {str(_base / "bin"), str(_base / "lib")} | ({str(_base / "etc" / "fonts")} if (_base / "etc" / "fonts").exists() else set())
KEEP = [Path(k) for k in sorted(KEEP)]
THREADS = {k: "8" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
# Resource limits of the script and everything it starts (soft = hard, set by prlimit right before the
# script, so the script cannot raise them): address space per process (64 GiB: torch CPU training and the frameworks'
# simulators need a few GiB; a runaway allocation gets MemoryError instead of taking the machine's memory), size of
# any one file written (4 GiB: Python gets OSError "File too large"), and tasks (processes + threads). RLIMIT_NPROC
# is set inside the sandbox's own user namespace, where Linux counts only that namespace's tasks (ucounts), not the
# processes this uid runs elsewhere on the machine. Measured peaks in RunPython: the NVFLARE skeleton with 3 clients
# 180 tasks (VmPeak 4.8 GiB), with 20 clients 646, with 100 clients 2985 (about 30 per client, before any training
# threads); the APPFL skeleton 23. 16384 leaves room for 100+ clients that train with 8 threads each and still stops
# a fork bomb. Baselines: baselines/run_baseline.py LIMITS (the same values).
LIMITS = {"as": 64 << 30, "fsize": 4 << 30, "nproc": 16384}
# Output the harness keeps of each of stdout and stderr: the first 1 MiB and the last 4 MiB; what lies
# between is dropped while reading (never held in memory) and a line in the kept text says how much (the record has
# the byte counts and *_truncated).
KEEP_HEAD, KEEP_TAIL = 1 << 20, 4 << 20
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PIP_NO_INDEX": "1"}

# Private user, mount, PID, IPC and network namespaces, the same policy as the baselines' sandbox
# (baselines/run_baseline.py SANDBOX; separate code). Positional arguments come in triples: mode (ro or rw), the path
# inside the sandbox, the host path bound there (the same path except for the harness's scratch). They are staged in a
# private /dev/shm, the HIDE directories are covered with empty tmpfs, and the staged directories are bound back
# (read-only unless rw), parents before children. /dev is replaced by a minimal one (null, zero, full, random, urandom,
# tty, a private shm and pts; no GPU or other device nodes). Only loopback networking exists. No nested user namespace
# can be created, and all capabilities are dropped before the script starts, so it cannot unmount, remount or mount
# anything. The script starts under LIMITS (prlimit) with every signal at its default action (env
# --default-signal): `unshare --fork` (util-linux 2.37) sets SIGINT and SIGTERM to "ignore" before it forks,
# and an ignored signal stays ignored across exec, so without this every process in the sandbox would ignore SIGTERM and
# SIGINT (Pool.terminate() could not stop its workers; KeyboardInterrupt would never come).
# `unshare --kill-child`: the sandbox's first process (the script itself, PID 1 of the namespace) gets
# SIGKILL when unshare dies, so killing unshare's process group at the time limit ends the whole PID namespace even
# when the script has left that process group (os.setsid()).
# cgroups: the sandbox has its own cgroup namespace (unshare --cgroup; /proc/self/cgroup shows "/", not
# the host's scope path) and every cgroup file system mounted in it (/sys/fs/cgroup) is remounted read-only before the
# script starts. Otherwise the script (uid-mapped to the account that owns its systemd scope and the user manager's
# cgroups) could write memory.max / pids.max of its own scope (lifting MemoryMax and TasksMax), cgroup.procs (move
# itself out of the scope) or cgroup.kill of a parent (kill every process of this uid). The scope's limits still apply:
# they belong to the cgroup the sandbox runs in, which a namespace or a read-only view does not change. The same two
# lines are in baselines/run_baseline.py SANDBOX.
# /sys (as in the baseline sandbox): after the cgroup mounts of the host's view are made
# read-only, /sys is covered by a fresh read-only sysfs of the sandbox's network namespace (nothing of the host's
# fusectl, selinuxfs, bpf, debugfs, ... under it) and
# /sys/fs/cgroup by the sandbox's own cgroup2 (its cgroup namespace, rooted at its scope), read-only. The scope's
# MemoryMax and TasksMax still apply (they belong to the cgroup, not to a view of it).
SANDBOX_SH = r"""
set -e
mount -t tmpfs -o mode=1777,size=$SBX_TMPFS none /dev/shm
mkdir -p /dev/shm/.sbx
i=0; j=0; for a in "$@"; do
  if [ $((j % 3)) -eq 2 ]; then mkdir -p /dev/shm/.sbx/$i; mount --bind "$a" /dev/shm/.sbx/$i; i=$((i+1)); fi
  j=$((j+1)); done
for h in $(echo "$SBX_HIDE" | tr ':' ' '); do if [ -d "$h" ] && [ ! -L "$h" ]; then mount -t tmpfs -o mode=755,size=$SBX_TMPFS none "$h"; fi; done
i=0; j=0; for a in "$@"; do
  case $((j % 3)) in
    0) m=$a ;;
    1) p=$a ;;
    2) mkdir -p "$p"; mount --bind /dev/shm/.sbx/$i "$p"
       if [ "$m" = ro ]; then mount -o remount,bind,ro "$p"; fi; umount /dev/shm/.sbx/$i; i=$((i+1)) ;;
  esac; j=$((j+1)); done
rm -rf /dev/shm/.sbx
for d in $(echo "$SBX_RO_INSIDE" | tr ':' ' '); do
  if [ -e "$d" ] && [ ! -L "$d" ]; then mount --bind "$d" "$d"; mount -o remount,bind,ro "$d"; fi; done
D=/dev/shm/.sbxdev; mkdir "$D"; mount -t tmpfs -o mode=755,size=1m none "$D"
for n in null zero full random urandom tty; do : > "$D/$n"; mount --bind "/dev/$n" "$D/$n"; done
mkdir "$D/shm" "$D/pts"; ln -s /proc/self/fd "$D/fd"; ln -s pts/ptmx "$D/ptmx"
ln -s /proc/self/fd/0 "$D/stdin"; ln -s /proc/self/fd/1 "$D/stdout"; ln -s /proc/self/fd/2 "$D/stderr"
mount --rbind "$D" /dev
mount -t tmpfs -o mode=1777,size=$SBX_TMPFS none /dev/shm
mount -t devpts -o newinstance,ptmxmode=0666,mode=620 devpts /dev/pts 2>/dev/null || true
mount -o remount,bind,ro /dev               # nothing can be added to /dev (shm and pts stay writable)
for c in $(awk '{for(i=7;i<=NF;i++) if($i=="-"){if($(i+1)=="cgroup2"||$(i+1)=="cgroup") print $5; break}}' /proc/self/mountinfo); do
  mount -o remount,bind,ro "$c"; done      # every cgroup file system read-only (limits stay; nothing can change them)
mount -t sysfs -o ro,nosuid,nodev,noexec none /sys                 # a fresh read-only sysfs (no fusectl,
mount -t cgroup2 -o ro,nosuid,nodev,noexec none /sys/fs/cgroup     # bpf, debugfs, ...) and this namespace's cgroup2, ro
if [ -x /usr/sbin/ip ]; then /usr/sbin/ip link set lo up; else /sbin/ip link set lo up; fi
echo 0 > /proc/sys/user/max_user_namespaces
sbx_py="$SBX_PY"; sbx_script="$SBX_SCRIPT"; cd "$SBX_CWD"
unset SBX_PY SBX_SCRIPT SBX_CWD SBX_HIDE SBX_RO_INSIDE SBX_TMPFS
sbx_limits="$SBX_LIMITS"; unset SBX_LIMITS
exec /usr/bin/prlimit $sbx_limits /usr/bin/env --default-signal \
  /usr/bin/setpriv --bounding-set=-all --inh-caps=-all --ambient-caps=-all --no-new-privs "$sbx_py" "$sbx_script"
"""


def sandbox_mounts(workdir, extra_ro=(), code_root=None, overlay=None, obs=None, home=None, observer=None,
                   code_host=None, workdir_ro=False):
    """The (mode, path inside, host path) triples of SANDBOX_SH, parents before children: KEEP and `extra_ro`
    read-only, the run directory writable, the submission (code_root, when it lies inside the run directory) as its own
    writable mount (a script cannot replace it by a link; `code_host`: a fresh copy bound there instead of the code
    root itself, eval/eval_run.py), the framework copy with framework_patch read-only, the harness's scratch (`obs`,
    `home`) at SANDBOX_FIXED and the observer's code (`observer`, a copy) read-only at OBS_INSIDE. `workdir_ro` (the
    evaluation): the run directory itself read-only; only the code root (its fresh copy) is writable."""
    rows = ([("ro", Path(k), Path(k)) for k in KEEP] + [("ro", Path(x).resolve(), Path(x).resolve()) for x in extra_ro]
            + [("ro" if workdir_ro else "rw", Path(workdir), Path(workdir))])
    if code_root is not None and Path(code_root) != Path(workdir) and Path(workdir) in Path(code_root).parents:
        rows.append(("rw", Path(code_root), Path(code_host or code_root)))
    if observer is not None:
        rows.append(("ro", OBS_INSIDE, Path(observer)))
    if overlay is not None:
        rows.append(("ro", Path(overlay), Path(overlay)))
    if obs is not None:
        rows.append(("rw", SANDBOX_FIXED / "events", Path(obs)))
    if home is not None:
        rows.append(("rw", SANDBOX_FIXED / "home", Path(home)))
    rows = sorted({str(r[1]): r for r in rows}.values(), key=lambda r: len(r[1].parts))
    return [str(x) for m, inside, host in rows if host.exists() for x in (m, inside, host)]


def records_dir(workdir):
    return Path(workdir) / "records"


def observations_dir(workdir):
    """Where the evaluation keeps what the framework itself sent, received and loaded in each run (the
    observer is an evaluation instrument, not part of Paper2Frame). Beside the run directory, so neither the agents nor
    the code they run can read it."""
    workdir = Path(workdir).resolve()
    return workdir.parent / (workdir.name + ".observations")


def harness_dir(workdir):
    """Where the harness keeps a generation run's transcript and report: beside the run directory, like
    the observations, so neither the agents (file tools: only the run directory) nor the code they run (the sandbox
    hides the run directory's parent) can read or change them. They name the model, its endpoint and, for the port
    arm, the stage-1 system."""
    workdir = Path(workdir).resolve()
    return workdir.parent / (workdir.name + ".harness")


def scratch_dir(workdir):
    """The harness's RunPython scratch of a run, outside the run directory (where a script could
    replace a directory by a link and make the harness create or delete directories elsewhere): obs/run_NNN (the
    observer's events, bound at SANDBOX_FIXED/obs for one call), home/ (HOME and TMPDIR of the scripts, bound at
    SANDBOX_FIXED/home) and fw_<framework>/ (the framework copy, read-only inside)."""
    return harness_dir(workdir) / "runpython"


def fallback_records(workdir):
    """Where a RunPython record goes when records/ cannot take it (harness side, numbered with records/)."""
    return scratch_dir(workdir) / "records_fallback"


def overlay_dir(workdir, framework):
    """Where the framework copy with framework_patch laid over it lives (harness-only; read-only to the code run)."""
    return scratch_dir(workdir) / f"fw_{framework}"


def limit_args(limits=None):
    """prlimit's options for LIMITS (soft and hard alike)."""
    return " ".join(f"--{k}={v}" for k, v in (limits or LIMITS).items())


class _Kept:
    """What the harness keeps of one output stream: the first `head` and the last `tail` bytes, and the total."""

    def __init__(self, head=None, tail=None):
        self.head_max = KEEP_HEAD if head is None else head
        self.tail_max = KEEP_TAIL if tail is None else tail
        self.head, self.tail, self.total = bytearray(), bytearray(), 0

    def add(self, b):
        self.total += len(b)
        room = self.head_max - len(self.head)
        if room > 0:
            self.head += b[:room]
            b = b[room:]
        if b:
            self.tail += b
            if len(self.tail) > 2 * self.tail_max:
                del self.tail[:len(self.tail) - self.tail_max]

    @property
    def truncated(self):
        return self.total > len(self.head) + min(len(self.tail), self.tail_max)

    def text(self):
        """The kept bytes as text, decoded and newline-translated as subprocess's text mode does; a line marks the
        bytes dropped in between."""
        tail = bytes(self.tail[-self.tail_max:]) if self.tail_max else b""
        enc = locale.getpreferredencoding(False)

        def dec(b):
            return b.decode(enc, errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        if not self.truncated:
            return dec(bytes(self.head) + tail)
        dropped = self.total - len(self.head) - len(tail)
        return (dec(bytes(self.head)) + f"\n[... {dropped} bytes of this output were not kept by the harness (of "
                f"{self.total} in total it keeps the first {self.head_max} and the last {self.tail_max}) ...]\n"
                + dec(tail))


def capture(proc, limit, grace=30):
    """Read the stdout and stderr pipes of `proc` until both end, keeping what _Kept keeps; after `limit` seconds the
    process group is killed (SIGKILL; unshare --kill-child then kills the sandbox's first process, and the PID namespace
    ends with it, also when that process left the group). Returns
    (stdout _Kept, stderr _Kept, timed_out)."""
    kept = {proc.stdout.fileno(): _Kept(), proc.stderr.fileno(): _Kept()}
    order = list(kept.values())
    sel = selectors.DefaultSelector()
    for fd in kept:
        os.set_blocking(fd, False)
        sel.register(fd, selectors.EVENT_READ)
    deadline, timed_out = time.monotonic() + limit, False
    try:
        while sel.get_map():
            left = deadline - time.monotonic()
            if left <= 0:
                if timed_out:  # still open `grace` seconds after the kill: stop reading
                    break
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + grace
                continue
            for key, _ in sel.select(timeout=min(left, 1.0)):
                try:
                    b = os.read(key.fd, 1 << 16)
                except BlockingIOError:
                    continue
                if b:
                    kept[key.fd].add(b)
                else:
                    sel.unregister(key.fd)
        if not timed_out:
            try:
                proc.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        proc.wait()
    finally:
        sel.close()
        proc.stdout.close()
        proc.stderr.close()
    return order[0], order[1], timed_out



def reset_permissions(*roots):
    """Give the harness's uid back read and write access to its own files under `roots`, before the harness
    reads anything there after a sandbox ended: a walk by lstat that never follows a link, chmod u+rwx on every
    directory and u+rw (u+x where any x bit is set: u+rwX) on every regular file owned by this uid. A script runs as
    this uid (uid-mapped), so it can chmod 0 its files or the run directory itself; without this, the harness's next
    read (code hashes, the record's directory, prepare.py's copy) would raise PermissionError and lose the run's record.
    Returns {"changed": n, "errors": [...]}."""
    uid, changed, errors = os.getuid(), 0, []
    stack = [Path(r) for r in roots if r is not None]
    while stack:
        p = stack.pop()
        try:
            st = os.lstat(p)
        except FileNotFoundError:
            continue
        except OSError as exc:
            errors.append(f"{p}: {exc!r}")
            continue
        if stat.S_ISLNK(st.st_mode) or st.st_uid != uid:
            continue
        mode = stat.S_IMODE(st.st_mode)
        if stat.S_ISDIR(st.st_mode):
            want = mode | 0o700
        elif stat.S_ISREG(st.st_mode):
            want = mode | 0o600 | (0o100 if mode & 0o111 else 0)
        else:
            continue
        if want != mode:
            try:
                os.chmod(p, want)
                changed += 1
            except OSError as exc:
                errors.append(f"{p}: {exc!r}")
                continue
        if stat.S_ISDIR(st.st_mode):
            try:
                stack.extend(p / n for n in os.listdir(p))
            except OSError as exc:
                errors.append(f"{p}: {exc!r}")
    return {"changed": changed, "errors": errors[:20]}


def run_env(framework, workdir, import_path, home, tmp, obs):
    """The whole environment of a RunPython script (an allowlist: no keys, no endpoints, no proxies of the harness);
    the same for generation and evaluation, except that `obs` None (generation) leaves the observer out."""
    env = {k: v for k, v in os.environ.items() if k == "LANG" or k.startswith("LC_")}
    env.setdefault("LANG", "C.UTF-8")
    env.update(THREADS, **OFFLINE)
    env.update(PATH=os.pathsep.join([str(PY[framework].parent), os.environ.get("PATH") or "/usr/local/bin:/usr/bin:/bin"]),
               HOME=str(home), XDG_CACHE_HOME=str(home / ".cache"), TMPDIR=str(tmp), PYTHONWARNINGS="ignore",
               PYTHONPATH=os.pathsep.join(([str(OBS_INSIDE)] if obs is not None else [])
                                          + [str(import_path), str(workdir / "submission"),
                                             str(workdir / "submission" / "components")]),
               CUDA_VISIBLE_DEVICES="", SBX_HIDE=":".join(str(h) for h in HIDE), SBX_TMPFS=TMPFS_SIZE)
    if obs is not None:  # the evaluation's observer (obs None = generation, no observer)
        env.update(OBS_EVENTS_DIR=str(obs), OBS_FRAMEWORK=framework)
    env.update(fwpatch.RUN_ENV.get(framework, {}))  # the framework runtime's own needs (fwpatch.RUN_ENV)
    return env


RUNNING = set()  # process groups of RunPython sandboxes in progress (the SIGTERM handler kills them)


class HarnessPathError(Exception):
    """A path the harness would create, delete or write through is a symbolic link or not a directory."""


def _components(path, base):
    """base, then every path from base down to path (path must lie inside base)."""
    path, base = Path(path), Path(base)
    out = [base]
    for part in path.relative_to(base).parts:
        out.append(out[-1] / part)
    return out


def link_problem(path, base):
    """Why `path` cannot be used as a directory the code lives in: the first of base and the components below it down to
    path that is a symbolic link, or a path whose real location differs from its name; None when it is plain."""
    for c in _components(path, base):
        if os.path.islink(c):
            return f"{c} is a symbolic link (to {os.readlink(c)})"
    if Path(path).exists() and os.path.realpath(path) != str(Path(path)):
        return f"{path} resolves to {os.path.realpath(path)}"
    return None


def harness_mkdir(path, base):
    """Create the directory `path` (and the missing ones between base and it) as the harness, never through a link:
    every component that exists must be a real directory."""
    for c in _components(path, base):
        try:
            st = os.lstat(c)
        except FileNotFoundError:
            os.mkdir(c)
            continue
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            what = f"a symbolic link (to {os.readlink(c)})" if stat.S_ISLNK(st.st_mode) else "not a directory"
            raise HarnessPathError(f"{c} is {what}; the harness creates and writes nothing through it")
    return Path(path)


def harness_clear(path, base):
    """Remove whatever is at `path` (a link itself, never its target; a directory without following links in it);
    the directories above it, from base on, must be real directories."""
    path = Path(path)
    harness_mkdir(path.parent, base)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode):
        shutil.rmtree(path)
    else:
        os.unlink(path)


def harness_write(path, data, base):
    """Write a file as the harness: its directories (from base on) must be real directories, the data goes to a new
    file opened with O_NOFOLLOW|O_EXCL, which then replaces whatever was at `path` (a link there is replaced, never
    followed)."""
    path = Path(path)
    harness_mkdir(path.parent, base)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    harness_clear(tmp, base)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data.encode() if isinstance(data, str) else data)
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    os.replace(tmp, path)


def code_root_problem(workdir, code_root):
    """Why the harness must not read or run the code under code_root: a symbolic link anywhere from the run directory
    down to code_root (e.g. `submission` replaced by a link to another run's submission), or code_root lying outside
    the run directory; None when it is a plain directory of the run (or does not exist yet)."""
    workdir, code_root = Path(workdir), Path(code_root)
    if not (code_root == workdir or workdir in code_root.parents):
        return f"{code_root} is not inside the run directory {workdir}"
    problem = link_problem(code_root, workdir)
    if problem:
        return problem + "; the code must be a directory of the run directory itself"
    if code_root.exists() and not code_root.is_dir():
        return f"{code_root} is not a directory"
    return None


def _clean_obs(obs):
    """Leave only regular files in the observer's scratch (a link, pipe or directory a script left there is removed
    unread: the harness reads these files on the host)."""
    removed = []
    for e in os.scandir(obs):
        if e.is_dir(follow_symlinks=False):
            shutil.rmtree(e.path)
            removed.append(e.name)
        elif not e.is_file(follow_symlinks=False):
            os.unlink(e.path)
            removed.append(e.name)
    return sorted(removed)


def _state(path):
    """What is at a path, without following links: None, ("file", bytes), ("dir",) or ("other", link text / mode)."""
    path = Path(path)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    if os.path.islink(path):
        return ("other", os.readlink(path))
    if stat.S_ISREG(st.st_mode):
        return ("file", path.read_bytes())
    return ("dir",) if stat.S_ISDIR(st.st_mode) else ("other", st.st_mode)


def _restore(path, state):
    """Put a harness-owned file back as it was before a RunPython call."""
    path = Path(path)
    if os.path.islink(path) or (path.exists() and not path.is_dir()):
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)
    if state is not None and state[0] == "file":
        harness_write(path, state[1], path.parent)


HASH_CHUNK = 1 << 20


def file_sha256(path, limit=None):
    """SHA-256 of a regular file, read in chunks (never whole into memory), opened without following a link and without
    blocking (a pipe or device is refused); (digest, bytes hashed, truncated). With `limit`, only the first `limit`
    bytes are hashed (truncated True when the file is longer). Raises OSError for a link or a special file."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as fh:
        if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            raise OSError(f"{path} is not a regular file")
        h, n = hashlib.sha256(), 0
        while True:
            want = HASH_CHUNK if limit is None else min(HASH_CHUNK, limit - n)
            if want <= 0:
                break
            b = fh.read(want)
            if not b:
                break
            h.update(b)
            n += len(b)
        truncated = limit is not None and n >= limit and bool(fh.read(1))
    return h.hexdigest(), n, truncated


def plain_copy(src, dst):
    """Copy a directory tree as the harness: directories and regular files; a symbolic link is recreated as the same
    link (its text, never followed: inside the sandbox the copy is bound at the original's place, so a link inside the
    code resolves inside the copy); pipes, sockets and devices are left out. Returns the left-out paths."""
    src, dst = Path(src), Path(dst)
    left_out = []
    os.makedirs(dst)
    for d, dirs, names in os.walk(src, followlinks=False):
        d = Path(d)
        out = dst / d.relative_to(src)
        for x in list(dirs):
            if os.path.islink(d / x):
                dirs.remove(x)
                os.symlink(os.readlink(d / x), out / x)
            else:
                os.mkdir(out / x)
        for n in names:
            f = d / n
            st = os.lstat(f)
            if stat.S_ISLNK(st.st_mode):
                os.symlink(os.readlink(f), out / n)
            elif stat.S_ISREG(st.st_mode):
                fd = os.open(f, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as fh, open(out / n, "xb") as w:
                    shutil.copyfileobj(fh, w, HASH_CHUNK)
                shutil.copystat(f, out / n, follow_symlinks=False)
            else:
                left_out.append(str(f.relative_to(src)))
    return left_out


_SCOPE = {}


def scope_prefix():
    """systemd-run's command prefix for a transient user scope with SCOPE_LIMITS, or [] when this account's systemd
    manager does not accept one (tested once per process; PAPER2FRAME_SANDBOX_SCOPE=0 turns it off)."""
    if "prefix" not in _SCOPE:
        prefix = []
        exe = shutil.which("systemd-run")
        if exe and os.environ.get("PAPER2FRAME_SANDBOX_SCOPE", "1") != "0":
            prefix = [exe, "--user", "--scope", "--quiet", "--collect"] + [f"--property={k}={v}" for k, v in
                                                                           SCOPE_LIMITS.items()]
            try:
                ok = subprocess.run(prefix + ["/bin/true"], capture_output=True, timeout=30).returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                ok = False
            if not ok:
                prefix = []
        _SCOPE["prefix"] = prefix
    return list(_SCOPE["prefix"])


def observer_copy(dest, base):
    """The observer's files (observe.OBSERVER_FILES only) copied into the harness's scratch, bound at OBS_INSIDE."""
    harness_clear(dest, base)
    harness_mkdir(dest, base)
    for name in observe.OBSERVER_FILES:
        harness_write(dest / name, (observe.OBSERVER_DIR / name).read_bytes(), base)
    return dest


def run_python_tool(framework, workdir, code_root=None, label=lambda: "", max_timeout=600, extra_ro=(), protect=(),
                    fresh_copy=False, record_extra=None, record_lines=True, workdir_ro=False, observe_run=None):
    """Execute a script with the framework installed (every arm, and the evaluation through eval/eval_run.py). A plain
    execution aid, not a check. Files under <code_root>/framework_patch are laid over a copy of the framework
    (fwpatch.build_overlay), which the script imports instead of the clean checkout. The harness keeps a record of
    every call (records/run_NNN: command, code hash, framework_patch placements, exit code, timing, stdout/stderr even
    on timeout: the first 1 MiB and the last 4 MiB of each); the agent gets a short result and the paths. The observer's account of the run goes to
    observations_dir() for the evaluation only. `extra_ro`: further directories the script may read (evaluation data).
    `protect`: files in the run directory that only the harness writes (decisions.md, review.md, a map's transcript
    and report): read-only inside the sandbox when they exist; whatever a script left at their place otherwise is
    undone after the run (said in the result and the record). Nothing runs when code_root, or a directory between the
    run directory and it, is a symbolic link (code_root_problem); the harness's own scratch is in scratch_dir().
    `fresh_copy` (the evaluation): every call runs on a new copy of code_root
    (scratch_dir()/copies/run_NNN, plain_copy) bound at code_root's place, so code_root itself never changes and no
    run sees what an earlier run wrote; the copy stays for inspection (the record names it). `record_extra`: a callable
    returning further fields for the record (e.g. eval_run's shim hash). `record_lines=False` leaves the RECORD lines
    out of the record (the evaluation: graders see the records). The sandbox runs in a systemd user scope with
    SCOPE_LIMITS when available (scope_prefix), its tmpfs mounts have TMPFS_SIZE, and the script's hash is streamed.
    `workdir_ro` (the evaluation) binds the run directory read-only, so the code under evaluation can write
    only into its fresh copy (and its HOME/TMPDIR), never next to the files graders read.
    `observe_run` says whether the observer (paper2frame/observer, and through it the evaluation's
    tracer) is installed in the sandbox; default: only in the evaluation (workdir_ro). Generation (every arm, the map
    build and its check) runs without it: no observer files on PYTHONPATH, no OBS_* variables; the harness's own facts
    still go to observations_dir()."""
    observe_run = workdir_ro if observe_run is None else bool(observe_run)
    workdir = Path(workdir).resolve()
    code_root = Path(code_root or workdir / "submission")
    outer = workdir.parent  # the harness's side: <run>.harness and <run>.observations live here

    def run_python(path, timeout=300):
        problem = code_root_problem(workdir, code_root)
        if problem:
            return f"ERROR: nothing was run: {problem}."
        p = Path(path).resolve()
        if (p == workdir or workdir in p.parents) and not os.path.lexists(p):  # say what is wrong
            return (f"ERROR: {p} does not exist: RunPython runs a file that is already on disk; write the script "
                    "with Write first, then run it")
        if not (p == workdir or workdir in p.parents) or not p.is_file():
            return f"ERROR: {path} must be an existing file inside {workdir}" + (
                f" (it resolves to {p})" if p != Path(os.path.abspath(path)) else "")
        if fresh_copy and not (code_root in p.parents):
            return f"ERROR: {path} must lie inside {code_root} (each run uses a fresh copy of it)"
        records = records_dir(workdir)
        try:
            harness_mkdir(records, workdir)
            fw = fwpatch.build_overlay(code_root, framework, harness_mkdir(scratch_dir(workdir), outer) /
                                       overlay_dir(workdir, framework).name, base=workdir)
            n = 1 + max([int(d.name[4:]) for base in (records, fallback_records(workdir))
                         for d in base.glob("run_[0-9]*") if d.name[4:].isdigit()] or [0])
            obs = scratch_dir(workdir) / "obs" / f"run_{n:03d}"
            harness_clear(obs, outer)
            harness_mkdir(obs, outer)
            home = harness_mkdir(scratch_dir(workdir) / "home", outer)
            observer = observer_copy(scratch_dir(workdir) / "observer", outer) if observe_run else None
            copy, copy_left_out = None, []
            if fresh_copy:
                copy = scratch_dir(workdir) / "copies" / f"run_{n:03d}"
                harness_clear(copy, outer)
                harness_mkdir(copy.parent, outer)
                copy_left_out = plain_copy(code_root, copy)
        except fwpatch.PatchError as exc:
            return f"ERROR: nothing was run: {exc}."
        except (HarnessPathError, OSError) as exc:
            return f"ERROR: nothing was run: {exc}."
        code_host = copy or code_root  # where the code the script sees lives on the host
        rec = records / f"run_{n:03d}"
        limit = max(1, min(int(timeout), max_timeout))
        harness_errors = []  # what the harness could not work out about this run; the record is written anyway
        try:
            before = code_digests(code_host, exclude=[records]) if code_host.exists() else {}
        except Exception as exc:
            before = {}
            harness_errors.append(f"code digests before the run: {exc!r}")
        guarded = [Path(f) for f in protect]
        snapshot = {f: _state(f) for f in guarded}
        env = run_env(framework, workdir, fw["import_path"], SANDBOX_FIXED / "home", SANDBOX_FIXED / "home",
                      SANDBOX_FIXED / "events" if observe_run else None)
        env.update(SBX_CWD=str(p.parent), SBX_PY=str(PY[framework]), SBX_SCRIPT=str(p),
                   SBX_RO_INSIDE=":".join(str(d) for d in (records, *guarded)), SBX_LIMITS=limit_args())
        try:
            script_sha256 = file_sha256(code_host / p.relative_to(code_root) if copy else p)[0]
        except OSError as exc:
            return f"ERROR: nothing was run: {exc}."
        scope = scope_prefix()
        mounts = sandbox_mounts(workdir, extra_ro, code_root=code_root, overlay=fw["overlay"], obs=obs if observe_run else None, home=home,
                                observer=observer, code_host=copy, workdir_ro=workdir_ro)
        cmd = [*scope, *(["/usr/bin/env", "-u", "XDG_RUNTIME_DIR", "-u", "DBUS_SESSION_BUS_ADDRESS", "-u", "INVOCATION_ID"]
                          if scope else []),
               "unshare", "--user", "--map-root-user", "--mount", "--pid", "--net", "--ipc", "--cgroup", "--fork",
               "--kill-child", "--mount-proc",
               "sh", "-c", SANDBOX_SH, "sh", *mounts]
        popen_env = dict(env)
        if scope:  # systemd-run needs the user manager's address; the sandbox does not get it (env -u above)
            popen_env.update({k: os.environ[k] for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")
                              if k in os.environ})
        t0 = time.time()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=popen_env,
                                start_new_session=True)
        RUNNING.add(proc.pid)
        try:  # at most KEEP_HEAD + KEEP_TAIL bytes of each stream are kept
            kept_out, kept_err, timed_out = capture(proc, limit)
        finally:
            RUNNING.discard(proc.pid)
        seconds = round(time.time() - t0, 1)
        out, err = kept_out.text(), kept_err.text()
        # the sandbox has ended; before the harness reads anything the script could write, the harness's
        # access to its own files there is restored (a script can chmod 0 its files or the run directory),
        # in the directories this script could write (the run directory unless read-only, and this run's own
        # scratch under <run>.harness/runpython); the walk never follows a link
        try:
            perms = reset_permissions(*[r for r in ([] if workdir_ro else [workdir]) + [copy, obs, home]
                                        if r is not None])
        except Exception as exc:
            perms = {"changed": None, "errors": [repr(exc)]}
        if perms["errors"]:
            harness_errors.append("restoring permissions: " + "; ".join(perms["errors"][:5]))
        restored = []
        for f in guarded:  # harness-owned files: a script may not leave anything at their place
            try:
                if _state(f) != snapshot[f]:
                    _restore(f, snapshot[f])
                    restored.append(str(f.relative_to(workdir)) if workdir in f.parents else str(f))
            except Exception as exc:
                harness_errors.append(f"restoring {f}: {exc!r}")
        code_hash = None  # a hash of the code it ran on
        try:
            outputs = {} if copy else run_outputs(workdir)  # files a run created or rewrote are outputs until an agent edits them
            after = (code_digests(code_host, exclude=[records])
                     if code_host.exists() and (copy or not code_root_problem(workdir, code_root)) else {})
            outputs.update({rel: d for rel, d in after.items() if before.get(rel) != d})
            if not copy:
                harness_write(records / "run_outputs.json", json.dumps(outputs, indent=1), workdir)
            code_hash = code_key(code_host, outputs, digests=after) if after else None
        except Exception as exc:
            harness_errors.append(f"code hash after the run: {exc!r}")
        # The observer's files are written by the code under test (forgeable, possibly malformed): reading and
        # summarising them must never cost the run its record. When the scratch cannot be cleaned, its
        # files are not read at all (they could be links or pipes).
        removed, events, events_found, obs_error = [], [], None, None
        if not observe_run:  # generation runs without the observer
            facts = {"observer": "not installed (generation run)"}
        else:
            try:
                removed = _clean_obs(obs)
                events = observe.load_events(obs)
                events_found = observe.events_files(obs)
                _, facts = observe.summarize(events)
            except Exception as exc:
                obs_error = repr(exc)
                facts = {"trust": observe.TRUST, "observer_summary_error": obs_error}
        # facts the harness itself saw, outside the sandbox: the observer's events are written in-process
        # and can be forged by the code under test; these cannot (eval/GRADING.md "Observer evidence")
        facts["harness"] = {
            "trust": "harness: recorded outside the sandbox; the code under test cannot change it",
            "entry_script": str(p.relative_to(workdir)), "entry_script_sha256": script_sha256,
            "exit_code": None if timed_out else proc.returncode, "timed_out": timed_out, "seconds": seconds,
            "framework_import_path": str(fw["import_path"]),
            "framework_patch_files": len(fw["placements"]) if fw["overlay"] else 0,
            "pythonpath": env["PYTHONPATH"].split(os.pathsep),
            "events_files": events_found,
            "non_regular_entries_removed": removed,
            "note": "events_files: the files the harness found in the observer's scratch after the run; the pid in "
                    "a file's name and the pids inside it are what was written there, not attested writers"}
        # the record's directory (a record is never lost, even when a script made the run directory
        # unreadable): records/run_NNN, else the harness's own fallback
        # <run>.harness/runpython/records_fallback/run_NNN, which the record and the result name
        try:
            harness_mkdir(records, workdir)
            os.mkdir(rec)
        except Exception as exc:
            harness_errors.append(f"writing the record under {records}: {exc!r}")
            rec = fallback_records(workdir) / rec.name
            harness_clear(rec, outer)
            harness_mkdir(rec, outer)
        for name, text in (("stdout.txt", out), ("stderr.txt", err)):
            try:
                harness_write(rec / name, text, rec.parent)
            except Exception as exc:
                harness_errors.append(f"writing {name}: {exc!r}")
        try:
            ev_dir = harness_mkdir(observations_dir(workdir) / rec.name, outer)  # evaluation only
            with (ev_dir / "observer.jsonl").open("w") as f:
                for e in events:
                    f.write(json.dumps(e) + "\n")
            (ev_dir / "summary.json").write_text(json.dumps(facts, indent=1, default=repr))
        except Exception as exc:  # the run's record below is written regardless
            obs_error = (obs_error + "; " if obs_error else "") + f"writing the observations: {exc!r}"
        try:
            harness_clear(obs, outer)
        except Exception as exc:  # the next call clears this run's scratch again before using it
            obs_error = (obs_error + "; " if obs_error else "") + f"clearing the observer's scratch: {exc!r}"
        record = {"run": n, "phase": label(), "script": str(p.relative_to(workdir)), "timeout_s": limit,
                  "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), "seconds": seconds,
                  "exit_code": None if timed_out else proc.returncode, "timed_out": timed_out,
                  "code_root": str(code_root), "code_hash": code_hash, "code_hash_version": CODE_HASH_VERSION,
                  "code_hash_rules": code_hash_rules(code_host, [records]), "script_sha256": script_sha256,
                  "framework_import_path": str(fw["import_path"]),
                  "framework_patch": {"placements": fw["placements"], "warnings": fw["warnings"]} if fw["overlay"] else None,
                  "harness_files_restored": restored,
                  "stdout_chars": len(out), "stderr_chars": len(err),
                  "stdout_bytes": kept_out.total, "stderr_bytes": kept_err.total,
                  "stdout_truncated": kept_out.truncated, "stderr_truncated": kept_err.truncated,
                  "output_kept": f"first {KEEP_HEAD} and last {KEEP_TAIL} bytes of each stream",
                  "limits": dict(LIMITS),
                  **({"permissions_reset": perms} if perms.get("changed") or perms.get("errors") else {}),
                  "sandbox": {"extra_ro": [str(Path(x).resolve()) for x in extra_ro], "tmpfs_size": TMPFS_SIZE,
                              "scope": dict(SCOPE_LIMITS) if scope else None,
                              "fresh_copy": str(copy) if copy else None,
                              "run_directory": "read-only" if workdir_ro else "writable",
                              **({"fresh_copy_left_out": copy_left_out} if copy_left_out else {})},
                  **({"observer_summary_error": obs_error} if obs_error else {}),
                  **({"harness_errors": harness_errors} if harness_errors else {})}
        if record_lines:
            record["record_lines"] = [l for l in out.splitlines() if l.startswith("RECORD ")][:300]
        if record_extra is not None:
            try:
                record.update(record_extra() if callable(record_extra) else record_extra)
            except Exception as exc:
                record["record_extra_error"] = repr(exc)
        harness_write(rec / "record.json", json.dumps(record, indent=1), rec.parent)
        status = f"TIMEOUT after {limit} s (partial output below)" if timed_out else f"exit code {proc.returncode} after {seconds} s"
        if not timed_out and proc.returncode in (-9, 137) and scope:
            status += f" (killed by SIGKILL; the sandbox's memory limit is {SCOPE_LIMITS['MemoryMax']})"
        def tail(s, k):
            return s[-k:] if len(s) > k else s
        undone = ("" if not restored else "The harness undid what the run wrote at " + ", ".join(restored) +
                  " (files written only by the harness).\n")
        cut = "".join(f"The {name} was {k.total} bytes; the harness kept its first {KEEP_HEAD} and last {KEEP_TAIL} "
                      "bytes.\n" for name, k in (("stdout", kept_out), ("stderr", kept_err)) if k.truncated)
        return (fwpatch.describe(fw, framework) +
                f"run {n}: {status}. Record (kept by the harness): {rec} (code hash {code_hash}).\n" + undone + cut +
                f"--- stdout ({'last 4000 of ' if len(out) > 4000 else ''}{len(out)} characters; full: {rec / 'stdout.txt'})\n"
                f"{tail(out, 4000)}\n"
                f"--- stderr ({'last 2500 of ' if len(err) > 2500 else ''}{len(err)} characters; full: {rec / 'stderr.txt'})\n"
                f"{tail(err, 2500)}\n")
    return tool("RunPython", f"Run a Python script inside the run directory with {framework} installed (CPU only, "
                "at most 600 s, no network). Files under the submission's framework_patch/ are laid over the framework "
                "for the run, as in the evaluation. Returns the exit code and the tail of stdout/stderr; the harness "
                "keeps a record of every run.",
                {"path": {"type": "string"}, "timeout": {"type": "integer"}}, ["path"])(run_python)


WRITES_CODE = ("implement", "direct", "port")  # the stages that write the submission (one per arm)


def framework_patch_note(run):
    """The one line every arm gets when a write into the framework checkout is refused: the task
    statement's framework_patch convention (baselines/task_statement.md), with this run's paths."""
    return (f"Framework files are read-only; to change or add one, put it at {run.sub / 'framework_patch'}/<path "
            f"relative to {FRAMEWORKS[run.framework]}> (the task's framework_patch convention): it is laid over the "
            "framework whenever the code is run.")


TOTAL_KEYS = ("prompt_tokens", "completion_tokens", "cached_tokens", "cache_write_tokens", "tool_calls", "turns")


class Run:
    def __init__(self, arm, paper, framework, out, endpoint, harness=None, stages=None):
        """`harness`: the directory of transcript.jsonl and report.json; harness_dir(out) for a generation run (out of
        the agents' and the sandbox's reach), the map directory itself for a map build. `stages`: stages of
        an earlier attempt kept on record (a map build). The report is saved at once, without a status,
        with pid and pid_start: from the first second a live run is visible as running and a crashed one as a crash
        (paper2frame/status.py)."""
        self.arm, self.paper, self.framework = arm, paper, framework
        self.dir = Path(out).resolve()
        self.sub = self.dir / "submission"
        self.sub.mkdir(parents=True, exist_ok=True)
        self.hdir = Path(harness).resolve() if harness else harness_dir(self.dir)
        self.hdir.mkdir(parents=True, exist_ok=True)
        self.endpoint = endpoint
        self.transcript = self.hdir / "transcript.jsonl"
        self.report_path = self.hdir / "report.json"
        # pid and pid_start: paper2frame/status.py tells a run in progress (report without a top-level
        # status yet, the process alive) from a crashed one
        self.report = {"arm": arm, "paper": paper, "framework": framework, "model": endpoint.model,
                       "stages": list(stages or []), "pid": os.getpid(), "pid_start": round(process_start(), 2)}
        self.started = time.time()
        self.active = []  # stages in progress (the reviewer runs inside the implementer): (name, transcript offset,
        #                   number of stages recorded when it started)
        self.save()

    def stage(self, name, system, user, readable, writable, extra=(), required=None, setup=None, deliverables="",
              deny=(), hints=True, compaction=True, phase_compaction=True, notice_extra=None):
        """`notice_extra`: a callable giving further fact lines for the turn notices (paper2frame: card checks without a
        RECORD line, unrecorded_checks)."""
        box = ToolBox(readable, writable, dict(extra), required=required, agent_feedback=True)
        box.deny_write = [Path(d).resolve() for d in deny]
        if name in WRITES_CODE:  # every arm gets the same pointer when a framework write is refused
            box.write_notes = [(Path(FRAMEWORKS[self.framework]).resolve(), framework_patch_note(self))]
        if setup:
            setup(box)
        # harness facts with the same wording for every arm: the turns left (core/agent.py TURN_NOTICES)
        # and, after every file write to a .py file of the submission, its syntax errors (syntax_note)
        if name in WRITES_CODE:
            box.turn_notice = lambda left: turn_notice(self, left, notice_extra)
            inner = box.after_tool

            def after(tool_name, args, output):
                notes = [syntax_note(self, box, tool_name, args, output),
                         inner(tool_name, args, output) if inner else None]
                return "\n\n".join(n for n in notes if n) or None
            box.after_tool = after
        elif name in ("map", "map_fix"):  # the map stage's state (Paper2Frame only; no other arm has it)
            box.turn_notice = lambda left: map_turn_notice(Path(writable[0]), left)
            box.notice_turns = MAP_NOTICES
            inner = box.after_tool  # the same syntax fact after .py writes as every arm gets

            def after(tool_name, args, output):
                notes = [syntax_note(self, box, tool_name, args, output, root=Path(writable[0]) / "skeleton"),
                         inner(tool_name, args, output) if inner else None]
                return "\n\n".join(n for n in notes if n) or None
            box.after_tool = after
        elif name == "review":
            box.turn_notice = lambda left: (f"Turn budget: {left} turns remain in this conversation, this one "
                                            "included; when they run out, the files are taken as they are at that "
                                            "moment.")
        max_in, max_out = TOKEN_BUDGET.get(name, (None, None))
        self.active.append((name, self.transcript.stat().st_size if self.transcript.exists() else 0,
                            len(self.report["stages"])))
        try:
            res = A.run_agent(name=name, system=system, user=user, toolbox=box, endpoint=self.endpoint,
                              transcript=self.transcript, max_turns=BUDGET[name], deliverables=deliverables,
                              max_input_tokens=max_in, max_output_tokens=max_out, hints=hints, compaction=compaction,
                              phase_compaction=phase_compaction)
        finally:
            self.active.pop()
        self.report["stages"].append({"stage": name, "finished": res.finished, "stop_reason": res.stop_reason,
                                      "summary": res.summary, **res.usage(),
                                      **({"api_error": res.extra["api_error"]} if res.extra.get("api_error") else {})})
        self.save()
        return res

    def save(self):
        self.report["seconds"] = round(time.time() - self.started, 1)
        if self.transcript.exists():
            self.report["by_phase"] = phase_costs(self.transcript)
        if "interrupted" not in self.report:
            self.report["totals"] = {k: sum(s.get(k, 0) for s in self.report["stages"]) for k in TOTAL_KEYS}
        # a new file (O_EXCL|O_NOFOLLOW: in a map directory a skeleton run could leave a link at the tmp
        # path) renamed over the old one: never a half-written report (a signal can arrive during a save)
        tmp = report_tmp(self.report_path)
        try:
            if os.path.islink(tmp) or (os.path.lexists(tmp) and not os.path.isdir(tmp)):
                os.unlink(tmp)
            elif os.path.isdir(tmp):
                shutil.rmtree(tmp)
        except FileNotFoundError:
            pass
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(self.report, indent=1))
        os.replace(tmp, self.report_path)

    def interrupted(self, signame, timed_out=True, cap=None):
        """The process was told to stop: status 'timeout' when the wall-clock cap was reached (SIGTERM from `timeout`),
        else 'stopped: killed', with the usage of the stages that finished plus that of the stage in progress as far as
        the transcript has it."""
        outer = self.active[0] if self.active else None
        done = self.report["stages"][:outer[2]] if outer else self.report["stages"]
        partial = transcript_totals(self.transcript, outer[1]) if outer else {k: 0 for k in TOTAL_KEYS}
        if timed_out:
            self.report.update(status="timeout", finished=False, stop_reason="timeout")
        else:
            self.report.update(status="stopped: killed", finished=False, stop_reason="killed")
        self.report["interrupted"] = {"signal": signame, "stages_in_progress": [a[0] for a in self.active],
                                      "usage_in_progress": partial, "cap": cap,
                                      "note": "totals = finished stages + the stages in progress, from the transcript"}
        self.report["totals"] = {k: sum(s.get(k, 0) for s in done) + partial.get(k, 0) for k in TOTAL_KEYS}
        try:
            self.report["run_records"] = run_summary(self)
        except Exception as exc:  # the report is written regardless
            self.report["run_records"] = {"error": repr(exc)}
        self.save()


def report_tmp(report_path):
    """The temporary file Run.save writes before renaming it over report.json (a map build protects it too)."""
    return Path(report_path).with_name(f".{Path(report_path).name}.{os.getpid()}.tmp")


def transcript_totals(transcript, offset=0):
    """Usage in a transcript from a byte offset on (the TOTAL_KEYS of a stage's usage)."""
    out = {k: 0 for k in TOTAL_KEYS}
    if not Path(transcript).exists():
        return out
    with open(transcript, "rb") as f:
        f.seek(offset)
        for line in f:
            try:
                e = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if e.get("event") == "assistant":
                u = e.get("usage") or {}
                d = u.get("prompt_tokens_details") or {}
                out["turns"] += 1
                out["prompt_tokens"] += u.get("prompt_tokens") or 0
                out["completion_tokens"] += u.get("completion_tokens") or 0
                out["cached_tokens"] += u.get("cache_read") or d.get("cached_tokens") or 0
                out["cache_write_tokens"] += u.get("cache_write") or d.get("cache_write_tokens") or 0
            elif e.get("event") == "tool":
                out["tool_calls"] += 1
    return out


PROBES = ("PROBE C2", "PROBE C3", "PROBE C4", "PROBE C5", "PROBE C6", "PROBE C7")  # prompts/map.md


def tree_key(*parts):
    """Content hash of directories/files/strings: invalidates a cached map when the framework or the map prompt changes."""
    import hashlib
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, Path) and part.is_dir():
            for f in sorted(x for x in part.rglob("*") if x.is_file() and "__pycache__" not in x.parts):
                h.update(os.fsencode(f.relative_to(part)))
                h.update(f.read_bytes())
        else:
            h.update(os.fsencode(part) if isinstance(part, Path) else str(part).encode())
    return h.hexdigest()[:16]


CODE_SUFFIXES = {".py", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".sh"}
CODE_HASH_LIMIT = 64 << 20  # bytes of one file code_digests hashes (a run can write a huge .json)
STATIC_FILE_LIMIT = 16 << 20  # largest file static_copy copies for static_check.py
STATIC_TOTAL_LIMIT, STATIC_MAX_FILES = 256 << 20, 20000  # and at most this much / this many files in all


# Code hash: every regular file under the code root is hashed by its content, whatever its name or
# directory, so a change to any file the code reads (e.g. a data file or a .txt) changes the hash and
# "runs_on_final_code". Left out of the content hash, as the framework_patch overlay leaves them out (fwpatch.SKIP, *.pyc):
# __pycache__/ and .git/ directories and *.pyc files; they are hashed by name, size and modification time instead, so a
# change to them still changes the hash. The harness's own records/ (when it lies inside the code root) is left out
# entirely. A symbolic link is hashed as its text, a special file by its type, a file over CODE_HASH_LIMIT by its first
# CODE_HASH_LIMIT bytes and its size, an unreadable file by its error. Files a recorded run wrote are left out while
# unchanged since (code_key). Records carry "code_hash_version" 2 and these rules ("code_hash_rules"); run_summary
# matches only records of this version.
CODE_HASH_VERSION = 2
META_ONLY_DIRS = tuple(fwpatch.SKIP)  # ("__pycache__", ".git")
META_ONLY_SUFFIXES = (".pyc",)


def code_hash_rules(root=None, exclude=()):
    """The rules of code_digests as the record lists them; `exclude` given: the excluded paths that lie under root."""
    rules = {"content": "every regular file under the code root (first 64 MiB, then its size)",
             "metadata_only": [d + "/" for d in META_ONLY_DIRS] + ["*" + x for x in META_ONLY_SUFFIXES],
             "metadata_note": "hashed by name, size and modification time (not content), as framework_patch leaves "
                              "them out; a change still changes the hash",
             "links": "hashed as their text, never followed", "special_files": "hashed by type",
             "run_outputs": "files a recorded run wrote are left out while unchanged since"}
    if root is not None:
        rules["excluded"] = [str(Path(e).relative_to(root)) + "/ (harness records)" for e in exclude
                             if Path(root) in Path(e).parents]
    return rules


def code_digests(root, exclude=()):
    """{relative path: digest} of every file under root (code_hash_rules). Names are taken as the file system gives them
    (a name that is not valid UTF-8 is kept with surrogateescape and hashed as its bytes, os.fsencode). `exclude`: directories left out entirely (the
    harness's records/ when it lies under root)."""
    root = Path(root)
    skip = {str(Path(e)) for e in exclude}
    out = {}
    files = []
    def unreadable(exc):  # a directory os.walk cannot list is an entry of its own, never silently left out
        if exc.filename and Path(exc.filename) != root:
            out[str(Path(exc.filename).relative_to(root)) + "/"] = f"unreadable-dir:{exc.errno}"
    for d, dirs, names in os.walk(root, followlinks=False, onerror=unreadable):
        dirs[:] = [x for x in dirs if str(Path(d, x)) not in skip]
        files += [Path(d, n) for n in names]
        files += [Path(d, x) for x in dirs if os.path.islink(os.path.join(d, x))]  # a link to a directory: as a link
    for f in sorted(files):
        rel = f.relative_to(root)
        try:
            st = os.lstat(f)
        except OSError as exc:
            out[str(rel)] = f"unreadable:{exc.errno}"
            continue
        if stat.S_ISLNK(st.st_mode):  # a link is hashed as its text, never followed
            out[str(rel)] = hashlib.sha256(b"link:" + os.fsencode(os.readlink(f))).hexdigest()
        elif not stat.S_ISREG(st.st_mode):
            out[str(rel)] = f"special:{stat.S_IFMT(st.st_mode):o}"
        elif any(p in META_ONLY_DIRS for p in rel.parts[:-1]) or f.suffix in META_ONLY_SUFFIXES:
            out[str(rel)] = f"meta:{st.st_size}:{st.st_mtime_ns}"
        else:  # streamed; at most CODE_HASH_LIMIT bytes, then the size stands for the rest
            try:
                digest, _, truncated = file_sha256(f, CODE_HASH_LIMIT)
            except OSError as exc:
                out[str(rel)] = f"unreadable:{exc.errno}:{st.st_size}:{st.st_mtime_ns}"
                continue
            out[str(rel)] = digest if not truncated else f"{digest}+size:{st.st_size}"
    return out


def run_outputs(workdir):
    """Files under the code root that a run created or rewrote ({path: digest after that run}), kept by the harness."""
    f = records_dir(workdir) / "run_outputs.json"
    return json.loads(f.read_text()) if f.exists() else {}


def code_key(root, outputs=None, digests=None, exclude=()):
    """Hash of the files under root (code_digests; `digests` when already computed), so that a run record can be matched
    with the code it ran on. A file a run wrote (`outputs`) is left out while it is unchanged since: it is what the code
    produced, not the code (e.g. the NVFLARE simulator rewrites its workspace under the submission on every run;
    identical code keeps its hash)."""
    h = hashlib.sha256()
    for rel, digest in (digests if digests is not None else code_digests(root, exclude)).items():
        if (outputs or {}).get(rel) == digest:
            continue
        h.update(os.fsencode(rel))  # the name's bytes (the same as .encode() for UTF-8 names)
        h.update(digest.encode())
    return h.hexdigest()[:16]


def phase_costs(transcript):
    """Per-phase turns, tokens and tool errors of the implementer (and totals for other agents), from the transcript."""
    out, phase = {}, {"implement": "1"}
    for line in transcript.open(errors="ignore"):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        agent = e.get("agent", "?")
        key = f"implement:{phase['implement']}" if agent == "implement" else agent
        row = out.setdefault(key, {"turns": 0, "prompt_tokens": 0, "cache_read": 0, "cache_write": 0,
                                   "completion_tokens": 0, "tool_errors": 0})
        if e.get("event") == "assistant":
            u = e.get("usage") or {}
            row["turns"] += 1
            row["prompt_tokens"] += u.get("prompt_tokens") or 0
            d = u.get("prompt_tokens_details") or {}  # OpenAI-compatible usage too (as transcript_totals)
            row["cache_read"] += u.get("cache_read") or d.get("cached_tokens") or 0
            row["cache_write"] += u.get("cache_write") or u.get("cache_write_tokens") or d.get("cache_write_tokens") or 0
            row["completion_tokens"] += u.get("completion_tokens") or 0
        elif e.get("event") == "tool":
            o = e.get("output") or ""
            row["tool_errors"] += o.startswith("ERROR")
            if agent == "implement":
                for marker, ph in (("PHASE 2 OPEN", "2"), ("PHASE 3 OPEN", "3")):
                    if marker in o:
                        phase["implement"] = ph
    return out


RUNNER_IGNORE = ("__pycache__", "*.pyc", "workspace*", "_workspace*", "ws*", "output*")
# Blinding: the map's runner is named by the map prompt (run_skeleton.py, runner_config.json) and prints
# the map check's markers (SKELETON_OK, PROBE Cx). Copied into a submission under those names and with those prints,
# with the map build's modification times kept, it would make every Paper2Frame entry identifiable to a grader. The
# copy phase 3 gets uses generic names (the first free one of each list), the old names replaced in the copied
# text, the map-check prints removed, and the time of the copy as the files' modification time. The map check runs the
# same renamed copy with the prints kept (markers=True), so it checks what phase 3 gets apart from the prints.
RUNNER_ENTRY, RUNNER_CONFIG = "run_skeleton.py", "runner_config.json"  # the names in the map (prompts/map.md)
NEUTRAL_NAMES = {RUNNER_ENTRY: ("run.py", "main.py", "train.py"),
                 RUNNER_CONFIG: ("config.json", "settings.json", "run_config.json")}
MARKER = re.compile(r"SKELETON_OK|PROBE C\d")
RENAME_SUFFIXES = {".py", ".json", ".md", ".txt", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
RENAME_LIMIT = 16 << 20  # larger files are copied as they are


def neutral_names(names):
    """{map name: generic name} for the runner's entry point and settings file, avoiding names already in the runner."""
    taken, out = set(names), {}
    for old, choices in NEUTRAL_NAMES.items():
        new = next((c for c in choices if c not in taken), None)
        if new is not None:
            out[old] = new
            taken.add(new)
    return out


def rename_refs(text, renames):
    """The runner's text with the map names replaced by the generic ones (also the entry point's module name)."""
    for old, new in renames.items():
        text = text.replace(old, new)
        if old.endswith(".py"):
            text = re.sub(rf"\b{re.escape(old[:-3])}\b", new[:-3], text)
    return text


def strip_marker_prints(source):
    """(source, removed, problem): every print(...) statement whose text holds a map-check marker (MARKER) replaced by
    `pass` on its first line (the other lines of a multi-line call left empty, so line numbers stay); the result must
    still parse, else the source is returned unchanged with the problem."""
    import ast
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return source, 0, f"not parsed: {exc.msg}"
    hits = [n for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name) and n.value.func.id == "print"
            and MARKER.search(ast.get_source_segment(source, n) or "")]
    if not hits:
        return source, 0, None
    lines = source.encode().splitlines(keepends=True)  # ast's column offsets count UTF-8 bytes
    for n in sorted(hits, key=lambda x: (x.lineno, x.col_offset), reverse=True):
        a, b = n.lineno - 1, n.end_lineno - 1
        lines[a] = lines[a][:n.col_offset] + b"pass" + lines[b][n.end_col_offset:]
        for i in range(a + 1, b + 1):
            lines[i] = b"\n"
    new = b"".join(lines).decode()
    try:
        ast.parse(new)
    except SyntaxError as exc:
        return source, 0, f"prints not removed (the result did not parse: {exc.msg})"
    return new, len(hits), None


SKELETON_WORD = re.compile(r"(?i)\bskeleton('s)?(?: runner\b)?")


def neutral_comments(source):
    """(source, replaced): the word "skeleton" in comments and docstrings only (never in code or other strings) replaced
    by "runner template" (a comment such as "Single entry point of the skeleton" in a copied runner would point a
    grader to the framework map's skeleton). Unchanged when the source does not tokenize or parse."""
    import ast
    import io
    import tokenize
    try:
        tree = ast.parse(source)
        toks = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (SyntaxError, tokenize.TokenError, IndentationError):
        return source, 0
    doc_lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                doc_lines.add(first.lineno)
    spans = [(t.start, t.end) for t in toks if t.type == tokenize.COMMENT
             or (t.type == tokenize.STRING and t.start[0] in doc_lines)]
    lines = source.splitlines(keepends=True)
    n = 0
    for (r0, c0), (r1, c1) in sorted(spans, reverse=True):
        seg = "".join(lines[r0 - 1:r1])
        start, end = c0, len(seg) - (len(lines[r1 - 1]) - c1)
        new, k = SKELETON_WORD.subn(lambda m: "runner template" + (m.group(1) or ""), seg[start:end])
        if k:
            n += k
            seg = seg[:start] + new + seg[end:]
            lines[r0 - 1:r1] = seg.splitlines(keepends=True)
    out = "".join(lines)
    try:
        ast.parse(out)
    except SyntaxError:
        return source, 0
    return out, n


def copy_runner(runner, dest, markers=False):
    """What phase 3 hands the implementer (and what the map check runs): a copy of skeleton/runner/ only, made without
    following links (a link or special file in the runner is left out and listed, never followed or
    materialised), the settings file's components_dir set to "components" and
    an empty components/ package next to the runner; under generic names (neutral_names; the old names
    replaced in the copied text), modification times = the time of the copy, and without the map-check prints unless
    `markers` (the map check), and with the word "skeleton" in its comments and docstrings reworded (neutral_comments).
    Returns {"entry", "config", "renamed", "left_out", "markers_removed", "markers_left", "comments_reworded",
    "problems"} (entry/config: the names in dest)."""
    runner, dest = Path(runner), Path(dest)
    left_out, problems, markers_left = [], [], []
    removed = reworded = 0
    os.makedirs(dest, exist_ok=True)
    renames = runner_renames(runner)
    for d, dirs, names in os.walk(runner, followlinks=False):
        d = Path(d)
        rel = d.relative_to(runner)
        for x in list(dirs):
            if any(fnmatch_name(x, g) for g in RUNNER_IGNORE) or os.path.islink(d / x):
                dirs.remove(x)
                if os.path.islink(d / x):
                    left_out.append(str(rel / x))
        os.makedirs(dest / rel, exist_ok=True)
        for n in names:
            if any(fnmatch_name(n, g) for g in RUNNER_IGNORE):
                continue
            f = d / n
            st = os.lstat(f)
            if not stat.S_ISREG(st.st_mode):
                left_out.append(str(rel / n))
                continue
            target = dest / rel / (renames.get(n, n) if rel == Path(".") else n)
            if os.path.islink(target) or (os.path.lexists(target) and not os.path.isfile(target)):
                left_out.append(str(rel / n) + " (destination is not a regular file)")
                continue
            fd = os.open(f, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as fh:
                data = fh.read(RENAME_LIMIT + 1)
                small = len(data) <= RENAME_LIMIT
                if small and f.suffix in RENAME_SUFFIXES:
                    try:
                        text = rename_refs(data.decode(), renames)
                        if f.suffix == ".py" and not markers:
                            text, k, problem = strip_marker_prints(text)
                            removed += k
                            if problem:
                                problems.append(f"{rel / n}: {problem}")
                            text, k = neutral_comments(text)
                            reworded += k
                        if not markers and MARKER.search(text):
                            markers_left.append(str(rel / target.name))
                        data = text.encode()
                    except UnicodeDecodeError:
                        pass
                with open(target, "wb") as w:  # a new file's time is the copy's (no copystat)
                    w.write(data)
                    if not small:
                        shutil.copyfileobj(fh, w, HASH_CHUNK)
            os.chmod(target, stat.S_IMODE(st.st_mode) | 0o600)
    cfg = dest / renames.get(RUNNER_CONFIG, RUNNER_CONFIG)
    if cfg.is_file() and not cfg.is_symlink():  # the skeleton's runner points at ../components; here they live next to it
        try:
            c = json.loads(cfg.read_text())
            c["components_dir"] = "components"
            cfg.write_text(json.dumps(c, indent=1))
        except Exception:
            pass
    comp = dest / "components"
    if not os.path.islink(comp):
        comp.mkdir(exist_ok=True)
        (comp / "__init__.py").touch()
    return {"entry": renames.get(RUNNER_ENTRY, RUNNER_ENTRY), "config": renames.get(RUNNER_CONFIG, RUNNER_CONFIG),
            "renamed": renames, "left_out": left_out, "markers_removed": removed, "markers_left": markers_left,
            "comments_reworded": reworded,
            "problems": problems}


def runner_renames(runner):
    """{map name: generic name} that copy_runner uses for the runner in `runner` (also said in the PHASE 2
    OPEN message, before the copy is made)."""
    runner = Path(runner)
    top = [n for n in os.listdir(runner) if not any(fnmatch_name(n, g) for g in RUNNER_IGNORE)] if runner.is_dir() else []
    return neutral_names(top)


def expected_components(runner_config, components):
    """The component names the copied runner's settings expect ("module.Class" values of component_names whose module
    file is in the skeleton's components/, as the map check copies them), each with that module file relative to
    components/ (said in the PHASE 3 OPEN message)."""
    try:
        cfg = json.loads(Path(runner_config).read_text())
    except Exception:
        return []
    out = []
    for v in component_names(cfg):
        rel = Path(*v.split(".")[:-1]).with_suffix(".py")
        f = Path(components) / rel
        if f.is_file() and not f.is_symlink() and (v, str(rel)) not in out:
            out.append((v, str(rel)))
    return out


def fnmatch_name(name, pattern):
    import fnmatch
    return fnmatch.fnmatch(name, pattern)


def named_components(runner_config, components):
    """The component modules runner_config.json names ("module.Class" values whose module file is in the skeleton's
    components/): {module file relative to components/: its path}."""
    try:
        cfg = json.loads(Path(runner_config).read_text())
    except Exception:
        return {}
    out = {}
    for v in component_names(cfg):
        rel = Path(*v.split(".")[:-1]).with_suffix(".py")
        f = Path(components) / rel
        if f.is_file() and not f.is_symlink():
            out[str(rel)] = f
    return out


def component_names(cfg):
    """The "module.Class" names in a runner configuration, at any depth, and {"module": m, "class": c}
    objects as "m.c"."""
    found = []
    if isinstance(cfg, dict):
        mod, cls = cfg.get("module"), cfg.get("class")
        if isinstance(mod, str) and isinstance(cls, str) and re.fullmatch(r"[A-Za-z_][\w.]*", mod) and \
                re.fullmatch(r"[A-Za-z_]\w*", cls):
            found.append(f"{mod}.{cls}")
            cfg = {k: v for k, v in cfg.items() if k not in ("module", "class")}
        for v in cfg.values():
            found += component_names(v)
    elif isinstance(cfg, list):
        for v in cfg:
            found += component_names(v)
    elif isinstance(cfg, str) and re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+", cfg):
        found.append(cfg)
    return found


MAP_MIN_LINES = 20  # a framework_map.md with fewer non-empty lines counts as not written


def map_lines(home):
    """Non-empty lines of the map (None when there is no map file)."""
    f = Path(home) / "framework_map.md"
    if not f.is_file():
        return None
    return sum(1 for l in read_text_file(f).splitlines() if l.strip())


def clip_middle(text, limit=4000, head=1200):
    """`text` cut in the middle when longer than `limit` (the end of a check's output holds the error)."""
    if len(text) <= limit:
        return text
    return text[:head] + f"\n... [{len(text) - limit} characters omitted] ...\n" + text[-(limit - head):]


def map_tree_problems(home):
    """Symbolic links and special files in a map directory: a map is refused (map_status) and never
    marked READY (ensure_map) while it has any; the harness and the implementer read and copy from it."""
    home = Path(home)
    if os.path.islink(home):
        return [f"{home} is a symbolic link (to {os.readlink(home)})"]
    if not home.is_dir():
        return [f"{home} is not a directory"]
    found = []
    for d, dirs, names in os.walk(home, followlinks=False):
        for n in dirs + names:
            f = Path(d) / n
            st = os.lstat(f)
            if stat.S_ISLNK(st.st_mode):
                found.append(f"{f} is a symbolic link (to {os.readlink(f)})")
            elif not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
                found.append(f"{f} is a special file (mode {oct(st.st_mode)})")
            if len(found) >= 20:
                return found + ["(more not listed)"]
    return found


def map_content_key(home):
    """Hash of the parts of a map the implementer gets (framework_map.md and skeleton/, without caches), streamed."""
    home = Path(home)
    h = hashlib.sha256()
    files = [home / "framework_map.md"]
    for d, dirs, names in os.walk(home / "skeleton", followlinks=False):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        files += [Path(d) / n for n in sorted(names) if not n.endswith(".pyc")]
    for f in files:
        h.update(os.fsencode(f.relative_to(home)))
        try:
            h.update(file_sha256(f)[0].encode())
        except OSError:
            h.update(b"<not a regular file>")
    return h.hexdigest()[:16]


def skeleton_problems(framework, home, scratch=None):
    """The map stage ends only when its skeleton really runs (framework-level, paper-independent). The
    map directory may hold no symbolic link or special file, and the runner is run the way phase 3 gets it: a copy of
    skeleton/runner/ ALONE (copy_runner: components_dir "components"), in a scratch directory, with only the component
    modules runner_config.json names copied from skeleton/components/ into components/ (they stand in for the
    implementer's own). A runner that imports anything else of the skeleton (e.g. a model file in components/) fails
    here, as it would in phase 3. Nothing is written into the map directory (the check's records stay in `scratch`, or in
    a temporary directory that is removed). The copy is phase 3's, under the generic names (copy_runner:
    run_skeleton.py -> run.py, runner_config.json -> config.json, the names replaced in its text), with the map-check
    prints kept (markers=True); the copy phase 3 gets differs from it only by those prints."""
    home = Path(home)
    n = map_lines(home)
    problems = ([f"{home / 'framework_map.md'} does not exist"] if n is None else
                [f"{home / 'framework_map.md'} has {n} non-empty lines: write the map (sections 1-7 of the task)"]
                if n < MAP_MIN_LINES else [])
    script = home / "skeleton" / "runner" / "run_skeleton.py"
    if not script.exists():
        return problems + [f"{script} does not exist"]
    if not (home / "skeleton" / "runner" / "runner_config.json").exists():
        problems.append(f"{home / 'skeleton' / 'runner' / 'runner_config.json'} does not exist")
    tree = map_tree_problems(home)
    if tree:
        return problems + ["the map directory must hold only regular files and directories: " + "; ".join(tree)]
    temp = scratch is None
    work = Path(tempfile.mkdtemp(prefix="mapcheck-")) if temp else Path(scratch)
    try:
        if not temp:
            harness_clear(work, work.parent)
            harness_mkdir(work, work.parent)
        work = work.resolve()
        sub = work / "submission"
        info = copy_runner(home / "skeleton" / "runner", sub, markers=True)
        left_out = info["left_out"]
        comps = named_components(home / "skeleton" / "runner" / "runner_config.json", home / "skeleton" / "components")
        for rel, f in comps.items():
            (sub / "components" / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, sub / "components" / rel, follow_symlinks=False)
        out = run_python_tool(framework, work, code_root=sub, label=lambda: "map check")[1][0](
            str(sub / info["entry"]), 600)
        runs = sorted(records_dir(work).glob("run_[0-9]*"))
        full = (runs[-1] / "stdout.txt").read_text(errors="ignore") if runs else ""
    finally:
        if temp:
            shutil.rmtree(work, ignore_errors=True)
            shutil.rmtree(work.parent / (work.name + ".harness"), ignore_errors=True)
            shutil.rmtree(work.parent / (work.name + ".observations"), ignore_errors=True)
    lines = full.splitlines()
    ok = ": exit code 0 after" in out.splitlines()[0] and any(l.strip() == "SKELETON_OK" for l in lines)
    missing = [p for p in PROBES if not any(p in l for l in lines)]
    if not ok or missing:
        try:
            named = component_names(json.loads((home / "skeleton" / "runner" / "runner_config.json").read_text()))
        except Exception:
            named = []
        problems.append(
            "run_skeleton.py must exit 0, print every PROBE line and end with SKELETON_OK when it is run as phase 3 "
            "gets it: a copy of skeleton/runner/ alone in another directory (the harness renames run_skeleton.py and "
            "runner_config.json in the copy and in the copied text, so the runner opens runner_config.json by that "
            "literal name next to its own file; do not create other settings files), with components_dir set to "
            "\"components\" and holding only the component modules that runner_config.json names as \"module.Class\" "
            f"strings (named there: {named or 'none'}; copied: {sorted(comps) or 'none'}); the runner itself must hold "
            "the model and the data and import nothing else of the skeleton"
            + (f" (left out of the copy: {left_out})" if left_out else "") +
            f". Missing: {missing if missing else 'SKELETON_OK / exit code 0'}. Output of that run:\n"
            + clip_middle(out, 3000, 900))
    return problems


def strip_observation_notes(home):
    """Remove a trailing section the harness once wrote from the observer into older maps; the observer is an
    evaluation instrument (the map agent's own text is unchanged)."""
    mp = home / "framework_map.md"
    if mp.exists():
        text = mp.read_text()
        cut = text.split("\n\n## Harness observations of the skeleton run")[0]
        if cut != text:
            mp.write_text(cut)


def map_readable(framework):
    """The parts of a framework's map directory that the implementer (phase 2 on) and the reviewer may read: the map
    and the skeleton; not the map agent's transcript, records, report or other files."""
    home = MAPS / framework
    return [home / "framework_map.md", home / "skeleton"]


def map_harness_only(home, framework):
    """Files in a map directory that only the harness writes."""
    home = Path(home)
    return [records_dir(home), home / ".obs", home / "transcript.jsonl", home / "report.json", home / "READY",
            home / ".lock"]


def map_protected(home):
    """Harness-written files of a map directory that a skeleton run must not change (including the lock and the
    report's temporary file, report_tmp)."""
    home = Path(home)
    return [home / "transcript.jsonl", home / "report.json", home / "READY", home / ".lock",
            report_tmp(home / "report.json")]


RUNNER_CHECK_VERSION = "r9a"  # the runner-only check of skeleton_problems: generic names


def gen_model_id():
    """The model id generation uses: PAPER2FRAME_GEN_MODEL, which the launcher must set (no
    default model; SystemExit without it)."""
    model = os.environ.get("PAPER2FRAME_GEN_MODEL", "").strip()
    if not model:
        raise SystemExit("PAPER2FRAME_GEN_MODEL is not set: the launcher names the generation model (no default)")
    return model


def map_status(framework, scratch=None, model=None):
    """(map report, None) when the framework's map is READY for the current framework copy and map prompt, else
    (None, the reason). Generation never builds or repairs a map (experiments/api_maps.py does). A map
    directory that is a link or holds a link or special file is refused, and the runner must pass the runner-only check
    of skeleton_problems (run here, records in `scratch` or a removed temporary directory, unless READY records a pass
    of the current check version for the map's current content, map_content_key). READY must name the
    model that built the map ("model"), and it must be PAPER2FRAME_MAP_MODEL when set, else `model` (default:
    gen_model_id(), the generation model)."""
    home = MAPS / framework
    tree = map_tree_problems(home) if os.path.lexists(home) else []
    if tree:
        return None, f"{home} must hold only regular files and directories: " + "; ".join(tree)
    ready_file = home / "READY"
    if not ready_file.exists():
        return None, f"{home} has no READY map; build it with experiments/api_maps.py before generating"
    text = ready_file.read_text()
    ready = json.loads(text) if text.startswith("{") else {}
    key = tree_key(FRAMEWORKS[framework], prompt("map"))
    if ready.get("key") != key:
        return None, (f"{home} was built for a different framework copy or map prompt (key {ready.get('key')} != "
                      f"{key}); rebuild it with experiments/api_maps.py before generating")
    # PAPER2FRAME_MAP_MODEL names the one model whose maps every generation model uses (maps
    # built once per framework, shared); unset, a map is used only with the model that built it
    want = os.environ.get("PAPER2FRAME_MAP_MODEL") or model or gen_model_id()
    built_by = ready.get("model")
    if not built_by:
        return None, (f"{ready_file} does not name the model that built the map (READY has no \"model\"; an older "
                      f"map), so it cannot be tied to the generation model {want}; rebuild the map with "
                      f"{want} (experiments/api_maps.py), or, if it is known that {want} built it, add \"model\": "
                      f"\"{want}\" to READY")
    if built_by != want:
        return None, (f"{home} was built by {built_by}, not by the generation model {want} (PAPER2FRAME_GEN_MODEL); a "
                      f"framework map is used only with the model that built it: build one with {want} in its own "
                      "maps directory")
    strip_observation_notes(home)  # older maps carry the observer's notes
    checked = ready.get("runner_only_check") or {}
    if checked.get("content_key") != map_content_key(home) or checked.get("version") != RUNNER_CHECK_VERSION:
        problems = skeleton_problems(framework, home, scratch)
        if problems:
            return None, (f"{home} fails the runner-only skeleton check: " + "; ".join(problems))[:6000]
    return json.loads((home / "report.json").read_text()), None


def map_side_dir(home):
    """The harness's own directory beside a map directory (outside the map agent's reach): earlier
    attempts' files and the last skeleton that passed the check."""
    home = Path(home)
    return home.parent / f"{home.name}.attempts"


def map_resumable(home):
    """A retry continues from the files when the runner exists; else (nothing runnable was written) it
    starts afresh."""
    return (Path(home) / "skeleton" / "runner" / "run_skeleton.py").is_file()


def map_python_tool(framework, home, label):
    """RunPython of the map stages: the plain tool, and when the script is skeleton/runner/run_skeleton.py
    the harness then runs the map check (skeleton_problems: the copy phase 3 gets) and appends its verdict, so the agent
    sees what Finish will see; a skeleton that passes is kept beside the map directory (restore_passed_skeleton)."""
    home = Path(home)
    name, (fn, schema) = run_python_tool(framework, home, code_root=home / "skeleton", label=lambda: label,
                                         protect=map_protected(home))
    runner = (home / "skeleton" / "runner" / "run_skeleton.py").resolve()

    def run_and_check(path, timeout=300):
        out = fn(path, timeout)
        try:
            is_runner = Path(path).resolve() == runner
        except OSError:
            is_runner = False
        if not is_runner or out.startswith("ERROR"):
            return out
        if re.search(r"^run \d+: TIMEOUT after ", out, re.M):  # the check copy would hang the same way
            return out + ("\n\n--- map check skipped: this run reached its time limit; Finish runs the check (limit "
                          "600 s) ---")
        problems = skeleton_problems(framework, home)
        if not runner_problems(home, problems):
            side = map_side_dir(home)
            keep = side / "passed_skeleton"
            harness_clear(keep, home.parent)
            harness_mkdir(side, home.parent)
            shutil.copytree(home / "skeleton", keep, symlinks=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            verdict = ("passed (the map is accepted once you call Finish)" if not problems else
                       "the skeleton passes; still missing:\n- " + "\n- ".join(problems))
        else:
            verdict = "not passed yet:\n- " + "\n- ".join(clip_middle(p, 3000, 900) for p in problems)
        return out + "\n\n--- map check (run by the harness right after this run, as Finish runs it) ---\n" + verdict
    return name, (run_and_check, schema)


def runner_problems(home, problems):
    """The problems of skeleton_problems that concern the skeleton (not the map file)."""
    fmap = str(Path(home) / "framework_map.md")
    return [p for p in problems if not p.startswith(fmap)]


def restore_passed_skeleton(framework, home, run):
    """When a stage ended with a skeleton that fails the check although an earlier state passed it, put that state
    back."""
    home = Path(home)
    keep = map_side_dir(home) / "passed_skeleton"
    if not keep.is_dir() or not runner_problems(home, skeleton_problems(framework, home)):
        return
    broken = map_side_dir(home) / "failed_skeleton_replaced"
    harness_clear(broken, home.parent)
    if os.path.lexists(home / "skeleton"):
        os.replace(home / "skeleton", broken)
    shutil.copytree(keep, home / "skeleton", symlinks=True)
    run.report.setdefault("restored_skeleton", []).append(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def ensure_map(framework, endpoint):
    """Build the framework map + runnable skeleton (once per framework, shared by every paper; paper-independent).
    Used by experiments/api_maps.py only: a generation run checks map_status() and stops if the map is not READY."""
    home = MAPS / framework
    home.mkdir(parents=True, exist_ok=True)
    try:  # never through a link a skeleton run left
        lock_fd = os.open(home / ".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    except OSError as exc:
        raise SystemExit(f"{home / '.lock'} cannot be opened as the map lock: {exc}")
    with os.fdopen(lock_fd, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        key = tree_key(FRAMEWORKS[framework], prompt("map"))
        if (home / "READY").exists():
            report, problem = map_status(framework, model=endpoint.model)
            if report is not None:
                return report
            raise SystemExit(problem)
        user = (f"- Framework checkout ({framework}, read-only): {FRAMEWORKS[framework]}\n"
                f"- Write the map: {home / 'framework_map.md'}\n- Write the skeleton under: {home / 'skeleton'} "
                f"(runner/ and components/)\n")
        previous = json.loads((home / "report.json").read_text()) if (home / "report.json").exists() else None
        # an earlier attempt left its files: keep its cost on record (saved at once by Run)
        run = Run("map", "-", framework, home, endpoint, harness=home,
                  stages=(previous or {}).get("stages", []) if isinstance(previous, dict) else [])
        side = map_side_dir(home)
        harness_clear(side / "passed_skeleton", home.parent)  # a snapshot belongs to one attempt
        user_map = user
        if previous is not None:
            # A retry gets the full map budget, not only the 60-turn fix stage. When the earlier attempt
            # left no runner or no written map, it starts afresh (its files are moved beside the map directory, out of
            # the agent's reach); otherwise it continues from the files with the check's problems.
            k = len([s for s in run.report["stages"] if s.get("stage") == "map"])
            earlier = skeleton_problems(framework, home)
            if not earlier:
                final = []
            elif map_resumable(home):
                user_map = user + ("\nAn earlier session left framework_map.md and the skeleton files; the skeleton does "
                                   "not pass the check yet. Read the files first, then fix the skeleton (and the map where "
                                   "it is wrong), run it, and Finish. Current problems:\n- "
                                   + "\n- ".join(clip_middle(p) for p in earlier) + "\n")
            else:
                moved = side / f"attempt_{k}"
                harness_clear(moved, home.parent)
                harness_mkdir(moved, home.parent)
                for name in ("framework_map.md", "skeleton"):
                    if os.path.lexists(home / name):
                        os.replace(home / name, moved / name)
                run.report.setdefault("restarts", []).append({"moved_to": str(moved), "problems": earlier[:3]})
        if previous is None or skeleton_problems(framework, home):
            run.stage("map", prompt("map"), user_map, [FRAMEWORKS[framework]], [home],
                      [map_python_tool(framework, home, "map")],
                      required=lambda: skeleton_problems(framework, home), deny=map_harness_only(home, framework),
                      deliverables="framework_map.md and a skeleton whose run_skeleton.py prints all PROBE lines and "
                                   "SKELETON_OK")
            restore_passed_skeleton(framework, home, run)
        final = skeleton_problems(framework, home)
        if final:  # one continuation with the concrete problems (framework stage only; same requirement)
            fix_user = user + ("\nThe previous session ended before the skeleton worked. framework_map.md and the skeleton "
                               "files are already there; read them, fix the skeleton (and the map where it is wrong), "
                               "run it, and Finish. Current problems:\n- " + "\n- ".join(clip_middle(p) for p in final)
                               + "\n")
            run.stage("map_fix", prompt("map"), fix_user, [FRAMEWORKS[framework]], [home],
                      [map_python_tool(framework, home, "map_fix")],
                      required=lambda: skeleton_problems(framework, home), deny=map_harness_only(home, framework),
                      deliverables="a skeleton whose run_skeleton.py prints all PROBE lines and SKELETON_OK")
            restore_passed_skeleton(framework, home, run)
            final = skeleton_problems(framework, home)
        run.report["skeleton_ok"] = not final
        if not final:
            strip_observation_notes(home)
        run.save()
        if final:
            raise SystemExit("map stage ended without a working skeleton:\n" + clip_middle("\n".join(final), 3000, 600))
        tree = map_tree_problems(home)  # skeleton_problems checked it; checked again right before READY
        if tree:
            raise SystemExit("map directory holds links or special files: " + "; ".join(tree))
        harness_write(home / "READY", json.dumps({
            "key": key, "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": endpoint.model,  # map_status refuses the map for any other generation model
            "runner_only_check": {"content_key": map_content_key(home), "version": RUNNER_CHECK_VERSION,
                                  "passed": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}), home)
        return run.report


# What the harness reads on the host of a file in the run directory (algorithm_card.md, plan.md, review.md,
# decisions.md): a regular file only, opened without following a link and without blocking (a pipe or a
# link to /dev/zero left by a script reads as empty), at most this many bytes.
TEXT_READ_LIMIT = 4 << 20


def read_text_file(path, limit=TEXT_READ_LIMIT):
    """The text of a regular file (at most `limit` bytes, undecodable bytes dropped); "" when it is absent, a symbolic
    link, a pipe, a device or a directory."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return ""
    with os.fdopen(fd, "rb") as fh:
        if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            return ""
        return fh.read(limit).decode("utf-8", errors="ignore")


def regular_size(path):
    """Size of a regular file (never through a link); -1 when it is absent or anything else."""
    try:
        st = os.lstat(path)
    except OSError:
        return -1
    return st.st_size if stat.S_ISREG(st.st_mode) else -1


def card_ids(path, prefixes="XAR", text=None):
    """IDs like X12, A3, R2 mentioned in a file or text (existence only, no content judgement)."""
    import re
    if text is None:
        text = read_text_file(path)
    return set(re.findall(rf"\b([{prefixes}][0-9]{{1,3}})\b", text))


def card_parts(card):
    """Split algorithm_card.md into part A (scope + elements), B (round structure), C (checks) by '## A/B/C' headings."""
    import re
    text = read_text_file(card)
    parts = {"A": "", "B": "", "C": ""}
    for m in re.finditer(r"^##\s*(?:Part\s+)?([ABC])\b.*?$(.*?)(?=^##\s*(?:Part\s+)?[ABC]\b|\Z)", text, re.S | re.M):
        parts[m.group(1)] += m.group(2)
    return text, parts


def card_headings(card):
    import re
    text = read_text_file(card)
    return {m.group(1) for m in re.finditer(r"^##\s*(?:Part\s+)?([ABC])\b", text, re.M)}


def card_problems(card):
    text, parts = card_parts(card)
    heads = card_headings(card)
    missing_heads = [h for h in "ABC" if h not in heads]
    if missing_heads:  # say exactly which part heading is absent (a check written under part B is not in part C)
        return [f"the card has no heading for part {h} (a line starting with '## {h}', e.g. "
                f"'## {h}. {dict(A='Scope and elements', B='Round structure', C='Checks')[h]}'); the card is read by "
                "these headings, so what belongs to that part must be written under it" for h in missing_heads]
    problems = []
    if "scope" not in parts["A"].lower():
        problems.append("part A has no Scope section")
    xs = card_ids(None, "X", parts["A"])
    if not xs:
        problems.append("part A lists no elements X1, X2, ...")
    if not card_ids(None, "A", parts["C"]):
        problems.append("part C lists no checks A1, A2, ...")
    return problems


def card_unplaced(card):
    """Elements of part A that part B does not mention (advice only: it does not hold back phase 2)."""
    _, parts = card_parts(card)
    xs = card_ids(None, "X", parts["A"])
    return sorted(xs - card_ids(None, "X", parts["B"]), key=lambda x: int(x[1:]))


# '## Files', '## 5. Files to be created', '### E. Files', '## 5 Files', '## 4.2 Files', '## **Files**',
# '## **5. Files**'; never a heading of level 4 or more ('#### Files')
FILES_HEADING = re.compile(r"^(#{2,3})(?!#)[ \t]*(?:\*\*|__)?[ \t]*(?:(?:[0-9]+(?:\.[0-9]+)*\.?|[A-Za-z][.)]|[0-9]+\))"
                           r"[ \t]*)?(?:\*\*|__)?[ \t]*`?Files\b.*$", re.M | re.I)


def plan_files(plan):
    """Files the plan promises: lines like `submission/x.py` in its Files section, a heading of level 2 or 3 that
    starts with "Files" after optional numbering ('## Files', '## 5. Files to be created', '### E. Files'); the
    section ends at the next heading of the same or a higher level. None when the plan has no such section. A listed
    path with a '..' component (or an absolute one) is left out (the harness checks the listed files
    on the host and must not look outside the submission)."""
    text = read_text_file(plan)
    m = FILES_HEADING.search(text)
    if not m:
        return None
    level = len(m.group(1))
    end = re.search(rf"^#{{1,{level}}}(?!#)", text[m.end():], re.M)
    body = text[m.end():m.end() + end.start()] if end else text[m.end():]
    return [f for f in re.findall(r"`(submission/[^`]+)`", body)
            if not os.path.isabs(f) and ".." not in Path(f).parts and "\0" not in f]


def sort_ids(ids):
    return sorted(ids, key=lambda x: (x[0], int(x[1:])))


def element_labels(card):
    """Short label for each X ID from part A and each A ID (check) from part C of the card (for clearer messages; no
    content judgement). A dash after the ID is not part of the label."""
    import re
    _, parts = card_parts(card)
    labels = {}
    for part, letter in (("A", "X"), ("C", "A")):
        for line in parts[part].splitlines():
            m = re.search(rf"\b({letter}[0-9]{{1,3}})\b[\s|:*.)\-\u2013\u2014]*(.*)", line)
            if m and m.group(1) not in labels:
                labels[m.group(1)] = re.sub(r"[|*`]", " ", m.group(2)).strip()[:60]
    return labels


def named(ids, labels):
    return ", ".join(f"{i} ({labels[i]})" if labels.get(i) else i for i in ids)


DECISIONS_HEADER = "# Decisions (recorded by the harness from Decide calls; the paper stays the authority)\n"
DECIDE_KINDS = ("paper does not say", "paper inconsistent", "scope boundary unclear", "math object vs code structure")


def cited_lines(paper_md, text, max_chars=2500):
    """The paper.md lines a text cites ("line 150", "lines 191-201", "lines 156/192/210-212"), as they stand."""
    import re
    lines = read_text_file(paper_md, 64 << 20).splitlines()
    rng = r"\d+(?:\s*(?:-|–|to)\s*\d+)?"
    wanted = []
    for group in re.findall(rf"\blines?\s+({rng}(?:\s*(?:,|/|and|&)\s*{rng})*)", text, re.I):
        for a, b in re.findall(r"(\d+)(?:\s*(?:-|–|to)\s*(\d+))?", group):
            lo, hi = int(a), int(b or a)
            for n in range(lo, min(hi, lo + 12) + 1):
                if n not in wanted and (n > len(lines) or lines[n - 1].strip()):  # blank lines are left out
                    wanted.append(n)
    out, size = [], 0
    for n in wanted:
        row = (f"{n}: {lines[n - 1].strip()[:400]}" if 0 < n <= len(lines) else f"{n}: (paper.md has {len(lines)} lines)")
        if size + len(row) > max_chars:
            out.append("...")
            break
        out.append(row)
        size += len(row)
    return out


def decide_tool(run, phase):
    """Decide: the implementer records a decision on something the paper does not settle. The harness writes it
    to decisions.md (the agent cannot edit that file); a later decision may replace an earlier one. The answer shows the
    paper lines the decision cites, as they stand, so the agent can compare its decision with the cited text."""
    path = run.dir / "decisions.md"
    paper_md = PREPARED / run.paper / "paper.md"

    def decide(question, kind, paper, options, choice, reason, effect, replaces=""):
        text = read_text_file(path) or DECISIONS_HEADER  # never through a link or from a pipe
        n = 1 + len(card_ids(None, "D", "\n".join(l for l in text.splitlines() if l.startswith("## D"))))
        stamp = round(time.time() - run.started)
        entry = (f"\n## D{n} (phase {phase()}, {stamp // 60} min after start)"
                 f"{' - replaces ' + replaces if replaces else ''}\n- question: {question}\n- kind: {kind}\n"
                 f"- what the paper says: {paper}\n- options: {options}\n- choice: {choice}\n- reason: {reason}\n"
                 f"- effect on the algorithm: {effect}\n")
        harness_write(path, text + entry, run.dir)  # a new file renamed over whatever is there
        run.report.setdefault("decisions", []).append({"id": f"D{n}", "phase": phase(), "kind": kind,
                                                       "replaces": replaces or None, "t": stamp})
        run.save()
        cited = cited_lines(paper_md, paper)
        return (f"recorded as D{n} in {path}" + ("" if not cited else
                "\nThe paper lines it cites, as they stand in paper.md:\n" + "\n".join(cited)))
    props = {"question": {"type": "string", "description": "what the implementation needs that the paper does not settle"},
             "kind": {"type": "string", "enum": list(DECIDE_KINDS)},
             "paper": {"type": "string", "description": "what the paper does say about it, with paper.md line numbers"},
             "options": {"type": "string", "description": "the readings or implementations that are possible"},
             "choice": {"type": "string"},
             "reason": {"type": "string", "description": "why the choice is the paper's algorithm: its purpose, its other "
                        "definitions, its experiments or appendix, standard federated-learning practice"},
             "effect": {"type": "string", "description": "how the algorithm's behaviour differs between the options"},
             "replaces": {"type": "string", "description": "ID of an earlier decision this one replaces (optional)"}}
    return tool("Decide", "Record a decision about something the implementation needs that the paper does not settle "
                "(the harness keeps it in decisions.md). Use it whenever you meet such a point, in any phase.",
                props, ["question", "kind", "paper", "options", "choice", "reason", "effect"])(decide)


def run_reviewer(run, framework):
    """Framework reviewer: reads the paper, the card, the plan, the decisions and the framework; writes review.md only.
    Returns {"review_status": "issues" | "no_issues" | "failed", "items": [...], "stop_reason": ...} (only the report's
    top-level "status" is a run status, paper2frame/status.py)."""
    home = MAPS / framework
    review = run.dir / "review.md"
    decisions = run.dir / "decisions.md"
    user = (f"- Paper: {PREPARED / run.paper / 'paper.md'}\n- Card: {run.dir / 'algorithm_card.md'}\n"
            f"- Plan: {run.dir / 'plan.md'}\n- Decisions: {decisions}"
            f"{'' if decisions.exists() else ' (none recorded)'}\n"
            f"- Framework ({framework}, read-only): {FRAMEWORKS[framework]}\n"
            f"- Framework map: {home / 'framework_map.md'}\n- Runnable skeleton: {home / 'skeleton'}\n"
            f"- Write: {review}\n")
    readable = [PREPARED / run.paper, run.dir / "algorithm_card.md", run.dir / "plan.md", decisions,
                Path(FRAMEWORKS[framework])] + map_readable(framework)
    res = run.stage("review", agent_prompt("reviewer", framework), user, readable, [review],
                    required=lambda: [] if review.exists() else [f"{review} has not been written"])
    text = read_text_file(review)
    items = sort_ids(card_ids(None, "R", text))
    if items:
        status = "issues"
    elif res.finished and "no issues" in text.lower():
        status = "no_issues"
    else:
        status = "failed"
    out = {"review_status": status, "items": items, "stop_reason": res.stop_reason, "finished": res.finished}
    run.report["review"] = out
    run.save()
    return out


# turns of Paper2Frame phase 1 (no complete card) or phase 2 (no plan.md) after which phase_length_note is
# said once
PHASE_LENGTH_NOTICE = 40


def phased_setup(run, framework):
    """One implementer conversation; phases open on the existence of their outputs (format only, not content):
    1 paper only -> algorithm_card.md (scope, elements X, round structure B with links, checks A);
    2 + framework, map, skeleton -> plan.md (mentions every X and A); then the reviewer writes review.md, which
      goes straight into the conversation;
    3 runner copied in, RunPython available -> the implementation in submission/.
    Decide is available in every phase."""
    card, plan = run.dir / "algorithm_card.md", run.dir / "plan.md"
    review = run.dir / "review.md"
    out_of_scope = run.sub / "OUT_OF_SCOPE.md"
    home = MAPS / framework
    fw_root = Path(FRAMEWORKS[framework]).resolve()
    state = {"phase": 1, "turn": 0, "phase_from": 0, "length_said": set()}
    run.report["phases"] = []
    card_rule = ("algorithm_card.md has the headings of parts A, B and C, a Scope section and the elements X1, X2, ... in "
                 "part A, and checks A1, A2, ... in part C")

    def mark(ph):
        state["phase"] = ph
        state["phase_from"] = state["turn"]  # the phase's turns are counted from the next request on
        run.report["phases"].append({"phase": ph, "t": round(time.time() - run.started, 1)})
        run.save()

    def path_note(path, mode):
        p = Path(path).resolve()
        inside = lambda root: p == root or root in p.parents
        if mode == "write" and inside(fw_root):  # the pointer to framework_patch itself is every arm's (Run.stage)
            return (None if state["phase"] >= 3 else
                    "framework_patch/ is part of the submission directory, which opens in phase 3.")
        if inside(home.resolve()) and not any(inside(x.resolve()) for x in map_readable(framework)):
            return (f"Of the map directory only {home / 'framework_map.md'} and {home / 'skeleton'} are part of this "
                    "task (from phase 2 on).")
        if state["phase"] == 1 and (inside(fw_root) or inside(home.resolve()) or inside(run.dir)):
            return (f"This is the phase order, not a permission problem: it opens in phase 2, which starts as soon as "
                    f"{card_rule}.")
        if state["phase"] == 2 and inside(run.sub):
            return ("This is the phase order, not a permission problem: the submission directory opens in phase 3, "
                    "right after the independent review of the plan.")
        if not inside(run.dir):
            return "This path is not part of this task."
        return None

    def phase3_layout():
        """Where the runner will be in phase 3, said when phase 2 opens (so the plan's ## Files lists submission
        paths, not the skeleton's own)."""
        try:
            names = runner_renames(home / "skeleton" / "runner")
        except OSError:
            names = {}
        entry, cfg = names.get(RUNNER_ENTRY, RUNNER_ENTRY), names.get(RUNNER_CONFIG, RUNNER_CONFIG)
        return (f" In phase 3 the files of {home / 'skeleton' / 'runner'} are copied into {run.sub}, with "
                f"{RUNNER_ENTRY} as {run.sub / entry} and {RUNNER_CONFIG} as {run.sub / cfg}, and "
                f"{run.sub / 'components'} starts empty. In the Files section of {plan.name}, list only the files you "
                f"will create, as `submission/...` paths.")

    def open_impl(box):
        info = copy_runner(home / "skeleton" / "runner", run.sub)  # no link followed; generic names
        run.report["runner_copy"] = info
        try:  # the demonstrations' key names, for demo_fact (recorded in the report)
            state["demo_keys"] = demo_keys(home / "skeleton")
        except Exception as exc:
            state["demo_keys"] = []
            run.report["skeleton_demo_keys_error"] = repr(exc)
        run.report["skeleton_demo_keys"] = state["demo_keys"]
        if info["left_out"]:
            run.report["runner_copy_left_out"] = info["left_out"]
        cfg, entry = run.sub / info["config"], run.sub / info["entry"]
        box.write_roots = [run.dir.resolve()]
        decisions = run.dir / "decisions.md"
        if not decisions.exists():  # so that it is read-only inside the sandbox from the first run on
            decisions.write_text(DECISIONS_HEADER)
        # the card and the plan too: written by the agent's file tools only, never by the code it runs;
        # the same tool arguments serve the harness's final run (settle_submission)
        state["tool_args"] = {"protect": [decisions, review, card, plan]}
        fn, schema = run_python_tool(framework, run.dir, label=lambda: state["phase"], **state["tool_args"])[1]
        box.extra["RunPython"] = (snapshotting(run, fn), schema)  # snapshot after a successful run.py
        box.compact_now = True  # the plan and the review hold what phase 2 read; every file stays readable
        mark(3)
        # components/ is empty, so the copy does not run as it is; name what its settings expect
        try:
            expected = expected_components(cfg, home / "skeleton" / "components")
        except Exception:
            expected = []
        run.report["expected_components"] = [v for v, _ in expected]
        empty = (f"{run.sub / 'components'} is empty, so the copied runner does not run yet: "
                 + (f"{cfg.name} names " + ", ".join(f'"{v}" (components/{rel})' for v, rel in expected)
                    if expected else f"the components {cfg.name} names must exist there first") + ". ")
        return (f"PHASE 3 OPEN: the skeleton runner has been copied into {run.sub}: the entry point is {entry} (the "
                f"skeleton's {RUNNER_ENTRY}) and the settings are in {cfg} (its {RUNNER_CONFIG}; data sizes and local "
                f"steps per client, rounds, "
                f"participants, seed; set them to what the paper's algorithm allows). " + empty +
                f"Write the main algorithm's server "
                f"and client components in {run.sub / 'components'} from your design and point the runner at them. "
                f"The card and the plan stay writable. RunPython is now available; every run is recorded by the harness "
                f"under {records_dir(run.dir)}. " + card_fact)

    # a fact said when phases 2 and 3 open, so that after a phase-boundary compaction the agent knows the card holds
    # what it read of the paper
    card_fact = f"{card} holds what the paper says about the algorithm (written in phase 1)."

    def phase_length_note(left):
        """core/agent.py turn_hook ( called once before every request with the stage's turns left, this
        one included): a fact, once per phase, when phase 1 has used PHASE_LENGTH_NOTICE turns without a complete card,
        or phase 2 as many without plan.md written."""
        state["turn"] += 1
        ph, used = state["phase"], state["turn"] - 1 - state["phase_from"]
        if ph not in (1, 2) or used != PHASE_LENGTH_NOTICE or ph in state["length_said"] or out_of_scope.exists():
            return None
        try:
            pending = (regular_size(card) <= 300 or bool(card_problems(card))) if ph == 1 else regular_size(plan) <= 200
        except Exception:
            pending = False
        if not pending:
            return None
        state["length_said"].add(ph)
        return (f"Phase {ph} has used {PHASE_LENGTH_NOTICE} turns; {left} turns of the stage remain for this and the "
                "later phases (phase 3 is where the code is written and run).")

    def setup(box):
        box.path_note = path_note
        box.turn_hook = phase_length_note

        def after(name, args, output):
            edited = name in ("Write", "Append", "Edit", "EditLines") and not str(output).startswith("ERROR")
            target = Path(str((args or {}).get("path", ""))).resolve() if edited else None
            if state["phase"] == 1 and target == card.resolve() and regular_size(card) > 300:
                problems = card_problems(card)
                if problems:
                    return ("Phase 2 (framework, map, skeleton) opens as soon as " + card_rule + " (a format check "
                            f"only). Still to do in {card}: " + "; ".join(problems) + ".")
                unplaced = card_unplaced(card)
                advice = ("" if not unplaced else " Note: part B does not mention " + named(unplaced, element_labels(card))
                          + "; if an element is used in the round, say in part B where.")
                box.read_roots += [fw_root] + [x.resolve() for x in map_readable(framework)]
                box.write_roots = [plan.resolve(), card.resolve()]
                box.compact_now = True  # the card holds what phase 1 read; the paper stays readable
                mark(2)
                return (f"PHASE 2 OPEN: now readable: the framework checkout {fw_root}, the map {home / 'framework_map.md'} "
                        f"and the runnable skeleton {home / 'skeleton'}. Write {plan}." + advice + phase3_layout() + " "
                        + card_fact)
            if state["phase"] == 2 and target == plan.resolve() and regular_size(plan) > 200:
                _, parts = card_parts(card)
                need = card_ids(None, "X", parts["A"]) | card_ids(None, "A", parts["C"])
                missing = sort_ids(need - card_ids(plan, "XA"))
                if missing:
                    return (f"The review starts as soon as {plan} mentions every card ID. Not yet mentioned: "
                            + named(missing, element_labels(card)) + ". Add a ## Mapping row for each.")
                r = run_reviewer(run, framework)
                box.read_roots += [review.resolve()]
                if r["review_status"] == "no_issues":
                    head = "The independent reviewer reported no issues.\n\n"
                elif r["review_status"] == "failed":
                    head = (f"REVIEW UNAVAILABLE: the reviewer did not produce a review ({r['stop_reason']}). The run "
                            "continues without it.\n\n")
                else:
                    early = ("" if r["finished"] else f" The reviewer stopped before it finished ({r['stop_reason']}); "
                             "these are the items it had written.")
                    head = (f"REVIEW ARRIVED: an independent reviewer read the paper, your card, your plan, your decisions "
                            f"and the framework.{early} Its review ({review}):\n\n"
                            + read_text_file(review)[:9000] +
                            "\n\nCheck each item against the paper yourself. Where it is right, change the card or the "
                            "plan, and implement it that way; where the paper says otherwise, keep yours.\n\n")
                return head + open_impl(box)
            if name == "RunPython" and state["phase"] >= 3:  # a fact after every run, not a gate
                try:
                    fact = demo_fact(run, state.get("demo_keys", []))
                except Exception:
                    fact = None
                return fact[0].upper() + fact[1:] + "." if fact else None
            return None
        box.after_tool = after
        # a turn without a tool call in phases 1-2 is told what is still open (the same sentence as
        # Finish gets from required()), in place of core/agent.py's default note
        def pending_note():
            if state["phase"] >= 3:  # whether the current code was run, and that Finish is a tool call
                try:
                    ran = run_state(current_code_run(run)[0]) + ". "
                except Exception:
                    ran = ""
                return (ran + "Finish is a tool: when the task is complete, call the Finish tool (a tool call, not "
                        "text in a message).")
            open_items = required()  # phases 1-2: required() has no side effects
            return "Not done yet: " + "; ".join(open_items) + "." if open_items else None
        box.pending_note = pending_note

    def required():
        if out_of_scope.exists():
            return []
        if state["phase"] == 1:  # say what opens the next phase (a format check), not only that it is closed
            if not card.exists():
                return [f"the run is in phase 1: {card} has not been written yet; phase 2 opens as soon as {card_rule}"]
            return [f"the run is in phase 1: phase 2 opens as soon as {card_rule}; still to do in {card}: "
                    + "; ".join(card_problems(card) or ["write the card again with the file tools"])]
        if state["phase"] == 2:
            if not plan.exists():
                return [f"the run is in phase 2: {plan} has not been written yet; the independent review, and then "
                        "phase 3, start as soon as plan.md mentions every card ID"]
            _, parts = card_parts(card)
            need = card_ids(None, "X", parts["A"]) | card_ids(None, "A", parts["C"])
            missing = sort_ids(need - card_ids(plan, "XA"))
            return [f"the run is in phase 2: the independent review, and then phase 3, start as soon as {plan} mentions "
                    "every card ID" + (f"; not yet mentioned: {named(missing, element_labels(card))}" if missing else
                                       "; write plan.md again with the file tools to start it")]
        files = plan_files(plan)
        if files is None or not files:  # said once; a second Finish submits as it is
            if said_files:
                return []
            said_files.append(True)
            what = ("has no Files section (a '## Files' heading)" if files is None else
                    "has a Files section that lists no `submission/...` path")
            return [f"{plan} {what}, so the harness cannot check that the planned files exist. Call Finish again to "
                    "submit as it is"]
        absent = [f"{run.dir / f} does not exist (listed in the Files section of {plan})" for f in files
                  if not os.path.lexists(run.dir / f)]
        if not absent or said_absent:  # said once; a second Finish submits as it is
            return []
        said_absent.append(True)
        return absent + ["create them if they are needed, or call Finish again to submit as it is"]
    said_files, said_absent = [], []

    def finish_facts():  # said once at Finish with last_run_note (phase 3, not when out of scope)
        if out_of_scope.exists() or state["phase"] < 3:
            return []
        return unrecorded_checks(run, card) + [demo_fact(run, state.get("demo_keys", []))]

    def notice_facts():  # added to the turn notices (Run.stage notice_extra)
        if out_of_scope.exists() or state["phase"] < 3:
            return []
        return unrecorded_checks(run, card)
    return setup, required, state, finish_facts, notice_facts


def static_copy(sub, dest):
    """What static_check.py reads, copied from the submission without following links: every directory, every regular
    .py file and every regular file under framework_patch/. Symbolic links and special files are left out and listed
    (static_check.py runs on the host, and a submission file x.py that is a link to /dev/zero or a pipe
    would make it read forever)."""
    left_out = []
    budget = {"bytes": STATIC_TOTAL_LIMIT, "files": STATIC_MAX_FILES}
    for d, dirs, names in os.walk(sub, followlinks=False):
        d = Path(d)
        rel = d.relative_to(sub)
        os.makedirs(dest / rel, exist_ok=True)
        for x in list(dirs):
            if x == "__pycache__" or os.path.islink(d / x):
                dirs.remove(x)
                if x != "__pycache__":
                    left_out.append(str(rel / x))
        for n in names:
            f = d / n
            wanted = f.suffix == ".py" or (rel.parts[:1] == ("framework_patch",) and f.suffix != ".pyc")
            if not wanted:
                continue
            try:
                fd = os.open(f, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except OSError:  # a link (ELOOP) or unreadable
                left_out.append(str(rel / n))
                continue
            with os.fdopen(fd, "rb") as fh:
                st = os.fstat(fh.fileno())
                if not stat.S_ISREG(st.st_mode):
                    left_out.append(str(rel / n))
                    continue
                if st.st_size > STATIC_FILE_LIMIT:  # static_check.py reads every copied file whole
                    left_out.append(f"{rel / n} (larger than {STATIC_FILE_LIMIT} bytes)")
                    continue
                if budget["files"] <= 0 or budget["bytes"] < st.st_size:
                    left_out.append(f"{rel / n} (beyond {STATIC_MAX_FILES} files / {STATIC_TOTAL_LIMIT} bytes)")
                    continue
                data = fh.read(STATIC_FILE_LIMIT + 1)[:STATIC_FILE_LIMIT]
                budget["files"] -= 1
                budget["bytes"] -= len(data)
                (dest / rel / n).write_bytes(data)
    return left_out


def static_check(run):
    """S1: syntax, import and name resolution of the final submission, without importing or running it. Not made when
    the submission (or a directory above it in the run directory) is a symbolic link (code_root_problem). Runs on a
    copy of the submission's regular files (static_copy)."""
    problem = code_root_problem(run.dir, run.sub)
    if problem:
        return {"error": f"not checked: {problem}"}
    out = records_dir(run.dir) / "static_check.json"
    copy = scratch_dir(run.dir) / "static_check_copy"
    try:
        harness_clear(out, run.dir)
        harness_clear(copy, run.dir.parent)
        harness_mkdir(copy, run.dir.parent)
        left_out = static_copy(run.sub, copy)
        if len(left_out) > 200:  # the report stays small
            left_out = left_out[:200] + [f"... and {len(left_out) - 200} more"]
    except HarnessPathError as exc:
        return {"error": f"not checked: {exc}"}
    try:  # the framework as the submission's code sees it: framework_patch laid over it
        harness_mkdir(scratch_dir(run.dir), run.dir.parent)
        fw = fwpatch.build_overlay(run.sub, run.framework, overlay_dir(run.dir, run.framework), base=run.dir)
        patch_note = None
    except (fwpatch.PatchError, HarnessPathError) as exc:
        fw = {"import_path": FRAMEWORK_PATH[run.framework], "checkout": FRAMEWORKS[run.framework], "overlay": None}
        patch_note = f"framework_patch not laid over the framework: {exc}"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    try:
        proc = subprocess.run([str(PY[run.framework]), str(Path(__file__).resolve().parent / "static_check.py"),
                               str(copy), str(fw["import_path"]), str(fw["checkout"]), str(out)],
                              capture_output=True, text=True, timeout=300, env=env)
    except subprocess.TimeoutExpired:
        return {"error": "static_check.py did not finish within 300 s", "framework_patch_error": patch_note,
                "left_out": left_out}
    finally:
        harness_clear(copy, run.dir.parent)
    if proc.returncode != 0 or not out.exists():
        return {"error": (proc.stderr or proc.stdout)[-1500:], "framework_patch_error": patch_note, "left_out": left_out}
    d = json.loads(out.read_text())
    return {"framework": str(fw["import_path"]), "framework_patch_error": patch_note, "python_files": d["python_files"], "syntax_errors": len(d["syntax_errors"]),
            "imports": d["imports_total"], "unresolved_imports": len(d["unresolved"]),
            "missing_names": len(d["names_missing"]), "uncertain_names": len(d["names_maybe"]),
            "entry_points": d["entry_points"], "framework_patch_files": d["framework_patch_files"],
            "left_out": left_out}


def run_summary(run):
    """The harness's own account of RunPython calls: which runs happened, on which code, with which exit."""
    rows = []
    for rec in sorted([*records_dir(run.dir).glob("run_[0-9]*/record.json"),
                       *fallback_records(run.dir).glob("run_[0-9]*/record.json")], key=lambda f: f.parent.name):
        r = json.loads(rec.read_text())
        rows.append({k: r.get(k) for k in ("run", "phase", "script", "exit_code", "timed_out", "seconds", "code_hash",
                                           "code_hash_version")})
    try:  # a script may have left files the harness cannot read
        reset_permissions(run.sub)
    except Exception:
        pass
    final = (code_key(run.sub, run_outputs(run.dir), exclude=[records_dir(run.dir)])
             if run.sub.exists() and not code_root_problem(run.dir, run.sub) else None)
    # only records hashed under the same rules (code_hash_version) can match
    on_final = [r for r in rows if r["code_hash"] == final and r.get("code_hash_version") == CODE_HASH_VERSION]
    return {"runs": rows, "final_code_hash": final, "code_hash_version": CODE_HASH_VERSION,
            "code_hash_rules": code_hash_rules(),
            "runs_on_final_code": [r["run"] for r in on_final],
            "last_run_on_final_code_exit": on_final[-1]["exit_code"] if on_final else None}


def last_run_note(run, said, extra=None):
    """Said once, at the first Finish that is otherwise accepted: whether a recorded run used the code being submitted
    A fact; a second Finish submits as is.
    `extra` (paper2frame): a callable giving further fact lines said at the same Finish (unrecorded_checks,
    demo_fact)."""
    if said:
        return []
    said.append(True)
    s = run_summary(run)
    facts = []
    if not s["runs"]:
        facts.append("no run of the submission was recorded (RunPython)")
    elif not s["runs_on_final_code"]:
        last = s["runs"][-1]
        facts.append(f"the last recorded run (run {last['run']}, exit code {last['exit_code']}) used code that has "
                     f"changed since; no recorded run uses the code being submitted")
    elif s["last_run_on_final_code_exit"] != 0:
        facts.append(f"the last run of the code being submitted ended with exit code "
                     f"{s['last_run_on_final_code_exit']}")
    try:
        facts += [f for f in (extra() if extra else []) if f]
    except Exception:  # a fact the harness cannot work out is left out; Finish is never blocked by it
        pass
    if not facts:
        return []
    return [f"for your information, {'; '.join(facts)} (records: {records_dir(run.dir)}). Call Finish again to "
            "submit as it is"]


def current_code_run(run):
    """(row, record directory) of the latest recorded run whose code hash is that of the code as it is now (run_summary),
    or (None, None) when the current code has not been run."""
    s = run_summary(run)
    if not s["runs_on_final_code"]:
        return None, None
    n = s["runs_on_final_code"][-1]
    row = [r for r in s["runs"] if r["run"] == n][-1]
    where = [b / f"run_{n:03d}" for b in (records_dir(run.dir), fallback_records(run.dir))]
    return row, next((d for d in where if (d / "record.json").is_file()), None)


# Last successful state (Paper2Frame only; not direct, port, the map or the judge): if the run ends broken, the
# submission is the state after the last successful run. In phase 3, after every RunPython of the submission's entry script
# (entry_script: the evaluation's rule) that exits 0 without a timeout, the harness copies submission/ (framework_patch/
# included) to <run>.harness/last_success/ (last_success.json: the run, its record, run_outputs.json at that moment).
# When the implement stage ends, however it ends, settle_submission decides what is submitted. Nothing of it reaches the
# agent or the reviewer (no prompt, budget, turn or tool result changes).
def entry_script(sub):
    """The submission's entry script, relative to sub, by the evaluation's rule (eval/eval_run.py default_script, kept
    identical): submission/run.py; else the one run.py below it (outside framework_patch/ and hidden directories) when
    there is exactly one; else None."""
    sub = Path(sub)
    if (sub / "run.py").is_file():
        return "run.py"
    found = [p for p in sub.rglob("run.py") if p.is_file() and not p.is_symlink()
             and not any(part == "framework_patch" or part.startswith(".") for part in p.relative_to(sub).parts[:-1])]
    return str(found[0].relative_to(sub)) if len(found) == 1 else None


def last_success_dir(workdir):
    """Where the harness keeps the submission as it was after the last successful entry-script run."""
    return harness_dir(workdir) / "last_success"


def submission_tree(root):
    """What settle_submission compares: every directory and every file under root, files by content
    (code_digests: links by their text, special files by type), except __pycache__/ and *.pyc (derived from the
    sources; code_digests hashes them by modification time only)."""
    root = Path(root)
    out = {k: v for k, v in code_digests(root).items()
           if not (any(p in META_ONLY_DIRS for p in Path(k).parts[:-1]) or k.endswith(META_ONLY_SUFFIXES))}
    for d, dirs, _ in os.walk(root, followlinks=False):
        dirs[:] = [x for x in dirs if x not in META_ONLY_DIRS and not os.path.islink(os.path.join(d, x))]
        for x in dirs:
            out.setdefault(str(Path(d, x).relative_to(root)) + "/", "dir")
    return out


def latest_record(workdir):
    """(number, record dict) of the newest RunPython record (records/ or the fallback), or (0, None)."""
    found = [(int(d.name[4:]), d) for base in (records_dir(workdir), fallback_records(workdir))
             for d in base.glob("run_[0-9]*") if d.name[4:].isdigit() and (d / "record.json").is_file()]
    if not found:
        return 0, None
    n, d = max(found)
    try:
        return n, json.loads((d / "record.json").read_text())
    except (OSError, ValueError):
        return n, None


def snapshot_submission(run, record):
    """Copy submission/ to last_success_dir() (a new copy renamed over the old one) with last_success.json."""
    base = harness_dir(run.dir)
    dest, tmp = last_success_dir(run.dir), base / ".last_success.tmp"
    harness_clear(tmp, base.parent)
    left_out = plain_copy(run.sub, tmp)
    harness_clear(dest, base.parent)
    os.rename(tmp, dest)
    outputs = records_dir(run.dir) / "run_outputs.json"
    meta = {"run": record.get("run"), "script": record.get("script"), "code_hash": record.get("code_hash"),
            "timeout_s": record.get("timeout_s"), "t": round(time.time() - run.started, 1),
            "left_out": left_out, "run_outputs": json.loads(outputs.read_text()) if outputs.is_file() else None}
    harness_write(base / "last_success.json", json.dumps(meta, indent=1), base.parent)
    return meta


def snapshotting(run, fn):
    """RunPython of phase 3 with the last-success snapshot after it: the agent's result is returned unchanged."""
    def run_python(path, timeout=300):
        before = latest_record(run.dir)[0]
        out = fn(path, timeout)
        try:
            n, rec = latest_record(run.dir)
            entry = entry_script(run.sub)
            if (n > before and rec and entry and rec.get("script") == str((run.sub / entry).relative_to(run.dir))
                    and rec.get("exit_code") == 0 and not rec.get("timed_out")):
                snapshot_submission(run, rec)
        except Exception as exc:  # never the agent's concern; recorded for the evaluation
            run.report.setdefault("last_success_errors", []).append(repr(exc)[:300])
        return out
    return run_python


def settle_submission(run, tool_args):
    """What the run submits, decided once when the implement stage has ended (Finish, turn or token
    budget, no tool call, an API error). No snapshot: the current code. submission/ the same as the snapshot
    (submission_tree): nothing to do. OUT_OF_SCOPE.md in the current submission: kept (the agent's explicit stop).
    Otherwise the harness runs the entry script once on the current code, with the agent's RunPython (same sandbox,
    limits and protected files; the snapshot run's timeout), recorded under records/ as a harness run; exit 0: the
    current code is kept; else submission/ is replaced by the snapshot (the replaced code stays in
    <run>.harness/replaced_submission/), records/run_outputs.json goes back to its state at the snapshot, and
    report["restored_last_success"] = {run, reason}."""
    meta_file = harness_dir(run.dir) / "last_success.json"
    snap = last_success_dir(run.dir)
    if not meta_file.is_file() or not snap.is_dir():
        return {"decision": "kept", "why": "no successful run of the entry script"}
    meta = json.loads(meta_file.read_text())
    info = {"last_success_run": meta.get("run")}
    problem = code_root_problem(run.dir, run.sub)
    if not problem and run.sub.is_dir():
        reset_permissions(run.sub)
        if submission_tree(run.sub) == submission_tree(snap):
            return dict(info, decision="kept", why="the submission is the same as after the last successful run")
        if os.path.lexists(run.sub / "OUT_OF_SCOPE.md"):
            return dict(info, decision="kept", why="OUT_OF_SCOPE.md is in the submission")
    entry = entry_script(run.sub) if not problem and run.sub.is_dir() else None
    if entry:
        timeout = int(meta.get("timeout_s") or 300)
        fn, _ = run_python_tool(run.framework, run.dir, label=lambda: "harness: final check",
                                record_extra={"harness_run": True, "purpose": "run of the final code "
                                              "after the implement stage ended (not seen by the agent)"},
                                **tool_args)[1]
        before = latest_record(run.dir)[0]
        fn(str(run.sub / entry), timeout)
        n, rec = latest_record(run.dir)
        rec = rec if n > before else None
        info.update(harness_run=n if rec else None, timeout_s=timeout)
        if rec and rec.get("exit_code") == 0 and not rec.get("timed_out"):
            return dict(info, decision="kept", why=f"harness run {n} of {entry} exited 0")
        reason = (f"harness run {n} of {entry} " + ("timed out" if rec.get("timed_out") else
                                                    f"exited {rec.get('exit_code')}")
                  if rec else f"the harness could not run {entry}")
    else:
        reason = (f"the submission cannot be run ({problem})" if problem else
                  "the submission has no entry script (run.py)")
    base = harness_dir(run.dir)
    tmp, old = run.dir / ".submission.restore", base / "replaced_submission"
    harness_clear(tmp, run.dir)
    plain_copy(snap, tmp)
    harness_clear(old, base.parent)
    moved = os.path.lexists(run.sub)
    if moved:
        os.rename(run.sub, old)  # the run directory and its .harness are siblings (one file system)
    try:
        os.rename(tmp, run.sub)
    except OSError:
        if moved:
            os.rename(old, run.sub)  # the submission is never left missing
        raise
    if meta.get("run_outputs") is not None:
        harness_write(records_dir(run.dir) / "run_outputs.json", json.dumps(meta["run_outputs"], indent=1), run.dir)
    run.report["restored_last_success"] = {"run": meta.get("run"), "reason": reason}
    return dict(info, decision="restored", why=reason)


def run_state(row):
    """The state of the latest run of the current code, as one sentence."""
    if row is None:
        return "The current code has not been run"
    if row.get("timed_out"):
        return f"The latest run of the current code (run {row['run']}) reached its time limit"
    return f"The latest run of the current code (run {row['run']}) ended with exit code {row['exit_code']}"


# Turns left at which the map stages are told their state (turns left and whether anything runnable exists yet),
# so that a map agent does not spend its whole budget reading the framework without writing the skeleton runner.
MAP_NOTICES = (100, 60, 25, 10)


def map_turn_notice(home, left):
    """The map stage's turn notice: turns left, what Finish needs, and what is on disk now (files only)."""
    fmap = home / "framework_map.md"
    runner = home / "skeleton" / "runner" / "run_skeleton.py"
    comps = sorted(p.name for p in (home / "skeleton" / "components").glob("*.py")) if (
        home / "skeleton" / "components").is_dir() else []
    try:
        lines = len(read_text_file(fmap).splitlines()) if fmap.is_file() else None
    except OSError:
        lines = None
    state = [f"framework_map.md: {'not written yet' if lines is None else f'{lines} lines'}",
             f"skeleton/runner/run_skeleton.py: {'exists' if runner.is_file() else 'not written yet'}",
             f"skeleton/components/: {', '.join(comps) if comps else 'no .py file yet'}"]
    last = None  # the latest run of the runner (its exit code)
    try:
        for rec in sorted(records_dir(home).glob("run_[0-9]*/record.json")):
            r = json.loads(rec.read_text())
            if r.get("script") == "skeleton/runner/run_skeleton.py":
                last = r.get("exit_code")
    except (OSError, ValueError):
        pass
    if runner.is_file():
        state[1] = ("skeleton/runner/run_skeleton.py: exists, " +
                    ("not run yet" if last is None else f"last run exit code {last}"))
    nudge = ("" if runner.is_file() else " Nothing runnable exists yet: write a minimal skeleton/runner/run_skeleton.py "
             "now (the framework's runner driving a few rounds of plain FedAvg from its stock pieces, printing "
             "SKELETON_OK), run it, and add the PROBE demonstrations once it runs.")
    if lines is None or lines < MAP_MIN_LINES:
        nudge += (" framework_map.md is not written yet: write what you have learned so far into it now (with source "
                  "locations) and extend it as you go.")
    return (f"Turn budget: {left} turns remain in this conversation, this one included. The map is accepted only when "
            "framework_map.md exists and skeleton/runner/run_skeleton.py runs and prints the PROBE lines and "
            "SKELETON_OK. What is not written to a file can be lost when older tool outputs are removed. Now on disk: "
            + "; ".join(state) + "." + nudge)


def turn_notice(run, left, extra=None):
    """The line every arm gets when 25 and 10 turns of its stage remain (core/agent.py TURN_NOTICES): the
    turns left, that the submission is the files as they are when the turns run out, and the state of the latest run
    of the current code. `extra`: further fact lines (paper2frame: unrecorded_checks)."""
    try:
        state = run_state(current_code_run(run)[0]) + "."
    except Exception:  # the harness could not work it out; the turns are said anyway
        state = ""
    try:
        more = [f for f in (extra() if extra else []) if f]
    except Exception:
        more = []
    return " ".join([f"Turn budget: {left} turns remain in this conversation, this one included; when they run out, "
                     "the submission is the files as they are at that moment.", state]
                    + [m[0].upper() + m[1:] + "." for m in more]).strip()


WRITE_TOOLS = ("Write", "Append", "Edit", "EditLines")
# Run by the framework's own Python (the code's version, not the harness's), with the source on stdin: compile() only
# parses and compiles; nothing of the file is imported or run.
COMPILE_CHECK = ("import sys\nsrc = sys.stdin.buffer.read()\ntry:\n    compile(src, sys.argv[1], 'exec', dont_inherit=True)\n"
                 "except SyntaxError as exc:\n    print(exc.lineno, exc.msg, sep='\\t')\n"
                 "except ValueError as exc:\n    print('', exc, sep='\\t')\n")


def syntax_note(run, box, tool_name, args, output, root=None):
    """After a successful Write/Append/Edit/EditLines of a .py file in the submission (every arm): the
    file's syntax error as the framework's Python reports it ("<path>: syntax error at line N: msg"), or None when it
    compiles (or the harness cannot tell). Nothing is said for a file that compiles."""
    if tool_name not in WRITE_TOOLS or str(output).startswith("ERROR") or not isinstance(args, dict):
        return None
    raw = next((args[k] for k in ("path", "file_path", "file", "filename") if args.get(k)), None)
    if not raw:
        return None
    p = Path(box._abs(str(raw))).resolve()
    if p.suffix != ".py" or Path(root or run.sub).resolve() not in p.parents:  # root: the map skeleton
        return None
    try:
        proc = subprocess.run([str(PY[run.framework]), "-I", "-S", "-W", "ignore", "-c", COMPILE_CHECK, str(p)],
                              input=read_text_file(p, STATIC_FILE_LIMIT).encode(), capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    line = proc.stdout.decode(errors="replace").strip().split("\n")[0] if proc.returncode == 0 else ""
    if "\t" not in line:
        return None
    where, msg = line.split("\t", 1)
    return f"{p}: syntax error at line {where}: {msg}" if where else f"{p}: cannot be compiled: {msg}"


def unrecorded_checks(run, card):
    """The checks A<n> of part C of the card that no `RECORD ` line of the latest run of the current code names
    (paper2frame). [] before the card has checks."""
    _, parts = card_parts(card)
    ids = sort_ids(card_ids(None, "A", parts["C"]))
    if not ids:
        return []
    _, rec = current_code_run(run)
    seen = set()
    if rec is not None:
        for line in read_text_file(rec / "stdout.txt", KEEP_HEAD + KEEP_TAIL + (1 << 20)).splitlines():
            m = re.search(r"(?<!\w)RECORD\s(.*)", line)
            if m:
                seen |= card_ids(None, "A", m.group(1))
    missing = [i for i in ids if i not in seen]
    if not missing:
        return []
    return ["checks of the card that no `RECORD A<n>` line of the latest run of the current code names: "
            + ", ".join(missing)]


# The skeleton's demonstrations (paper2frame): prompts/map.md asks the map agent to put every PROBE
# demonstration of skeleton/components/ in a block marked `# PROBE demo (...)`; implementations based on the example
# components must leave them out (e.g. demo values such as extra tensors in real messages).
DEMO_MARK = re.compile(r"#.*\bPROBE demo\b")  # also "# ---- PROBE demo (...) ----"
DEMO_END = re.compile(r"#.*\bEND PROBE demo\b", re.I)
PROBE_LINE = re.compile(r"PROBE C\d")
# a key-like string: no spaces, at least 6 characters, not a prefix ending in a separator; no dots (a dotted name such
# as "fc1.bias" is a parameter of the runner's model, which an implementation keeps)
DEMO_KEY = re.compile(r"[A-Za-z_][\w:\-]{4,}[A-Za-z0-9]")


def _string_tokens(source):
    """[(line, literal value, plain)] of the string literals of a Python source: plain literals with their value, and
    the literal text parts of f-strings (plain False; Python 3.12 and later tokenize those separately); None when it
    does not tokenize."""
    import ast
    import io
    import tokenize
    import warnings
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    out = []
    middle = getattr(tokenize, "FSTRING_MIDDLE", None)
    for t in toks:
        if t.type == tokenize.STRING:
            try:
                with warnings.catch_warnings():  # e.g. "invalid escape sequence" of the submission's strings
                    warnings.simplefilter("ignore")
                    v = ast.literal_eval(t.string)
            except (ValueError, SyntaxError):  # an f-string before Python 3.12: its text as it stands
                out.append((t.start[0], t.string, False))
                continue
            if isinstance(v, str):
                out.append((t.start[0], v, True))
            elif isinstance(v, bytes):
                out.append((t.start[0], v.decode(errors="replace"), True))
        elif middle is not None and t.type == middle:
            out.append((t.start[0], t.string, False))
    return out


def demo_blocks(source):
    """Line ranges (first, last; 1-based) of the `# PROBE demo` blocks of a source: from the marker to the next
    `# END PROBE demo` line when one comes before the next marker, else to the line before the first blank line or
    the first line indented less than the marker."""
    lines = source.splitlines()
    out = []
    for i, l in enumerate(lines):
        if not DEMO_MARK.search(l) or DEMO_END.search(l):
            continue
        nxt = next((k for k in range(i + 1, len(lines)) if DEMO_MARK.search(lines[k]) or DEMO_END.search(lines[k])),
                   None)
        if nxt is not None and DEMO_END.search(lines[nxt]):
            out.append((i + 1, nxt + 1))
            continue
        ind, j = len(l) - len(l.lstrip()), i + 1
        while j < len(lines) and lines[j].strip() and len(lines[j]) - len(lines[j].lstrip()) >= ind \
                and not DEMO_MARK.search(lines[j]):
            j += 1
        out.append((i + 1, j))
    return out


def _py_files(root):
    """Regular .py files under root (no link followed; __pycache__ and RUNNER_IGNORE directories left out)."""
    root = Path(root)
    for d, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__" and not any(fnmatch_name(x, g) for g in RUNNER_IGNORE))
        for n in sorted(names):
            f = Path(d) / n
            if n.endswith(".py") and stat.S_ISREG(os.lstat(f).st_mode):
                yield f


def demo_keys(skeleton):
    """Key-like string literals (DEMO_KEY) inside the `# PROBE demo` blocks of the skeleton's .py files that occur
    nowhere else in the skeleton as a string literal (a key the FedAvg example itself uses is not a demonstration's)."""
    inside, outside = set(), set()
    for f in _py_files(skeleton):
        text = read_text_file(f)
        toks = _string_tokens(text) or []
        blocks = demo_blocks(text)
        for line, v, plain in toks:
            if plain:
                (inside if any(a <= line <= b for a, b in blocks) else outside).add(v)
    return sorted(v for v in inside - outside if DEMO_KEY.fullmatch(v))


def demo_leftovers(run, keys):
    """["file:line (what)"] of the skeleton's demonstration code in the submission's .py files: `# PROBE demo`
    markers, `PROBE C<n>` in a string, and string literals equal to a demonstration key (demo_keys). Files a run
    wrote and nobody changed since (run_outputs) and RUNNER_IGNORE directories are left out."""
    found, keys, outputs = [], set(keys), run_outputs(run.dir)
    for f in _py_files(run.sub):
        sub_rel = str(f.relative_to(run.sub))
        if sub_rel in outputs and outputs[sub_rel] == file_sha256(f, CODE_HASH_LIMIT)[0]:
            continue
        rel, text = f.relative_to(run.dir), read_text_file(f)
        toks = _string_tokens(text)
        for n, l in enumerate(text.splitlines(), 1):
            if DEMO_MARK.search(l):
                found.append(f"{rel}:{n} (# PROBE demo)")
            elif toks is None and PROBE_LINE.search(l.split("#")[0]):  # a file that does not tokenize: by line
                found.append(f"{rel}:{n} ({PROBE_LINE.search(l).group(0)})")
        for line, v, plain in toks or []:
            if PROBE_LINE.search(v):
                found.append(f"{rel}:{line} ({PROBE_LINE.search(v).group(0)})")
            elif plain and v in keys:
                found.append(f"{rel}:{line} ({v!r})")
    return found


def demo_fact(run, keys):
    """The fact line on the skeleton's demonstrations left in the submission, or None (paper2frame)."""
    found = list(dict.fromkeys(demo_leftovers(run, keys)))
    if not found:
        return None
    return ("the submission still contains skeleton demonstration code: " + ", ".join(found[:10])
            + (f" and {len(found) - 10} more" if len(found) > 10 else ""))


def copy_reference(src, dst, check_only=False):
    """Copy a stage-1 submission for the port arm: regular files and directories only. A symbolic link (and any special
    file) is left out and listed, never followed or materialised. The reference itself must be a directory,
    not a symbolic link (the directories above it may be links); otherwise SystemExit."""
    if src is None or not str(src).strip():  # Path("") would be the working directory
        raise SystemExit("--reference is missing: the port arm needs the stage-1 submission directory")
    src = Path(src)
    if not os.path.lexists(src):
        raise SystemExit(f"--reference {src} does not exist")
    if os.path.islink(src):
        raise SystemExit(f"--reference {src} is a symbolic link (to {os.readlink(src)}); give the submission directory itself")
    if not src.is_dir():
        raise SystemExit(f"--reference {src} is not a directory")
    if check_only:
        return []
    dst = Path(dst)
    if os.path.lexists(dst):  # never written into (or through) an existing reference/
        raise SystemExit(f"{dst} already exists; the port arm copies the reference into a fresh run directory (use "
                         "--fresh or a new --out)")
    skipped = []
    for d, dirs, names in os.walk(src, followlinks=False):
        d = Path(d)
        out = dst / d.relative_to(src)
        out.mkdir(parents=True, exist_ok=True)
        for x in list(dirs):
            if x == "__pycache__" or (d / x).is_symlink() or x in REFERENCE_SKIP_DIRS:
                dirs.remove(x)
                if x != "__pycache__":
                    skipped.append(str((d / x).relative_to(src)))
        for n in names:
            f = d / n
            if n.endswith(".pyc"):
                continue
            if not stat.S_ISREG(os.lstat(f).st_mode):
                skipped.append(str(f.relative_to(src)))
                continue
            if not reference_code_file(n, os.lstat(f).st_size):  # code only; documents, logs,
                skipped.append(str(f.relative_to(src)))  # data and pickles may carry the paper's text
                continue
            shutil.copy2(f, out / n, follow_symlinks=False)
    return skipped


# The files of a stage-1 submission the port arm receives: source code and its
# configuration only. Documents (README, notes, summaries), logs, data, pickles and notebooks are left out, since they
# can carry the paper's text and the porting run works from the code alone.
REFERENCE_CODE_SUFFIXES = (".py", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".sh")
# A paper-to-code system can keep the paper itself as JSON next to its code (e.g. segmented
# paper text in a document_segments/ directory). Left out as well: directories of that name, .json files over
# REFERENCE_JSON_MAX bytes, and .json files whose name points to paper or document content.
REFERENCE_SKIP_DIRS = ("document_segments",)
REFERENCE_JSON_MAX = 1 << 20
REFERENCE_DOC_NAME = re.compile(r"paper|document|segment|manuscript|full.?text|pdf|arxiv", re.I)


def reference_code_file(name, size=0):
    low = name.lower()
    if low.endswith(".json") and (size > REFERENCE_JSON_MAX or REFERENCE_DOC_NAME.search(low)):
        return False
    return low.endswith(REFERENCE_CODE_SUFFIXES) or (low.startswith("requirements") and low.endswith(".txt"))


def process_start():
    """When this process started (epoch seconds), from /proc; the time of this call if /proc cannot tell."""
    try:
        ticks = int(Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19])
        btime = next(int(l.split()[1]) for l in Path("/proc/stat").read_text().splitlines() if l.startswith("btime "))
        return btime + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):
        return time.time()


CAP_MARGIN = 2.0  # seconds: a SIGTERM this close to the cap's deadline (or later) is the cap's


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["paper2frame", "direct", "port"])
    ap.add_argument("--reference", default="",
                    help="port arm: the submission directory of another system's standalone implementation")
    ap.add_argument("--paper", required=True)
    ap.add_argument("--framework", required=True, choices=sorted(FRAMEWORKS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--cap-seconds", type=float, default=None,
                    help="the wall-clock cap this run is under (from this process's start); a SIGTERM at or after it is "
                         "recorded as status timeout, an earlier one as 'stopped: killed'. Without it the deadline comes "
                         "from PAPER2FRAME_CAP_DEADLINE (epoch seconds, set by a launcher)")
    args = ap.parse_args()
    if args.cap_seconds is not None:
        cap = {"seconds": args.cap_seconds, "deadline": process_start() + args.cap_seconds, "from": "--cap-seconds"}
    elif os.environ.get("PAPER2FRAME_CAP_DEADLINE"):
        cap = {"deadline": float(os.environ["PAPER2FRAME_CAP_DEADLINE"]), "from": "PAPER2FRAME_CAP_DEADLINE"}
    else:
        cap = None
    if args.arm == "port":  # before anything is created: a missing or linked reference is refused (copy_reference)
        try:
            copy_reference(args.reference, None, check_only=True)
        except SystemExit as exc:
            raise SystemExit(f"port arm: {exc}")
        if not args.fresh and os.path.lexists(Path(args.out) / "reference"):  # a fresh reference/ only
            raise SystemExit(f"port arm: {Path(args.out) / 'reference'} already exists; use --fresh or a new --out")
    if args.fresh:
        for d in (Path(args.out), observations_dir(args.out), harness_dir(args.out)):
            if d.exists():
                shutil.rmtree(d)
    endpoint = generator()
    run = Run(args.arm, args.paper, args.framework, args.out, endpoint)

    def on_sigterm(signum, frame):  # kill a sandbox in progress, keep the status, leave: 'timeout' (exit 124) only when
        # the cap's deadline is reached, any other SIGTERM is 'stopped: killed' (143)
        for pid in list(RUNNING):
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        now = time.time()
        timed_out = bool(cap) and now >= cap["deadline"] - CAP_MARGIN
        info = None if not cap else dict(cap, deadline=round(cap["deadline"], 1),
                                         seconds_before_deadline=round(cap["deadline"] - now, 1))
        try:
            run.interrupted(signal.Signals(signum).name, timed_out=timed_out, cap=info)
        finally:
            os._exit(124 if timed_out else 143)
    signal.signal(signal.SIGTERM, on_sigterm)
    paper = PREPARED / args.paper / "paper.md"
    # written only by the harness: the run records (the transcript, the report and the RunPython scratch live in
    # harness_dir(), outside the run directory)
    harness_only = [records_dir(run.dir)]
    if args.arm == "paper2frame":  # the map must be READY before the run; a run never builds or repairs it
        m, problem = map_status(args.framework, scratch=harness_dir(run.dir) / "map_check", model=endpoint.model)
        if problem:
            run.report.update(status="map_not_ready", finished=False, stop_reason="map_not_ready", map_problem=problem)
            run.save()
            raise SystemExit(f"map not ready: {problem}")
    if args.arm == "direct":
        base = (f"- Paper: {paper}\n- Framework checkout ({args.framework}, read-only): {FRAMEWORKS[args.framework]}\n"
                f"- Run directory (writable): {run.dir}\n- Submission directory: {run.sub}\n"
                f"- Run records (kept by the harness): {records_dir(run.dir)}\n")
        readable = [PREPARED / args.paper, FRAMEWORKS[args.framework]]
    elif args.arm == "port":  # the two-stage baseline: a published paper-to-code system's standalone
        # code, then an agent puts it on the framework, without
        # the paper: no paper in the user message and the paper directory not readable (the RunPython sandbox hides it
        # for every arm); the task text is baselines/port_task_statement.md (prompts/port.md). Tools, budgets, compaction
        # and the harness notices are direct's. --paper still names the cell (report, grading against the paper).
        ref = run.dir / "reference"
        skipped = copy_reference(args.reference, ref)
        run.report["reference"] = str(Path(args.reference).resolve())
        run.report["reference_skipped_links"] = skipped
        base = (f"- Existing implementation to port (copied from another system's output): {ref}\n"
                f"- Framework checkout ({args.framework}, read-only): {FRAMEWORKS[args.framework]}\n"
                f"- Run directory (writable): {run.dir}\n- Submission directory: {run.sub}\n"
                f"- Run records (kept by the harness): {records_dir(run.dir)}\n")
        readable = [FRAMEWORKS[args.framework]]
    if args.arm in ("direct", "port"):
        # The direct arm gets the paper, the framework, the task and the tools, and nothing of Paper2Frame's help:
        # no file requirement at Finish, only the neutral sentence after a turn without a tool
        # call. The one note, at the first Finish, is whether a recorded run used the code being submitted.
        # Compaction: on, with the same
        # mechanism and thresholds as Paper2Frame's agent loop (context budget 90K), since every arm has the same context
        # budget; Paper2Frame's extra compaction when a phase opens is not used (it belongs to Paper2Frame's phases).
        said = []
        run.stage(args.arm, agent_prompt(args.arm, args.framework), base, readable, [run.dir],
                  [run_python_tool(args.framework, run.dir, label=lambda: args.arm)],
                  required=lambda: last_run_note(run, said), deny=harness_only,
                  deliverables="the implementation in the submission directory", hints=False, compaction=True,
                  phase_compaction=False)
    else:
        run.report["map"] = {"path": str(MAPS / args.framework), "totals": m.get("totals"),
                             "seconds": m.get("seconds"), "note": "built once per framework; not in this run's totals"}
        setup, required, state, finish_facts, notice_facts = phased_setup(run, args.framework)
        said = []
        user = (f"- Paper: {paper}\n- Algorithm card (write in phase 1): {run.dir / 'algorithm_card.md'}\n"
                f"- Plan (write in phase 2): {run.dir / 'plan.md'}\n"
                f"- Review (written by an independent reviewer after phase 2): {run.dir / 'review.md'}\n"
                f"- Decisions (written by the harness from your Decide calls): {run.dir / 'decisions.md'}\n"
                f"- Submission directory (phase 3): {run.sub}\n"
                f"- Run records (kept by the harness, phase 3): {records_dir(run.dir)}\n"
                f"- Framework ({args.framework}, read-only, opens in phase 2): {FRAMEWORKS[args.framework]}\n"
                f"- Framework map and runnable skeleton (open in phase 2): {MAPS / args.framework / 'framework_map.md'} "
                f"and {MAPS / args.framework / 'skeleton'}\n")
        run.stage("implement", agent_prompt("implement", args.framework), user, [PREPARED / args.paper, run.dir / "decisions.md"],
                  [run.dir / "algorithm_card.md", run.sub / "OUT_OF_SCOPE.md"],
                  [decide_tool(run, lambda: state["phase"])],
                  required=lambda: required() or last_run_note(run, said, finish_facts), setup=setup,
                  notice_extra=notice_facts,
                  deny=harness_only + [run.dir / "decisions.md", run.dir / "review.md"],
                  deliverables="algorithm_card.md, then plan.md, then the files listed in plan.md")
        run.report["last_phase"] = state["phase"]
        try:  # keep the last successful state when the run ends broken (settle_submission)
            run.report["final_state"] = settle_submission(run, state.get("tool_args", {}))
        except Exception as exc:
            run.report["final_state"] = {"decision": "error", "error": repr(exc)[:500]}
        fs = run.report["final_state"]
        print(f"[harness] final submission: {fs.get('decision')} ({fs.get('why') or fs.get('error')})", flush=True)
        run.save()
    last = run.report["stages"][-1] if run.report["stages"] else {}
    run.report["finished"] = bool(last.get("finished"))
    run.report["stop_reason"] = last.get("stop_reason")
    run.report["status"] = "finished" if run.report["finished"] else f"stopped: {last.get('stop_reason')}"
    if str(last.get("stop_reason") or "").startswith("api_error") and last.get("api_error"):
        run.report["api_error"] = last["api_error"]  # type and status code (paper2frame/status.py)
    run.save()  # the status first: nothing after this line can take it away
    post_process(run)


def post_process(run):
    """What the harness adds to a finished run's report after its status is saved: each step on its own,
    an exception in one recorded under its key ({"error": ...}) and in "post_processing_errors"; the report is saved
    after each step, never without its status. These steps read files the system wrote (submission/, its links and
    names), so they must not be able to turn a finished run into a crash."""
    steps = (("out_of_scope", lambda: os.path.lexists(run.sub / "OUT_OF_SCOPE.md")),
             ("run_records", lambda: run_summary(run)), ("static_check", lambda: static_check(run)))
    for key, fn in steps:
        try:
            run.report[key] = fn()
        except Exception as exc:
            run.report[key] = {"error": repr(exc)}
            run.report.setdefault("post_processing_errors", []).append(f"{key}: {exc!r}")
        try:
            run.save()
        except Exception:
            pass


if __name__ == "__main__":
    main()
