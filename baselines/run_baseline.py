"""Run one published paper-to-code system on one paper (or one (paper, framework) cell), the same way for every system.

With --framework none the published systems run once per paper, framework-free, as the paper-to-repo tools they are:
the task is baseline_task_statement.md (the main-algorithm definition, run.py with a few federated rounds on small
synthetic data, no internet; no framework sentence, no framework path, no framework_patch paragraph); no framework
source is on PYTHONPATH or in the sandbox; the Python environment that runs the system's code is the APPFL environment
(STANDALONE_ENV: it has torch and the usual scientific packages; its editable APPFL install points at a path the
sandbox hides, so `import appfl` fails as for any framework). The standalone output is then put on each framework by
the porting run (paper2frame/pipeline.py --arm port). --framework appfl|nvflare|flower runs the system on one
framework instead (task_statement.md).

  PAPER2FRAME_RELAY_KEY=<run key> python run_baseline.py --system paper2code --paper scaffold --framework appfl \
      --out RUNS/paper2code/scaffold_appfl --base-url http://127.0.0.1:8100/v1 --model openai/gpt-oss-120b \
      [--relay-socket CONTROL_SOCK] [--proxy-log FILE] [--timeout 21600] [--fresh]

What every system gets, through inputs it already has and nothing else:
  - the paper (papers_prepared/<paper>/paper.md) and the shared task statement: in the system's own slot for task
    clarifications when it has one (addendum.md for HiRAS and ReproAgent, --instructions for AutoReproduce),
    otherwise prepended to the paper text (Paper2Code, DeepCode);
  - in per-framework mode, the framework checkout (the same clean copy Paper2Frame uses), read-only at the path the
    statement names;
  - the model through the relay (llm_proxy.py or anthropic_relay.py), which logs token usage under this run;
  - code that the system executes runs with the framework's Python environment and the clean framework source;
  - a wall-clock cap, and a sandbox (SANDBOX below) built from private user, mount, PID, IPC, cgroup and network
    namespaces:
      * no network: the run has its own network namespace with only loopback, so every connection off the machine
        and every DNS lookup fails. The relay is the one way out: with the run's key (environment
        PAPER2FRAME_RELAY_KEY, removed from this process's environment and never given to the system) this harness
        asks the relay's control socket (--relay-socket; by default runs_local/.relay/<port>/relay.sock) for a socket
        bound to this run (relay_common.py bind_run), whose directory is the only thing exposed from the relay side; a
        small forwarder inside the namespace serves 127.0.0.1:<port> from it, so the system keeps the same base URL.
        Every request through that socket is charged to this run, whatever URL or key the system sends; the binding
        is removed when the run ends. The proxy variables pointing at a dead port and the offline switches
        (NETWORK_OFF) stay as a second layer;
      * files: everything under HIDE is hidden (empty tmpfs) except what the run needs, re-exposed at the same paths:
        the system's venv and the framework's venv, the bin/ and lib/ directories of their base interpreters (e.g. the
        conda installation's, uv's Python under the home directories), the frameworks directory and baselines/tools
        (all read-only), and the run directory (writable); /tmp, /var/tmp, /dev/shm and /run (= /var/run) are fresh
        tmpfs, so no system can read earlier results or other runs' files, nor reach a host socket there (the session
        systemd/D-Bus bus under /run/user, docker.sock, tmux and editor sockets in /tmp). A kept path under one of
        these (a run directory or relay socket under /tmp) is bound before the tmpfs covers its root. Abstract Unix
        sockets belong to the network namespace, so the host's are unreachable; System V IPC and POSIX message queues
        are private too (own IPC namespace);
      * privileges: every capability is dropped before the system starts (setpriv: empty bounding and inheritable
        sets, no_new_privs) and no further user namespace can be created, so it cannot mount, unmount or remount
        anything to undo the above;
      * devices: /dev is a minimal tmpfs (null, zero, full, random, urandom, tty, a private shm and pts), so no GPU
        (/dev/nvidia*) or other device node is there;
      * threads: OMP/MKL/OPENBLAS/NUMEXPR thread counts are capped at 8, as in Paper2Frame's RunPython;
      * resource limits (LIMITS, the same values as RunPython's): 64 GiB address space per process, 4 GiB per file
        written, 16384 tasks (processes + threads) in the sandbox. They are set with prlimit inside the sandbox's own
        user namespace, where RLIMIT_NPROC counts only that namespace's tasks (not this uid's processes elsewhere on
        the machine), soft = hard, so nothing in the run can raise them. They are set on the setup shell before the
        relay forwarder starts, so the forwarder has them too;
      * signals: the system starts with every signal at its default action (env --default-signal). `unshare --fork`
        (util-linux 2.37) sets SIGINT and SIGTERM to "ignore" before it forks and that survives exec; without the
        reset every process of a run would ignore both, so the SIGINT sent at the time cap would stop a system only if
        it installed its own handler (Python does not install KeyboardInterrupt for an ignored SIGINT), and a
        multiprocessing.Pool could not terminate its workers;
      * time limit: `unshare --kill-child` gives the sandbox's first process SIGKILL when unshare dies, so the SIGKILL
        to unshare's process group at the cap ends the whole PID namespace, also when the system has left that
        process group (os.setsid());
      * cgroup and /sys: own cgroup namespace (unshare --cgroup, rooted at the systemd scope); /sys is a fresh
        read-only sysfs of the sandbox's network namespace with that cgroup namespace mounted read-only at
        /sys/fs/cgroup (the host's cgroup tree under it is made read-only first). The scope's own memory.max,
        pids.max, cgroup.procs and cgroup.kill belong to this uid, so without this a system could lift its memory and
        task limits or move itself to another cgroup, and /sys/fs/fuse/connections would let it abort this uid's FUSE
        mounts;
      * harness facts: the sandbox runs under a small holder (HOLDER), outside its namespaces and inside the scope
        (which has OOMPolicy=continue). The harness stops the sandbox only through it (SIGINT at the cap, SIGKILL 60 s
        later or on a stop request), and it reads the scope's memory.events (OOM kills) when the sandbox has ended,
        before the scope goes away. The sandbox setup writes its messages to the harness
        (<run>.harness/sandbox_setup.log, kept as sandbox_error.txt exactly when the setup did not complete), never
        to system.log; only after its last line does the system's stderr go to system.log.
        <run>.harness/harness_events.json has oom_kill (from the scope's memory.events; null without a scope),
        harness_signal (the last signal the harness sent into the sandbox, or null) and the stop request the harness
        received. Nothing the system writes (system.log, its exit code) can fake these. A stop request (SIGTERM/SIGINT
        to this process) kills the sandbox and the report says "stopped: killed";
      * multiprocessing: Python's own default start method in every interpreter (nothing is changed).
    Paper2Frame's own RunPython sandbox (paper2frame/pipeline.py SANDBOX_SH) follows the same policy: private user,
    mount, PID, IPC and network namespaces, the hidden roots and /tmp hidden, minimal /dev, no nested user namespace,
    capabilities dropped; the two are separate code with the same policy.
The system's output (stdout and stderr together) goes to system.log through the harness, which writes the first 16 MiB
as it comes and keeps only the last 4 MiB of the rest, written at the end after a line saying how much was dropped; the
report has log_bytes and log_truncated.
The produced code is copied to submission/ without following symlinks (a symlink the system left is skipped and
counted in the report, so the copy and the file counts never read anything outside the run). The copy is made in the
run's harness directory and then moved into place, replacing whatever the system left at submission/ (a link there is
removed, never written through).
Each run works on its own copy of the system's code (no shared output folders between parallel runs).
The report (<run dir>.harness/report.json, beside the run directory, out of the system's reach) gives the status
("stopped: cost_cap" when the relay refused calls of this run because of its per-run cost cap; the process's own
outcome is then in exit_status; "stopped: killed" when the harness was stopped from outside; "timeout" at the cap),
wall-clock seconds and the run's token usage from the relay log. An early report without a status, with this
process's pid and pid_start, is written before anything else, so a live baseline is seen as running
(paper2frame/status.py) and a crashed harness as a failure.
After the sandbox has ended:
  - this uid's access to everything in the run directory is restored first (pipeline.reset_permissions: an lstat walk
    that skips links, u+rwX on directories and regular files), since a system can chmod 0 its files or the run
    directory; the report's "permissions_reset" says what was changed;
  - the final report (status, usage, harness events) is written before any post-processing; the code counts
    (py_new, python_files_nontrivial, ...) and the copy to submission/ come after it, each in its own try block, and
    the report is written again with their results and "postprocess_errors" (empty when all went well);
  - the copy to submission/ is capped (COPY_MAX_FILES files, COPY_MAX_BYTES in all, COPY_MAX_FILE_BYTES per file;
    source files first, then the rest by size); the report's "copy" gives what was copied and what was left out;
  - usage has "upstream_errors" (rows the relay answered itself after an upstream failure: an "error" key, not a
    cost-cap refusal and not a 4xx the upstream returned) and "last_status" (the status of the run's last row).
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import yaml

BL = Path(__file__).resolve().parent
V3 = BL.parent
sys.path[:0] = [str(V3 / "core"), str(V3 / "paper2frame"), str(BL)]
import pipeline as P  # noqa: E402  (framework paths, framework Python environments, prepared papers)
import relay_common  # noqa: E402  (where a relay's Unix socket is)

SYSTEMS = ("paper2code", "deepcode", "autoreproduce", "hiras", "reproagent")
NONE = "none"  # --framework none: framework-free mode (module docstring)
STANDALONE_ENV = "appfl"  # whose Python environment runs a framework-free run's code (module docstring)
FRAMEWORK_NAME = P.FRAMEWORK_NAME  # APPFL, NVFLARE, Flower (one table, pipeline.py)
HIDE = [Path("/data"), Path("/home")]  # everything under these is hidden except the run's keep list
# replaced by empty tmpfs (kept paths under them are re-exposed); /var/run is usually a symlink to /run and is
# skipped by the script when it is one (mounting on it would cover /run, the staging area)
FRESH_TMP = ["/tmp", "/var/tmp", "/dev/shm", "/run", "/var/run"]
THREADS = {k: "8" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
LIMITS = dict(P.LIMITS)  # address space, file size, tasks: the same as RunPython (paper2frame/pipeline.py LIMITS)
# the same as RunPython: every writable tmpfs of the sandbox has this size, and the whole sandbox runs in a transient
# systemd user scope with pipeline.SCOPE_LIMITS (MemoryMax 32G, MemorySwapMax 0, TasksMax 16384) when this uid's
# systemd manager accepts one (pipeline.scope_prefix), else without (report "scope": null)
TMPFS_SIZE = P.TMPFS_SIZE
LOG_HEAD, LOG_TAIL = 16 << 20, 4 << 20  # what system.log keeps of the system's output (module docstring)
# what copy_output copies at most: files, bytes in all, bytes of one file; files with these suffixes first
COPY_MAX_FILES, COPY_MAX_BYTES, COPY_MAX_FILE_BYTES = 20000, 256 << 20, 32 << 20
COPY_WALK_MAX = 200000  # entries looked at under the system's output at most
SOURCE_SUFFIXES = {".py", ".sh", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini", ".txt", ".md", ".ipynb"}
HASH_MAX_BYTES = 4 << 20  # a .py file larger than this is counted but not hashed or read for python_files_nontrivial
TOOLS = {name: shutil.which(name, path="/usr/sbin:/usr/bin:/sbin:/bin")
         for name in ("ip", "setpriv", "python3", "prlimit")}
# second layer only (the network namespace is the real isolation): proxy variables point at a dead port (nothing
# listens there), the relay on 127.0.0.1 is exempt, and the offline switches of the usual tools are on
DEAD = "http://127.0.0.1:9"
NETWORK_OFF = {"HTTP_PROXY": DEAD, "HTTPS_PROXY": DEAD, "http_proxy": DEAD, "https_proxy": DEAD, "ALL_PROXY": DEAD,
               "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost", "HF_HUB_OFFLINE": "1",
               "TRANSFORMERS_OFFLINE": "1", "UV_OFFLINE": "1", "PIP_NO_INDEX": "1", "npm_config_offline": "true",
               "GIT_TERMINAL_PROMPT": "0"}

# Runs as root of a private user namespace (with private mount, PID, network and IPC namespaces) and ends by exec'ing the
# system with every capability dropped. BL_KEEP: paths to re-expose (read-only unless also in BL_RW); BL_HIDE: roots
# to hide; BL_PORT/BL_SOCK: the relay's TCP port to serve inside and the Unix socket it is forwarded to.
SANDBOX = r"""
set -euf
mount -t tmpfs -o size=$BL_TMPFS none /run   # /run first: it is fresh in the end and the staging area meanwhile
mkdir /run/.blkeep
IFS=:
i=0; for d in $BL_KEEP; do mkdir /run/.blkeep/$i; mount --bind "$d" /run/.blkeep/$i; i=$((i+1)); done
for r in $BL_HIDE; do mount -t tmpfs -o size=$BL_TMPFS none "$r"; done
for r in $BL_FRESH; do if [ -d "$r" ] && [ ! -L "$r" ]; then mount -t tmpfs -o size=$BL_TMPFS none "$r"; fi; done
i=0; for d in $BL_KEEP; do
  mkdir -p "$d"; mount --bind /run/.blkeep/$i "$d"
  case ":$BL_RW:" in *":$d:"*) ;; *) mount -o remount,bind,ro "$d" ;; esac
  umount /run/.blkeep/$i; i=$((i+1))
done
unset IFS
rm -rf /run/.blkeep
D=/run/.bldev; mkdir "$D"; mount -t tmpfs -o mode=755,size=1m none "$D"   # a minimal /dev: no GPU or other device nodes
for n in null zero full random urandom tty; do : > "$D/$n"; mount --bind "/dev/$n" "$D/$n"; done
mkdir "$D/shm" "$D/pts"; ln -s /proc/self/fd "$D/fd"; ln -s pts/ptmx "$D/ptmx"
ln -s /proc/self/fd/0 "$D/stdin"; ln -s /proc/self/fd/1 "$D/stdout"; ln -s /proc/self/fd/2 "$D/stderr"
mount --rbind "$D" /dev
umount -l "$D"; rmdir "$D"
mount -t tmpfs -o mode=1777,size=$BL_TMPFS none /dev/shm
mount -t devpts -o newinstance,ptmxmode=0666,mode=620 devpts /dev/pts 2>/dev/null || true
mount -o remount,bind,ro /dev               # nothing can be added to /dev (shm and pts stay writable)
# /sys: every cgroup mount of the host's view made read-only, then covered by a fresh read-only sysfs of this network
# namespace (no fusectl, selinuxfs, bpf, debugfs, ... under it) and, at /sys/fs/cgroup, this sandbox's own cgroup
# namespace (rooted at its scope), read-only: memory.max, pids.max, cgroup.procs, cgroup.kill cannot be written
for c in $(awk '{for(i=7;i<=NF;i++) if($i=="-"){if($(i+1)=="cgroup2"||$(i+1)=="cgroup") print $5; break}}' /proc/self/mountinfo); do
  mount -o remount,bind,ro "$c"; done   # every cgroup mount read-only (8a's lines, as in RunPython's sandbox)
mount -t sysfs -o ro,nosuid,nodev,noexec none /sys
mount -t cgroup2 -o ro,nosuid,nodev,noexec none /sys/fs/cgroup
rm -rf /run/mount           # util-linux's record of the mounts above, recreated by each mount: removed after the last
"$BL_IP" link set lo up
echo 0 > /proc/sys/user/max_user_namespaces  # no nested user namespace (it would hand out capabilities again)
nocaps() { "$BL_SETPRIV" --bounding-set=-all --inh-caps=-all --ambient-caps=-all --no-new-privs "$@"; }
"$BL_PRLIMIT" --pid $$ $BL_LIMITS            # the limits on this process, inherited by the forwarder and the system
nocaps true                                 # dropping the capabilities works (checked before the system starts)
if [ -n "$BL_PORT" ]; then                # the relay's URL inside: 127.0.0.1:<port> -> its Unix socket
  nocaps "$BL_PY3" -I -c "$BL_FWD" "$BL_PORT" "$BL_SOCK" /tmp/.blfwd_ready 2>&1 &   # its errors: system.log
  n=0; while [ ! -e /tmp/.blfwd_ready ]; do
    n=$((n+1)); [ $n -gt 300 ] && { echo "sandbox: relay forwarder did not start" >&2; exit 97; }; sleep 0.1
  done
  rm -f /tmp/.blfwd_ready
fi
cd "$BL_CWD"
sp=$BL_SETPRIV
unset BL_KEEP BL_RW BL_HIDE BL_FRESH BL_CWD BL_PORT BL_SOCK BL_FWD BL_IP BL_SETPRIV BL_PY3 BL_PRLIMIT BL_LIMITS BL_TMPFS
# fd 2 was the harness's setup log until here (sandbox_error.txt when this line is not reached); from here on the
# system's stderr goes with its stdout to system.log, and nothing it starts holds the setup log
echo "@@paper2frame-sandbox-setup-complete@@" >&2
exec 2>&1
exec /usr/bin/env --default-signal "$sp" --bounding-set=-all --inh-caps=-all --ambient-caps=-all --no-new-privs "$@"
"""
SETUP_DONE = "@@paper2frame-sandbox-setup-complete@@"

# The sandbox's first process outside its namespaces, inside the systemd scope when there is one:
# starts the sandbox (unshare ...) in its own process group, forwards the harness's stop requests to that group
# (SIGINT as SIGINT: the cap; SIGUSR1, SIGTERM, SIGHUP as SIGKILL), and when the sandbox has ended reads the memory
# events of its own cgroup (the scope, which still exists because this process is in it) into a JSON file of the
# harness. It then ends the way the sandbox ended (same exit code, or the same signal). System python3, standard
# library only; nothing in the sandbox can see or signal it (other PID and user namespaces).
HOLDER = r"""
import json, os, signal, subprocess, sys, time
events, cmd = sys.argv[1], sys.argv[2:]
p = subprocess.Popen(cmd, start_new_session=True)
sent = []
def fwd(signum, frame):
    sig = signal.SIGINT if signum == signal.SIGINT else signal.SIGKILL
    sent.append({"t": round(time.time(), 3), "received": signal.Signals(signum).name, "sent": sig.name})
    try:
        os.killpg(p.pid, sig)
    except ProcessLookupError:
        pass
for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGUSR1):
    signal.signal(s, fwd)
rc = p.wait()
out = {"exit": rc, "forwarded": sent, "cgroup": None, "memory_events": None}
try:
    out["cgroup"] = next(l[3:].strip() for l in open("/proc/self/cgroup") if l.startswith("0::"))
    with open("/sys/fs/cgroup" + out["cgroup"] + "/memory.events") as f:
        out["memory_events"] = {k: int(v) for k, v in (l.split() for l in f if l.strip())}
except Exception as exc:
    out["error"] = repr(exc)
with open(events + ".tmp", "w") as f:
    json.dump(out, f)
os.replace(events + ".tmp", events)
for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGUSR1):
    signal.signal(s, signal.SIG_DFL)
if rc < 0:
    os.kill(os.getpid(), -rc)
    time.sleep(5)
sys.exit(rc if rc >= 0 else 128 - rc)
"""

# TCP 127.0.0.1:<port> -> Unix socket, inside the sandbox (system python3, standard library only)
FORWARDER = r"""
import asyncio, signal, sys
port, sock, ready = int(sys.argv[1]), sys.argv[2], sys.argv[3]
signal.signal(signal.SIGINT, signal.SIG_IGN)  # the cap's SIGINT is for the system; it may still call the model

async def pipe(r, w):
    try:
        while True:
            data = await r.read(65536)
            if not data:
                break
            w.write(data)
            await w.drain()
        if w.can_write_eof():
            w.write_eof()
    except OSError:
        pass

async def handle(cr, cw):
    try:
        ur, uw = await asyncio.open_unix_connection(sock)
    except OSError:
        cw.close()
        return
    await asyncio.gather(pipe(cr, uw), pipe(ur, cw))
    for w in (uw, cw):
        w.close()

async def main():
    srv = await asyncio.start_server(handle, "127.0.0.1", port)
    open(ready, "w").close()
    async with srv:
        await srv.serve_forever()

asyncio.run(main())
"""


def base_interpreters(venv):
    """The bin/ and lib/ directories (and etc/fonts, for fontconfig, when it exists) of the installation a venv's python
    comes from (pyvenv.cfg `home` is its bin directory), as written and resolved (uv keeps a version symlink), so both
    paths exist inside the sandbox; the rest of that installation (e.g. a conda installation's envs and pkgs) stays
    hidden."""
    cfg = Path(venv) / "pyvenv.cfg"
    if not cfg.exists():
        return set()
    home = next((ln.split("=", 1)[1].strip() for ln in cfg.read_text().splitlines()
                 if ln.split("=", 1)[0].strip() == "home"), None)
    if not home:
        return set()
    roots = {Path(home).parent, Path(home).resolve().parent}
    return {r / sub for r in roots for sub in ("bin", "lib", "etc/fonts") if (r / sub).exists()}  # fonts: fontconfig


def exec_env_of(framework):
    """The framework whose Python environment runs the code: the framework itself, or STANDALONE_ENV (none)."""
    return STANDALONE_ENV if framework == NONE else framework


def keep_paths(system, framework):
    """What a run of `system` on `framework` reads (re-exposed read-only): the two venvs, their base interpreters, the
    frameworks directory (not in framework-free mode) and baselines/tools."""
    fw_env = P.PY[exec_env_of(framework)].parent.parent
    return [BL / "envs" / system, fw_env, *([] if framework == NONE else [V3 / "frameworks"]), BL / "tools",
            *base_interpreters(BL / "envs" / system), *base_interpreters(fw_env)]


def exec_pythonpath(framework):
    """PYTHONPATH of every process in the sandbox: the clean framework source only; empty in framework-free mode."""
    return "" if framework == NONE else str(P.FRAMEWORK_PATH[framework])


def keep_list(paths):
    """Existing paths under a hidden or fresh root, without duplicates and without paths inside another kept path
    (a path elsewhere is visible anyway)."""
    roots = [*HIDE, *map(Path, FRESH_TMP)]
    out = []
    for p in sorted({Path(p) for p in paths}, key=lambda p: len(p.parts)):
        if not p.exists() or not any(h == p or h in p.parents for h in roots):
            continue
        if not any(k == p or k in p.parents for k in out):
            out.append(p)
    return out


def sandbox(cmd, keep, rw, cwd, relay_port=None, relay_sock=None, events=None):
    """argv and environment additions that run `cmd` in the sandbox (module docstring). The argv starts the holder
    (HOLDER, in the systemd scope when there is one), which writes the scope's memory events to `events` (a file the
    harness reads; required) when the sandbox has ended."""
    missing = [n for n, p in TOOLS.items() if not p]
    if missing:
        raise SystemExit(f"sandbox: missing {missing}")
    if not events:
        raise SystemExit("sandbox: an events file for the holder is required")
    keep = keep_list([*keep, rw, *([Path(relay_sock).parent] if relay_sock else [])])
    under_run = [str(k) for k in keep if any(r == k or r in k.parents for r in (Path("/run"), Path("/var/run")))]
    if under_run:  # /run is covered first (it is the staging area), so nothing under it can be re-exposed
        raise SystemExit(f"sandbox: cannot keep paths under /run: {under_run}")
    under_dev = [str(k) for k in keep if Path("/dev") in k.parents or Path("/sys") in k.parents]
    if under_dev:  # /dev and /sys are replaced after the kept paths are bound
        raise SystemExit(f"sandbox: cannot keep paths under /dev or /sys: {under_dev}")
    env = {"BL_KEEP": ":".join(map(str, keep)), "BL_RW": str(rw), "BL_HIDE": ":".join(map(str, HIDE)),
           "BL_FRESH": ":".join(t for t in FRESH_TMP if t != "/run"),  # /run is the script's first mount
           "BL_CWD": str(cwd), "BL_PORT": str(relay_port or ""),
           "BL_SOCK": str(relay_sock or ""), "BL_FWD": FORWARDER, "BL_IP": TOOLS["ip"], "BL_SETPRIV": TOOLS["setpriv"],
           "BL_PY3": TOOLS["python3"], "BL_PRLIMIT": TOOLS["prlimit"], "BL_LIMITS": P.limit_args(LIMITS),
           "BL_TMPFS": TMPFS_SIZE}
    scope = P.scope_prefix()  # [] when this uid's systemd manager does not accept a scope
    if scope:  # systemd-run needs the user manager's address; the sandbox does not get it (env -u)
        # OOMPolicy=continue: systemd's default (stop) ends the whole scope, holder included, after the
        # kernel's OOM kill of one process, so nothing could record it; with continue the kernel kills the largest
        # process only (as on a plain machine), the system may go on, and the holder reads oom_kill afterwards
        scope = [*scope, "--property=OOMPolicy=continue", "/usr/bin/env", "-u", "XDG_RUNTIME_DIR", "-u", "DBUS_SESSION_BUS_ADDRESS", "-u",
                 "INVOCATION_ID"]
        env.update({k: os.environ[k] for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS") if k in os.environ})
    # --cgroup: its own cgroup namespace, rooted at the scope; the script mounts it read-only
    argv = [*scope, TOOLS["python3"], "-I", "-c", HOLDER, str(events),
            "unshare", "--user", "--map-root-user", "--mount", "--pid", "--net", "--ipc", "--cgroup", "--fork",
            "--kill-child", "--mount-proc",
            "sh", "-c", SANDBOX, "sh", *[str(c) for c in cmd]]
    return argv, env


def sandbox_scope(argv):
    """The scope limits the sandbox runs under (None when there is no scope)."""
    return dict(P.SCOPE_LIMITS) if argv and argv[0] != TOOLS["python3"] else None


def relay_endpoint(base_url, relay_socket=""):
    """(port, control socket) of the relay a base URL names: it must be on 127.0.0.1/localhost (the sandbox has no
    other network), and its control socket (given, or the conventional one for the port) must exist."""
    u = urlparse(base_url)
    if u.hostname not in ("127.0.0.1", "localhost") or not u.port:
        raise SystemExit(f"--base-url must be http://127.0.0.1:<port>/... (the relay); got {base_url}")
    sock = Path(relay_socket or relay_common.socket_path(V3, u.port))
    if not sock.is_socket():
        raise SystemExit(f"the relay's control socket {sock} does not exist: start the relay with --unix {sock}")
    return u.port, sock


def run_socket(control, key):
    """A socket of the relay bound to this run (relay_common.bind_run): its path, checked."""
    try:
        sock = Path(relay_common.bind_run(control, key))
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"the relay did not give this run a socket: {exc}")
    if not sock.is_socket():
        raise SystemExit(f"the relay's run socket {sock} does not exist")
    if len(str(sock)) > 100:
        raise SystemExit(f"Unix socket path too long ({len(str(sock))} characters): {sock}")
    return sock


def task_statement(framework):
    if framework == NONE:  # framework-free (no framework sentence, path or framework_patch)
        return (BL / "baseline_task_statement.md").read_text().rstrip("\n")
    return (BL / "task_statement.md").read_text().format(
        framework_name=FRAMEWORK_NAME[framework], framework_path=P.FRAMEWORKS[framework]).rstrip("\n")


def copy_system(system, dest):
    shutil.copytree(BL / system, dest, ignore=shutil.ignore_patterns(".git", "__pycache__", "outputs", "output",
                                                                        "deepcode_lab", "logs"))


# ---- per-system setup: returns (command, cwd, extra env); all paths are inside the run directory --------------------

def setup_paper2code(run, model, base_url, combined):
    out, repo = run / "work" / "artifacts", run / "work" / "repo"
    out.mkdir(parents=True), repo.mkdir(parents=True)
    py = BL / "envs" / "paper2code" / "bin" / "python"
    codes = run / "system" / "codes"
    common = ["--paper_name", "paper", "--gpt_version", model, "--pdf_latex_path", str(combined),
              "--paper_format", "LaTeX", "--output_dir", str(out)]
    # the same steps, arguments and order as upstream scripts/run_latex.sh
    steps = [[py, codes / "1_planning.py", *common],
             [py, codes / "1.1_extract_config.py", "--paper_name", "paper", "--output_dir", out],
             ["cp", "-rp", out / "planning_config.yaml", repo / "config.yaml"],
             [py, codes / "2_analyzing.py", *common],
             [py, codes / "3_coding.py", *common, "--output_repo_dir", repo]]
    script = " && ".join(" ".join(f"'{a}'" for a in step) for step in steps)
    # request timeout: the OpenAI SDK default (600 s per request, 2 SDK retries), as every system
    return ["bash", "-c", script], run / "system" / "scripts", {"OPENAI_API_KEY": "EMPTY", "OPENAI_BASE_URL": base_url}


def setup_deepcode(run, model, base_url, combined, env, provider="openai"):
    sysdir = run / "system"
    venv = BL / "envs" / "deepcode"
    cfg_path = sysdir / "mcp_agent.config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["llm_provider"] = provider
    if provider == "anthropic":  # its own Anthropic support (mcp-agent), pointed at the relay
        cfg.setdefault("anthropic", {}).update(default_model=model, base_url=base_url)
        # its Anthropic calls are not streamed, and the Anthropic SDK refuses an unstreamed request whose max_tokens
        # implies over 10 minutes (> ~21333) on the client side; its token limits (read from the openai section for
        # every provider, 40000/32768) are kept under that. This is only the client's value: anthropic_relay.py sets
        # every request's max_tokens to exactly 32000 on the server side, so DeepCode's calls carry the same 32000 as
        # every other system's. (The Anthropic SDK's own read timeout, 600 s by default, still applies to these
        # unstreamed calls: an answer that takes longer is retried by the SDK. The OpenAI path keeps the OpenAI SDK
        # default, 600 s per request, as every system.)
        cfg["openai"]["base_max_tokens"] = min(cfg["openai"].get("base_max_tokens", 21000), 21000)
        cfg["openai"]["retry_max_tokens"] = min(cfg["openai"].get("retry_max_tokens", 21000), 21000)
    else:
        cfg.setdefault("openai", {})["default_model"] = model
    servers = cfg["mcp"]["servers"]
    for name, srv in servers.items():  # launch every tool server with DeepCode's own interpreter / pre-installed binaries
        if srv.get("command") in ("python", "python3"):
            srv["command"] = str(venv / "bin" / "python")
    servers["filesystem"].update(command=str(BL / "tools" / "npm-global" / "bin" / "mcp-server-filesystem"), args=["."])
    servers["brave"].update(command=str(BL / "tools" / "npm-global" / "bin" / "mcp-server-brave-search"), args=[])
    servers["fetch"].update(command=str(venv / "bin" / "mcp-server-fetch"), args=[])
    # MCP passes only a few variables (PATH, HOME, ...) to tool servers, so the experiment environment and the
    # no-internet settings are written into each server's own env; "." stays first for DeepCode's own tool modules
    passed = {k: v for k, v in env.items()
              if k in NETWORK_OFF or k in THREADS or k in ("BASELINE_EXEC_PYTHON", "TIKTOKEN_CACHE_DIR")}
    for srv in servers.values():
        own = srv.get("env") or {}
        if not env.get("PYTHONPATH"):  # framework-free mode: nothing to add
            pass
        elif "PYTHONPATH" in own:
            own["PYTHONPATH"] = own["PYTHONPATH"] + os.pathsep + env["PYTHONPATH"]
        else:
            own["PYTHONPATH"] = env["PYTHONPATH"]
        srv["env"] = {**own, **passed}
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    (sysdir / "mcp_agent.secrets.yaml").write_text(yaml.safe_dump(
        {"openai": {"api_key": "EMPTY", "base_url": base_url},
         "anthropic": {"api_key": "relay-holds-key" if provider == "anthropic" else ""}, "google": {"api_key": ""}}))
    return [str(venv / "bin" / "python"), "cli/main_cli.py", "--file", str(combined)], sysdir, {}


def setup_hiras(run, model, base_url, case, framework):
    sysdir = run / "system"
    data = sysdir / "data" / "paperbench" / case
    data.mkdir(parents=True)
    shutil.copy(run / "inputs" / "paper.md", data / "paper.md")
    shutil.copy(run / "inputs" / "addendum.md", data / "addendum.md")
    (sysdir / "splits" / "paper2frame.txt").write_text(case + "\n")
    alias = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
    cmd = [str(BL / "envs" / "hiras" / "bin" / "python"), "run.py", "--data_dir", "data/", "--output_dir", "output/",
           "--run_dir", "run", "--benchmark", "paperbench", "--split", "paper2frame", "--model", alias,
           "--base_env_name", "paper2frame", "--exp_env_name", "paper2frame"]  # equal names: no conda clone (their option)
    return cmd, sysdir, {"HIRAS_API_BASE": base_url, "HIRAS_MODEL_ID": model, "HIRAS_MODEL_ALIAS": alias,
                         "HIRAS_EXEC_VENV": str(P.PY[exec_env_of(framework)].parent.parent)}


def setup_reproagent(run, model, base_url, case):
    sysdir = run / "system"
    data = sysdir / "paperbench_data" / case
    data.mkdir(parents=True)
    shutil.copy(run / "inputs" / "paper.md", data / "paper.md")
    shutil.copy(run / "inputs" / "addendum.md", data / "addendum.md")
    env = {}
    for stage in ("NODE", "STRUCTURED_STAGE"):
        env.update({f"PAPERBENCH_REPRO_{stage}_MODEL": model, f"PAPERBENCH_REPRO_{stage}_BASE_URL": base_url,
                    f"PAPERBENCH_REPRO_{stage}_API_KEY": "EMPTY"})
    env["PAPERBENCH_REPRO_GITHUB_TOKEN"] = ""
    cmd = [str(BL / "envs" / "reproagent" / "bin" / "python"), "run_paperbench.py", case,
           "--data-root", "paperbench_data", "--run-id", case, "--stage", "repair",  # the README's full run
           "--no-clone-references", "--language", "en"]
    return cmd, sysdir, env


def setup_autoreproduce(run, model, base_url, statement):
    # its own slots: --instructions (task), --paper-path; no dataloader ("none": its own path that asks the model to
    # write one); --import-exp-config "" turns off its benchmark's per-paper config (argparse bool of an empty string)
    # request timeout: the OpenAI SDK default (600 s per request, 2 SDK retries), as every system
    cmd = [str(BL / "envs" / "autoreproduce" / "bin" / "python"), "reproduce.py", "--llm-backend", model,
           "--paper-path", str(run / "inputs" / "paper.md"), "--dataloader-path", "none", "--import-exp-config", "",
           "--instructions", statement]
    return cmd, run / "system", {"OPENAI_API_KEY": "EMPTY", "BASE_URL": base_url}


def native_output(system, run, case):
    """Where the system put the code it produced (None when it is not there). Nothing here follows a link the system
    left: entries are looked at with lstat, so a dangling or outside link is skipped, never an error."""
    try:
        return _native_output(system, run, case)
    except OSError:
        return None


def _is_dir(p):
    try:
        return stat.S_ISDIR(os.lstat(p).st_mode)
    except OSError:
        return False


def _native_output(system, run, case):
    sysdir = run / "system"
    if system == "paper2code":
        return run / "work" / "repo"
    if system == "deepcode":
        papers = sorted((p for p in (sysdir / "deepcode_lab" / "papers").glob("*") if _is_dir(p)),
                        key=lambda p: os.lstat(p).st_mtime)
        if not papers:
            return None
        code = papers[-1] / "generate_code"
        # no fallback to the whole paper directory: it holds document_segments/ (the paper's text cut into pieces),
        # which the porting run would get as reference/ (a run without generate_code has no code)
        return code if _is_dir(code) else None
    if system == "hiras":
        hits = sorted(p for p in (sysdir / "output" / "paperbench").glob(f"*/run/{case}") if _is_dir(p))
        return hits[-1] if hits else None
    if system == "reproagent":
        d = sysdir / "output" / "reproagent" / case
        return d if _is_dir(d) else None
    if system == "autoreproduce":
        d = sysdir / "output_dir"
        return d if _is_dir(d) else None


def scaffold_hashes(system):
    """sha256 of every .py file in the system's own source (its scaffold and templates): a produced .py file with one
    of these contents was copied, not written by the model."""
    out = set()
    for f in regular_files(BL / system)[0]:
        if f.suffix == ".py":
            try:
                out.add(hashlib.sha256(f.read_bytes()).hexdigest())
            except OSError:
                pass
    return out


def nontrivial(text):
    """At least 5 lines that are neither blank nor comments."""
    return sum(1 for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")) >= 5


def regular_files(root):
    """(regular files, symlinks) under root, without following any symlink (a system may leave one pointing anywhere,
    and this runs outside the sandbox)."""
    files, links = [], []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for n in dirnames + filenames:
            p = Path(dirpath) / n
            if p.is_symlink():
                links.append(p)
            elif n in filenames and p.is_file():
                files.append(p)
    return files, links


def harness_dir(run):
    """Where the harness keeps a run's report: beside the (resolved) run directory, out of the system's reach (the
    sandbox exposes only the run directory), as pipeline.harness_dir does for Paper2Frame's runs."""
    run = Path(run)
    return run.parent / (run.name + ".harness")


def _remove(path):
    """Remove whatever is at path without following a link (a link itself is removed, never its target)."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(st.st_mode):
        shutil.rmtree(path)
    else:
        os.unlink(path)


def copy_output(out, dest, scratch):
    """Copy the produced code: regular files only (symlinks, sockets and pipes are left out; directories are made as the
    files need them), within COPY_MAX_FILES / COPY_MAX_BYTES / COPY_MAX_FILE_BYTES: source files
    (SOURCE_SUFFIXES) first, then the rest, each by size, smallest first. Every file is opened with O_NOFOLLOW and
    checked to be regular. The copy is made in `scratch` (the harness directory) and then renamed to `dest`, after
    whatever the system left at `dest` (a link, a file, a directory) is removed: nothing is written through a link
    the system planted. Returns what was copied and what was left out."""
    out = Path(out)
    found, links, walk_cut, seen = [], 0, False, 0
    stack = [out]
    while stack:
        d = stack.pop()
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            seen += 1
            if seen > COPY_WALK_MAX:
                walk_cut = True
                break
            try:
                st = e.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISDIR(st.st_mode):
                stack.append(Path(e.path))
            elif stat.S_ISREG(st.st_mode):
                found.append((Path(e.path).relative_to(out), st.st_size))
            else:
                links += 1
        if walk_cut:
            break
    found.sort(key=lambda f: (f[0].suffix.lower() not in SOURCE_SUFFIXES, f[1], str(f[0])))
    take, total, large, over = [], 0, 0, 0
    for rel, size in found:
        if size > COPY_MAX_FILE_BYTES:
            large += 1
        elif len(take) >= COPY_MAX_FILES or total + size > COPY_MAX_BYTES:
            over += 1
        else:
            take.append(rel)
            total += size
    tmp = Path(scratch) / "submission.tmp"
    _remove(tmp)
    tmp.mkdir()
    copied, copied_bytes, failed = 0, 0, 0
    for rel in take:
        try:
            src = os.open(out / rel, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            failed += 1
            continue
        try:
            st = os.fstat(src)
            if not stat.S_ISREG(st.st_mode):
                failed += 1
                continue
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            dst = os.open(tmp / rel, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                          (stat.S_IMODE(st.st_mode) & 0o755) | 0o600)
            with os.fdopen(dst, "wb") as fo, os.fdopen(os.dup(src), "rb") as fi:
                n = 0
                while n <= COPY_MAX_FILE_BYTES:
                    b = fi.read(1 << 20)
                    if not b:
                        break
                    fo.write(b)
                    n += len(b)
            copied, copied_bytes = copied + 1, copied_bytes + n
        except OSError:
            failed += 1
        finally:
            os.close(src)
    _remove(dest)
    os.rename(tmp, dest)
    return {"files": copied, "bytes": copied_bytes, "found_files": len(found), "left_out_too_large": large,
            "left_out_over_cap": over, "failed": failed, "non_regular_skipped": links, "walk_cut": walk_cut,
            "caps": {"files": COPY_MAX_FILES, "bytes": COPY_MAX_BYTES, "file_bytes": COPY_MAX_FILE_BYTES}}


class LogPump(threading.Thread):
    """Copies the system's output (one pipe) to system.log: the first LOG_HEAD bytes as they come, of the rest only the
    last LOG_TAIL bytes, kept in memory and written when the pipe ends, after a line saying how much was dropped."""

    def __init__(self, pipe, path):
        super().__init__(daemon=True)
        self.pipe, self.path = pipe, path
        self.total = self.written = 0
        self.tail = bytearray()
        self.truncated = False

    def run(self):
        fd = self.pipe.fileno()
        with open(self.path, "wb") as log:
            while True:
                try:
                    b = os.read(fd, 1 << 16)
                except OSError:
                    break
                if not b:
                    break
                self.total += len(b)
                room = LOG_HEAD - self.written
                if room > 0:
                    log.write(b[:room])
                    log.flush()
                    self.written += min(room, len(b))
                    b = b[room:]
                if b:
                    self.tail += b
                    if len(self.tail) > 2 * LOG_TAIL:
                        del self.tail[:len(self.tail) - LOG_TAIL]
            tail = bytes(self.tail[-LOG_TAIL:])
            dropped = self.total - self.written - len(tail)
            if dropped > 0:
                self.truncated = True
                log.write(f"\n[... {dropped} bytes of output were not kept by the harness (of {self.total} in total "
                          f"it keeps the first {LOG_HEAD} and the last {LOG_TAIL}) ...]\n".encode())
            log.write(tail)
        self.pipe.close()


def write_report(path, report):
    """report.json in the harness directory: a new file (O_EXCL|O_NOFOLLOW) renamed over the old one."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    _remove(tmp)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(report, indent=1))
    os.replace(tmp, path)


def usage(proxy_log, run_id, since=0.0):
    tot = {"requests": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0,
           "cache_write_tokens": 0, "cost_usd": 0.0, "requests_without_usage": 0, "capped_requests": 0, "refused_requests": 0,
           "upstream_errors": 0, "last_status": None}
    if not proxy_log or not Path(proxy_log).exists():
        return None
    for line in open(proxy_log, errors="ignore"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("run") != run_id or r.get("t", 0) < since:  # only this attempt's requests
            continue
        if r.get("refused"):  # refused by the relay before reaching the model (no key, path not allowed)
            tot["refused_requests"] += 1
            continue
        tot["requests"] += 1
        tot["errors"] += int((r.get("status") or 0) >= 400)
        tot["capped_requests"] += int(bool(r.get("capped")))  # refused by the relay's per-run cost cap
        # answered by the relay itself after the upstream failed (connection refused, reset, timeout:
        # the relay's 502 rows carry "error"); not a cost-cap refusal, not a 4xx the upstream returned
        st = r.get("status") or 0
        tot["upstream_errors"] += int("error" in r and not r.get("capped") and not 400 <= st < 500)
        tot["last_status"] = r.get("status")
        if "input_tokens" in r:  # anthropic_relay.py: prompt = uncached + cache reads + cache writes
            r = dict(r, prompt_tokens=r["input_tokens"] + r.get("cache_read_input_tokens", 0)
                     + r.get("cache_creation_input_tokens", 0), completion_tokens=r.get("output_tokens", 0),
                     cached_tokens=r.get("cache_read_input_tokens", 0))
            tot["cache_write_tokens"] += r.get("cache_creation_input_tokens", 0)
            tot["cost_usd"] = round(tot["cost_usd"] + (r.get("cost_usd") or 0), 6)
        elif r.get("cost_usd"):  # llm_proxy.py in gateway mode (an API model through a gateway) prices its rows
            tot["cost_usd"] = round(tot["cost_usd"] + r["cost_usd"], 6)
        if r.get("prompt_tokens") is None:
            tot["requests_without_usage"] += 1
        for k in ("prompt_tokens", "completion_tokens", "cached_tokens"):
            tot[k] += r.get(k) or 0
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=SYSTEMS)
    ap.add_argument("--paper", required=True)
    ap.add_argument("--framework", required=True, choices=sorted(P.FRAMEWORKS) + [NONE],
                    help="none: framework-free (see the module docstring)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", required=True, help="the relay, http://127.0.0.1:<port>/r/<run-id>[/v1]")
    ap.add_argument("--relay-socket", default="",
                    help="the relay's Unix socket (default: relay_common.socket_path for the URL's port)")
    ap.add_argument("--proxy-log", default="")
    ap.add_argument("--provider", default="openai", choices=("openai", "anthropic"),
                    help="anthropic: the system calls Claude through its own Anthropic support (Paper2Code through "
                         "codes/claude_compat.py), with --base-url the relay (anthropic_relay.py) and a placeholder key")
    ap.add_argument("--timeout", type=int, default=6 * 3600)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    key = os.environ.pop("PAPER2FRAME_RELAY_KEY", "")
    run_id = relay_common.key_run(key)
    if not run_id:
        raise SystemExit("PAPER2FRAME_RELAY_KEY (the run's relay key, made by the launcher) is not set")
    relay_port, relay_control = relay_endpoint(a.base_url, a.relay_socket)

    run = Path(a.out).resolve()
    hdir = harness_dir(run)
    if a.fresh:
        _remove(run)
        _remove(hdir)
    run.mkdir(parents=True)
    hdir.mkdir(parents=True, exist_ok=True)  # exists from the start: consumers never fall back to <run>/report.json
    # the early report: no status yet, this process's pid and start time, so paper2frame/status.py sees a
    # live baseline as running (and a crashed harness as a harness failure) before the final report exists
    base = {"arm": a.system, "paper": a.paper, "framework": a.framework, "model": a.model, "run_id": run_id,
            "pid": os.getpid(), "pid_start": round(P.process_start(), 2)}
    write_report(hdir / "report.json", dict(base, harness_started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    case = a.paper if a.framework == NONE else f"{a.paper}_{a.framework}"
    copy_system(a.system, run / "system")
    inputs = run / "inputs"
    inputs.mkdir()
    paper_text = (P.PREPARED / a.paper / "paper.md").read_text()
    statement = task_statement(a.framework)
    (inputs / "paper.md").write_text(paper_text)
    (inputs / "addendum.md").write_text(statement)
    combined = inputs / "task_and_paper.md"
    combined.write_text("# Task\n\n" + statement + "\n\n# Paper\n\n" + paper_text)
    home = run / ".home"
    home.mkdir()

    fw_env = P.PY[exec_env_of(a.framework)].parent.parent
    env = {
        "PATH": os.pathsep.join([str(fw_env / "bin"), str(BL / "envs" / a.system / "bin"), str(BL / "tools" / "node" / "bin"),
                                 str(BL / "tools" / "npm-global" / "bin"), "/usr/local/bin", "/usr/bin", "/bin"]),
        "PYTHONPATH": exec_pythonpath(a.framework), "PYTHONUNBUFFERED": "1", "LANG": "C.UTF-8",
        "HOME": str(home), "XDG_CACHE_HOME": str(home / ".cache"), "TMPDIR": "/tmp", "MPLBACKEND": "Agg",
        "BASELINE_EXEC_PYTHON": str(P.PY[exec_env_of(a.framework)]), "CUDA_VISIBLE_DEVICES": "",
        "TIKTOKEN_CACHE_DIR": str(BL / "tools" / "tiktoken_cache"), "npm_config_cache": str(home / ".npm"),
        **THREADS, **NETWORK_OFF,
        **P.fwpatch.RUN_ENV.get(a.framework, {})}  # the framework runtime's own needs (fwpatch.RUN_ENV)
    if not env["PYTHONPATH"]:  # framework-free mode: no PYTHONPATH at all (an empty one is the cwd)
        del env["PYTHONPATH"]
    if a.provider == "anthropic":  # the relay holds the real key; every Anthropic client here reads these two
        env.update(ANTHROPIC_API_KEY="relay-holds-key", ANTHROPIC_BASE_URL=a.base_url)
    if a.system == "paper2code":
        cmd, cwd, extra = setup_paper2code(run, a.model, a.base_url, combined)
        if a.provider == "anthropic":
            extra["PAPER2CODE_PROVIDER"] = "anthropic"
    elif a.system == "deepcode":
        cmd, cwd, extra = setup_deepcode(run, a.model, a.base_url, combined, env, a.provider)
    elif a.system == "autoreproduce":
        cmd, cwd, extra = setup_autoreproduce(run, a.model, a.base_url, statement)
    elif a.system == "hiras":
        cmd, cwd, extra = setup_hiras(run, a.model, a.base_url, case, a.framework)
    else:
        cmd, cwd, extra = setup_reproagent(run, a.model, a.base_url, case)
    env.update(extra)
    keep = keep_paths(a.system, a.framework)
    relay_sock = run_socket(relay_control, key)
    holder_events = hdir / ".holder_events.json"
    _remove(holder_events)
    full, box_env = sandbox(cmd, keep, run, cwd, relay_port, relay_sock, events=holder_events)
    (run / "command.json").write_text(json.dumps({"cmd": [str(c) for c in cmd], "cwd": str(cwd), "env": env,
                                                  "sandbox": {"keep": box_env["BL_KEEP"].split(":"),
                                                              "writable": str(run), "hidden": box_env["BL_HIDE"],
                                                              "fresh_tmpfs": FRESH_TMP, "network": "none (loopback)",
                                                              "relay": f"127.0.0.1:{relay_port} -> {relay_sock}",
                                                              "capabilities": "all dropped", "limits": LIMITS,
                                                              "tmpfs_size": TMPFS_SIZE,
                                                              "cgroup": "own namespace, read-only",
                                                              "scope": sandbox_scope(full)}}, indent=1))
    t0 = time.time()
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0))
    # the sandbox setup's own messages (and systemd-run's, unshare's) go to the harness, not to system.log: stderr of
    # the holder is this file until the setup's last line, after which the system's stderr is its stdout
    setup_log = hdir / "sandbox_setup.log"
    _remove(setup_log)
    _remove(hdir / "sandbox_error.txt")
    _remove(hdir / "harness_events.json")
    setup_fd = os.open(setup_log, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    signals = []        # what the harness asked the holder to send into the sandbox, and why
    received = {}       # a stop request to this process from outside (a launcher, an emergency stop)
    proc = subprocess.Popen(full, stdout=subprocess.PIPE, stderr=setup_fd, env={**env, **box_env},
                            start_new_session=True)
    os.close(setup_fd)
    pump = LogPump(proc.stdout, run / "system.log")
    pump.start()

    def to_sandbox(sig, why):  # through the holder only (killing the holder would leave the sandbox running)
        signals.append({"t": round(time.time(), 3), "signal": "SIGINT" if sig == signal.SIGINT else "SIGKILL",
                        "reason": why})
        try:
            os.kill(proc.pid, sig)
        except ProcessLookupError:
            pass

    def wait_holder(seconds):
        try:
            return proc.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            return None

    def stop(signum, frame):  # a launcher (or an emergency stop) ends this run: the sandbox is killed, the report written
        if not received:
            received.update(signal=signal.Signals(signum).name, t=round(time.time(), 3))
            to_sandbox(signal.SIGUSR1, f"{signal.Signals(signum).name} to the harness")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    timed_out = False
    try:
        deadline, code, last = t0 + a.timeout, None, None
        while code is None:  # the holder ends when the sandbox has ended
            now = time.time()
            if received and now - received["t"] > 60:
                break  # the stop request's SIGKILL did not end it within 60 s
            if timed_out and now - last > 60:
                if signals[-1]["signal"] == "SIGINT":
                    to_sandbox(signal.SIGUSR1, "wall-clock cap: still running 60 s after SIGINT")
                    last = now
                else:
                    break
            if not timed_out and not received and now >= deadline:
                timed_out, last = True, now
                to_sandbox(signal.SIGINT, "wall-clock cap")  # Python systems stop cleanly on SIGINT; SIGKILL 60 s later
            code = wait_holder(max(0.1, min(5.0, deadline - now if not timed_out else 5.0)))
        if code is None:  # the holder itself does not end: kill it and everything below it
            for pid in reversed(descendants(proc.pid)):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            code = proc.wait()
            signals.append({"t": round(time.time(), 3), "signal": "SIGKILL", "reason": "the holder did not end"})
        if timed_out:
            code = None
    finally:  # the rest of the output (the pipe ends with the sandbox) and the kept tail go to system.log
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # the report is written whatever comes now
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        pump.join(timeout=60)
        try:
            relay_common.unbind_run(relay_control, key)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"relay unbind failed: {exc}", file=sys.stderr)
    seconds = round(time.time() - t0, 1)
    # the sandbox has ended (nothing of the system runs any more): this uid's access to the run directory comes back
    # first (a system can chmod 0 its files or the run directory itself)
    post_errors = []
    try:
        perms = P.reset_permissions(run)
    except Exception as exc:
        perms = {"changed": None, "errors": [repr(exc)[:300]]}
    if perms.get("errors"):
        post_errors.append("restoring permissions: " + "; ".join(perms["errors"][:5]))
    try:
        events = harness_events(hdir, setup_log, holder_events, signals, received, proc.returncode,
                                bool(sandbox_scope(full)))
    except Exception as exc:  # the report below still gets a status
        events = {"error": repr(exc)[:300], "setup_complete": None}
        post_errors.append(f"harness_events: {exc!r}"[:300])
    if timed_out:
        status = "timeout"
    elif received:
        status = "stopped: killed"  # a harness failure (paper2frame/status.py): ended from outside, not by the system
    else:
        status = "finished" if code == 0 else f"exited {code}"
    try:
        commit = subprocess.run(["git", "-C", str(BL / a.system), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as exc:
        commit = None
        post_errors.append(f"system_commit: {exc!r}"[:300])
    # the final status first: written before any post-processing, which may fail on what the system left
    report = {**base, "system_commit": commit,
              "started": started, "seconds": seconds, "timeout_s": a.timeout, "exit_code": code, "timed_out": timed_out,
              "status": status, "tmpfs_size": TMPFS_SIZE, "scope": sandbox_scope(full),
              "log_bytes": pump.total, "log_truncated": pump.truncated,
              "sandbox_setup_complete": events.get("setup_complete"), "harness_events": events,
              "permissions_reset": perms, "usage": usage(a.proxy_log, run_id, since=t0),
              "postprocess": "pending", "postprocess_errors": list(post_errors)}
    if (report["usage"] or {}).get("capped_requests") and status != "stopped: killed":
        # the relay refused calls of this run at its per-run cost cap: the system stopped there (paper2frame/status.py:
        # done, whatever the number of requests that reached the model)
        report["exit_status"] = report["status"]
        report["status"] = "stopped: cost_cap"
        report["spend_usd"] = report["usage"].get("cost_usd")  # what the run cost when the relay stopped it
    write_report(hdir / "report.json", report)
    # post-processing: each step in its own try block; a failure is recorded, never fatal
    out = files = links = py = py_new = None
    try:
        out = native_output(a.system, run, case)
        if out and (out.is_symlink() or not out.resolve().is_relative_to(run)):  # never follow a link out of the run
            out = None
        files, links = regular_files(out) if out and _is_dir(out) else ([], [])
        py = [p for p in files if p.suffix == ".py"]
        report.update({"native_output": str(out) if out else None, "files": len(files), "python_files": len(py),
                       "symlinks_skipped": len(links)})
    except Exception as exc:
        post_errors.append(f"finding the output: {exc!r}"[:300])
    if py is not None:
        try:
            small = [p for p in py if os.lstat(p).st_size <= HASH_MAX_BYTES]
            scaffold = scaffold_hashes(a.system)
            py_new = [p for p in small if hashlib.sha256(p.read_bytes()).hexdigest() not in scaffold]
            report.update({"python_files_new": len(py_new),
                           "python_files_nontrivial": sum(nontrivial(p.read_text(errors="ignore")) for p in py_new),
                           "python_lines": sum(len(p.read_text(errors="ignore").splitlines()) for p in small),
                           "python_files_not_read": len(py) - len(small)})
        except Exception as exc:
            post_errors.append(f"counting the code: {exc!r}"[:300])
    if out and _is_dir(out):
        try:
            report["copy"] = copy_output(out, run / "submission", hdir)
        except Exception as exc:
            post_errors.append(f"copying the output to submission/: {exc!r}"[:300])
    report["postprocess"] = "done"
    report["postprocess_errors"] = post_errors
    write_report(hdir / "report.json", report)
    print(json.dumps({k: report.get(k) for k in ("arm", "paper", "framework", "status", "seconds", "files")}))
    if received:
        sys.exit(128 + getattr(signal, received["signal"]))


def descendants(pid):
    """pid and every process below it (from /proc), parents before children."""
    kids = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                ppid = int(Path(f"/proc/{d}/stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            kids.setdefault(ppid, []).append(int(d))
    out, queue = [], [pid]
    while queue:
        p = queue.pop(0)
        out.append(p)
        queue.extend(kids.get(p, []))
    return out


def harness_events(hdir, setup_log, holder_events, signals, received, returncode, scoped):
    """What the harness itself saw (out of the system's reach, unlike system.log): whether the sandbox
    setup completed (its last line reached the setup log), the signals the harness sent into the sandbox, a stop
    request it received, and the OOM kills of the sandbox's scope (memory.events, read by the holder before the scope
    went away; None without a scope). Writes <run>.harness/harness_events.json, and sandbox_error.txt with the setup
    log when the setup did not complete; returns the events."""
    try:
        text = Path(setup_log).read_text(errors="replace")
    except OSError:
        text = ""
    done = SETUP_DONE in text
    rest = "\n".join(ln for ln in text.splitlines() if ln.strip() != SETUP_DONE).strip()
    try:
        holder = json.loads(Path(holder_events).read_text())
    except (OSError, ValueError):
        holder = {}
    mem = holder.get("memory_events") if scoped else None
    ev = {"oom_kill": (mem or {}).get("oom_kill") if mem is not None else None,
          # the harness's own signal (a stop request, a holder that did not end); the cap's are only in the list
          "harness_signal": next((x["signal"] for x in reversed(signals) if not x["reason"].startswith("wall-clock cap")),
                                 None),
          "harness_signals": signals, "received_signal": received.get("signal"),
          "setup_complete": done, "scope": scoped, "memory_events": mem,
          "holder_exit": holder.get("exit"), "holder_error": holder.get("error"), "process_exit": returncode}
    if not done:
        Path(hdir, "sandbox_error.txt").write_text(
            (rest or f"(no message; the sandbox ended with {returncode} before its setup completed)") + "\n" +
            (f"(the harness had sent {signals[-1]['signal']}: {signals[-1]['reason']})\n" if signals else ""))
    if rest:  # warnings of a completed setup (e.g. systemd-run) are kept, an empty log is removed
        ev["setup_messages"] = rest[-2000:]
    else:
        _remove(setup_log)
    _remove(holder_events)
    write_report(Path(hdir) / "harness_events.json", ev)
    return ev


if __name__ == "__main__":
    main()
