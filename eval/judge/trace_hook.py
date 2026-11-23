"""Inject the evaluation-only tracer (tracer/obs_trace.py) into the RunPython sandbox of one eval/eval_run.py process.

Nothing in paper2frame/pipeline.py or the observer is edited. `install(P, framework, submission)` wraps three functions of
the already-imported pipeline module, in this process only:
  - P.observer_copy: after the observer's own files are copied into the run's scratch (bound read-only at OBS_INSIDE,
    first on PYTHONPATH), add obs_trace.py and trace_config.json and append a two-line bootstrap to the copied
    sitecustomize.py (the observer's file in paper2frame/observer is never touched);
  - P.run_env: add PAPER2FRAME_EVAL_TRACE (the config's path inside the sandbox) and PAPER2FRAME_EVAL_TRACE_FW (the
    framework import root the run uses: the clean checkout or the framework_patch overlay);
  - P.observe.load_events: called by the harness after the sandbox ended and before it clears the observer's scratch;
    the wrapper first copies the tracer's trace_<pid>.jsonl files (regular files only, no link followed) to this
    hook's holding directory.
Generation never imports this module, so its sandboxes never get the tracer. The trace config holds: the submission
root as the sandbox sees it, the SHA-256 -> relative path manifest of every .py file of the submission (to recognise
copies, e.g. a framework's workspace copy of job code or a framework_patch file in the overlay) and the framework's
driver list, round points, failure functions and job entry points (config/<framework>.json, evaluation-only).
"""
import hashlib
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACER = HERE / "tracer" / "obs_trace.py"
TRACE_VERSION = "t3"  # t3: records round points, failure functions and job entry points (config round_points,
# failure_calls, job_entry_points)
BOOT = ("\n# --- evaluation-only tracer (added to this copy by eval/judge/trace_hook.py; not in generation runs) ---\n"
        "if os.environ.get('PAPER2FRAME_EVAL_TRACE'):\n"
        "    try:\n"
        "        import obs_trace\n"
        "        obs_trace.install()\n"
        "    except Exception as exc:\n"
        "        try:\n"
        "            sys.stderr.write(f'[tracer disabled: {exc!r}]\\n')\n"
        "        except Exception:\n"
        "            pass\n")
MAX_TRACE_BYTES = 256 << 20


STANDALONE_CONFIG = {"framework": "none", "drivers": [], "server_drivers": [], "client_api": {}, "component_prefixes": [],
                     "round_points": [], "failure_calls": [], "job_entry_points": [],
                     "observer": False,
                     "note": "framework-free run (eval_run.py --framework none): no driver, no component"}


def framework_config(framework):
    if framework == "none":
        return dict(STANDALONE_CONFIG)
    return json.loads((HERE / "config" / f"{framework}.json").read_text())


def manifest(sub):
    """{sha256: path relative to the submission} of every regular .py file (no link followed; the first path wins for
    identical files)."""
    out = {}
    for d, dirs, names in os.walk(sub, followlinks=False):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for n in sorted(names):
            f = Path(d) / n
            if n.endswith(".py") and f.is_file() and not f.is_symlink():
                try:
                    out.setdefault(hashlib.sha256(f.read_bytes()).hexdigest(), str(f.relative_to(sub)))
                except OSError:
                    pass
    return out


class Hook:
    def __init__(self, P, framework, sub, holding):
        self.P, self.framework, self.sub = P, framework, Path(sub)
        self.holding = Path(holding)
        self.cfg = framework_config(framework)
        self.runs = []  # [{"obs_run": "run_NNN", "trace_dir": path, "files": n, "bytes": n, "skipped": [...]}]
        self.import_path = None

    def config(self):
        # "framework" here is the top-level package the tracer looks for in framework_patch paths: config
        # "package" when the framework's package name differs from its registry name, else the registry name
        return {"version": TRACE_VERSION, "framework": self.cfg.get("package", self.framework),
                "submission_roots": [str(self.sub)],
                "manifest": manifest(self.sub), "drivers": self.cfg["drivers"],
                "round_points": self.cfg.get("round_points", []), "failure_calls": self.cfg.get("failure_calls", []),
                "job_entry_points": self.cfg.get("job_entry_points", [])}

    def install(self):
        P = self.P
        orig_copy, orig_env, orig_load = P.observer_copy, P.run_env, P.observe.load_events

        def observer_copy(dest, base):
            out = orig_copy(dest, base)
            P.harness_write(Path(dest) / "obs_trace.py", TRACER.read_bytes(), base)
            P.harness_write(Path(dest) / "trace_config.json", json.dumps(self.config()), base)
            site = (Path(dest) / "sitecustomize.py").read_text()
            P.harness_write(Path(dest) / "sitecustomize.py", site + BOOT, base)
            return out

        def run_env(framework, workdir, import_path, home, tmp, obs):
            env = orig_env(framework, workdir, import_path, home, tmp, obs)
            self.import_path = str(import_path)
            env["PAPER2FRAME_EVAL_TRACE"] = str(P.OBS_INSIDE / "trace_config.json")
            env["PAPER2FRAME_EVAL_TRACE_FW"] = "" if framework == "none" else str(import_path)
            return env

        def load_events(obs_dir):
            try:
                self.collect(Path(obs_dir))
            except Exception as exc:  # never costs the run its record
                self.runs.append({"obs_run": Path(obs_dir).name, "error": repr(exc)})
            return orig_load(obs_dir)

        P.observer_copy, P.run_env, P.observe.load_events = observer_copy, run_env, load_events

    def collect(self, obs):
        dest = self.holding / obs.name
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        n, size, skipped = 0, 0, []
        for f in sorted(obs.glob("trace_*.jsonl")):
            if f.is_symlink() or not f.is_file():
                skipped.append(f.name)
                continue
            if size + f.stat().st_size > MAX_TRACE_BYTES:
                skipped.append(f.name + " (size cap)")
                continue
            shutil.copyfile(f, dest / f.name, follow_symlinks=False)
            n += 1
            size += f.stat().st_size
        self.runs.append({"obs_run": obs.name, "trace_dir": str(dest), "files": n, "bytes": size, "skipped": skipped})


def install(P, framework, sub, holding):
    h = Hook(P, framework, sub, holding)
    h.install()
    return h
