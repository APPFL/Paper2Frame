"""Rebuild the clean framework copies used by Paper2Frame (library code only, trimmed, target algorithms removed).

  python prepare_frameworks.py --appfl /path/to/APPFL@v1.11.0 --nvflare /path/to/NVFlare@2.9.0 \
      --flower /path/to/flower@framework-1.39.0 --out frameworks [--answer-keys answer_keys]
  python prepare_frameworks.py --check frameworks      (the import-closure and target-name checks only)

Upstream versions of the copies: APPFL v1.11.0 (v1.11.0-4-ga00a3987), NVFLARE commit 16dbf277 (tags 2.9.0 /
2.10.0dev0), Flower framework-1.39.0. In nvflare/_version.py the git-archive placeholders are filled from the checkout.

What it does, in this order:
  1. copies only the library packages (APPFL src/appfl, NVFLARE nvflare/, Flower framework/py/flwr) plus LICENSE; no
     examples, docs, research, tests or git history; deletes documentation files (*.md, *.rst) inside the packages and
     Flower's in-package unit tests (*_test.py);
  2. removes the target algorithms of the experiment papers (rule B below); every removed file and the original of
     every edited file is saved under --answer-keys/<framework>/<path in the copy> with INDEX.json (the answer key,
     outside the copies, never readable by a run: the sandboxes expose only frameworks/, the environments and the
     run directory);
  3. trims each copy by the fixed rule A below;
  4. --check: the closure check (no kept module imports a removed module at module level, and no kept file names a
     removed module in a string, e.g. a class path in a registry) and the target-name grep.

Rule A (trimming; the same for the three frameworks). KEEP everything an FL algorithm implementation and its execution
could need: algorithm building blocks (trainers, aggregators, schedulers, strategies, executors, controllers/workflows,
filters), communication and message formats, configuration, model/data loading utilities, privacy and compression
utilities, the framework's own local round runner/simulator, and everything those modules import at module level or
load by module name (strings). REMOVE what is unrelated to running a PyTorch server-client FL simulation:
deployment/provisioning/dashboard/CLI/admin tools, edge-device stacks, adapters to TensorFlow, XGBoost, scikit-learn,
LLM/Hugging Face, federated statistics, PSI and homomorphic encryption, docs, tests, examples. A file of a removed
category stays when a kept module imports it at module level or names it as a module string (it is listed as
"rescued" in TRIM below). Trimming only deletes whole files; the one edit it makes is to drop, from a kept package
__init__.py, the import line (and its __all__ entry / lazy __getattr__ branch) of a module it deletes, and to drop
registry entries (NVFLARE's component_classes.json and default class allow list) that name a deleted module.
The local runners kept (and smoke-tested in the RunPython sandbox and through eval/eval_run.py --trace): APPFL
ServerAgent/ClientAgent driven by appfl.vsim (SyncSimDriver/AsyncSimDriver) or run_serial; NVFLARE's simulator
(SimulatorRunner, FedJob.simulator_run, recipes with SimEnv; in-process and external-process Client API); Flower's
run_simulation and `flwr run` with the local SuperLink (Flower's runner stack, which imports its CLI, SuperLink,
SuperNode and SuperExec, so these stay; Flower's agent/connector modules are loaded by module name from that stack,
so they stay too).

Rule B (target algorithms of the experiment papers: SCAFFOLD in NVFLARE, FedNova-style normalized averaging in APPFL,
the Flower strategies, and the rest of the paper set). Removed from all three copies: implementations, exports,
helper losses, recipes and controller options of FedOpt (FedAdam, FedYogi, FedAdagrad, server-optimizer FedOpt
controllers/recipes), FedAvgM, FedProx (losses, trainers, recipes, the Lightning FedProx handler, and the fedprox_mu
option of NVFLARE's stock FedAvg controller), SCAFFOLD, Ditto, q-FFL/QFedAvg, FedNova; the copies hold no
implementation of MOON, FedRep, FedDyn, Per-FedAvg, pFedHN, pFedMe, FedPAQ, FetchSGD, FedBN, FedDC, FedLUAR, FedExP,
FedExProx, FedSPS, AdaPeD, LoCoDL, DoCoFL, FedVARP or DGC (grep, see TARGET_PATTERN). FedAvg and every generic
building block stay (base trainers, generic aggregators and weighted-averaging helpers, controllers, filters,
simulators; generic quantization/compression filters: APPFL compressor/, NVFLARE app_opt/pt/quantization).
Before using a new paper, search the copies for its name and key functions and remove any implementation.
"""
import argparse
import ast
import json
import re
import shutil
from pathlib import Path

# the answer key: where removed files and originals of edited files go (set in main; None = not saved)
CTX = {"ak": None, "roots": {}, "index": {}}


def _fw_rel(path):
    path = Path(path).resolve()
    for fw, root in CTX["roots"].items():
        if root == path or root in path.parents:
            return fw, path.relative_to(root)
    raise AssertionError(f"{path} is not inside a framework copy")


def _save(path, kind):
    """Copy the upstream content of path into the answer key (once per file)."""
    if CTX["ak"] is None:
        return
    fw, rel = _fw_rel(path)
    entry = CTX["index"].setdefault(fw, {"removed": [], "edited": []})
    if str(rel) in entry["removed"] or str(rel) in entry["edited"]:
        return
    dst = CTX["ak"] / fw / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dst)
    entry[kind].append(str(rel))


def rm(path):
    """Delete a target-algorithm file (rule B), keeping it in the answer key."""
    _save(path, "removed")
    Path(path).unlink()


def write(path, text):
    """Rewrite a file to remove a target algorithm (rule B), keeping the original in the answer key."""
    _save(path, "edited")
    Path(path).write_text(text)


def edit(path, pairs):
    s = path.read_text()
    for a, b in pairs:
        assert a in s, (str(path), a[:60])
        s = s.replace(a, b)
    write(path, s)


def strip_docs(root):
    for p in list(root.rglob("*")):
        if p.is_file() and p.suffix in {".md", ".rst"}:
            p.unlink()


def strip_scaffold(nv):
    for rel in ["app_common/workflows/scatter_and_gather_scaffold.py", "app_common/workflows/scaffold.py",
                "app_common/pt/pt_scaffold.py", "app_opt/tf/recipes/scaffold.py", "app_opt/tf/scaffold.py",
                "app_opt/lightning/scaffold.py", "app_opt/pt/recipes/scaffold.py", "app_opt/pt/scaffold.py"]:
        rm(nv / rel)
    edit(nv / "app_opt/lightning/algorithm.py", [(
        "def _create_scaffold_handler():\n    # Keep the algorithm implementation out of the generic Lightning import path.\n"
        "    from .scaffold import _ScaffoldHandler\n\n    return _ScaffoldHandler()\n\n\n", ""),
        ("        (AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL, _create_scaffold_handler),\n", "")])
    api = nv / "app_opt/lightning/api.py"
    s = api.read_text()
    s = s[:s.index("    SCAFFOLD:\n")] + s[s.index("    FedProx:\n"):]
    s = s.replace(" FedProx composes\n        with automatic SCAFFOLD support.", "")
    s = s.replace("precision restrictions as automatic SCAFFOLD;", "precision restrictions as described above;")
    write(api, s)
    edit(nv / "app_opt/pt/__init__.py", [("from nvflare.app_opt.pt.scaffold import PTScaffoldHelper, get_lr_values\n", "")])
    edit(nv / "app_opt/pt/recipes/__init__.py", [("from .scaffold import ScaffoldRecipe\n", ""), ('    "ScaffoldRecipe",\n', "")])
    edit(nv / "app_opt/tf/recipes/__init__.py", [("from .scaffold import ScaffoldRecipe\n", ""), ('"ScaffoldRecipe", ', "")])
    edit(nv / "app_common/app_constant.py", [(
        '    SCAFFOLD_CTRL_DIFF = "scaffold_c_diff"\n    SCAFFOLD_CTRL_GLOBAL = "scaffold_c_global"\n'
        '    SCAFFOLD_CTRL_AGGREGATOR_ID = "scaffold_ctrl_aggregator"\n', "")])
    edit(nv / "app_common/default_component_policy.py", [('    "nvflare.app_common.workflows.scaffold.Scaffold",\n', "")])
    cc = nv / "fuel/utils/component_classes.json"
    d = json.loads(cc.read_text())
    for k in ("Scaffold", "ScatterAndGatherScaffold"):
        d.pop(k, None)
    write(cc, json.dumps(d, indent=4))
    cat = nv / "tool/recipe/recipe_catalog.json"

    def strip(x):
        if isinstance(x, list):
            return [strip(v) for v in x if not (isinstance(v, dict) and
                                                "scaffold" in json.dumps(v.get("summary", v.get("name", ""))).lower())]
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if "scaffold" not in k.lower()}
        return x
    write(cat, json.dumps(strip(json.loads(cat.read_text())), indent=2))
    cli = nv / "tool/recipe/recipe_cli.py"
    s = cli.read_text()
    s = re.sub(r'    "scaffold-(pt|tf)": \{.*?\n    \},\n', "", s, flags=re.S)
    s = s.replace('        ("scaffold", "scaffold"),\n', "")
    s = s.replace('{"fedavg", "fedprox", "scaffold"}', '{"fedavg", "fedprox"}')
    s = s.replace('{"fedavg", "fedprox", "scaffold", "cyclic", "swarm", "fedeval"}', '{"fedavg", "fedprox", "cyclic", "swarm", "fedeval"}')
    write(cli, s)


def strip_nova(ap):
    rm(ap / "algorithm/legacy/server_fed_compass_nova.py")
    edit(ap / "algorithm/__init__.py", [("from .legacy.server_fed_compass_nova import ServerFedCompassNova\n", ""),
                                         ('    "ServerFedCompassNova",\n', "")])
    edit(ap / "config/utils.py", [('        "ServerFedCompassNova",\n', ""),
                                   ('["ServerFedCompass", "ServerFedCompassMom", "ServerFedCompassNova"]',
                                    '["ServerFedCompass", "ServerFedCompassMom"]')])
    edit(ap / "run_globus_compute_server.py", [('self.cfg.fed.servername == "ServerFedCompassNova",', "False,")])
    edit(ap / "run_mpi_compass.py", [('cfg.fed.servername == "ServerFedCompassNova",', "False,")])
    sc = ap / "algorithm/legacy/scheduler_compass.py"
    s = sc.read_text()
    s = re.sub(r"            if self\.use_nova:\n(.*?)\n            else:\n(.*?\n                \))",
               lambda m: re.sub(r"^    ", "", m.group(2), flags=re.M), s, flags=re.S)
    s = s.replace("        use_nova: bool,", "        _unused_flag: bool,")
    s = s.replace("        self.use_nova = use_nova  # whether to use normalized averaging\n", "        self._unused_flag = False\n")
    assert "use_nova" not in s, "scheduler_compass still references use_nova"
    write(sc, s)


FLOWER_REMOVED = ("fedopt", "fedadam", "fedyogi", "fedadagrad", "fedavgm", "fedprox", "qfedavg")
FLOWER_CLASSES = {"fedopt": "FedOpt", "fedadam": "FedAdam", "fedyogi": "FedYogi", "fedadagrad": "FedAdagrad",
                  "fedavgm": "FedAvgM", "fedprox": "FedProx", "qfedavg": "QFedAvg"}


def strip_flower(fl):
    """Remove the paper set's algorithms from the flwr package."""
    for p in list(fl.rglob("*_test.py")):
        p.unlink()
    for api in ("server/strategy", "serverapp/strategy"):
        for mod in FLOWER_REMOVED:
            rm(fl / api / f"{mod}.py")
        init = fl / api / "__init__.py"
        s = init.read_text()
        for mod in FLOWER_REMOVED:
            cls = FLOWER_CLASSES[mod]
            s2 = re.sub(rf"^from \.{mod} import {cls}( as {cls})?\n", "", s, flags=re.M)
            assert s2 != s or cls not in s, (str(init), mod)  # serverapp/strategy never exported FedOpt
            s = s2.replace(f'    "{cls}",\n', "")
        write(init, s)
    agg = fl / "server/strategy/aggregate.py"
    s = agg.read_text()
    a = s.index("def aggregate_qffl(")
    b = s.index("def _compute_distances(")
    write(agg, s[:a] + s[b:])
    left = [str(p.relative_to(fl)) for p in fl.rglob("*.py")
            if re.search(r"FedAdam|FedYogi|FedAdagrad|FedAvgM|FedOpt\b|FedProx|QFedAvg|aggregate_qffl|proximal",
                         p.read_text())]
    assert not left, ("flower copy still names removed strategies", left)



# ---------------------------------------------------------------- rule B: the rest of the paper set

NV_TARGET_FILES = [  # FedOpt family, FedProx and Ditto in NVFLARE (relative to the nvflare package)
    "app_common/pt/pt_ditto.py", "app_common/pt/pt_fedopt.py", "app_common/pt/pt_fedproxloss.py",
    "app_common/utils/fedprox_utils.py",
    "app_opt/pt/ditto.py", "app_opt/pt/fedopt.py", "app_opt/pt/fedopt_ctl.py", "app_opt/pt/fedproxloss.py",
    "app_opt/pt/recipes/fedopt.py", "app_opt/pt/recipes/fedprox.py", "app_opt/lightning/fedprox.py",
    "app_opt/tf/fedopt_ctl.py", "app_opt/tf/fedprox_loss.py", "app_opt/tf/recipes/fedopt.py"]
APPFL_TARGET_FILES = [  # FedOpt family, FedAvgM and FedProx in APPFL (relative to the appfl package)
    "algorithm/aggregator/fedavgm_aggregator.py", "algorithm/aggregator/fedadam_aggregator.py",
    "algorithm/aggregator/fedyogi_aggregator.py", "algorithm/aggregator/fedadagrad_aggregator.py",
    "algorithm/legacy/server_fed_avgmom.py", "algorithm/legacy/server_fed_adagrad.py",
    "algorithm/legacy/server_fed_adam.py", "algorithm/legacy/server_fed_yogi.py",
    "algorithm/trainer/fedprox_trainer.py"]
# the names of every target algorithm of the paper set (the closure check greps the copies for them)
TARGET_PATTERN = (r"(?i)fedopt|fedadam|fedyogi|fedadagrad|fedavgm|avgmom|fedprox|prox(imal)?_?mu|scaffold|ditto|"
                  r"\bmoon\b|fedrep|feddyn|q-?ffl|qfedavg|per-?fedavg|perfedavg|pfedhn|pfedme|fedpaq|fetchsgd|"
                  r"fednova|use_nova|fedbn|fedexp|fedsps|adaped|locodl|docofl|fedvarp|feddc|fedluar|\bdgc\b")


def strip_targets_nvflare(nv):
    for rel in NV_TARGET_FILES:
        rm(nv / rel)
    # the fedprox_mu option of the stock FedAvg controller (only that option path; FedAvg itself stays)
    edit(nv / "app_common/workflows/fedavg.py", [
        ("from nvflare.app_common.utils.fedprox_utils import normalize_fedprox_mu, set_fedprox_metadata\n", ""),
        ("        fedprox_mu (float or None, optional): Positive FedProx proximal coefficient sent to\n"
         "            compatible clients. ``None`` or ``0.0`` disables FedProx. Defaults to None.\n", ""),
        ("        fedprox_mu: Optional[float] = None,\n", ""),
        ("        self.fedprox_mu = normalize_fedprox_mu(fedprox_mu)\n", ""),
        ("                set_fedprox_metadata(model, self.fedprox_mu)\n", "")])
    edit(nv / "app_common/app_constant.py", [('class AlgorithmConstants(object):\n    FEDPROX_MU = "fedprox_mu"\n',
                                             "class AlgorithmConstants(object):\n    pass\n")])
    # the Lightning client's algorithm-handler registry keeps its mechanism with no handler
    edit(nv / "app_opt/lightning/algorithm.py", [
        ("def _create_fedprox_handler():\n    # Keep the algorithm implementation out of the generic Lightning import path.\n"
         "    from .fedprox import _FedProxHandler\n\n    return _FedProxHandler()\n\n\n", ""),
        ("        (AlgorithmConstants.FEDPROX_MU, _create_fedprox_handler),\n", "")])
    api = nv / "app_opt/lightning/api.py"
    s = api.read_text()
    write(api, s[:s.index("    FedProx:\n")] + s[s.index("    Example:\n"):])
    edit(nv / "recipe/utils.py", [("is for recipes such as FedOpt that do not", "is for recipes that do not"),
                                  ("Used by FedOpt-style recipes for", "Used by recipes for")])


def strip_targets_appfl(ap):
    for rel in APPFL_TARGET_FILES:
        rm(ap / rel)
    fed = ap / "config/fed/federated.py"
    s = fed.read_text()
    a = s.index("(2) ServerFedAvgMomentum")
    b = s.index('"""', a)
    write(fed, s[:a] + "\n" + s[b:])


# ---------------------------------------------------------------- rule A: trimming
# path (relative to the package; a directory means everything under it) -> files inside it that stay ("rescued":
# a kept module imports them at module level or names them as a module string)
TRIM = {
    "appfl": {
        "cli": [], "comm/globus_compute": [], "comm/globus_compute_legacy": [], "comm/tes": [],
        "comm/utils/colab_connector.py": [], "service": [], "run_globus_compute_server.py": [], "privacy/test": [],
        "algorithm/legacy/globus_compute_client_optimizer.py": [],
        "algorithm/legacy/globus_compute_client_step_optimizer.py": [],
        "algorithm/trainer/sklearn_trainer.py": [], "algorithm/trainer/llm_dummy_trainer.py": [],
        "algorithm/trainer/fedsb_trainer.py": [], "algorithm/aggregator/fedsb_aggregator.py": [],
    },
    "nvflare": {
        "dashboard": [], "tool": [], "cli.py": [], "edge": [],
        "lighter": ["__init__.py", "tool_consts.py", "utils.py"],  # server/client job signing imports these
        "app_opt/tf": [], "app_opt/xgboost": [], "app_opt/sklearn": [], "app_opt/hf": [], "app_opt/psi": [],
        "app_opt/he": [], "app_opt/statistics": [], "app_opt/feature_election": [],
        "app_opt/confidential_computing": [], "app_opt/kaggle": [],
        "app_opt/job_launcher": ["__init__.py", "workspace_cell_transfer.py"],  # imported by the job processes
        "app_opt/flower": ["__init__.py", "defs.py"],  # constants imported by the server's job validator
        "client/hf": [], "app_common/psi": [], "app_common/statistics": [], "app_common/homomorphic_encryption": [],
        "app_common/tie": ["__init__.py", "defs.py"],  # imported by app_opt/flower/defs.py
        "app_common/executors/statistics": [], "app_common/filters/statistics_privacy_filter.py": [],
        "app_common/workflows/statistics_controller.py": [],
        "app_common/workflows/hierarchical_statistics_controller.py": [],
        "recipe/poc_env.py": [], "recipe/prod_env.py": [], "recipe/fedstats.py": [], "job_config/stats_job.py": [],
        "private/fed/app/relay": [], "private/fed/app/client/client_train.py": [],
        "private/fed/app/server/server_train.py": [], "fuel_opt/statsd": [], "fuel/hci/tools": [], "metrics": [],
        "app_opt/pt/he_model_reader_writer.py": [], "app_opt/pt/recipes/fedavg_he.py": [], "utils/cli_utils.py": [],
    },
    "flower": {
        "server/strategy/fedxgb_bagging.py": [], "server/strategy/fedxgb_cyclic.py": [],
        "server/strategy/fedxgb_nn_avg.py": [], "server/strategy/fedavg_android.py": [],
        "serverapp/strategy/fedxgb_bagging.py": [], "serverapp/strategy/fedxgb_cyclic.py": [],
    },
}
PKG = {"appfl": "appfl", "nvflare": "nvflare", "flower": "flwr"}


def pkg_root(out, fw):
    return {"appfl": out / "appfl" / "src", "nvflare": out / "nvflare", "flower": out / "flower"}[fw]


def module_names(root, pkg):
    mods = {}
    for p in (root / pkg).rglob("*.py"):
        if "__pycache__" in p.parts:
            continue
        parts = list(p.relative_to(root).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        mods[".".join(parts)] = p
    return mods


def trim(root, fw):
    """Rule A: delete the TRIM paths of fw except their rescued files; returns the deleted module names."""
    pkg = root / PKG[fw]
    before = set(module_names(root, PKG[fw]))
    for rel, rescued in TRIM[fw].items():
        p = pkg / rel
        assert p.exists(), f"{fw}: {rel} is not in the copy"
        if p.is_file():
            p.unlink()
            continue
        keep = {p / r for r in rescued}
        for f in sorted(p.rglob("*"), reverse=True):
            if f.is_file() and f not in keep:
                f.unlink()
            elif f.is_dir() and not any(f.iterdir()):
                f.rmdir()
        if not any(p.iterdir()):
            p.rmdir()
    return before - set(module_names(root, PKG[fw]))


def _from_module(node, modname, is_pkg):
    if not node.level:
        return node.module or ""
    base = modname.split(".") if is_pkg else modname.split(".")[:-1]
    base = base[:len(base) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def drop_imports(root, pkg, gone, b_modules):
    """Drop from every kept package __init__.py the imports of deleted modules (`gone`): the import statement, a
    try/except around it alone, a lazy __getattr__ branch that only imports and returns it, and the __all__ entries
    of the names it imported. The original goes to the answer key when a target algorithm (b_modules) is involved."""
    for mod, path in module_names(root, pkg).items():
        if path.name != "__init__.py":
            continue
        src = path.read_text()
        tree = ast.parse(src)
        parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
        spans, names, involved = [], [], set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            target = _from_module(node, mod, True)
            hit = [target + "." + a.name if target + "." + a.name in gone else target for a in node.names]
            if not any(h in gone for h in hit):
                continue
            assert all(h in gone for h in hit), (str(path), ast.unparse(node))
            involved |= set(hit)
            names += [a.asname or a.name for a in node.names]
            stmt, par = node, parents.get(node)
            if isinstance(par, ast.Try) and len(par.body) == 1:
                stmt = par
            elif isinstance(par, ast.If) and all(isinstance(x, (ast.ImportFrom, ast.Return)) for x in par.body):
                stmt = par
            spans.append((stmt.lineno, stmt.end_lineno))
        if not spans:
            continue
        lines = src.splitlines(keepends=True)
        for a, b in sorted(set(spans), reverse=True):
            del lines[a - 1:b]
        s = "".join(lines)
        for n in set(names):
            s = re.sub(rf'^[ \t]*"{re.escape(n)}",?[ \t]*\n', "", s, flags=re.M)
            s = re.sub(rf'"{re.escape(n)}",[ \t]*', "", s)
        ast.parse(s)
        (write if involved & b_modules else Path.write_text)(path, s)


def prune_registries(nv_root):
    """NVFLARE: drop the class-path registry entries (component_classes.json, the default class allow list) whose
    module was deleted."""
    mods = set(module_names(nv_root, "nvflare"))
    cc = nv_root / "nvflare/fuel/utils/component_classes.json"
    d = json.loads(cc.read_text())
    d2 = {k: [m for m in v if m in mods] for k, v in d.items()}
    d2 = {k: v for k, v in d2.items() if v}
    if d2 != d:
        b = any("fedopt" in m or "fedprox" in m or "ditto" in m for v in d.values() for m in v if m not in mods)
        (write if b else Path.write_text)(cc, json.dumps(d2, indent=4) + "\n")
    pol = nv_root / "nvflare/app_common/default_component_policy.py"
    s = pol.read_text()
    out, b = [], False
    for line in s.splitlines(keepends=True):
        m = re.match(r'\s*"(nvflare\.[\w.]+)\.([A-Z]\w*)",\s*$', line)
        if m and m.group(1) not in mods:
            b = b or bool(re.search(TARGET_PATTERN, m.group(1)))
            continue
        out.append(line)
    if "".join(out) != s:
        (write if b else Path.write_text)(pol, "".join(out))


def fill_version(src, ver):
    """NVFLARE's _version.py has git-archive placeholders; fill them from the checkout."""
    import subprocess
    try:
        d, h, c = subprocess.run(["git", "-C", str(src), "log", "-1", "--format=%d|%H|%ci"], capture_output=True,
                                 text=True, check=True).stdout.strip("\n").split("|")
    except Exception as exc:  # noqa: BLE001
        print("note: _version.py left with placeholders:", exc)
        return
    s = ver.read_text()
    for k, v in (("git_refnames", d), ("git_full", h), ("git_date", c)):
        s = re.sub(rf'^(\s*{k} = )"\$Format:%[a-zA-Z]+\$"', lambda m: f'{m.group(1)}"{v}"', s, count=1, flags=re.M)
    ver.write_text(s)


# ---------------------------------------------------------------- checks

# missing modules a kept file may name (each checked by hand): (framework, file, module prefix, why)
ALLOWED_MISSING = [
    ("flower", "", "flwr.ee", "Flower's enterprise package, absent upstream too; imported inside try/except"),
    ("nvflare", "nvflare/fuel/utils/fobs/builtin_decomposers.py", "nvflare.",
     "FOBS allow lists of type and decomposer names; a class is loaded only when a message carries that type"),
    ("nvflare", "nvflare/fuel/utils/class_utils.py", "nvflare.app_common.homomorphic_encryption",
     "list of deprecated package prefixes (a warning on use)"),
    ("nvflare", "nvflare/recipe/utils.py", "nvflare.app_opt.tf.", "the TensorFlow branch of the recipe table"),
]


def _allowed(fw, rel, name):
    return any(f == fw and (not r or r == rel) and name.startswith(p) for f, r, p, _ in ALLOWED_MISSING)


def check(out, notes=None):
    """Closure check for each copy: every module-level import of a package module resolves, and no string in a kept
    file names a module that is not there (ALLOWED_MISSING aside); then the target-name grep. Returns the problems;
    imports inside functions of a missing module (optional paths of a removed category) and allowed names go to
    `notes`."""
    problems = []
    notes = [] if notes is None else notes
    for fw in ("appfl", "nvflare", "flower"):
        root = pkg_root(out, fw)
        if not root.exists():
            continue
        pkg = PKG[fw]
        mods = module_names(root, pkg)
        modset = set(mods)
        for mod, path in mods.items():
            src = path.read_text()
            tree = ast.parse(src)
            lazy = {c for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    for c in ast.walk(n)}
            lazy |= {c for n in ast.walk(tree) if isinstance(n, ast.If) and "TYPE_CHECKING" in ast.unparse(n.test)
                     for c in ast.walk(n)}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    target = _from_module(node, mod, path.name == "__init__.py")
                    if target.split(".")[0] != pkg:
                        continue
                    if target not in modset:
                        rel = str(path.relative_to(root))
                        msg = f"{fw}: {'lazy ' if node in lazy else ''}import of missing {target} in {rel}:{node.lineno}"
                        (notes if node in lazy or _allowed(fw, "", target) else problems).append(msg)
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        if a.name.split(".")[0] == pkg and a.name not in modset:
                            rel = str(path.relative_to(root))
                            msg = f"{fw}: {'lazy ' if node in lazy else ''}import of missing {a.name} in {rel}:{node.lineno}"
                            (notes if node in lazy or _allowed(fw, "", a.name) else problems).append(msg)
        for path in [p for p in (root / pkg).rglob("*") if p.suffix in (".py", ".json", ".yml", ".yaml", ".conf")]:
            if "__pycache__" in path.parts:
                continue
            for m in re.finditer(rf'["\']({pkg}(?:\.[A-Za-z_]\w*)+)["\']', path.read_text(errors="replace")):
                parts = m.group(1).split(".")
                i = max(k for k in range(1, len(parts) + 1) if ".".join(parts[:k]) in modset)
                if i < len(parts) and parts[i][:1].islower() and (root / "/".join(parts[:i])).is_dir():
                    rel = str(path.relative_to(root))
                    msg = f"{fw}: string names missing module {m.group(1)} in {rel}"
                    (notes if _allowed(fw, rel, m.group(1)) else problems).append(msg)
        for path in (root / pkg).rglob("*"):
            if path.is_file() and path.suffix in (".py", ".json", ".yml", ".yaml") and "__pycache__" not in path.parts:
                for i, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                    if re.search(TARGET_PATTERN, line):
                        problems.append(f"{fw}: target name in {path.relative_to(root)}:{i}: {line.strip()[:100]}")
    return problems


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--appfl", help="APPFL checkout at tag v1.11.0")
    a.add_argument("--nvflare", help="NVFlare checkout at tag 2.9.0")
    a.add_argument("--flower", help="Flower checkout at tag framework-1.39.0")
    a.add_argument("--out", help="where the copies go (<out>/appfl, <out>/nvflare, <out>/flower)")
    a.add_argument("--answer-keys", help="where removed target-algorithm files go")
    a.add_argument("--no-trim", action="store_true", help="skip rule A (no trimming)")
    a.add_argument("--check", metavar="DIR", help="only run the checks on the copies under DIR")
    args = a.parse_args()
    if args.check:
        notes = []
        problems = check(Path(args.check), notes)
        print("\n".join(["note: " + n for n in notes] + problems) or "check: no problems")
        print(f"check: {len(problems)} problems, {len(notes)} notes")
        raise SystemExit(1 if problems else 0)
    if not (args.out and args.appfl and args.nvflare and args.flower):
        a.error("name --appfl, --nvflare, --flower and --out (all three copies are built together)")
    out = Path(args.out)
    assert not out.exists() or not any(out.iterdir()), f"{out} must be empty"
    if args.answer_keys:
        CTX["ak"] = Path(args.answer_keys).resolve()
        assert not CTX["ak"].exists() or not any(CTX["ak"].iterdir()), f"{CTX['ak']} must be empty"
    # 1. library packages, licenses, no docs or tests
    shutil.copytree(Path(args.appfl) / "src" / "appfl", out / "appfl" / "src" / "appfl")
    shutil.copytree(Path(args.nvflare) / "nvflare", out / "nvflare" / "nvflare")
    shutil.copytree(Path(args.flower) / "framework" / "py" / "flwr", out / "flower" / "flwr")
    for fw, src in (("appfl", args.appfl), ("nvflare", args.nvflare), ("flower", args.flower)):
        for lic in Path(src).glob("LICENSE*"):
            shutil.copy(lic, out / fw)
        CTX["roots"][fw] = (out / fw).resolve()
    fill_version(args.nvflare, out / "nvflare" / "nvflare" / "_version.py")
    strip_docs(out)
    for p in list((out / "flower" / "flwr").rglob("*_test.py")):
        p.unlink()
    # 2. rule B: target algorithms
    roots = {fw: pkg_root(out, fw) for fw in PKG}
    before = {fw: set(module_names(r, PKG[fw])) for fw, r in roots.items()}
    strip_scaffold(out / "nvflare" / "nvflare")
    strip_nova(out / "appfl" / "src" / "appfl")
    strip_flower(out / "flower" / "flwr")
    strip_targets_nvflare(out / "nvflare" / "nvflare")
    strip_targets_appfl(out / "appfl" / "src" / "appfl")
    b_gone = {fw: before[fw] - set(module_names(r, PKG[fw])) for fw, r in roots.items()}
    # 3. rule A: trimming
    gone = {fw: set(b_gone[fw]) for fw in PKG}
    if not args.no_trim:
        for fw, r in roots.items():
            gone[fw] |= trim(r, fw)
    for fw, r in roots.items():
        drop_imports(r, PKG[fw], gone[fw], b_gone[fw])
    prune_registries(roots["nvflare"])
    for p in list(out.rglob("__pycache__")):
        shutil.rmtree(p, ignore_errors=True)
    if CTX["ak"] is not None:
        (CTX["ak"] / "INDEX.json").write_text(json.dumps({
            "note": "upstream files removed from (or edited in) the framework copies as target algorithms of the "
                    "experiment papers (prepare_frameworks.py rule B); paths are relative to each framework copy; "
                    "'edited' files are the upstream originals. Evaluation-only: never expose to a run.",
            **CTX["index"]}, indent=1))
    # 4. checks
    notes = []
    problems = check(out, notes)
    print("\n".join(["note: " + n for n in notes] + problems))
    print(f"check: {len(problems)} problems, {len(notes)} notes")
    print("frameworks prepared under", out)


if __name__ == "__main__":
    main()
