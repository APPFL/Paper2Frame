"""Shared helpers of the run observer: event output, payload description, model comparison,
and the import hook that applies framework patches right after a framework module is executed."""
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
import sys
import threading
import time

_LOCK = threading.Lock()
_LOCAL = threading.local()


class State:
    """Process-wide observer state (round counter on the server side, last model a client received)."""
    round = 0
    last_digest = None
    client = None
    client_round = None
    received = None  # dict of the parameters this process last received from the server


def emit(event, **fields):
    out_dir = os.environ.get("OBS_EVENTS_DIR")
    if not out_dir:
        return
    rec = {"t": round(time.time(), 4), "pid": os.getpid(), "event": event}
    rec.update(fields)
    try:
        line = json.dumps(rec, default=str)
        with _LOCK:
            with open(os.path.join(out_dir, f"events_{os.getpid()}.jsonl"), "a") as f:
                f.write(line + "\n")
    except Exception:
        pass


def error(where, exc):
    emit("observer_error", where=where, error=repr(exc)[:300])


def guard():
    """Re-entrancy guard: only the outermost wrapped call of a kind emits (super() chains call the base too)."""
    class _G:
        def __init__(self, key):
            self.key = key

        def __enter__(self):
            depth = getattr(_LOCAL, self.key, 0)
            setattr(_LOCAL, self.key, depth + 1)
            return depth == 0

        def __exit__(self, *exc):
            setattr(_LOCAL, self.key, getattr(_LOCAL, self.key, 1) - 1)
            return False
    return _G


Guard = guard()


def tensor_info(v):
    """(dtype, number of values, shape) of a torch tensor or numpy array/scalar, else None."""
    try:
        import torch
        if isinstance(v, torch.Tensor):
            return str(v.dtype).replace("torch.", ""), int(v.numel()), list(v.shape)
    except Exception:
        pass
    try:
        import numpy as np
        if isinstance(v, (np.ndarray, np.generic)):
            a = np.asarray(v)
            return str(a.dtype), int(a.size), list(a.shape)
    except Exception:
        pass
    return None


def _numeric_list_size(v):
    """Number of values of a (nested) list of numbers, else None."""
    try:
        import numpy as np
        a = np.asarray(v)
        return int(a.size) if a.dtype.kind in "fiub" else None
    except Exception:
        return None


def describe(obj, depth=0):
    """Short description of a payload: tensors (count, values, dtypes), keys, and other value types."""
    d = {"type": type(obj).__name__}
    if obj is None:
        return d
    if isinstance(obj, (bytes, bytearray)):
        d["bytes_len"] = len(obj)
        return d
    info = tensor_info(obj)
    if info:
        d.update(dtype=info[0], values=info[1], shape=info[2])
        return d
    if isinstance(obj, dict):
        keys = list(obj.keys())
        d["n_keys"] = len(keys)
        d["keys"] = [str(k) for k in keys[:12]]
        tensors, values, dtypes, other, nested = 0, 0, {}, {}, {}
        for k, v in obj.items():
            ti = tensor_info(v)
            if ti:
                tensors += 1
                values += ti[1]
                dtypes[ti[0]] = dtypes.get(ti[0], 0) + 1
            elif isinstance(v, dict) and depth < 1:
                nested[str(k)] = describe(v, depth + 1)
            elif isinstance(v, (list, tuple)) and _numeric_list_size(v) is not None:
                tensors += 1
                values += _numeric_list_size(v)
                dtypes["python list"] = dtypes.get("python list", 0) + 1
            elif len(other) < 8:
                if isinstance(v, (list, tuple)):
                    other[str(k)] = f"{type(v).__name__}[{len(v)}]"
                elif isinstance(v, (int, float, str, bool)) or v is None:
                    other[str(k)] = f"{type(v).__name__}={str(v)[:40]}"
                else:
                    other[str(k)] = type(v).__name__
        d.update(tensors=tensors, values=values, dtypes=dtypes)
        if other:
            d["other"] = other
        if nested:
            d["nested"] = nested
        return d
    if isinstance(obj, (list, tuple)):
        d["len"] = len(obj)
        d["items"] = [describe(x, depth + 1) for x in list(obj)[:3]] if depth < 1 else []
        return d
    if isinstance(obj, (int, float, str, bool)):
        d["value"] = str(obj)[:40]
    return d


def to_numpy(v):
    try:
        import torch
        if isinstance(v, torch.Tensor):
            return v.detach().cpu().double().numpy()
    except Exception:
        pass
    try:
        import numpy as np
        return np.asarray(v, dtype=np.float64)
    except Exception:
        return None


def digest(params):
    """Content hash of a dict of tensors (to tell model versions apart); None for other payloads."""
    if not isinstance(params, dict):
        return None
    h = hashlib.sha1()
    n = 0
    for k in sorted(params, key=str):
        a = to_numpy(params[k])
        if a is None or a.dtype == object:
            continue
        h.update(str(k).encode())
        h.update(a.tobytes()[:1 << 20])
        n += 1
    return h.hexdigest()[:10] if n else None


def compare_state(state, sent):
    """Compare a model's state after loading with the parameters that were sent (by key)."""
    if not isinstance(state, dict) or not isinstance(sent, dict):
        return {"comparable": False}
    common = [k for k in sent if k in state]
    worst, mismatched = 0.0, []
    for k in common:
        a, b = to_numpy(state[k]), to_numpy(sent[k])
        if a is None or b is None or a.dtype == object or b.dtype == object or a.shape != b.shape:
            mismatched.append(str(k))
            continue
        if a.size:
            worst = max(worst, float(abs(a - b).max()))
    return {"comparable": True, "sent_keys": len(sent), "model_keys": len(state), "common_keys": len(common),
            "not_loaded": [str(k) for k in sent if k not in state][:8],
            "model_keys_not_sent": [str(k) for k in state if k not in sent][:8],
            "shape_or_type_mismatch": mismatched[:8],
            "max_abs_diff": worst if common and len(mismatched) < len(common) else None}


# ------------------------------------------------------------------ import hook
class _Loader(importlib.abc.Loader):
    def __init__(self, inner, patch):
        self._inner, self._patch = inner, patch

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        try:
            self._patch(module)
        except Exception as exc:
            error(f"patch {module.__name__}", exc)

    def __getattr__(self, name):  # get_code, get_source, is_package, resource readers, ...
        return getattr(self._inner, name)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, targets):
        self.targets = targets

    def find_spec(self, fullname, path, target=None):
        patch = self.targets.get(fullname)
        if patch is None:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            try:
                spec = finder.find_spec(fullname, path, target)
            except Exception:
                spec = None
            if spec is not None:
                if spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _Loader(spec.loader, patch)
                return spec
        return None


def install(framework):
    if framework == "appfl":
        import obs_appfl as mod
    elif framework == "nvflare":
        import obs_nvflare as mod
    else:
        return
    sys.meta_path.insert(0, _Finder(mod.TARGETS))
