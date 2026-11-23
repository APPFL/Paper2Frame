"""APPFL observer patches (written by hand for APPFL v1.11.0).

  ServerAgent.get_parameters  -> server_send     (the global model handed to clients; a new model = a new round)
  ClientAgent.load_parameters -> client_load     (after loading: the client's trainer model vs the model it was given)
  ClientAgent.get_parameters  -> client_upload   (what the client hands back for communication)
  ServerAgent.global_update   -> server_receive  (what the server receives, and from which client)

Sizes are those of APPFL's gRPC transport (torch.save of the payload; metadata as YAML). Subclasses that
override these methods are wrapped as well; only the outermost call of a super() chain is recorded.
"""
import io

from obs_common import Guard, State, compare_state, describe, digest, emit, error


def _serialized_len(obj):
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    try:
        import torch
        buf = io.BytesIO()
        torch.save(obj, buf)
        return len(buf.getvalue())
    except Exception:
        return None


def _meta_len(meta):
    if not meta:
        return 0
    try:
        import yaml
        return len(yaml.dump(meta).encode())
    except Exception:
        return None


def _split(payload):
    if isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[1], dict):
        return payload[0], payload[1]
    return payload, None


def _is_future(x):
    from concurrent.futures import Future
    return isinstance(x, Future)


def _cid(agent):
    cid = getattr(agent, "client_id", None)
    if cid is None:
        try:
            cid = agent.client_agent_config.client_id
        except Exception:
            cid = None
    return str(cid) if cid is not None else f"client@{id(agent):x}"


def _client_load(f):
    def load_parameters(self, *a, **k):
        with Guard("appfl_load") as outer:
            out = f(self, *a, **k)
            if outer:
                try:
                    params = k.get("params", a[0] if a else None)
                    model_part, meta = _split(params)
                    model = getattr(getattr(self, "trainer", None), "model", None)
                    if model is not None and hasattr(model, "state_dict"):
                        cmp = compare_state(model.state_dict(), model_part)
                    else:
                        cmp = {"comparable": False, "why": "the client has no trainer.model"}
                    emit("client_load", client=_cid(self), round=State.round, payload=describe(model_part),
                         meta=describe(meta) if meta else None, digest=digest(model_part), compare=cmp)
                except Exception as exc:
                    error("appfl client_load", exc)
            return out
    return load_parameters


def _client_get(f):
    def get_parameters(self, *a, **k):
        with Guard("appfl_cget") as outer:
            out = f(self, *a, **k)
            if outer:
                try:
                    model_part, meta = _split(out)
                    emit("client_upload", client=_cid(self), round=State.round, payload=describe(model_part),
                         meta=describe(meta) if meta else None, bytes=_serialized_len(model_part),
                         meta_bytes=_meta_len(meta))
                except Exception as exc:
                    error("appfl client_upload", exc)
            return out
    return get_parameters


def _server_get(f):
    def get_parameters(self, *a, **k):
        with Guard("appfl_sget") as outer:
            out = f(self, *a, **k)
            if outer and not _is_future(out):
                try:
                    model_part, meta = _split(out)
                    d = digest(model_part)
                    if State.round == 0 or (d is not None and d != State.last_digest):
                        State.round += 1
                    State.last_digest = d if d is not None else State.last_digest
                    emit("server_send", round=State.round, to=k.get("client_id"), payload=describe(model_part),
                         meta=describe(meta) if meta else None, bytes=_serialized_len(model_part),
                         meta_bytes=_meta_len(meta), digest=d, num_clients=getattr(self, "num_clients", None))
                except Exception as exc:
                    error("appfl server_send", exc)
            return out
    return get_parameters


def _server_update(f):
    def global_update(self, *a, **k):
        with Guard("appfl_supd") as outer:
            if outer:
                try:
                    client_id = k.get("client_id", a[0] if a else None)
                    local_model = k.get("local_model", a[1] if len(a) > 1 else None)
                    meta = {key: v for key, v in k.items() if key not in ("client_id", "local_model", "blocking")}
                    emit("server_receive", round=State.round, client=str(client_id), payload=describe(local_model),
                         meta=describe(meta) if meta else None, digest=digest(local_model),
                         num_clients=getattr(self, "num_clients", None))
                except Exception as exc:
                    error("appfl server_receive", exc)
            return f(self, *a, **k)
    return global_update


def _patch_class(cls, wrappers):
    for name, wrap in wrappers.items():
        f = cls.__dict__.get(name)
        if f is not None and not getattr(f, "_obs_wrapped", False):
            w = wrap(f)
            w._obs_wrapped = True
            w.__name__, w.__doc__, w.__wrapped__ = f.__name__, f.__doc__, f
            setattr(cls, name, w)


def _install(base, wrappers):
    _patch_class(base, wrappers)
    previous = base.__dict__.get("__init_subclass__")

    def __init_subclass__(cls, **kw):
        if previous is not None:
            previous.__func__(cls, **kw)
        else:
            super(base, cls).__init_subclass__(**kw)
        _patch_class(cls, wrappers)
    base.__init_subclass__ = classmethod(__init_subclass__)


def patch_client(mod):
    _install(mod.ClientAgent, {"load_parameters": _client_load, "get_parameters": _client_get})


def patch_server(mod):
    _install(mod.ServerAgent, {"get_parameters": _server_get, "global_update": _server_update})


TARGETS = {"appfl.agent.client": patch_client, "appfl.agent.server": patch_server}
