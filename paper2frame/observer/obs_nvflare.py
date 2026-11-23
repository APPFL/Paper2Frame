"""NVFLARE observer patches (written by hand for NVFLARE 2.9).

  ServerRunner.process_task_request -> server_send     (task data after the server's filters, per client)
  ServerRunner.process_submission   -> server_receive  (the result as it arrives from a client)
  ClientRunner._do_task             -> client_receive  (task data as it arrives) and
                                       client_upload   (the reply after the client's result filters)
  nvflare.client.api receive/send   -> client_api_receive / client_api_send (what a client script gets/gives)
  torch.nn.Module.load_state_dict   -> client_load     (a module's state after loading vs the parameters this
                                                        client process last received)

Sizes are those of NVFLARE's own message serialization (fobs). The simulator runs every client task in its
own process, so the "last received" parameters of a process belong to one client and one round.
"""
from obs_common import State, compare_state, describe, digest, emit, error


def _kind(x):
    return str(getattr(x, "value", x))


def _shareable_info(s):
    info, params = {}, None
    for key, fn in (("round", lambda: s.get_header("current_round")), ("return_code", lambda: s.get_return_code())):
        try:
            info[key] = fn()
        except Exception:
            pass
    try:
        from nvflare.fuel.utils import fobs
        from nvflare.fuel.utils.fobs.datum import DatumManager
        # nothing is externalised (threshold 1 TB), so the length is that of the whole message
        info["bytes"] = len(fobs.serialize(s, manager=DatumManager(threshold=1 << 40)))
    except Exception as exc:
        info["bytes"] = None
        info["bytes_error"] = repr(exc)[:120]
    try:
        from nvflare.apis.dxo import DataKind, from_shareable
        dxo = from_shareable(s)
        info["data_kind"] = _kind(dxo.data_kind)
        if dxo.data_kind == DataKind.COLLECTION and isinstance(dxo.data, dict):
            parts = {}
            for k, v in list(dxo.data.items())[:6]:
                parts[str(k)] = {"data_kind": _kind(getattr(v, "data_kind", "?")), **describe(getattr(v, "data", v))}
                if _kind(getattr(v, "data_kind", "")) in ("WEIGHTS", "WEIGHT_DIFF") and params is None:
                    params = getattr(v, "data", None)
            info["payload"] = {"type": "collection", "parts": parts}
        else:
            info["payload"] = describe(dxo.data)
            params = dxo.data if isinstance(dxo.data, dict) else None
        info["meta"] = describe(dict(dxo.meta or {}))
    except Exception as exc:
        info["payload"] = {"type": "no DXO", "error": repr(exc)[:120]}
    return info, params


def patch_client_runner(mod):
    R = mod.ClientRunner
    f = R._do_task

    def _do_task(self, task, fl_ctx, abort_signal):
        name = None
        try:
            name = fl_ctx.get_identity_name()
        except Exception:
            pass
        try:
            info, params = _shareable_info(task.data)
            State.client, State.client_round, State.received = name, info.get("round"), params
            emit("client_receive", client=name, task=getattr(task, "name", None), digest=digest(params), **info)
        except Exception as exc:
            error("nvflare client_receive", exc)
        reply = f(self, task, fl_ctx, abort_signal)
        try:
            info, params = _shareable_info(reply)
            emit("client_upload", client=name, task=getattr(task, "name", None), digest=digest(params), **info)
        except Exception as exc:
            error("nvflare client_upload", exc)
        return reply
    R._do_task = _do_task


def patch_server_runner(mod):
    R = mod.ServerRunner
    f_req, f_sub = R.process_task_request, R.process_submission

    def process_task_request(self, client, fl_ctx):
        out = f_req(self, client, fl_ctx)
        try:
            task_name, _task_id, data = out
            if task_name and data is not None and hasattr(data, "get_header"):
                info, params = _shareable_info(data)
                n = None
                try:
                    n = len(fl_ctx.get_engine().get_clients())
                except Exception:
                    pass
                emit("server_send", client=getattr(client, "name", str(client)), task=task_name, num_clients=n,
                     digest=digest(params), **info)
        except Exception as exc:
            error("nvflare server_send", exc)
        return out

    def process_submission(self, client, task_name, task_id, result, fl_ctx):
        try:
            info, params = _shareable_info(result)
            emit("server_receive", client=getattr(client, "name", str(client)), task=task_name,
                 digest=digest(params), **info)
        except Exception as exc:
            error("nvflare server_receive", exc)
        return f_sub(self, client, task_name, task_id, result, fl_ctx)
    R.process_task_request, R.process_submission = process_task_request, process_submission


def patch_client_api(mod):
    f_recv, f_send = getattr(mod, "receive", None), getattr(mod, "send", None)
    if f_recv is not None:
        def receive(*a, **k):
            m = f_recv(*a, **k)
            try:
                params = getattr(m, "params", None)
                if isinstance(params, dict):
                    State.received = params
                    State.client_round = getattr(m, "current_round", State.client_round)
                emit("client_api_receive", client=State.client, round=getattr(m, "current_round", None),
                     params_type=_kind(getattr(m, "params_type", None)), payload=describe(params),
                     meta=describe(dict(getattr(m, "meta", None) or {})))
            except Exception as exc:
                error("nvflare client_api_receive", exc)
            return m
        receive.__wrapped__ = f_recv
        mod.receive = receive
    if f_send is not None:
        def send(*a, **k):
            try:
                model = k.get("model", a[0] if a else None)
                emit("client_api_send", client=State.client, round=getattr(model, "current_round", None),
                     params_type=_kind(getattr(model, "params_type", None)),
                     payload=describe(getattr(model, "params", None)),
                     meta=describe(dict(getattr(model, "meta", None) or {})))
            except Exception as exc:
                error("nvflare client_api_send", exc)
            return f_send(*a, **k)
        send.__wrapped__ = f_send
        mod.send = send


def patch_torch_module(mod):
    M = mod.Module
    f = M.load_state_dict

    def load_state_dict(self, *a, **k):
        out = f(self, *a, **k)
        try:
            if State.received is not None:
                emit("client_load", client=State.client, round=State.client_round, module=type(self).__name__,
                     compare=compare_state(self.state_dict(), State.received))
        except Exception as exc:
            error("torch load_state_dict", exc)
        return out
    load_state_dict.__wrapped__ = f
    M.load_state_dict = load_state_dict


TARGETS = {"nvflare.private.fed.client.client_runner": patch_client_runner,
           "nvflare.private.fed.server.server_runner": patch_server_runner,
           "nvflare.client.api": patch_client_api,
           "torch.nn.modules.module": patch_torch_module}
