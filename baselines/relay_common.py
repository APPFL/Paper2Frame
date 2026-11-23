"""Shared by the two model relays (llm_proxy.py, anthropic_relay.py): who may call, as which run, and where.

Access. A relay never answers an unauthenticated caller:
  - per-relay secret: each relay reads a random secret from --secret-file (a 0600 file of this uid in a 0700
    directory; `python relay_common.py newsecret FILE` makes one). A run's key is derived from it:
    "fpr1.<HMAC-SHA256(secret, run id)>.<run id>" (`python relay_common.py key FILE RUN`). Only a process that can
    read the secret file can make keys; a key names exactly one run;
  - TCP 127.0.0.1:<port> and the control socket <relay dir>/relay.sock accept a request only with a valid run key
    (header x-api-key, or Authorization: Bearer); the run is the one the key names. The pipeline arms (Paper2Frame,
    direct, port, map builds) use TCP because their API clients take a base URL only, with their run's key as the API
    key (PAPER2FRAME_GEN_API_KEY). Any /r/<id> in the URL is ignored (logged as url_run when it differs);
  - per-run sockets: run_baseline.py asks the control socket (POST /_relay/bind, with the run's key) for a socket of
    its own run, <relay dir>/runs/<random>/relay.sock (0600 in a 0700 directory), and exposes only that directory to
    the sandboxed system. Every request on it is that run's, whatever key or URL it carries, so a system cannot spend
    another run's budget, and it never sees a key. The binding is removed at the end (POST /_relay/unbind) and kept in
    <relay dir>/bindings.json meanwhile, so a restarted relay opens the same sockets again;
  - allowlist: each relay passes the (method, path) pairs it serves; anything else is refused (404) and logged as a
    row with "refused" (as are requests without a valid key: 401, run "?"). A path with '%' or '..' (and, unless the
    relay accepts a query, any '?') is refused (400) before the allowlist, and the relays build the upstream URL from
    constants (llm_proxy.py upstream_path), never from the request's path.
The relay directory is <relay sock dir>/<port>/ (0700): relay.sock, secret, bindings.json, relay.pid, runs/.
Usage log (SafeLog): both relays write their rows with one os.write per row on an O_APPEND descriptor and never raise
on a failed write (a full disk, EIO), since the request was already answered. A lost row is counted (SafeLog.errors),
printed on stderr (the relay's own log) and appended, best effort, to relay_errors.jsonl beside the usage log; a short
write leaves a partial line, so the next row starts on a new line (readers skip the broken one).
"""
import asyncio
import errno
import hashlib
import hmac
import http.client
import json
import os
import re
import secrets
import signal
import socket
import stat
import sys
import time

KEY_PREFIX = "fpr1"
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}")
URL_RUN = re.compile(r"^/r/([^/]+)(/.*)?$")


def socket_path(v3, port):
    """The conventional control socket of the relay on TCP port `port` (one directory per relay)."""
    return os.path.join(str(v3), "runs_local", ".relay", str(port), "relay.sock")


# ---- secret and run keys ---------------------------------------------------------------------------------------------

def new_secret(path):
    """Create the secret file (0600, in a 0700 directory) if it does not exist; True when it was created."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, mode=0o700, exist_ok=True)
    os.chmod(d, 0o700)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as fh:
        fh.write(secrets.token_hex(32) + "\n")
    return True


def load_secret(path):
    """The secret: the file must be a regular file of this uid that nobody else can read."""
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
        raise SystemExit(f"secret file {path} must be a regular 0600 file of this user")
    s = open(path).read().strip()
    if len(s) < 32:
        raise SystemExit(f"secret file {path} is too short")
    return s.encode()


def run_key(secret, run):
    if not RUN_ID.fullmatch(run):
        raise ValueError(f"bad run id {run!r}")
    return f"{KEY_PREFIX}.{hmac.new(secret, run.encode(), hashlib.sha256).hexdigest()[:48]}.{run}"


def key_run(key):
    """The run id a key names (not verified: that is the relay's job)."""
    parts = (key or "").split(".", 2)
    return parts[2] if len(parts) == 3 and parts[0] == KEY_PREFIX else None


def check_key(secret, key):
    """The run id of a valid key, else None."""
    run = key_run(key)
    if not run or not RUN_ID.fullmatch(run):
        return None
    return run if hmac.compare_digest(run_key(secret, run), key) else None


def presented_keys(request):
    keys = [request.headers.get("x-api-key", "")]
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        keys.append(auth[7:].strip())
    return [k for k in keys if k]


# ---- the usage log ------------------------------------------------------------------------------------------------------

class SafeLog:
    """The relay's usage log (see the module docstring): write(line) never raises."""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        self.errors_path = os.path.join(os.path.dirname(self.path), "relay_errors.jsonl")
        self.errors = 0      # rows not written (or written only in part)
        self.partial = False  # the file may end with part of a row

    def write(self, line):
        data = line.encode()
        if self.partial:
            data = b"\n" + data
        try:
            n = os.write(self.fd, data)
            if n != len(data):
                self.partial = True
                raise OSError(errno.ENOSPC, f"short write: {n} of {len(data)} bytes")
            self.partial = False
        except OSError as exc:
            self.errors += 1
            note = json.dumps({"t": round(time.time(), 3), "log": self.path, "error": repr(exc)[:200],
                               "lost_rows_so_far": self.errors, "lost_row": line.rstrip("\n")[:4000]})
            try:
                print("relay: usage log row lost: " + note, file=sys.stderr, flush=True)
            except (OSError, ValueError):
                pass
            try:
                fd = os.open(self.errors_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
                try:
                    os.write(fd, (note + "\n").encode())
                finally:
                    os.close(fd)
            except OSError:
                pass
        return len(line)

    def close(self):
        try:
            os.close(self.fd)
        except OSError:
            pass


# ---- the gate: identity, allowlist, refusals, per-run sockets ----------------------------------------------------------

class Gate:
    """Who is calling (the run a request is charged to) and whether the call is allowed (module docstring)."""

    def __init__(self, secret, allow, log, allow_query=False):
        self.secret, self.allow, self.log = secret, allow, log
        self.allow_query = allow_query  # a query string at all (the Anthropic SDK's ?beta=true); never '%' or '..'
        self.control = None   # the control socket's path
        self.runner = None
        self.bound = {}       # per-run socket path -> run id
        self.sites = {}

    @staticmethod
    def split_path(request):
        """(path without a /r/<id> prefix, the <id> or None)."""
        m = URL_RUN.match(request.path)
        if m:
            return (m.group(2) or "/"), m.group(1)
        return request.path, None

    def _sockname(self, request):
        try:
            return request.transport.get_extra_info("sockname")
        except AttributeError:
            return None

    def refuse(self, request, run, status, reason, via="-"):
        path, url_run = self.split_path(request)
        rec = {"t": round(time.time(), 3), "run": run or "?", "via": via, "method": request.method, "path": path,
               "status": status, "refused": reason}
        if url_run:
            rec["url_run"] = url_run
        self.log.write(json.dumps(rec) + "\n")
        return _error(status, reason)

    def identify(self, request):
        """(run, via, url_run, path), or a refusal response (logged)."""
        path, url_run = self.split_path(request)
        sockname = self._sockname(request)
        if isinstance(sockname, str) and sockname in self.bound:
            run, via = self.bound[sockname], "run-socket"
        else:
            run = next((r for r in map(lambda k: check_key(self.secret, k), presented_keys(request)) if r), None)
            if run is None:
                return self.refuse(request, None, 401, "no valid run key",
                                   via="control" if isinstance(sockname, str) else "tcp")
            via = "control" if isinstance(sockname, str) and sockname == self.control else "tcp"
        raw = request.raw_path  # as sent: percent-encoding and query included
        target = raw if self.allow_query else raw.split("?", 1)[0]
        if "%" in target or ".." in raw or (not self.allow_query and "?" in raw):
            return self.refuse(request, run, 400, f"refused path: {raw[:200]!r} ('%', '..' and, here, '?' are not "
                                                  "accepted)", via=via)
        if not self.allow(request.method, path):
            return self.refuse(request, run, 404, f"not allowed: {request.method} {path}", via=via)
        return run, via, url_run, path

    # per-run sockets
    def _state(self):
        return os.path.join(os.path.dirname(self.control), "bindings.json")

    def _save(self):
        tmp = self._state() + ".tmp"
        with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as fh:
            json.dump(self.bound, fh)
        os.replace(tmp, self._state())

    async def _open(self, path, run):
        from aiohttp import web
        if os.path.lexists(path):
            os.unlink(path)
        site = web.UnixSite(self.runner, path)
        await site.start()
        os.chmod(path, 0o600)
        self.bound[path], self.sites[path] = run, site

    async def restore(self):
        """Open again the per-run sockets of an earlier relay process (bindings.json) whose directories remain."""
        try:
            old = json.load(open(self._state()))
        except (OSError, ValueError):
            return
        for path, run in old.items():
            if os.path.isdir(os.path.dirname(path)) and RUN_ID.fullmatch(str(run)):
                await self._open(path, run)
        self._save()

    async def admin(self, request):
        """POST /_relay/bind | /_relay/unbind on the control socket only, with the run's key."""
        from aiohttp import web
        sockname = self._sockname(request)
        if sockname != self.control or request.method != "POST":
            return self.refuse(request, None, 404, f"not allowed: {request.method} {request.path}")
        run = next((r for r in map(lambda k: check_key(self.secret, k), presented_keys(request)) if r), None)
        if run is None:
            return self.refuse(request, None, 401, "no valid run key", via="control")
        op = request.match_info["op"]
        if op == "bind":
            d = os.path.join(os.path.dirname(self.control), "runs", secrets.token_hex(8))
            os.makedirs(os.path.dirname(d), mode=0o700, exist_ok=True)
            os.mkdir(d, 0o700)
            path = os.path.join(d, "relay.sock")
            await self._open(path, run)
            self._save()
            return web.json_response({"socket": path, "run": run})
        if op == "unbind":
            gone = [p for p, r in self.bound.items() if r == run]
            for p in gone:
                await self.sites.pop(p).stop()
                self.bound.pop(p)
                for f in (lambda: os.unlink(p), lambda: os.rmdir(os.path.dirname(p))):
                    try:
                        f()
                    except OSError:
                        pass
            self._save()
            return web.json_response({"removed": len(gone), "run": run})
        return self.refuse(request, run, 404, f"unknown admin call {op}", via="control")


class AbortOnDisconnect:
    """Stop the upstream request when the client goes away, so a model server does not keep generating an answer
    nobody will receive (e.g. after a client's request timeout).

    Started in a request handler, it checks every POLL seconds whether the client's connection of `request` is gone
    (aiohttp sets the request's transport to None, or it is closing) and then cancels the handler task. The handler
    catches that CancelledError with `caught()` (True only for a cancel of this watcher; the task's cancel count is
    undone) while leaving the upstream `async with`, which closes the upstream connection: aiohttp closes a connection
    whose response was cancelled before its headers or whose body was not read to the end, and the model server
    (vLLM 0.30.0: with_cancellation on chat completions, StreamingResponse for streams) aborts the request on that
    disconnect. `stop()` must be called before the handler returns (in its finally)."""
    POLL = 1.0

    def __init__(self, request):
        self.request, self.task, self.fired, self.done = request, asyncio.current_task(), False, False
        self.watch = asyncio.ensure_future(self._run())

    def gone(self):
        t = self.request.transport
        return t is None or t.is_closing()

    async def _run(self):
        while not self.done:
            await asyncio.sleep(self.POLL)
            if not self.done and self.gone():
                self.fired = True
                self.task.cancel()
                return

    def caught(self):
        if self.fired:
            self.task.uncancel()
            return True
        return False

    def stop(self):
        self.done = True
        self.watch.cancel()


def _error(status, message):
    from aiohttp import web
    return web.json_response({"type": "error", "error": {"type": "permission_error" if status in (401, 403) else
                                                          "not_found_error" if status == 404 else
                                                          "invalid_request_error", "message": message}},
                             status=status)


def add_routes(app, gate, handler):
    app.router.add_route("POST", "/_relay/{op}", gate.admin)
    app.router.add_route("*", "/{tail:.*}", handler)


# ---- serving -------------------------------------------------------------------------------------------------------

async def start(app, port, unix, gate):
    """Listen on 127.0.0.1:port (keyed requests only; none when port is 0) and on the control socket `unix` (0600 in a
    0700 directory), and reopen earlier per-run sockets. Returns the runner."""
    from aiohttp import web
    runner = web.AppRunner(app)
    await runner.setup()
    gate.runner = runner
    if port:
        await web.TCPSite(runner, "127.0.0.1", port).start()
    unix = os.path.abspath(unix)
    os.makedirs(os.path.dirname(unix), mode=0o700, exist_ok=True)
    os.chmod(os.path.dirname(unix), 0o700)
    if os.path.lexists(unix):  # a socket left by an earlier relay that was killed
        os.unlink(unix)
    await web.UnixSite(runner, unix).start()
    os.chmod(unix, 0o600)
    gate.control = unix
    await gate.restore()
    return runner


async def stop(runner, gate):
    await runner.cleanup()
    for p in [gate.control, *gate.bound]:  # bindings.json stays: a restarted relay reopens the per-run sockets
        if p and os.path.lexists(p):
            os.unlink(p)


async def serve(app, port, unix, gate):
    """start(), then run until SIGTERM/SIGINT."""
    runner = await start(app, port, unix, gate)
    stopped = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, stopped.set)
    try:
        await stopped.wait()
    finally:
        await stop(runner, gate)


def run(app, port, unix, gate):
    asyncio.run(serve(app, port, unix, gate))


# ---- client side (run_baseline.py): standard library only -------------------------------------------------------------

class _UnixHTTP(http.client.HTTPConnection):
    def __init__(self, path, timeout=30):
        super().__init__("localhost", timeout=timeout)
        self.unix_path = path

    def connect(self):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self.unix_path)
        self.sock = s


def admin_call(control, key, op):
    conn = _UnixHTTP(str(control))
    try:
        conn.request("POST", f"/_relay/{op}", body=b"{}", headers={"x-api-key": key,
                                                                   "content-type": "application/json"})
        r = conn.getresponse()
        data = r.read()
    finally:
        conn.close()
    if r.status != 200:
        raise RuntimeError(f"relay {op} refused ({r.status}): {data[:300]!r}")
    return json.loads(data)


def bind_run(control, key):
    """A socket of this run's own (the path), from the relay's control socket."""
    return admin_call(control, key, "bind")["socket"]


def unbind_run(control, key):
    return admin_call(control, key, "unbind")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "newsecret":
        new_secret(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "key":
        print(run_key(load_secret(sys.argv[2]), sys.argv[3]))
    else:
        raise SystemExit("usage: relay_common.py newsecret FILE | key FILE RUN_ID")
