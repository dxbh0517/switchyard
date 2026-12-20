"""Which program is using an engine: live client attribution for the engine ports.

Every inference request is tracked while it waits and while it is served. The program
behind it is named from, in order:

  1. an `X-Switchyard-Client` header (or `X-Title`, which OpenRouter-style apps send)
  2. the container or process that owns the other end of the TCP connection (Linux /proc)
  3. the User-Agent
  4. the client's IP address

The /proc lookup runs on one background thread, so it never delays a request. It needs to
see the client's process: natively that means the same user (or root); in Docker it needs
`pid: host` and `cap_add: [SYS_PTRACE]`. Only a derived program name and pid are kept,
never the command line, which can contain secrets.
"""
from __future__ import annotations

import json
import os
import queue
import re
import socket
import sys
import threading
import time

from .restart import _UnixHTTPConnection

RECENT_SEC = 600     # how long a finished client stays listed
MAX_RECENT = 50      # per engine
LABEL_HEADERS = ("X-Switchyard-Client", "X-Title")

_INTERPRETERS = re.compile(r"^(python|pypy|node|nodejs|bun|deno|ruby|perl|java|php|sh|bash|dash|zsh|uv|npx)[\d.]*$")
_LAUNCHERS = {"uvicorn", "gunicorn", "hypercorn", "daphne", "celery"}
_GENERIC = {"main", "app", "server", "index", "cli", "run", "start", "__main__", "bin", "dist", "src", "build", "lib"}
_VALUE_FLAGS = {"-W", "-X", "-r", "--require", "--import", "--loader"}
_APP_REF = re.compile(r"^([A-Za-z_]\w*)[\w.]*:[A-Za-z_]\w*$")
_CONTAINER_ID = re.compile(r"[0-9a-f]{64}")


def clean(text: str | None, limit: int = 64) -> str:
    """Printable, single-line, bounded: these strings come from the client."""
    return " ".join("".join(c if c.isprintable() else " " for c in text or "").split())[:limit].strip()


def agent_name(user_agent: str | None) -> str:
    """'python-requests/2.31 ...' -> 'python-requests'; any browser -> 'browser'."""
    first = clean(user_agent, 200).split(" ")[0]
    if first.startswith("Mozilla/"):
        return "browser"
    return re.sub(r"/v?\d.*$", "", first)[:64]


def program_name(argv: list[str], comm: str = "") -> str:
    """A short program name from argv. Never returns other arguments."""
    argv = [a for a in argv if a]
    if not argv or (len(argv) == 1 and " " in argv[0]):  # kernel thread, or a rewritten title
        return clean(comm) or "unknown"
    exe = os.path.basename(argv[0])
    if not _INTERPRETERS.match(exe):
        return clean(exe) or clean(comm)
    script, args = None, iter(argv[1:])
    for a in args:
        if a == "-m":
            script = next(args, "").split(".")[0]
            break
        if a in ("-c", "-e", "--eval", "-jar", "-cp", "-"):
            break
        if a in _VALUE_FLAGS:
            next(args, None)
        elif not a.startswith("-"):
            script = a
            break
    if not script:
        return clean(exe)
    parts = [p for p in script.split("/") if p not in ("", ".", "..")]
    names = [os.path.splitext(parts[-1])[0], *reversed(parts[:-1])] if parts else [exe]
    name = next((n for n in names if n not in _GENERIC), names[0])
    if name in _LAUNCHERS:
        name = next((m.group(1) for m in map(_APP_REF.match, args) if m), name)
    return clean(name) or clean(exe)


class ProcLookup:
    """Find the process that owns a local TCP connection, via /proc (Linux only)."""

    def __init__(self, docker_socket=lambda: ""):
        self._docker_socket = docker_socket
        self._last_pids: list[str] = []      # recent owners, tried before a full scan
        self._names: dict[str, str] = {}     # container id and container IP -> name
        self._names_at = 0.0
        self.available = sys.platform == "linux" and os.path.exists("/proc/self/net/tcp")

    def find(self, ip: str, port: int, server_port: int) -> dict | None:
        """{"name", "pid", "container"} of the program behind ip:port, or None."""
        found = None
        if self.available:
            inode = self._inode("self", ip, port, server_port)
            if inode:
                pid = self._owner(inode)
            elif ip.startswith("127."):
                pid = None
            else:
                pid = self._other_namespaces(ip, port, server_port)
            if pid:
                found = self._describe(pid)
        if found is None and not ip.startswith("127."):
            name = self._container_name(ip)
            if name:
                found = {"name": name, "pid": None, "container": name}
        return found

    @staticmethod
    def _read(path: str) -> str:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return ""

    def _inode(self, pid: str, ip: str, port: int, server_port: int) -> str | None:
        """Inode of the client's end of the connection in that process's network namespace."""
        try:
            raw = socket.inet_aton(ip)
        except OSError:
            return None
        addr = (raw[::-1] if sys.byteorder == "little" else raw).hex().upper()
        mapped = "0000000000000000" + ("FFFF0000" if sys.byteorder == "little" else "0000FFFF") + addr
        for table, local in (("tcp", addr), ("tcp6", mapped)):
            needle, remote = f": {local}:{port:04X} ", f":{server_port:04X}"
            for line in self._read(f"/proc/{pid}/net/{table}").splitlines():
                if needle in line:
                    f = line.split()
                    if len(f) > 9 and f[2].endswith(remote) and f[9] != "0":
                        return f[9]
        return None

    @staticmethod
    def _pids() -> list[str]:
        return [p for p in os.listdir("/proc") if p.isdigit()]

    def _owner(self, inode: str, pids: list[str] | None = None) -> str | None:
        want = f"socket:[{inode}]"
        for pid in self._last_pids + (self._pids() if pids is None else pids):
            try:
                with os.scandir(f"/proc/{pid}/fd") as fds:
                    hit = any(self._link(fd.path) == want for fd in fds)
            except OSError:
                continue
            if hit:
                self._last_pids = [pid] + [p for p in self._last_pids if p != pid][:7]
                return pid
        return None

    @staticmethod
    def _link(path: str) -> str:
        try:
            return os.readlink(path)
        except OSError:
            return ""

    def _other_namespaces(self, ip: str, port: int, server_port: int) -> str | None:
        """Bridge-networked containers keep their sockets in their own namespace."""
        spaces: dict[str, list[str]] = {}
        for pid in self._pids():
            ns = self._link(f"/proc/{pid}/ns/net")
            if ns:
                spaces.setdefault(ns, []).append(pid)
        spaces.pop(self._link("/proc/self/ns/net"), None)
        for pids in spaces.values():
            inode = self._inode(pids[0], ip, port, server_port)
            if inode:
                return self._owner(inode, pids)
        return None

    def _describe(self, pid: str) -> dict:
        if int(pid) == os.getpid():
            return {"name": "switchyard", "pid": int(pid), "container": None}
        name = program_name(self._read(f"/proc/{pid}/cmdline").split("\0"),
                            self._read(f"/proc/{pid}/comm"))
        m = _CONTAINER_ID.search(self._read(f"/proc/{pid}/cgroup"))
        container = self._container_name(m.group(0)) if m else None
        return {"name": container or name, "pid": int(pid), "container": container}

    def _container_name(self, key: str) -> str | None:
        """Name for a container id or IP, if the Docker socket is mounted. Cached."""
        age = time.monotonic() - self._names_at
        if not self._names_at or age > 60 or (key not in self._names and age > 10):
            self._names, self._names_at = self._list_containers(), time.monotonic()
        return self._names.get(key)

    def _list_containers(self) -> dict[str, str]:
        path, out = self._docker_socket(), {}
        if not path or not os.path.exists(path):
            return out
        conn = _UnixHTTPConnection(path, timeout=3)
        try:
            conn.request("GET", "/containers/json")
            resp = conn.getresponse()
            for c in json.loads(resp.read()) if resp.status == 200 else []:
                name = clean((c.get("Names") or [""])[0].lstrip("/"))
                if not name:
                    continue
                out[c["Id"]] = name
                for net in ((c.get("NetworkSettings") or {}).get("Networks") or {}).values():
                    if net.get("IPAddress"):
                        out[net["IPAddress"]] = name
        except Exception:
            pass  # optional detail; the process name or User-Agent is used instead
        finally:
            conn.close()
        return out


class Peer:
    """One client connection. Keep-alive requests share its lookup."""

    def __init__(self, ip: str, port: int, server_port: int):
        self.ip, self.port, self.server_port = ip, port, server_port
        self.looked_up = False               # queued for a lookup (one per connection)
        self.resolved = False
        self.program: dict | None = None
        self.unfiled: list[Call] = []        # finished before the lookup did


class Call:
    """One inference request."""

    def __init__(self, engine: str, peer: Peer, headers):
        self.engine, self.peer = engine, peer
        self.label = next((v for h in LABEL_HEADERS if (v := clean(headers.get(h)))), "")
        self.agent = agent_name(headers.get("User-Agent"))
        self.started = time.time()
        self.ended: float | None = None
        self.serving = False

    def identity(self) -> dict:
        p = self.peer.program or {}
        local = bool(p) or self.peer.ip.startswith("127.")
        if self.label:
            name, source = self.label, "header"
        elif p:
            name, source = p["name"], "container" if p["container"] else "process"
        elif self.agent:
            name, source = self.agent, "user-agent"
        else:
            name, source = self.peer.ip, "address"
        return {"name": name, "source": source, "agent": self.agent or None, "pid": p.get("pid"),
                "container": p.get("container"), "address": None if local else self.peer.ip}


class ClientTracker:
    def __init__(self, lookup: ProcLookup):
        self._lookup = lookup
        self._lock = threading.Lock()
        self._calls: set[Call] = set()
        self._recent: dict[str, dict[tuple, dict]] = {}   # engine -> (name, where) -> row
        self._queue: queue.Queue = queue.Queue(maxsize=64)
        self._worker: threading.Thread | None = None

    def enter(self, engine: str, peer: Peer, headers) -> Call:
        """A request arrived; it counts as waiting until `serve`."""
        call = Call(engine, peer, headers)
        with self._lock:
            self._calls.add(call)
            if self._worker is None:
                self._worker = threading.Thread(target=self._resolve_loop, daemon=True)
                self._worker.start()
        if not peer.looked_up:
            peer.resolved = False
            try:
                self._queue.put_nowait(peer)
                peer.looked_up = True
            except queue.Full:  # a burst of new connections: name these by User-Agent
                self._resolved(peer, None)
        return call

    @staticmethod
    def serve(call: Call) -> None:
        call.serving = True

    def exit(self, call: Call) -> None:
        with self._lock:
            self._calls.discard(call)
            call.ended = time.time()
            if not call.serving:
                return  # refused: it never used the model
            if call.peer.resolved:
                self._file(call)
            else:
                call.peer.unfiled.append(call)

    def _resolve_loop(self) -> None:
        while True:
            peer = self._queue.get()
            program = None
            try:
                program = self._lookup.find(peer.ip, peer.port, peer.server_port)
            except Exception:
                pass  # processes come and go mid-scan
            self._resolved(peer, program)

    def _resolved(self, peer: Peer, program: dict | None) -> None:
        with self._lock:
            peer.program = program or peer.program
            peer.resolved = True
            for call in peer.unfiled:
                self._file(call)
            peer.unfiled = []

    @staticmethod
    def _key(ident: dict) -> tuple:
        return ident["name"], ident["container"] or ident["address"] or ""

    def _file(self, call: Call) -> None:
        ident = call.identity()
        rows = self._recent.setdefault(call.engine, {})
        row = rows.pop(self._key(ident), None) or {"requests": 0, "last": 0.0}
        row.update(ident, requests=row["requests"] + 1, last=max(row["last"], call.ended))
        rows[self._key(ident)] = row         # re-inserted, so the oldest is first
        while len(rows) > MAX_RECENT:
            del rows[next(iter(rows))]

    def view(self, engine: str) -> list[dict]:
        """Clients of one engine: those using it now first, then the most recent."""
        now, out = time.time(), {}
        with self._lock:
            rows = self._recent.get(engine, {})
            for key in [k for k, r in rows.items() if now - r["last"] > RECENT_SEC]:
                del rows[key]
            for key, r in rows.items():
                out[key] = {**r, "active": 0, "waiting": 0, "busy_sec": None}
            for call in self._calls:
                if call.engine != engine:
                    continue
                ident = call.identity()
                row = out.setdefault(self._key(ident), {"requests": 0, "active": 0, "waiting": 0,
                                                        "busy_sec": None})
                row.update(ident, last=now)
                row["active" if call.serving else "waiting"] += 1
                row["busy_sec"] = max(row["busy_sec"] or 0, round(now - call.started, 1))
        ordered = sorted(out.values(), key=lambda r: (-r["active"], -r["waiting"], -r["last"], r["name"]))
        return [{**{k: v for k, v in r.items() if k != "last"},
                 "last_seen_sec": max(0, round(now - r["last"]))} for r in ordered]
