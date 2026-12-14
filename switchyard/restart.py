"""External restart of vLLM / ComfyUI when soft recovery cannot free the GPU.

Switchyard does not own the engine containers. When an engine is stuck after a
failed wake, or stays unreachable long enough, it can run a configured command
(with backoff) so a flapping backend does not restart-loop.

Commands are env-only (`ENGINE_RESTART_CMD` / `COMFY_RESTART_CMD`):
  - empty: auto-restart disabled (default)
  - `shim`: POST /restart on the engine's backend (engine-shim stops the container)
  - `docker:<container>`: POST to the Docker Unix socket (no docker CLI)
  - any other string: a shell command, with `{name}` for the engine name

Soft recovery (wake retries, stuck sleep retry, health resume) still runs first.
"""
from __future__ import annotations

import http.client
import shlex
import socket
import subprocess
import threading
import time
from urllib.parse import quote

from .events import log

C = "arbiter"


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float = 60):
        super().__init__("localhost", timeout=timeout)
        self._unix_path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._unix_path)


def docker_restart(container: str, sock: str = "/var/run/docker.sock",
                   timeout: float = 120) -> None:
    """POST /containers/{id}/restart over the Docker Unix socket."""
    conn = _UnixHTTPConnection(sock, timeout=timeout)
    try:
        conn.request("POST", f"/containers/{quote(container, safe='')}/restart?t=10")
        resp = conn.getresponse()
        body = resp.read()[:200]
        if resp.status not in (204, 200):
            raise RuntimeError(f"docker restart {container}: HTTP {resp.status} {body!r}")
    except OSError as e:
        raise RuntimeError(f"docker socket {sock}: {e}") from e
    finally:
        conn.close()


def shim_restart(backend: str, timeout: float = 60) -> None:
    """POST /restart on the engine-shim (host:port). Stdlib only — no curl."""
    host, _, port = backend.rpartition(":")
    if not host or not port:
        raise RuntimeError(f"bad backend for shim restart: {backend!r}")
    conn = http.client.HTTPConnection(host, int(port), timeout=timeout)
    try:
        conn.request("POST", "/restart", body=b"{}",
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = resp.read()[:200]
        if resp.status != 200:
            raise RuntimeError(f"shim restart {backend}: HTTP {resp.status} {body!r}")
    except OSError as e:
        raise RuntimeError(f"shim restart {backend}: {e}") from e
    finally:
        conn.close()


def run_restart_command(cmd: str, *, docker_socket: str = "/var/run/docker.sock",
                        backend: str | None = None, timeout: float = 120) -> None:
    """Run a restart command. Raise on failure."""
    cmd = cmd.strip()
    if cmd == "shim":
        if not backend:
            raise RuntimeError("ENGINE_RESTART_CMD=shim needs an engine backend host:port")
        shim_restart(backend, timeout=timeout)
        return
    if cmd.startswith("docker:"):
        docker_restart(cmd[7:].strip(), sock=docker_socket, timeout=timeout)
        return
    proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[:300]
        raise RuntimeError(f"exit {proc.returncode}: {err or 'no output'}")


class RestartController:
    """Circuit-breaker around configurable restart commands."""

    def __init__(self, settings):
        self.s = settings
        self._lock = threading.Lock()
        self._history: dict[str, list[float]] = {}
        self._inflight: set[str] = set()
        self._last_attempt: dict[str, float] = {}
        self._last_skip_log: dict[str, float] = {}

    def command_for(self, name: str, *, backend: str | None = None) -> str:
        """Resolved command for an engine name or 'comfy'. Empty = disabled."""
        if name == "comfy":
            return (self.s.get("comfy_restart_cmd") or "").strip()
        tmpl = (self.s.get("engine_restart_cmd") or "").strip()
        if not tmpl:
            return ""
        if tmpl == "shim":
            return "shim"
        # Quote the name so a weird ENGINES value cannot break out of the shell.
        return tmpl.replace("{name}", shlex.quote(name))

    def _prune(self, name: str, now: float) -> list[float]:
        window = float(self.s.get("restart_window_sec"))
        hist = [t for t in self._history.get(name, []) if now - t < window]
        self._history[name] = hist
        return hist

    def _record_attempt(self, name: str, now: float) -> None:
        """Count an attempt (success or failure) toward restart_max."""
        with self._lock:
            self._history.setdefault(name, []).append(now)
            self._last_attempt[name] = now

    def can_restart(self, name: str, *, backend: str | None = None) -> tuple[bool, str]:
        """Whether a restart may run now. Second value is the skip reason."""
        cmd = self.command_for(name, backend=backend)
        if not cmd:
            return False, "no restart command configured"
        if cmd == "shim" and not backend:
            return False, "shim restart needs a backend host:port"
        with self._lock:
            if name in self._inflight:
                return False, "restart already in progress"
            now = time.time()
            backoff = float(self.s.get("restart_backoff_sec"))
            last = self._last_attempt.get(name, 0.0)
            if last and now - last < backoff:
                return False, f"backoff ({backoff - (now - last):.0f}s left)"
            hist = self._prune(name, now)
            max_n = int(self.s.get("restart_max"))
            if len(hist) >= max_n:
                return False, f"hit restart_max ({max_n}) in window"
            return True, ""

    def should_restart(self, name: str, *, consecutive_failures: int = 0,
                       stuck: bool = False, backend: str | None = None) -> bool:
        if not self.command_for(name, backend=backend):
            return False
        if stuck:
            return True
        need = int(self.s.get("restart_after_failures"))
        return consecutive_failures >= need

    def _log_skip(self, name: str, why: str) -> None:
        """Rate-limit skip logs so health ticks don't spam."""
        now = time.time()
        with self._lock:
            last = self._last_skip_log.get(name, 0.0)
            if now - last < 60:
                return
            self._last_skip_log[name] = now
        log(C, f"skip restart of {name}: {why}", "warn")

    def maybe_restart(self, name: str, reason: str, *, consecutive_failures: int = 0,
                      stuck: bool = False, runner=None, backend: str | None = None) -> bool:
        """Run the restart command if policy allows. Returns True if a restart ran."""
        if not self.should_restart(name, consecutive_failures=consecutive_failures,
                                   stuck=stuck, backend=backend):
            return False
        ok, why = self.can_restart(name, backend=backend)
        if not ok:
            self._log_skip(name, why)
            return False
        return self.restart(name, reason, runner=runner, backend=backend)

    def restart(self, name: str, reason: str, runner=None, backend: str | None = None) -> bool:
        """Force-run the configured command (still respects inflight + max)."""
        cmd = self.command_for(name, backend=backend)
        if not cmd:
            log(C, f"cannot restart {name}: no restart command configured", "warn")
            return False
        with self._lock:
            if name in self._inflight:
                return False
            now = time.time()
            hist = self._prune(name, now)
            if len(hist) >= int(self.s.get("restart_max")):
                log(C, f"skip restart of {name}: hit restart_max in window", "warn")
                return False
            self._inflight.add(name)
            self._last_attempt[name] = now
        log(C, f"restarting {name} ({reason}): {cmd}", "warn")
        try:
            if runner is not None:
                runner(cmd)
            else:
                run_restart_command(cmd, docker_socket=self.s.get("docker_socket"),
                                    backend=backend)
            self._record_attempt(name, time.time())
            log(C, f"restart command for {name} finished")
            return True
        except Exception as e:
            # Failed attempts still count, so a missing curl/socket cannot loop forever.
            self._record_attempt(name, time.time())
            log(C, f"restart of {name} failed: {e}", "error")
            return False
        finally:
            with self._lock:
                self._inflight.discard(name)
