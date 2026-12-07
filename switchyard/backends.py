"""GPU occupant backends: load/wake, unload/sleep, health, estimate_vram.

vLLM is the engine implementation; ComfyUI is the image-side occupant. Behavior of
the HTTP sequences is the same as when they lived on Arbiter.

To add another occupant (e.g. llama.cpp later): implement health, wake, sleep,
estimate_vram (and is_sleeping if the occupant has a sleep mode) and register it
in BACKENDS.
"""
from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.request

from .events import log

C = "arbiter"


def _ok(status_raw, what: str) -> None:
    status, raw = status_raw
    if status != 200:
        raise RuntimeError(f"{what} -> HTTP {status}: {raw[:300]!r}")


# The health monitor probes every backend on a fixed interval; without a TTL each
# probe opens a fresh HTTP connection and pays a full round trip, even when the
# caller only wants the current answer. gpu.py caches readings the same way.
TTL_SEC = 1.0


class _Ttl:
    """One-slot TTL cache: returns the cached value while it is fresh, else calls fn."""

    def __init__(self, ttl_sec: float = TTL_SEC):
        self.ttl_sec = ttl_sec
        self._at = 0.0
        self._val = None

    def get(self, fn):
        now = time.monotonic()
        if self.ttl_sec > 0 and now - self._at < self.ttl_sec:
            return self._val
        self._val = fn()
        self._at = time.monotonic()
        return self._val


class VllmBackend:
    """One vLLM OpenAI server with sleep mode (`VLLM_SERVER_DEV_MODE=1`)."""

    def __init__(self, host: str, port: int, ttl_sec: float = TTL_SEC):
        self.host, self.port = host, port
        self.ttl = _Ttl(ttl_sec)

    def _simple(self, method, path, body=None, timeout=600.0) -> tuple[int, bytes]:
        headers = {"Content-Type": "application/json"} if body is not None else None
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def health(self) -> bool | None:
        sleeping = self.is_sleeping()
        return None if sleeping is None else True

    def probe_health(self, timeout: float = 5.0) -> tuple[str, str | None]:
        """GET /health -> ("healthy" | "unhealthy" | "unreachable", error)."""
        try:
            code, raw = self._simple("GET", "/health", timeout=timeout)
            if code == 200:
                return "healthy", None
            return "unhealthy", f"HTTP {code}: {raw[:200]!r}"
        except Exception as e:
            return "unreachable", str(e)

    def is_sleeping(self) -> bool | None:
        return self.ttl.get(self._is_sleeping)

    def _is_sleeping(self) -> bool | None:
        try:
            status, raw = self._simple("GET", "/is_sleeping", timeout=10)
            if status != 200:
                return None
            data = json.loads(raw)
            return bool(data if isinstance(data, bool) else data.get("is_sleeping", False))
        except Exception:
            return None

    def wake(self, level: int = 2) -> None:
        """Load weights / leave sleep. Level 2 reloads weights from disk."""
        if level >= 2:
            _ok(self._simple("POST", "/wake_up?tags=weights"), "wake weights")
            _ok(self._simple("POST", "/collective_rpc",
                             json.dumps({"method": "reload_weights"}).encode(), timeout=900),
                "reload_weights")
            _ok(self._simple("POST", "/wake_up?tags=kv_cache"), "wake kv_cache")
            self._simple("POST", "/reset_prefix_cache", timeout=60)
        else:
            _ok(self._simple("POST", "/wake_up"), "wake_up")
        self.ttl = _Ttl(self.ttl.ttl_sec)  # occupancy changed; drop cached probes

    def sleep(self, level: int = 2) -> None:
        """Unload / enter vLLM sleep mode."""
        _ok(self._simple("POST", f"/sleep?level={level}", timeout=300), "sleep")
        self.ttl = _Ttl(self.ttl.ttl_sec)

    def estimate_vram(self) -> int | None:
        return None  # vLLM does not report a footprint; the budget layer estimates


class ComfyBackend:
    """ComfyUI occupant: models load on the next prompt; unload is POST /free."""

    def __init__(self, settings, ttl_sec: float = TTL_SEC):
        self.s = settings
        self.ttl = _Ttl(ttl_sec)

    def url(self) -> str:
        return self.s.get("comfy_url").rstrip("/")

    def _get(self, path: str, timeout: float = 5):
        with urllib.request.urlopen(f"{self.url()}{path}", timeout=timeout) as r:
            return json.load(r)

    def health(self) -> bool | None:
        try:
            self.ttl.get(lambda: self._get("/queue"))
            return True
        except Exception:
            return None

    def probe_health(self, timeout: float = 5.0) -> tuple[str, str | None]:
        """GET /system_stats -> ("healthy" | "unhealthy" | "unreachable", error)."""
        try:
            with urllib.request.urlopen(f"{self.url()}/system_stats", timeout=timeout) as r:
                if getattr(r, "status", 200) != 200:
                    return "unhealthy", f"HTTP {r.status}"
                json.load(r)
                return "healthy", None
        except urllib.error.HTTPError as e:
            return "unhealthy", f"HTTP {e.code}"
        except Exception as e:
            return "unreachable", str(e)

    def wake(self, level: int = 2) -> None:  # noqa: ARG002
        return  # models load on demand

    def sleep(self, level: int = 2) -> None:  # noqa: ARG002
        self.unload(0)
        self.ttl = _Ttl(self.ttl.ttl_sec)

    def estimate_vram(self) -> int | None:
        _, snap = self.vram()
        if not snap:
            return None
        return max(0, int(snap["total_mb"] - snap["free_mb"]))

    def vram(self) -> tuple[float | None, dict | None]:
        """(free MiB as float, {free_mb, total_mb, name}) from /system_stats."""
        try:
            devs = self._get("/system_stats").get("devices", [])
            cuda = [d for d in devs if d.get("type") == "cuda"] or devs
            if not cuda:
                return None, None
            free = cuda[0]["vram_free"] / 2**20
            snap = {
                "free_mb": round(free),
                "total_mb": round(cuda[0]["vram_total"] / 2**20),
                "name": re.sub(r"^cuda:\d+\s+", "", cuda[0].get("name", "").split(" : ")[0]),
            }
            return free, snap
        except Exception:
            return None, None

    def queue(self) -> tuple[bool | None, dict]:
        try:
            q = self._get("/queue")
            info = {"running": len(q.get("queue_running", [])), "pending": len(q.get("queue_pending", []))}
            return bool(q.get("queue_running")), info
        except Exception:
            return None, {"running": None, "pending": None}

    def unload(self, target_mb: float, require_idle: bool = False,
               running=None, free_mb=None) -> dict:
        """POST /free and wait until free_mb() >= target_mb. No-op if ComfyUI is down.

        Returns {"skipped": bool, "error": str | None, "free_mb": int | None} for telemetry.

        `running` and `free_mb` are callables so the arbiter can keep its queue/gpu
        snapshots in sync while we wait.
        """
        running = running or (lambda: self.queue()[0])
        free_mb = free_mb or (lambda: self.vram()[0])
        if require_idle:
            while running():
                time.sleep(5)
        try:
            req = urllib.request.Request(
                f"{self.url()}/free",
                data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            urllib.request.urlopen(req, timeout=5).read()
        except Exception as e:
            log(C, f"ComfyUI /free skipped: {e}")
            if free_mb() is None:
                log(C, "VRAM unknown; proceeding without a free-memory check", "warn")
            return {"skipped": True, "error": str(e), "free_mb": None}
        deadline = time.time() + self.s.get("comfy_free_wait_sec")
        free, t = None, time.time()
        while time.time() < deadline:
            free = free_mb()
            if free is None:
                log(C, "VRAM unknown after ComfyUI unload; proceeding without a free-memory check", "warn")
                break
            if free >= target_mb:
                break
            time.sleep(0.25)
        log(C, f"ComfyUI unloaded in {time.time() - t:.1f}s (GPU free {free and round(free)} MiB, want {target_mb})")
        return {"skipped": False, "error": None, "free_mb": None if free is None else round(free)}


# kind -> class. llama.cpp is not implemented; add it here when it is.
BACKENDS = {"vllm": VllmBackend, "comfy": ComfyBackend}
