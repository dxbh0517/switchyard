"""GPU arbiter: several vLLM engines and ComfyUI take turns on one NVIDIA GPU.

Default (`shared_vram=false`): exactly one of {each vLLM engine, ComfyUI} owns the
VRAM at a time. Engines that don't own it sleep (vLLM sleep mode; level 2 drops the
weights and leaves under 1 GiB each). Inference is serialized.

With `shared_vram=true`, several engines may stay awake while their VRAM costs fit
in the card budget minus a safety margin. Resident engines serve in parallel. A wake
that does not fit evicts least-recently-used residents, waiting only for those
victims' in-flight requests. ComfyUI still takes the whole GPU for a prompt.

Occupancy HTTP (sleep/wake/ComfyUI) runs outside the condition lock. `switching`
and `evicting` mark a transition so new requests wait without holding the lock
across the network.

  Engines : each engine gets an OpenAI-compatible listen port. After `idle_sleep_sec`
            without traffic an idle resident goes back to sleep.
  ComfyUI : the gpu_arbiter custom node (comfyui_node/) calls POST /gpu/acquire
            before each prompt and POST /gpu/release after it.
  Startup : an engine container calls POST /gpu/loading?engine=NAME before `vllm serve`.
            Engine loads are serialized; once an engine is up it is put to sleep.
  Training: an out-of-band trainer (LoRA, fine-tuning) takes the whole card with a lease:
            POST /gpu/training/begin?reason=&ttl=  -> {"lease": ID, ...} once every engine
            sleeps and ComfyUI has unloaded; renew with POST /gpu/training/renew?lease=ID
            and close with POST /gpu/training/end?lease=ID. Until then chat requests,
            ComfyUI prompts and engine loads wait. A lease that is not renewed within its
            ttl expires, so a crashed trainer cannot hold the GPU forever.
            `switchyard train -- CMD...` wraps all of this around a command.

  Health  : a background thread probes vLLM /health and ComfyUI /system_stats without
            holding the arbiter lock. Failed wakes retry with exponential backoff; an
            engine that stays down is marked unhealthy, ownership is released, and
            requests fail fast with HTTP 503 until a later probe recovers it.

GET /gpu/status on any engine port returns the state as JSON. Responses are streamed.
"""
from __future__ import annotations

import http.client
import json
import threading
import time
import uuid
from urllib.parse import parse_qs, urlparse

from . import analytics
from .backends import ComfyBackend, VllmBackend
from . import reserve
from .budget import lru_victims, resolve_cost, usable_mb
from .config import Settings
from .estimate import estimate_from_engine
from .events import Counters, log
from .gpu import GpuProbe
from .httputil import Handler, Server

INFER_PREFIXES = ("/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/responses",
                  "/v1/audio", "/v1/messages", "/tokenize", "/detokenize")
IMAGE_PART_TYPES = {"image_url", "input_image", "image", "video_url", "input_video"}
C = "arbiter"


TRAINING_TTL_DEFAULT = 300
TRAINING_TTL_MIN = 30
TRAINING_TTL_MAX = 3600


class TrainingConflict(RuntimeError):
    """Another trainer holds (or is waiting for) the GPU."""


class LeaseLost(RuntimeError):
    """The lease is unknown: it ended, expired, or never existed."""


class EngineUnavailable(RuntimeError):
    """Engine is marked down; fail the request without waiting for the GPU."""

    def __init__(self, engine: str, health: dict, retry_after: int):
        self.engine = engine
        self.health = health["status"]
        self.retry_after = retry_after
        err = health.get("last_error")
        msg = f"{engine} is {health['status']}"
        if err:
            msg += f": {err}"
        super().__init__(msg)


def _blank_health() -> dict:
    return {"status": "unknown", "last_error": None, "consecutive_failures": 0,
            "checked_at": None, "seen_up": False}


def _health_view(h: dict) -> dict:
    return {"status": h["status"], "last_error": h["last_error"],
            "consecutive_failures": h["consecutive_failures"],
            "checked_at": None if not h["checked_at"] else round(h["checked_at"], 3)}


def strip_images(body: bytes | None) -> tuple[bytes | None, int]:
    """Replace image parts in a chat request with a text note (for text-only engines)."""
    if not body:
        return body, 0
    try:
        req = json.loads(body)
    except ValueError:
        return body, 0
    n = 0
    for msg in req.get("messages") or []:
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            new = []
            for part in content:
                if isinstance(part, dict) and part.get("type") in IMAGE_PART_TYPES:
                    n += 1
                    new.append({"type": "text", "text": "[image omitted: this model is text-only]"})
                else:
                    new.append(part)
            msg["content"] = new
    return (json.dumps(req).encode(), n) if n else (body, 0)


class Arbiter:
    def __init__(self, settings: Settings):
        self.s = settings
        # Backends and listen ports are fixed for the life of the process.
        # Disabled engines are omitted: no listen port, no wake/sleep.
        self.engines = {e["name"]: dict(e) for e in settings.get("engines") if e.get("enabled", True)}
        for e in self.engines.values():
            host, _, port = e["backend"].rpartition(":")
            e["host"], e["port"] = host, int(port)
        names = list(self.engines)
        self.ctl = {n: VllmBackend(e["host"], e["port"]) for n, e in self.engines.items()}
        self.comfy = ComfyBackend(settings)
        self.cond = threading.Condition()
        now = time.time()
        self.state = {
            "owner": None,                                  # None | "comfy" | engine name
            "comfy_active": 0,                              # prompts running or waiting
            "inflight": {e: 0 for e in names},
            "last_infer": {e: now for e in names},
            "sleep_level": {e: settings.get("sleep_level") for e in names},
            "loading_until": {e: 0.0 for e in names},
            "load_gen": {e: 0 for e in names},              # bumped by each loading claim
            "comfy_waiting": 0,                             # prompts blocked inside comfy_acquire
            "switching": None,                              # engine name | "comfy" | None
            "evicting": set(),                              # engines being slept
            "training": None,                               # trainer lease, see training_begin
        }
        self.sleeping: dict = {e: None for e in names}      # cached; occupancy HTTP updates it
        self.health = {e: _blank_health() for e in names}
        self.comfy_health = _blank_health()
        self.waking: set[str] = set()                       # skip failed probes during a wake
        self.stuck: dict[str, str] = {}                     # engine -> why it holds VRAM it can't free
        self.measured_mb: dict = {}                         # engine -> MiB observed after a wake
        self.probe = GpuProbe(settings)
        self.gpu: dict = {"free_mb": None, "used_mb": None, "total_mb": None,
                          "name": None, "source": "unknown", "index": settings.get("gpu_index")}
        self.comfy_queue: dict = {"running": None, "pending": None}
        self.stats = {e: Counters() for e in names}
        self.servers: list = []
        self.ram: dict = {"total_mb": None, "available_mb": None}  # host RAM, refreshed by ram_guard
        self.psi: dict | None = None                        # memory pressure (PSI), Linux only
        self.ram_low_since: float | None = None

    # ------------------------------------------------------------ settings
    def shared(self) -> bool:
        return bool(self.s.get("shared_vram"))

    def free_mb(self, engine: str) -> int:
        live = self.s.engine(engine)
        return int((live or self.engines[engine])["free_mb"])

    def live_engine(self, engine: str) -> dict:
        return self.s.engine(engine) or self.engines[engine]

    def text_only(self, engine: str) -> bool:
        return engine in {x.strip() for x in self.s.get("text_only_engines").split(",")}

    def is_enabled(self, engine: str) -> bool:
        live = self.s.engine(engine)
        return bool(live and live.get("enabled", True))

    def wants_boot(self, engine: str) -> bool:
        live = self.s.engine(engine)
        return bool(live and live.get("enabled", True) and live.get("boot"))

    def comfy_url(self) -> str:
        return self.s.get("comfy_url").rstrip("/")

    def cost_of(self, engine: str) -> tuple[int, str]:
        cfg = self.live_engine(engine)
        try:
            estimated = estimate_from_engine(cfg)
        except (ValueError, TypeError):  # e.g. an unknown quant name; fall back, don't 500
            estimated = None
        return resolve_cost(
            self.measured_mb.get(engine),
            cfg.get("vram_mb"),
            estimated,
            cfg.get("free_mb") or 0,
        )

    def cost_mb(self, engine: str) -> int:
        return self.cost_of(engine)[0]

    def usable(self) -> int | None:
        budget = int(self.s.get("vram_budget_mb") or 0) or self.gpu.get("total_mb")
        return usable_mb(budget, int(self.s.get("vram_safety_mb") or 0) + self.vram_reserve())

    def vram_reserve(self) -> int:
        return int(self.s.get("vram_reserve_mb") or 0)

    def ram_reserve(self) -> int:
        return int(self.s.get("ram_reserve_mb") or 0)

    def wake_target_mb(self, engine: str) -> int:
        """Free VRAM to wait for before waking: the engine's need plus the desktop reserve."""
        return self.free_mb(engine) + self.vram_reserve()

    # ------------------------------------------------------------ helpers
    def any_inflight(self, exclude: str | None = None) -> bool:
        return any(n for e, n in self.state["inflight"].items() if e != exclude)

    def loading_engines(self, exclude: str | None = None) -> list[str]:
        now = time.time()
        return [e for e, t in self.state["loading_until"].items() if e != exclude and now < t]

    def backend(self, engine, method, path, body=None, headers=None, timeout=600.0):
        cfg = self.engines[engine]
        conn = http.client.HTTPConnection(cfg["host"], cfg["port"], timeout=timeout)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            return conn, conn.getresponse()
        except Exception:
            conn.close()
            raise

    def is_sleeping(self, engine: str) -> bool | None:
        """Probe the backend (HTTP). Callers must not hold `self.cond`."""
        val = self.ctl[engine].is_sleeping()
        self.sleeping[engine] = val
        return val

    def retry_after(self) -> int:
        return max(1, int(self.s.get("health_interval_sec")))

    def unavailable(self, engine: str) -> dict | None:
        """Health snapshot if this engine must not receive traffic, else None."""
        h = self.health[engine]
        if h["status"] == "unhealthy":
            return h
        if (h["status"] == "unreachable" and h.get("seen_up")
                and time.time() >= self.state["loading_until"][engine]):
            return h
        return None

    def _raise_if_unavailable(self, engine: str) -> None:
        h = self.unavailable(engine)
        if h:
            raise EngineUnavailable(engine, h, self.retry_after())

    def _record_health(self, slot: dict, name: str, status: str, error: str | None) -> None:
        prev = slot["status"]
        slot["checked_at"] = time.time()
        if status == "healthy":
            slot["consecutive_failures"] = 0
            slot["last_error"] = None
            slot["seen_up"] = True
            slot["status"] = "healthy"
        else:
            slot["consecutive_failures"] += 1
            slot["last_error"] = (error or status)[:300]
            slot["status"] = status
        if prev != slot["status"]:
            extra = f": {slot['last_error']}" if slot["last_error"] else ""
            log(C, f"{name} health {prev} → {slot['status']}{extra}",
                "info" if status == "healthy" else "error")
            # Transitions only: a row per probe would be thousands a day per engine.
            analytics.record_health_check(
                "comfy" if name == "ComfyUI" else name, ok=status == "healthy",
                details={"from": prev, "to": slot["status"], "error": slot["last_error"]})

    def _mark_unhealthy(self, engine: str, error: str) -> None:
        self._record_health(self.health[engine], engine, "unhealthy", error)

    def probe_engine_health(self, engine: str) -> tuple[str, str | None]:
        """GET /health. Callers must not hold `self.cond`."""
        if engine in self.stuck and not self._retry_stuck(engine):
            return "unhealthy", self.stuck[engine]
        return self.ctl[engine].probe_health(self.s.get("health_timeout_sec"))

    def _retry_stuck(self, engine: str) -> bool:
        """Try to sleep a stuck engine again; True once it worked (e.g. after a restart)."""
        try:
            self.ctl[engine].sleep(self.state["sleep_level"][engine])
        except Exception:
            return False
        self.stuck.pop(engine, None)
        self.sleeping[engine] = True
        log(C, f"{engine} is asleep again; its VRAM is free")
        return True

    def probe_comfy_health(self) -> tuple[str, str | None]:
        """GET ComfyUI /system_stats. Callers must not hold `self.cond`."""
        return self.comfy.probe_health(self.s.get("health_timeout_sec"))

    def _release_owner(self, engine: str) -> None:
        if self.state["owner"] == engine:
            self.state["owner"] = next(
                (e for e in self.engines if e != engine and self.sleeping[e] is False), None)

    def _admit(self, engine: str) -> None:
        self.state["owner"] = engine
        self.state["inflight"][engine] += 1
        self.state["last_infer"][engine] = time.time()

    def _begin_switch(self, who, victims) -> None:
        self.state["switching"] = who
        self.state["evicting"] = set(victims)
        self.cond.notify_all()

    def _end_switch(self, who) -> None:
        if self.state["switching"] == who:
            self.state["switching"] = None
        self.state["evicting"] = set()
        self.cond.notify_all()

    def _victims_locked(self, engine: str) -> list[str]:
        """Who must sleep so `engine` can wake. Uses cached `sleeping`, no HTTP."""
        awake = [e for e in self.engines if e != engine and self.sleeping[e] is False]
        if not self.shared():
            return awake
        room = self.usable()
        if room is None:
            return awake
        resident = {e: self.state["last_infer"][e] for e in awake}
        costs = {e: self.cost_mb(e) for e in awake}
        return lru_victims(resident, costs, engine, self.cost_mb(engine), room)

    # ------------------------------------------------------------ engine power (no cond held)
    def wake(self, engine: str) -> None:
        if engine in self.stuck and not self._retry_stuck(engine):
            raise RuntimeError(self.stuck[engine])
        if self.sleeping[engine]:
            level = self.state["sleep_level"][engine]
            log(C, f"waking {engine} (from level {level})")
            t, vram_b, ram_b = time.time(), self.vram_used_mb(), analytics.ram_used_mb()
            try:
                self.ctl[engine].wake(level)
            except Exception as e:
                self._undo_partial_wake(engine, level, e)
                raise
            took = time.time() - t
            self.stats[engine].inc("wakes")
            self.stats[engine].set("last_wake_sec", round(took, 1))
            log(C, f"{engine} awake in {took:.1f}s")
            self._emit("wake", engine, t0=t, vram_before=vram_b, ram_before=ram_b,
                       details={"level": level})
        self.sleeping[engine] = False
        status, err = self.probe_engine_health(engine)
        if status != "healthy":
            raise RuntimeError(f"{engine} not healthy after wake: {err or status}")
        with self.cond:
            self._record_health(self.health[engine], engine, "healthy", None)

    def _undo_partial_wake(self, engine: str, level: int, err: Exception) -> None:
        """Put an engine whose wake failed part-way back to sleep.

        A level-2 wake maps the weights first, then reloads them, then maps the KV
        cache. If a later step fails (e.g. reload_weights OOMs), vLLM still reports
        is_sleeping=true but holds the full weight allocation, and nothing would ever
        free it: sleep() skips engines already marked asleep. vLLM's /sleep only
        releases allocations that are still mapped, so calling it here is safe.
        """
        log(C, f"wake {engine} failed part-way ({err}); putting it back to sleep", "warn")
        t, vram_b, ram_b = time.time(), self.vram_used_mb(), analytics.ram_used_mb()
        try:
            self.ctl[engine].sleep(level)
        except Exception as e:
            # vLLM's in-place reload_weights leaves layers on the meta device when it
            # fails, after which /sleep fails too: only restarting the engine frees it.
            self.stuck[engine] = (f"{engine} is holding VRAM after a failed wake and cannot be "
                                  f"put back to sleep ({e}); restart the engine to free it")
            log(C, self.stuck[engine], "error")
            self._emit("error", engine, t0=t, vram_before=vram_b, ram_before=ram_b,
                       details={"op": "undo_wake", "level": level, "error": str(e)})
            return
        self._emit("sleep", engine, t0=t, vram_before=vram_b, ram_before=ram_b,
                   details={"level": level, "reason": "failed wake"})

    def sleep(self, engine: str, reason: str) -> None:
        if self.sleeping[engine] is False:
            level = self.sleep_level_for(engine)
            log(C, f"sleeping {engine} level={level} ({reason})")
            t, vram_b, ram_b = time.time(), self.vram_used_mb(), analytics.ram_used_mb()
            try:
                self.ctl[engine].sleep(level)
            except Exception as e:
                self._emit("error", engine, t0=t, vram_before=vram_b, ram_before=ram_b,
                           details={"op": "sleep", "reason": reason, "error": str(e)})
                raise
            self.state["sleep_level"][engine] = level
            self.stats[engine].inc("sleeps")
            log(C, f"{engine} asleep in {time.time() - t:.1f}s")
            self._emit("sleep", engine, t0=t, vram_before=vram_b, ram_before=ram_b,
                       details={"level": level, "reason": reason})
        self.sleeping[engine] = True

    def sleep_level_for(self, engine: str) -> int:
        """The configured level, or 2 when a level-1 RAM backup would eat the RAM reserve."""
        level = self.s.get("sleep_level")
        if level != 1:
            return level
        mem = reserve.meminfo()
        avail = mem and mem["available_mb"]
        backup = self.cost_mb(engine)
        if reserve.level1_fits(avail, backup, self.ram_reserve()):
            return 1
        log(C, f"{engine}: sleeping at level 2 instead of 1; backing ~{backup} MiB up to RAM "
               f"would leave {avail - backup} MiB, below the {self.ram_reserve()} MiB RAM reserve",
            "warn")
        return 2

    def _sleep_list(self, engines: list[str], reason: str) -> None:
        for e in engines:
            try:
                self.sleep(e, reason)
            except Exception as ex:
                log(C, f"sleep {e} failed: {ex}", "error")

    def _apply_wake(self, engine: str, victims: list[str], reason: str, unload_comfy: bool) -> None:
        st = self.state
        while self.comfy_running():
            if st["comfy_waiting"]:
                # ComfyUI's running prompt is blocked in comfy_acquire on this switch,
                # and its worker can't /free models until that prompt runs. Waiting here
                # deadlocks both; waking anyway OOMs on ComfyUI's resident models. So
                # yield: hand the reservation back, let the prompt run and release,
                # then take the reservation again and re-check.
                with self.cond:
                    saved = (st["switching"], set(st["evicting"]))
                    st["switching"], st["evicting"] = None, set()
                    self.cond.notify_all()
                    log(C, f"{engine} wake yields to a waiting ComfyUI prompt")
                    while st["comfy_active"] or st["switching"] or st["training"]:
                        self.cond.wait(timeout=2)
                    st["switching"], st["evicting"] = saved
                    self.cond.notify_all()
                continue
            time.sleep(0.5)
        self._sleep_list(victims, reason)
        target = self.wake_target_mb(engine)
        if unload_comfy:
            self.comfy_unload(target)
        attempts = self.s.get("wake_attempts")
        delay = self.s.get("wake_backoff_sec")
        for attempt in range(1, attempts + 1):
            try:
                before = self.gpu_free_mb()
                if before is None and self.sleeping[engine]:
                    log(C, f"waking {engine} with VRAM unknown", "warn")
                self.wake(engine)
                self._note_measured(engine, before)
                self._check_vram_reserve(engine)
                return
            except Exception as e:
                log(C, f"wake {engine} failed (attempt {attempt}/{attempts}): {e}", "error")
                if attempt == attempts:
                    analytics.record_wake_failure(
                        engine, error=str(e), details={"attempt": attempt, "attempts": attempts})
                    raise RuntimeError(f"{engine} could not wake: {e}") from e
                analytics.record_wake_retry(
                    engine, attempt=attempt, error=str(e),
                    details={"attempts": attempts, "backoff_sec": delay})
                self.comfy_unload(target)
                time.sleep(delay)
                delay *= 2

    def _check_vram_reserve(self, engine: str) -> None:
        """Warn when a woken engine leaves less VRAM free than the desktop reserve."""
        want = self.vram_reserve()
        free = self.gpu.get("free_mb")
        if want and free is not None and free < want:
            log(C, f"{engine} left {round(free)} MiB VRAM free, below the {want} MiB reserve; "
                   f"lower its --gpu-memory-utilization or KV cache size", "warn")

    def _note_measured(self, engine: str, before: float | None) -> None:
        after = self.gpu_free_mb()
        if before is None or after is None:
            return
        used = int(before - after)
        if used > 0:
            self.measured_mb[engine] = used

    # ------------------------------------------------------------ ComfyUI
    def gpu_free_mb(self) -> float | None:
        self.gpu = self.probe.read().as_dict()
        free = self.gpu.get("free_mb")
        return None if free is None else float(free)

    def vram_used_mb(self) -> int | None:
        """Cached used VRAM (MiB). None when the poller has not filled gpu yet."""
        if self.gpu.get("used_mb") is not None:  # NVML / nvidia-smi report it directly
            return int(self.gpu["used_mb"])
        total, free = self.gpu.get("total_mb"), self.gpu.get("free_mb")
        if total is None or free is None:
            return None
        try:
            return max(0, int(total) - int(free))
        except (TypeError, ValueError):
            return None

    def _emit(self, kind: str, engine: str | None = None, *, t0: float | None = None,
              vram_before: int | None = None, ram_before: int | None = None,
              details: dict | None = None) -> None:
        """Queue a telemetry event. Safe under self.cond: no sqlite I/O."""
        duration_ms = None if t0 is None else int(round((time.time() - t0) * 1000))
        analytics.emit(
            kind, engine=engine, duration_ms=duration_ms, details=details,
            vram_before_mb=vram_before, vram_after_mb=self.vram_used_mb(),
            ram_before_mb=ram_before, ram_after_mb=analytics.ram_used_mb(),
        )

    def comfy_running(self) -> bool | None:
        running, info = self.comfy.queue()
        self.comfy_queue = info
        return running

    def comfy_unload(self, target_mb: float, require_idle: bool = False) -> None:
        """Ask ComfyUI to drop its models and wait for target_mb free; no-op if it is down."""
        if require_idle:
            while self.comfy_running():  # prompts the hook didn't register
                time.sleep(5)
        t, vram_b, ram_b = time.time(), self.vram_used_mb(), analytics.ram_used_mb()
        result = self.comfy.unload(target_mb, running=self.comfy_running, free_mb=self.gpu_free_mb)
        self._emit("unload", "comfy", t0=t, vram_before=vram_b, ram_before=ram_b,
                   details={"target_mb": target_mb, **result})

    # ------------------------------------------------------------ ownership
    def engine_enter(self, engine: str) -> None:
        if engine not in self.engines:
            raise RuntimeError(f"unknown engine {engine}")
        if not self.is_enabled(engine):
            raise RuntimeError(f"{engine} is disabled")
        st = self.state
        self._raise_if_unavailable(engine)
        with self.cond:
            while True:
                self._raise_if_unavailable(engine)
                if (st["training"] or st["comfy_active"] or self.loading_engines()
                        or engine in st["evicting"]):
                    self.cond.wait(timeout=5)
                    continue
                resident = self.sleeping[engine] is False
                if self.shared():
                    if resident:
                        self._admit(engine)
                        return
                    if st["switching"]:
                        self.cond.wait(timeout=5)
                        continue
                else:
                    if self.any_inflight(engine) or st["switching"]:
                        self.cond.wait(timeout=5)
                        continue
                    if st["owner"] == engine:
                        self._admit(engine)
                        return
                break

            # No ComfyUI claim, load or switch is pending here. Reserve the switch before
            # draining the victims: cond.wait drops the lock, and without the reservation
            # another switch, ComfyUI prompt or load could start in between. New requests
            # to a victim see it in `evicting` and queue instead of starving this wake.
            victims = self._victims_locked(engine)
            prev = st["owner"]
            unload_comfy = prev not in self.engines
            reason = f"LRU for {engine}" if self.shared() else f"switching to {engine}"
            self._begin_switch(engine, victims)
            self.waking.add(engine)
            while any(st["inflight"][v] for v in victims):
                self.cond.wait(timeout=2)

        woke, error = False, None
        try:
            self._apply_wake(engine, victims, reason, unload_comfy)
            woke = True
        except Exception as e:
            error = e
            raise
        finally:
            with self.cond:
                self.waking.discard(engine)
                self._end_switch(engine)
                if woke:
                    self._admit(engine)
                    if prev and prev != engine:
                        self._emit("swap", engine, details={"from": prev, "to": engine})
                else:
                    if error is not None:
                        self._mark_unhealthy(engine, str(error))
                    # The failed engine never owns the GPU, even if vLLM woke but /health failed.
                    st["owner"] = next((e for e in self.engines
                                        if e != engine and self.sleeping[e] is False), None)

    def engine_exit(self, engine: str) -> None:
        with self.cond:
            self.state["inflight"][engine] -= 1
            self.state["last_infer"][engine] = time.time()
            self.cond.notify_all()

    def comfy_acquire(self) -> None:
        st = self.state
        with self.cond:
            # Wait out a trainer before counting this prompt: a pending trainer drains
            # comfy_active, so counting first would make each wait for the other.
            while st["training"]:
                self.cond.wait(timeout=5)
            st["comfy_active"] += 1
            st["comfy_waiting"] += 1
            try:
                while self.any_inflight() or self.loading_engines() or st["switching"]:
                    self.cond.wait(timeout=5)
            finally:
                st["comfy_waiting"] -= 1
            if st["owner"] == "comfy":
                return
            victims = [e for e in self.engines if self.sleeping[e] is False]
            prev = st["owner"]
            self._begin_switch("comfy", victims)
        try:
            self._sleep_list(victims, "ComfyUI prompt")
            with self.cond:
                st["owner"] = "comfy"
                log(C, "ComfyUI owns the GPU")
                if prev:
                    self._emit("swap", "comfy", details={"from": prev, "to": "comfy"})
        finally:
            with self.cond:
                self._end_switch("comfy")

    def comfy_release(self) -> None:
        with self.cond:
            self.state["comfy_active"] = max(0, self.state["comfy_active"] - 1)
            self.cond.notify_all()

    def engine_loading(self, engine: str) -> None:
        """Called by an engine container's entrypoint before `vllm serve`."""
        st = self.state
        with self.cond:
            # If this engine still holds the claim (vLLM crashed and restarted), waiting
            # for the parked ComfyUI prompts/engines would deadlock, so just renew it.
            renew = time.time() < st["loading_until"][engine]
            if not renew:
                while not (not self.loading_engines(engine) and st["comfy_active"] == 0
                           and not self.any_inflight(engine) and not st["switching"]
                           and not st["training"]):
                    self.cond.wait(timeout=5)
            st["loading_until"][engine] = time.time() + self.s.get("loading_max_sec")
            # Tell startup_watcher this engine is (re)starting, so it ends the claim as
            # soon as the new backend is healthy instead of waiting out loading_max_sec.
            st["load_gen"][engine] += 1
            st["owner"] = None
            log(C, f"{engine} is loading")
            victims = [e for e in self.engines if e != engine and self.sleeping[e] is False]
            self._begin_switch(engine, victims)
        try:
            self._sleep_list(victims, f"{engine} loading")
        finally:
            with self.cond:
                self._end_switch(engine)
        self._emit("load", engine, details={"renew": renew, "free_mb": self.free_mb(engine)})
        self.comfy_unload(self.wake_target_mb(engine), require_idle=not renew)

    # ------------------------------------------------------------ training lease
    def _lease_locked(self, lease: str | None) -> dict:
        t = self.state["training"]
        if not t or (lease is not None and t["lease"] != lease):
            raise LeaseLost(f"training lease {lease} is not active")
        return t

    def training_begin(self, reason: str = "", ttl: float | None = None) -> dict:
        """Give the whole GPU to an out-of-band trainer and return its lease.

        Blocks until in-flight requests, ComfyUI prompts, engine loads and switches
        finish, then sleeps every awake engine and unloads ComfyUI. New requests queue
        from the moment this is called, so a busy chat engine cannot starve the trainer.
        The lease expires `ttl` seconds after the last begin/renew.
        """
        ttl = float(ttl or TRAINING_TTL_DEFAULT)
        ttl = min(max(ttl, TRAINING_TTL_MIN), TRAINING_TTL_MAX)
        st = self.state
        lease = uuid.uuid4().hex[:16]
        with self.cond:
            if st["training"]:
                t = st["training"]
                raise TrainingConflict(
                    f"GPU is already reserved for training ({t['reason'] or 'no reason given'})")
            st["training"] = {"lease": lease, "reason": reason, "ttl": ttl, "since": time.time(),
                              "ready": False, "expires": None}
            self.cond.notify_all()
            log(C, f"training requested ({reason or 'no reason given'}); draining the GPU")
            try:
                while (self.any_inflight() or self.loading_engines() or st["switching"]
                       or st["comfy_active"]):
                    self.cond.wait(timeout=2)
                    self._lease_locked(lease)  # ended from the dashboard while we waited
            except LeaseLost:
                raise
            except BaseException:
                if st["training"] and st["training"]["lease"] == lease:
                    st["training"] = None
                    self.cond.notify_all()
                raise
            victims = [e for e in self.engines if self.sleeping[e] is False]
            prev = st["owner"]
            st["owner"] = "training"
            self._begin_switch("training", victims)
        t0 = time.time()
        try:
            self._sleep_list(victims, "training")
            self.comfy_unload(0, require_idle=True)
        finally:
            with self.cond:
                self._end_switch("training")
                t = st["training"]
                if t and t["lease"] == lease:
                    t["ready"] = True
                    t["expires"] = time.time() + ttl
        free = self.gpu_free_mb()
        with self.cond:
            t = self._lease_locked(lease)
            still_awake = [e for e in self.engines if self.sleeping[e] is False]
        if still_awake:
            log(C, f"training: could not sleep {', '.join(still_awake)}", "error")
        log(C, f"GPU reserved for training ({reason or 'no reason given'}); "
               f"{'?' if free is None else round(free)} MiB free")
        self._emit("swap", None, t0=t0, details={"from": prev, "to": "training", "reason": reason,
                                                 "slept": victims, "free_mb": free})
        return {"lease": lease, "ttl": ttl, "reason": reason, "slept": victims,
                "still_awake": still_awake, "free_mb": None if free is None else round(free),
                "total_mb": self.gpu.get("total_mb")}

    def training_renew(self, lease: str) -> dict:
        with self.cond:
            t = self._lease_locked(lease)
            if t["ready"]:
                t["expires"] = time.time() + t["ttl"]
            return {"lease": lease, "ttl": t["ttl"], "expires_in": t["ttl"]}

    def training_end(self, lease: str | None, why: str = "trainer finished") -> dict:
        """Release the GPU. `lease=None` force-closes whatever lease is open."""
        with self.cond:
            t = self._lease_locked(lease)
            st = self.state
            st["training"] = None
            if st["owner"] == "training":
                st["owner"] = None
            self.cond.notify_all()
        took = round(time.time() - t["since"])
        log(C, f"training lease released after {took}s ({why})", "warn" if lease is None else "info")
        self._emit("swap", None, details={"from": "training", "to": None, "why": why,
                                          "held_sec": took})
        # Engines marked boot come back without waiting for the next request.
        for e in self.engines:
            if self.wants_boot(e) and self.unavailable(e) is None:
                threading.Thread(target=self._safe, args=(lambda e=e: self._warm(e), f"warm {e}"),
                                 daemon=True).start()
        return {"released": True, "held_sec": took}

    def _warm(self, engine: str) -> None:
        self.engine_enter(engine)
        self.engine_exit(engine)

    def _expire_training(self) -> None:
        with self.cond:
            t = self.state["training"]
            if not (t and t["ready"] and t["expires"] and time.time() > t["expires"]):
                return
            lease = t["lease"]
        try:
            self.training_end(lease, why=f"lease not renewed for {round(t['ttl'])}s")
        except LeaseLost:
            pass

    def _training_view(self) -> dict | None:
        t = self.state["training"]
        if not t:
            return None
        now = time.time()
        return {"reason": t["reason"], "ready": t["ready"], "ttl": t["ttl"],
                "held_sec": round(now - t["since"]),
                "expires_in": None if not t["expires"] else max(0, round(t["expires"] - now))}

    # ------------------------------------------------------------ dashboard actions
    def action(self, name: str, target: str | None) -> str:
        if name in ("sleep", "warm") and target not in self.engines:
            raise ValueError(f"unknown engine {target}")
        if name == "warm" and not self.is_enabled(target):
            raise ValueError(f"{target} is disabled")
        if name == "sleep":
            def run():
                with self.cond:
                    while self.state["switching"]:  # never overwrite another transition
                        self.cond.wait(timeout=2)
                    if self.state["inflight"][target]:
                        log(C, f"not sleeping {target}: requests in flight", "warn")
                        return
                    if self.sleeping[target] is not False:
                        return
                    self._begin_switch(target, [target])
                try:
                    self.sleep(target, "dashboard")
                finally:
                    with self.cond:
                        self._release_owner(target)
                        self._end_switch(target)
        elif name == "warm":
            def run():
                self._warm(target)
        elif name == "comfy_unload":
            def run():
                with self.cond:
                    if self.state["comfy_active"]:
                        log(C, "not unloading ComfyUI: a prompt is running", "warn")
                        return
                self.comfy_unload(0)
                with self.cond:
                    if self.state["owner"] == "comfy":
                        self.state["owner"] = None
                    self.cond.notify_all()
        elif name == "training_end":
            def run():
                self.training_end(None, why="released from the dashboard")
        elif name == "comfy_release":
            def run():
                with self.cond:
                    log(C, "ComfyUI claim released from the dashboard", "warn")
                    self.state["comfy_active"] = 0
                    self.cond.notify_all()
        else:
            raise ValueError(f"unknown action {name}")
        threading.Thread(target=self._safe, args=(run, name), daemon=True).start()
        return "started"

    @staticmethod
    def _safe(fn, name):
        try:
            fn()
        except Exception as e:
            log(C, f"{name} failed: {e}", "error")
            analytics.emit("error", details={"op": name, "error": str(e)})

    def status(self) -> dict:
        st, now = self.state, time.time()
        engines = {}
        resident = []
        for live in self.s.get("engines"):
            e = live["name"]
            enabled, boot = bool(live.get("enabled", True)), bool(live.get("boot"))
            if e not in self.engines:
                engines[e] = {
                    "listen": live["listen"], "backend": live["backend"],
                    "free_mb": int(live.get("free_mb") or 0), "text_only": self.text_only(e),
                    "state": "disabled" if not enabled else "down",
                    "enabled": enabled, "boot": boot, "inflight": 0, "idle_sec": 0,
                }
                continue
            cfg = self.engines[e]
            loading = now < st["loading_until"][e]
            s = self.sleeping[e]
            cost, src = self.cost_of(e)
            if s is False:
                resident.append(e)
            engines[e] = {
                "listen": cfg["listen"], "backend": cfg["backend"], "free_mb": self.free_mb(e),
                "text_only": self.text_only(e), "enabled": enabled, "boot": boot,
                "state": ("stuck" if e in self.stuck else "loading" if loading
                          else {True: "asleep", False: "awake", None: "down"}[s]),
                "inflight": st["inflight"][e],
                "idle_sec": round(now - st["last_infer"][e]),
                "vram_mb": cost, "vram_source": src,
                "health": _health_view(self.health[e]),
                **self.stats[e].snapshot(),
            }
        room = self.usable()
        return {"owner": st["owner"], "comfy_active": st["comfy_active"], "comfy_queue": self.comfy_queue,
                "comfy_health": _health_view(self.comfy_health),
                "gpu": self.gpu, "engines": engines, "idle_sleep_sec": self.s.get("idle_sleep_sec"),
                "placement": "shared" if self.shared() else "exclusive",
                "resident": resident,
                "switching": st["switching"],
                "training": self._training_view(),
                "budget": {
                    "total_mb": int(self.s.get("vram_budget_mb") or 0) or self.gpu.get("total_mb"),
                    "safety_mb": self.s.get("vram_safety_mb"),
                    "usable_mb": room,
                    "resident_mb": sum(self.cost_mb(e) for e in resident),
                },
                "reserve": {
                    "vram_mb": self.vram_reserve(),
                    "ram_mb": self.ram_reserve(),
                    "ram_total_mb": self.ram.get("total_mb"),
                    "ram_available_mb": self.ram.get("available_mb"),
                    "ram_low": reserve.ram_low(self.ram.get("available_mb"), self.ram_reserve()),
                    "memory_pressure": self.psi,
                }}

    # ------------------------------------------------------------ background threads
    def idle_watcher(self) -> None:
        stale_since = None
        while True:
            time.sleep(10)
            self._expire_training()
            with self.cond:
                comfy_active = self.state["comfy_active"]
                busy = self.any_inflight()
            if comfy_active and not busy:
                if self.comfy_running() is not True:
                    stale_since = stale_since or time.time()
                    if time.time() - stale_since > 60:
                        with self.cond:
                            log(C, "ComfyUI claim looks stale; releasing", "warn")
                            self.state["comfy_active"] = 0
                            self.cond.notify_all()
                        stale_since = None
                else:
                    stale_since = None
            else:
                stale_since = None
            to_sleep = []
            with self.cond:
                st = self.state
                if st["switching"]:
                    continue
                idle_limit = self.s.get("idle_sleep_sec")
                now = time.time()
                if self.shared():
                    candidates = list(self.engines)
                else:
                    owner = st["owner"]
                    candidates = [owner] if owner in self.engines else []
                for e in candidates:
                    if (self.sleeping[e] is False and st["inflight"][e] == 0
                            and now - st["last_infer"][e] >= idle_limit):
                        to_sleep.append(e)
                if to_sleep:
                    self._begin_switch(to_sleep[0], to_sleep)
            if not to_sleep:
                continue
            try:
                self._sleep_list(to_sleep, "idle")
            finally:
                with self.cond:
                    for e in to_sleep:
                        self._release_owner(e)
                    self._end_switch(to_sleep[0])

    def on_backend_ready(self, engine: str) -> None:
        """Park a newly-up engine, or wake it if it is marked to load on boot."""
        with self.cond:
            self.state["loading_until"][engine] = 0.0
            busy = self.state["owner"] == engine or self.state["inflight"][engine]
            # A trainer owns the card: park the engine instead of waking it.
            boot = self.wants_boot(engine) and not self.state["training"]
            self.cond.notify_all()
        if busy:
            return
        if boot:
            try:
                self.engine_enter(engine)
                self.engine_exit(engine)
                log(C, f"{engine} loaded on boot")
            except Exception as e:
                log(C, f"boot load {engine} failed: {e}", "error")
            return
        should_sleep = False
        with self.cond:
            if (self.state["owner"] != engine and self.state["inflight"][engine] == 0
                    and not self.state["switching"] and self.sleeping[engine] is False):
                should_sleep = True
                self._begin_switch(engine, [engine])
        if should_sleep:
            try:
                self.sleep(engine, "startup")
            except Exception as e:
                log(C, f"startup sleep {engine} failed: {e}", "error")
            finally:
                with self.cond:
                    self._end_switch(engine)

    def _backend_up(self, engine: str) -> bool:
        """Backend answers /is_sleeping and reports healthy. Callers must not hold `self.cond`."""
        if self.is_sleeping(engine) is None:
            return False
        return self.probe_engine_health(engine)[0] == "healthy"

    def startup_watcher(self, engine: str) -> None:
        """Once an engine is up, park it (or boot-load it); repeat after restarts.

        A loading claim (`engine_loading`) means the engine is restarting, so the watcher
        goes straight back to waiting for it and ends the claim on the first healthy
        probe. A fast restart (vLLM back within the miss window) would otherwise go
        unnoticed and hold the claim for the full `loading_max_sec`.
        """
        while True:
            while not self._backend_up(engine):
                time.sleep(5)
            with self.cond:
                gen = self.state["load_gen"][engine]
                claimed = time.time() < self.state["loading_until"][engine]
            log(C, f"{engine} backend ready" + (" (loading claim ended early)" if claimed else ""))
            self.on_backend_ready(engine)
            # /is_sleeping can time out during a level-2 wake, so require several misses.
            misses, tick, restarted = 0, 0, False
            while misses < 4:
                time.sleep(5)
                with self.cond:
                    restarted = self.state["load_gen"][engine] != gen
                if restarted:
                    break
                tick += 1
                if tick % 3 == 0:
                    misses = misses + 1 if self.is_sleeping(engine) is None else 0
            if restarted:
                log(C, f"{engine} is restarting (loading claim); waiting for it to be healthy")
            else:
                log(C, f"{engine} backend went away; waiting for it to come back", "warn")
            with self.cond:
                if self.state["owner"] == engine:
                    self.state["owner"] = None
                self.cond.notify_all()

    def poller(self) -> None:
        """Keep GPU/ComfyUI numbers fresh for the dashboard."""
        while True:
            self.gpu_free_mb()
            self.comfy_running()
            time.sleep(3)

    def ram_guard(self, interval: float = 5.0, grace: float = 10.0, cooldown: float = 120.0) -> None:
        """Keep host RAM above the reserve: unload an idle ComfyUI, warn about level-1 backups."""
        last_action = 0.0
        while True:
            try:
                last_action = self.check_ram(grace, cooldown, last_action)
            except Exception as e:
                log(C, f"RAM guard failed: {e}", "error")
            time.sleep(interval)

    def check_ram(self, grace: float, cooldown: float, last_action: float) -> float:
        """One RAM guard pass. Returns the time of the last relief action."""
        self.ram = reserve.meminfo() or {"total_mb": None, "available_mb": None}
        self.psi = reserve.memory_pressure()
        want, avail = self.ram_reserve(), self.ram.get("available_mb")
        now = time.time()
        if not reserve.ram_low(avail, want):
            self.ram_low_since = None
            return last_action
        self.ram_low_since = self.ram_low_since or now
        if now - self.ram_low_since < grace or now - last_action < cooldown:
            return last_action
        full = (self.psi or {}).get("full_avg10")
        stall = f", memory stall {full:.0f}%" if full is not None else ""
        log(C, f"RAM low: {avail} MiB available, reserve {want} MiB{stall}", "warn")
        with self.cond:
            comfy_busy = self.state["comfy_active"] or self.state["owner"] == "comfy"
            level1 = [e for e in self.engines
                      if self.sleeping[e] and self.state["sleep_level"][e] == 1]
        if level1:
            log(C, f"{', '.join(level1)} asleep at level 1 hold weights in RAM; "
                   f"set Sleep level to 2 to free it", "warn")
        if not comfy_busy and self.comfy_running() is False:
            t, ram_b = time.time(), analytics.ram_used_mb()
            result = self.comfy.unload(0)
            self._emit("unload", "comfy", t0=t, vram_before=self.vram_used_mb(), ram_before=ram_b,
                       details={"reason": "ram_reserve", "available_mb": avail, **result})
        return now

    def health_monitor(self) -> None:
        """Probe engines and ComfyUI. HTTP runs outside `self.cond`."""
        while True:
            results = {e: self.probe_engine_health(e) for e in self.engines}
            comfy = self.probe_comfy_health()
            with self.cond:
                for e, (status, err) in results.items():
                    if status != "healthy" and e in self.waking:
                        continue
                    self._record_health(self.health[e], e, status, err)
                    if (self.unavailable(e) and self.state["owner"] == e
                            and self.state["inflight"][e] == 0):
                        self._release_owner(e)
                self._record_health(self.comfy_health, "ComfyUI", *comfy)
                self.cond.notify_all()
            time.sleep(self.s.get("health_interval_sec"))

    # ------------------------------------------------------------ HTTP
    def make_handler(self, engine: str):
        arb = self

        class EngineHandler(Handler):
            def _gpu_api(self, body: bytes) -> bool:
                u = urlparse(self.path)
                p = u.path
                if p == "/gpu/status":
                    self.send_json(200, arb.status())
                elif p == "/gpu/acquire" and self.command == "POST":
                    arb.comfy_acquire()
                    self.send_json(200, {"owner": "comfy"})
                elif p == "/gpu/release" and self.command == "POST":
                    arb.comfy_release()
                    self.send_json(200, {"released": True})
                elif p in ("/gpu/loading", "/gpu/qwen-loading") and self.command == "POST":
                    default = "qwen" if p == "/gpu/qwen-loading" else engine
                    name = (parse_qs(u.query).get("engine") or [default])[0]
                    if name not in arb.engines:
                        self.send_json(404, {"error": f"unknown engine {name}"})
                    else:
                        arb.engine_loading(name)
                        self.send_json(200, {"loading": name, "max_sec": arb.s.get("loading_max_sec")})
                elif p.startswith("/gpu/training/") and self.command == "POST":
                    self._training_api(p.rsplit("/", 1)[1], parse_qs(u.query))
                else:
                    return False
                return True

            def _training_api(self, op: str, qs: dict) -> None:
                def q(name):
                    return (qs.get(name) or [""])[0]
                try:
                    if op == "begin":
                        try:
                            ttl = float(q("ttl") or TRAINING_TTL_DEFAULT)
                        except ValueError:
                            self.send_json(400, {"error": "ttl must be a number"})
                            return
                        self.send_json(200, arb.training_begin(q("reason")[:200], ttl))
                    elif op == "renew":
                        self.send_json(200, arb.training_renew(q("lease")))
                    elif op == "end":
                        self.send_json(200, arb.training_end(q("lease")))
                    else:
                        self.send_json(404, {"error": f"unknown training op {op}"})
                except TrainingConflict as e:
                    self.send_json(409, {"error": str(e), "training": arb._training_view()})
                except LeaseLost as e:
                    self.send_json(410, {"error": str(e)})

            def proxy(self) -> None:
                body = self.body() or None
                if self.path.startswith("/gpu/") and self._gpu_api(body or b""):
                    return
                path = urlparse(self.path).path
                infer = path.startswith(INFER_PREFIXES)
                if arb.text_only(engine) and path.startswith("/v1/chat/completions"):
                    body, n = strip_images(body)
                    if n:
                        log(C, f"stripped {n} image part(s) from a request to text-only {engine}")
                down = arb.unavailable(engine)
                if down and not infer:
                    err = EngineUnavailable(engine, down, arb.retry_after())
                    arb.stats[engine].inc("errors")
                    self.send_json(503, {"error": str(err), "engine": engine, "health": err.health},
                                   extra={"Retry-After": str(err.retry_after)})
                    return
                if infer:
                    try:
                        arb.engine_enter(engine)
                    except EngineUnavailable as e:
                        arb.stats[engine].inc("errors")
                        self.send_json(503, {"error": str(e), "engine": e.engine, "health": e.health},
                                       extra={"Retry-After": str(e.retry_after)})
                        return
                    except Exception as e:
                        arb.stats[engine].inc("errors")
                        self.send_json(503, {"error": str(e)},
                                       extra={"Retry-After": str(arb.retry_after())})
                        return
                    arb.stats[engine].inc("requests")
                try:
                    try:
                        conn, resp = arb.backend(engine, self.command, self.path, body=body,
                                                 headers=self.forward_headers(), timeout=900)
                    except Exception as e:
                        if infer:
                            arb.stats[engine].inc("errors")
                        self.send_json(502, {"error": f"{engine} backend unavailable: {e}"})
                        return
                    try:
                        if infer and resp.status >= 400:
                            arb.stats[engine].inc("errors")
                        self.relay(resp)
                    finally:
                        conn.close()
                finally:
                    if infer:
                        arb.engine_exit(engine)

            do_GET = do_POST = do_PUT = do_DELETE = do_OPTIONS = proxy  # noqa: N815

        return EngineHandler

    def start(self) -> None:
        host = self.s.get("listen_host")
        mode = "shared" if self.shared() else "exclusive"
        if not self.engines:
            log(C, "no enabled engines; GPU API listen ports are not bound", "warn")
        for e, cfg in self.engines.items():
            boot = "boot" if cfg.get("boot") else "parked"
            log(C, f"{e}: {host}:{cfg['listen']} -> {cfg['backend']} "
                   f"(wake needs {cfg['free_mb']} MiB free, {mode}, {boot})")
        for target in (self.idle_watcher, self.poller, self.health_monitor, self.ram_guard):
            threading.Thread(target=target, daemon=True).start()
        for e, cfg in self.engines.items():
            threading.Thread(target=self.startup_watcher, args=(e,), daemon=True).start()
            srv = Server((host, cfg["listen"]), self.make_handler(e))
            self.servers.append(srv)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
