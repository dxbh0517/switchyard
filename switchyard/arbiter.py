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
            When ENGINE_RESTART_CMD / COMFY_RESTART_CMD are set, a stuck or repeatedly
            unreachable backend is restarted via that shell command (with backoff).
            A sleep that fails during a switch aborts the switch instead of waking
            another occupant into an OOM. A cold start that dies because the card
            is not free yet is retried after VRAM settles; it is not a corrupted
            wake, and restarting the container does not fix a KV-cache shortfall.

GET /gpu/status on any engine port returns the state as JSON. Responses are streamed.

The HTTP side (the engine listen-port handler, /gpu/* APIs, health probes) lives in
`arbiter_http.py`; the GPU policy (who owns the card, wake/sleep, training leases)
stays here.
"""
from __future__ import annotations

import http.client
import threading
import time
import uuid

from . import analytics
from .attribution import ClientTracker, ProcLookup
from .backends import ComfyBackend, VllmBackend
from . import reserve
from .budget import lru_victims, resolve_cost, usable_mb
from .config import Settings
from .estimate import estimate_from_engine
from .events import Counters, log
from .gpu import GpuProbe
from .httputil import Server
from .restart import RestartController
from .arbiter_http import _health_view, strip_images  # noqa: F401  (re-exported for tests/plugins)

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


class SwitchAborted(RuntimeError):
    """The switch cannot proceed safely. Request gets 503; the target is NOT marked unhealthy."""

    def __init__(self, msg: str, culprit: str | None = None):
        super().__init__(msg)
        self.culprit = culprit


def classify_startup_failure(err: BaseException) -> str | None:
    """Why a cold start died, or None when a live engine failed mid-wake.

    ``vram``: the process exited because the card was not free enough for vLLM's
    startup check. Nothing is mapped; retry after VRAM settles.
    ``kv``: max seq len does not fit the KV budget. Another start hits the same
    error, so do not restart-loop.
    """
    msg = str(err)
    if ("KV cache is needed" in msg or "larger than the available KV cache" in msg
            or "estimated maximum model length" in msg):
        return "kv"
    if ("less than desired GPU memory utilization" in msg
            or "Free memory on device" in msg
            or "needed to start" in msg
            or "container exited during startup" in msg):
        return "vram"
    return None


def _blank_health() -> dict:
    return {"status": "unknown", "last_error": None, "consecutive_failures": 0,
            "checked_at": None, "seen_up": False}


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
            # Prompts blocked on a training lease before they increment comfy_active /
            # comfy_waiting. Separate from comfy_waiting: _yield_to_comfy and restart
            # load arithmetic treat waiting as almost-running.
            "comfy_parked": 0,
            "switching": None,                              # engine name | "comfy" | None
            "evicting": set(),                              # engines being slept
            "training": None,                               # trainer lease, see training_begin
        }
        self.sleeping: dict = {e: None for e in names}      # cached; occupancy HTTP updates it
        self.health = {e: _blank_health() for e in names}
        self.comfy_health = _blank_health()
        self.waking: set[str] = set()                       # skip failed probes during a wake
        self.stuck: dict[str, str] = {}                     # engine -> why it holds VRAM it can't free
        self.corrupted: set[str] = set()                    # failed wake left process unrecoverable
        self.unrecoverable: dict[str, str] = {}             # engine -> config error a restart cannot fix
        self._loading_from_restart: set[str] = set()        # claims set by auto-restart (not renewals)
        self.measured_mb: dict = {}                         # engine -> MiB observed after a wake
        self.probe = GpuProbe(settings)
        self.gpu: dict = {"free_mb": None, "used_mb": None, "total_mb": None,
                          "name": None, "source": "unknown", "index": settings.get("gpu_index")}
        self.comfy_queue: dict = {"running": None, "pending": None}
        self.stats = {e: Counters() for e in names}
        self.clients = ClientTracker(ProcLookup(lambda: settings.get("docker_socket")))
        self.servers: list = []
        self.ram: dict = {"total_mb": None, "available_mb": None}  # host RAM, refreshed by ram_guard
        self.psi: dict | None = None                        # memory pressure (PSI), Linux only
        self.ram_low_since: float | None = None
        self.restarts = RestartController(settings)

    def make_handler(self, engine: str):
        from .arbiter_http import make_handler
        return make_handler(self, engine)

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
        """Open a connection to an engine's backend; returns (conn, response)."""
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

    def occupancy(self, engine: str, tries: int = 4) -> bool | None:
        """Re-read occupancy, retrying a timed-out probe. Callers must not hold `self.cond`."""
        val = self.is_sleeping(engine)
        for _ in range(max(0, tries - 1)):
            if val is not None:
                return val
            time.sleep(0.15)
            val = self.is_sleeping(engine)
        return val

    def refresh_occupancy(self, engines: list[str] | None = None) -> None:
        """Refresh cached occupancy. Callers must not hold `self.cond`."""
        for engine in (self.engines if engines is None else engines):
            self.occupancy(engine)

    def _maybe_holding(self, engine: str) -> bool:
        """True unless the backend is known asleep. Unknown occupancy still holds VRAM."""
        return self.sleeping[engine] is not True

    def retry_after(self) -> int:
        return max(1, int(self.s.get("health_interval_sec")))

    def unavailable(self, engine: str) -> dict | None:
        """Health snapshot if this engine must not receive traffic, else None."""
        if engine in self.stuck:
            # Refuse new work while stuck/corrupted so soft-recover /restart cannot
            # race an admitted request (and so queued clients fail fast with 503).
            h = self.health[engine]
            return {"status": "unhealthy", "last_error": self.stuck[engine],
                    "consecutive_failures": h.get("consecutive_failures", 0),
                    "checked_at": h.get("checked_at"), "seen_up": h.get("seen_up", False)}
        h = self.health[engine]
        if h["status"] == "unhealthy":
            return h
        if (h["status"] == "unreachable" and h.get("seen_up")
                and time.time() >= self.state["loading_until"][engine]):
            return h
        return None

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

    def _is_corrupted(self, engine: str) -> bool:
        """True when a failed wake left vLLM in a state /sleep and /health cannot heal."""
        return engine in self.corrupted

    def _retry_stuck(self, engine: str) -> bool:
        """Try to sleep a stuck engine again; True once it worked (e.g. after a restart).

        A corrupted wake (OOM mid /wake_up) must NOT be cleared by a 200 from /sleep:
        vLLM can report already-sleeping while weights stay mapped. Only a process
        restart (cold start) clears that; see `_clear_stuck_after_restart`.

        A KV-budget miss is the same shape from the outside (the shim is "asleep"
        because the container is stopped) and must not be cleared by that 200 either.
        """
        if self._is_corrupted(engine) or engine in self.unrecoverable:
            return False
        try:
            self.ctl[engine].sleep(self.state["sleep_level"][engine])
        except Exception:
            return False
        self.stuck.pop(engine, None)
        self.sleeping[engine] = True
        log(C, f"{engine} is asleep again; its VRAM is free")
        return True

    def _clear_stuck_after_restart(self, engine: str) -> None:
        """Clear stuck/corrupted only after the backend process is known to be new.

        Does not touch `sleeping` — `_backend_up` / `is_sleeping` already wrote the
        real value; wiping it to None would skip parking in `on_backend_ready`.
        """
        self.stuck.pop(engine, None)
        self.corrupted.discard(engine)
        self.unrecoverable.pop(engine, None)

    def probe_comfy_health(self) -> tuple[str, str | None]:
        """GET ComfyUI /system_stats. Callers must not hold `self.cond`."""
        return self.comfy.probe_health(self.s.get("health_timeout_sec"))

    def _release_owner(self, engine: str) -> None:
        if self.state["owner"] == engine:
            self.state["owner"] = next(
                (e for e in self.engines if e != engine and self.sleeping[e] is False), None)

    def _raise_if_unavailable(self, engine: str) -> None:
        h = self.unavailable(engine)
        if h:
            raise EngineUnavailable(engine, h, self.retry_after())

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
        awake = [e for e in self.engines if e != engine and self._maybe_holding(e)]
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
        # Re-probe when occupancy is unknown so a first-boot race does not call
        # /wake_up on a dead port and mis-mark the engine corrupted.
        if self.sleeping[engine] is None:
            self.occupancy(engine)
        # None (unknown) must not be treated as already awake — that skips /wake_up.
        if self.sleeping[engine] is not False:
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
        # Re-read occupancy: a backend that returns 200 from /wake_up can still
        # report asleep (engine-shim whose container never started). None means
        # the probe timed out or the port blipped — retry once before failing.
        # /is_sleeping can stall right after a level-2 wake; treating that as
        # asleep used to clear owner while the engine still held the card.
        sleeping = self.occupancy(engine)
        if sleeping is True:
            raise RuntimeError(f"{engine} still asleep after wake")
        if sleeping is not False:
            raise RuntimeError(f"{engine} occupancy unknown after wake")
        status, err = self.probe_engine_health(engine)
        if status != "healthy":
            raise RuntimeError(f"{engine} not healthy after wake: {err or status}")
        with self.cond:
            self._record_health(self.health[engine], engine, "healthy", None)

    @staticmethod
    def _is_connection_refused(err: BaseException) -> bool:
        msg = str(err).lower()
        return "connection refused" in msg or "errno 111" in msg

    def _undo_partial_wake(self, engine: str, level: int, err: Exception) -> None:
        """After a failed wake, mark the engine corrupted and try /sleep.

        A level-2 wake maps the weights first, then reloads them, then maps the KV
        cache. If any step fails, vLLM can still report is_sleeping=true and /sleep
        can return 200 while weights stay mapped ("Executor is already sleeping").
        The next /wake_up may then "succeed" in milliseconds with an empty KV cache
        and the next request dies with an illegal memory access. So we mark the
        engine corrupted: only a process restart clears it, not /health or /sleep.

        Connection refused means there is no process to corrupt — request a restart
        without the corruption flag.
        """
        if self._is_connection_refused(err):
            log(C, f"wake {engine} failed: backend unreachable ({err}); "
                   f"not marking corrupted", "warn")
            self.sleeping[engine] = None
            self._request_restart(engine, "unreachable during wake", stuck=True)
            return
        kind = classify_startup_failure(err)
        if kind == "vram":
            # The container already exited (engine-shim stops it). Weights are not
            # mapped. Marking this corrupted makes the next probe look "healthy"
            # (a stopped shim reports asleep) and restart-loops into the same OOM.
            log(C, f"wake {engine} died during startup ({err}); "
                   "will retry once VRAM is free", "warn")
            self.sleeping[engine] = None
            return
        if kind == "kv":
            msg = (f"{engine} cannot start: KV cache is smaller than max seq len; "
                   "lower --max-model-len or raise --gpu-memory-utilization "
                   "(restarting the container will not fix this)")
            self.unrecoverable[engine] = msg
            self.stuck[engine] = msg
            self.sleeping[engine] = None
            log(C, msg, "error")
            return
        log(C, f"wake {engine} failed part-way ({err}); putting it back to sleep", "warn")
        t, vram_b, ram_b = time.time(), self.vram_used_mb(), analytics.ram_used_mb()
        sleep_err = None
        try:
            self.ctl[engine].sleep(level)
            self._emit("sleep", engine, t0=t, vram_before=vram_b, ram_before=ram_b,
                       details={"level": level, "reason": "failed wake"})
        except Exception as e:
            sleep_err = e
            self._emit("error", engine, t0=t, vram_before=vram_b, ram_before=ram_b,
                       details={"op": "undo_wake", "level": level, "error": str(e)})
        # Corrupt even when /sleep returned 200 — weights may still be mapped.
        detail = f" and /sleep failed ({sleep_err})" if sleep_err else ""
        self.corrupted.add(engine)
        self.stuck[engine] = (f"{engine} is corrupted after a failed wake{detail}; "
                              f"restart the engine to free it")
        self.sleeping[engine] = True  # best-effort; VRAM may still be held
        log(C, self.stuck[engine], "error")
        self._request_restart(engine, "corrupted after failed wake", stuck=True)

    def sleep(self, engine: str, reason: str) -> None:
        # A timed-out /is_sleeping leaves None. Skipping sleep then can leave a
        # resident engine holding the card while the next occupant wakes into OOM.
        if self.sleeping[engine] is None:
            self.occupancy(engine)
        if self.sleeping[engine] is not True:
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

    def _sleep_list(self, engines: list[str], reason: str, *, strict: bool = False) -> list[str]:
        """Sleep each engine with retries. Returns names that failed (still holding VRAM).

        When `strict` is True, raises SwitchAborted if any engine stays awake so the
        caller does not wake another occupant into contested VRAM.
        """
        attempts = int(self.s.get("sleep_attempts"))
        base = float(self.s.get("sleep_backoff_sec"))
        failed = []
        for e in engines:
            delay, err = base, None
            for i in range(attempts):
                try:
                    self.sleep(e, reason)
                    err = None
                    break
                except Exception as ex:
                    err = ex
                    log(C, f"sleep {e} failed (attempt {i + 1}/{attempts}): {ex}", "error")
                    if i + 1 < attempts:
                        time.sleep(delay)
                        delay *= 2
            if err is not None:
                # The HTTP call failed; re-check in case the engine did sleep anyway.
                if self.is_sleeping(e) is True:
                    continue
                self.stuck[e] = (f"{e} could not sleep ({err}); restart the engine to free it")
                failed.append(e)
                self._request_restart(e, f"sleep failed ({reason})", stuck=True)
        if failed and strict:
            raise SwitchAborted(
                f"could not sleep {', '.join(failed)}; aborting switch to avoid OOM",
                culprit=failed[0])
        return failed

    def _soft_recover(self, name: str) -> bool:
        """Try to free/heal a backend without an external restart. True if healthy again.

        Corrupted wakes cannot be soft-healed — /health and /sleep lie after a partial
        /wake_up failure.
        """
        if name == "comfy":
            try:
                self.comfy_unload(0)
            except Exception as e:
                log(C, f"soft recover ComfyUI unload failed: {e}", "warn")
            status, _ = self.probe_comfy_health()
            if status == "healthy":
                with self.cond:
                    self._record_health(self.comfy_health, "ComfyUI", "healthy", None)
                    if self.state["comfy_active"] and self.comfy_running() is False:
                        self.state["comfy_active"] = 0
                    self.cond.notify_all()
                return True
            return False
        if name not in self.engines:
            return False
        if self._is_corrupted(name):
            return False
        if name in self.stuck and self._retry_stuck(name):
            return True
        sleeping = self.is_sleeping(name)
        if sleeping is False:
            with self.cond:
                idle = (self.state["inflight"][name] == 0 and self.state["owner"] != name
                        and not self.state["switching"])
            if idle:
                try:
                    self.sleep(name, "recovery")
                except Exception as e:
                    log(C, f"soft recover sleep {name}: {e}", "warn")
        status, err = self.probe_engine_health(name)
        if status == "healthy" and name not in self.stuck:
            with self.cond:
                self._record_health(self.health[name], name, "healthy", None)
                if self.state["owner"] == name and self.state["inflight"][name] == 0:
                    self._release_owner(name)
                self.cond.notify_all()
            return True
        return False

    def _request_restart(self, name: str, reason: str, *, stuck: bool = False,
                         consecutive_failures: int = 0) -> None:
        """Soft-recover first; then ask RestartController. Runs off-thread."""
        if name in self.unrecoverable:
            return
        backend = None
        if name in self.engines:
            backend = self.engines[name].get("backend")
            # An active loading claim means a cold start / prior restart is in flight.
            # Do not fire another restart into that window (qwen4 cold starts are 80–110s).
            with self.cond:
                if time.time() < self.state["loading_until"][name]:
                    return
        if not self.restarts.should_restart(
                name, consecutive_failures=consecutive_failures, stuck=stuck,
                backend=backend):
            return
        # Never kill ComfyUI while a prompt is claimed or the queue is active.
        if name == "comfy":
            with self.cond:
                busy = self.state["comfy_active"] > 0
            if busy or self.comfy_running() is True:
                log(C, "skip ComfyUI restart: a prompt is active", "warn")
                return
        # Engines: skip health-driven restarts while the engine still has in-flight
        # work or ComfyUI owns the card. Stuck/corruption restarts often fire from
        # inside an in-progress switch — do not block those on `switching`.
        if name in self.engines and not stuck:
            with self.cond:
                busy = (self.state["inflight"].get(name, 0) > 0
                        or self.state["comfy_active"] > 0)
            if busy or self.comfy_running() is True:
                log(C, f"skip restart of {name}: GPU is busy", "warn")
                return

        def run():
            if self._soft_recover(name):
                log(C, f"{name} recovered without a restart ({reason})")
                analytics.record_restart(name, reason=reason,
                                         details={"how": "soft", "stuck": stuck})
                return
            # Re-check loading claim: another thread may have started a restart.
            # Snapshot load_gen before the restart command — the entrypoint may call
            # /gpu/loading (and bump load_gen) before maybe_restart returns.
            gen_before = None
            if name in self.engines:
                with self.cond:
                    if time.time() < self.state["loading_until"][name]:
                        return
                    gen_before = self.state["load_gen"][name]
            ok = self.restarts.maybe_restart(
                name, reason, consecutive_failures=consecutive_failures, stuck=stuck,
                backend=backend)
            if not ok:
                return
            analytics.record_restart(name, reason=reason,
                                     details={"how": "hard", "stuck": stuck,
                                              "failures": consecutive_failures})
            # Keep stuck until the new process is healthy. Bump load_gen so
            # startup_watcher re-arms; do not hold `switching` (entrypoint needs
            # /gpu/loading). Claim for loading_max_sec; only this gen may clear it.
            # If load_gen already changed, the entrypoint claimed first — only attach
            # the restart flag / extend the claim when we still own this generation.
            if name in self.engines:
                claim_sec = float(self.s.get("loading_max_sec"))
                with self.cond:
                    self.sleeping[name] = None
                    if self.state["load_gen"][name] == gen_before:
                        self.state["loading_until"][name] = time.time() + claim_sec
                        self.state["load_gen"][name] += 1
                        self._loading_from_restart.add(name)
                    my_gen = self.state["load_gen"][name]
                    if self.state["owner"] == name:
                        self.state["owner"] = None
                    self.cond.notify_all()
                deadline = time.time() + claim_sec
                while time.time() < deadline:
                    if self._backend_up(name):
                        with self.cond:
                            self._clear_stuck_after_restart(name)
                            if self.state["load_gen"][name] == my_gen:
                                self.state["loading_until"][name] = 0.0
                                self._loading_from_restart.discard(name)
                            self.cond.notify_all()
                        log(C, f"{name} is healthy after restart; stuck cleared")
                        return
                    time.sleep(2)
                with self.cond:
                    if self.state["load_gen"][name] == my_gen:
                        self.state["loading_until"][name] = 0.0
                        self._loading_from_restart.discard(name)
                    self.cond.notify_all()
                log(C, f"{name} did not come back after restart; leaving stuck set", "error")

        threading.Thread(target=self._safe, args=(run, f"restart {name}"), daemon=True).start()

    def _yield_to_comfy(self, engine: str, saved) -> None:
        """Drop the switch reservation so a waiting ComfyUI prompt can run, then restore it."""
        st = self.state
        with self.cond:
            st["switching"], st["evicting"] = None, set()
            self.cond.notify_all()
            log(C, f"{engine} wake yields to a waiting ComfyUI prompt")
            while st["comfy_active"] or st["switching"] or st["training"]:
                self.cond.wait(timeout=2)
            st["switching"], st["evicting"] = saved
            self.cond.notify_all()

    def _comfy_blocks_wake(self) -> bool:
        """True when a ComfyUI prompt is running or blocked in acquire, except when
        only parked behind a trainer (nothing is executing on the GPU yet).

        Safe under the single-worker assumption: ComfyUI runs one prompt at a time, so
        a parked/waiting acquire means nothing else is executing on the GPU. Two Comfy
        instances sharing one arbiter would break that.
        """
        with self.cond:
            waiting = self.state["comfy_waiting"] > 0 or self.state["comfy_active"] > 0
            # Parked = hook is in comfy_acquire but still behind a training lease, so
            # it has not counted as active/waiting yet. /queue often still says
            # "running"; treating that as a blocker deadlocks with the trainer.
            if not waiting and self.state["comfy_parked"] > 0:
                return False
        return waiting or bool(self.comfy_running())

    def _driver_probe(self) -> bool:
        """True when a wake must be gated on the NVIDIA driver, not ComfyUI.

        `auto` prefers the driver and only falls back to ComfyUI for display. A
        ComfyUI reading is not permission to wake: it can report the card free
        while nvidia-smi still shows the previous engine holding VRAM.
        """
        return str(self.s.get("gpu_probe")) in ("auto", "nvidia-smi", "nvml")

    def gpu_gate_free_mb(self, fresh: bool = False) -> float | None:
        """Free VRAM used as permission to wake. None means the gate must not pass."""
        free = self.gpu_free_mb(fresh=fresh)
        if not self._driver_probe():
            return free
        if self.gpu.get("source") not in ("nvidia-smi", "nvml"):
            return None
        return free

    def _wait_for_vram(self, engine: str, need: float) -> None:
        """Abort only when free VRAM stays below the engine's free_mb (hard need).

        The desktop reserve is a soft target for unload, not a hard gate — warm wakes
        are often a few hundred MiB short of free_mb+reserve and must still proceed.
        Require two consecutive fresh samples at or above `need` so a stale probe
        cannot green-light a wake that the engine will refuse.
        A driver probe that cannot read the card waits, then aborts: waking blind
        is how a Qwen4 start used to pass Switchyard and fail inside the shim.
        """
        deadline = time.time() + float(self.s.get("comfy_free_wait_sec"))
        stable = 0
        free: float | None = None
        first = True
        while True:
            if not first:
                if self._comfy_blocks_wake():
                    raise SwitchAborted(
                        f"ComfyUI became active while waiting for {need} MiB free for {engine}",
                        culprit="comfy")
                time.sleep(0.25)
            first = False
            free = self.gpu_gate_free_mb(fresh=True)
            if free is None:
                if not self._driver_probe():
                    log(C, f"waking {engine} with VRAM unknown", "warn")
                    return
                stable = 0
                if time.time() >= deadline:
                    break
                continue
            if free >= need:
                stable += 1
                # First sample already above need still wants a second confirmation
                # when we have been waiting; an immediate first hit can proceed.
                if stable >= 2 or (stable == 1 and time.time() + 0.25 >= deadline):
                    reserve = self.vram_reserve()
                    if reserve and free < need + reserve:
                        log(C, f"waking {engine} with {round(free)} MiB free "
                               f"(need {need}, reserve {reserve}); proceeding", "warn")
                    return
                if stable == 1:
                    # Confirm the reading is not a one-shot blip.
                    continue
            else:
                stable = 0
            if time.time() >= deadline:
                break
        if free is not None and free >= need:
            reserve = self.vram_reserve()
            if reserve and free < need + reserve:
                log(C, f"waking {engine} with {round(free)} MiB free "
                       f"(need {need}, reserve {reserve}); proceeding", "warn")
            return
        if free is None and self._driver_probe():
            raise SwitchAborted(
                f"VRAM probe {self.s.get('gpu_probe')} has no driver reading "
                f"(source {self.gpu.get('source')}); "
                f"{engine} needs {need} MiB free; not waking blind",
                culprit=engine)
        raise SwitchAborted(
            f"only {round(free) if free is not None else '?'} MiB free, "
            f"{engine} needs {need}; not waking into OOM",
            culprit=engine)

    def _recompute_wake_plan(self, engine: str) -> tuple[list[str], bool, str]:
        """Victims / unload_comfy / reason after yielding to ComfyUI (state may have changed).

        Like `engine_enter`, drains in-flight requests on the new victims before the
        caller sleeps them — otherwise a victim that won the GPU after Comfy released
        can be slept mid-response.
        """
        st = self.state
        with self.cond:
            victims = self._victims_locked(engine)
            prev = st["owner"]
            unload_comfy = prev not in self.engines
            reason = f"LRU for {engine}" if self.shared() else f"switching to {engine}"
            st["evicting"] = set(victims)
            self.cond.notify_all()
            while any(st["inflight"][v] for v in victims):
                self.cond.wait(timeout=2)
            return victims, unload_comfy, reason

    def _apply_wake(self, engine: str, victims: list[str], reason: str, unload_comfy: bool) -> None:
        st = self.state
        # Outer loop: after any ComfyUI yield, recompute victims/unload and start over.
        # Raising SwitchAborted(comfy) used to 503 waiting requests even though the
        # prompt would finish — restart the switch instead.
        while True:
            saved = (st["switching"], set(st["evicting"]))
            while self._comfy_blocks_wake():
                if st["comfy_waiting"] or st["comfy_active"]:
                    self._yield_to_comfy(engine, saved)
                    victims, unload_comfy, reason = self._recompute_wake_plan(engine)
                    saved = (st["switching"], set(st["evicting"]))
                    continue
                time.sleep(0.5)
            try:
                self._sleep_list(victims, reason, strict=True)
            except SwitchAborted:
                raise  # victim would not sleep — not a Comfy race
            need = self.free_mb(engine)
            # Wait for the hard need, not need+reserve. The desktop reserve is a
            # warning; waiting for it used to burn the whole ComfyUI unload timeout
            # on every Qwen4 wake even after the card was free enough to start.
            # An already-awake engine holds the VRAM the gate waits for; skip the
            # wait so a stale/unknown occupancy cache cannot 503 a resident engine.
            already_awake = self.occupancy(engine) is False
            if not already_awake:
                if unload_comfy:
                    self.comfy_unload(need)
                    if self._comfy_blocks_wake():
                        if st["comfy_waiting"] or st["comfy_active"]:
                            self._yield_to_comfy(engine, saved)
                        victims, unload_comfy, reason = self._recompute_wake_plan(engine)
                        continue
                try:
                    self._wait_for_vram(engine, need)
                except SwitchAborted as e:
                    if e.culprit == "comfy":
                        if st["comfy_waiting"] or st["comfy_active"]:
                            self._yield_to_comfy(engine, saved)
                        victims, unload_comfy, reason = self._recompute_wake_plan(engine)
                        continue
                    # Occupancy probe may have failed while the engine still holds VRAM.
                    if self.occupancy(engine) is False:
                        already_awake = True
                    else:
                        raise
            attempts = self.s.get("wake_attempts")
            delay = self.s.get("wake_backoff_sec")
            restart_for_comfy = False
            for attempt in range(1, attempts + 1):
                if self._comfy_blocks_wake():
                    restart_for_comfy = True
                    break
                if engine in self.stuck:
                    # A prior attempt corrupted the engine; do not retry in place.
                    raise RuntimeError(self.stuck[engine])
                try:
                    before = self.gpu_free_mb()
                    self.wake(engine)
                    self._note_measured(engine, before)
                    self._check_vram_reserve(engine)
                    return
                except SwitchAborted as e:
                    if e.culprit == "comfy":
                        restart_for_comfy = True
                        break
                    raise
                except Exception as e:
                    log(C, f"wake {engine} failed (attempt {attempt}/{attempts}): {e}", "error")
                    if engine in self.stuck or attempt == attempts:
                        analytics.record_wake_failure(
                            engine, error=str(e),
                            details={"attempt": attempt, "attempts": attempts})
                        raise RuntimeError(f"{engine} could not wake: {e}") from e
                    analytics.record_wake_retry(
                        engine, attempt=attempt, error=str(e),
                        details={"attempts": attempts, "backoff_sec": delay})
                    if self._comfy_blocks_wake():
                        restart_for_comfy = True
                        break
                    self.comfy_unload(need)
                    # A VRAM refusal is not cured by immediately calling /wake_up
                    # again: wait until the card is actually free, then retry.
                    if classify_startup_failure(e) == "vram":
                        try:
                            self._wait_for_vram(engine, need)
                        except SwitchAborted as wait_err:
                            if wait_err.culprit == "comfy":
                                restart_for_comfy = True
                                break
                            raise
                    else:
                        time.sleep(delay)
                        delay *= 2
            if restart_for_comfy:
                if st["comfy_waiting"] or st["comfy_active"]:
                    self._yield_to_comfy(engine, saved)
                victims, unload_comfy, reason = self._recompute_wake_plan(engine)
                continue
            return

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
    def gpu_free_mb(self, fresh: bool = False) -> float | None:
        if fresh:
            self.probe.invalidate()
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
                # Hook-tracked acquires still in comfy_waiting / comfy_parked are
                # blocked on loading/switching/inflight/training. Spinning here
                # deadlocks with them (and Comfy's queue often reports those as
                # "running"). Single-worker: a blocked acquire means nothing else
                # is executing. The blocked worker may not act on /free until its
                # prompt finishes — proceed and warn rather than stall forever.
                if self.state["comfy_waiting"] > 0 or self.state["comfy_parked"] > 0:
                    log(C, "ComfyUI idle-wait skipped: hook is blocked on arbiter "
                           f"(waiting={self.state['comfy_waiting']} "
                           f"parked={self.state['comfy_parked']}); "
                           "unload may not free VRAM until that prompt finishes",
                        "warn")
                    break
                time.sleep(5)
        t, vram_b, ram_b = time.time(), self.vram_used_mb(), analytics.ram_used_mb()
        result = self.comfy.unload(target_mb, running=self.comfy_running,
                                   free_mb=lambda: self.gpu_gate_free_mb(fresh=True))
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
        # Always refresh this engine's occupancy. A timed-out /is_sleeping leaves
        # None (treated as asleep, then the VRAM gate waits for memory this engine
        # holds). A stale False admits traffic after the shim parked the container.
        self.occupancy(engine)
        resident = (self.state["owner"] == engine and self.sleeping[engine] is False)
        if not resident:
            for other in self.engines:
                if other != engine and self.sleeping[other] is not True:
                    self.occupancy(other)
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
                    # Owner alone is not enough: an external stop/restart can leave
                    # owner set while sleeping is True/None (shim reports asleep when off).
                    if st["owner"] == engine and self.sleeping[engine] is False:
                        self._admit(engine)
                        return
                    # Orphan awake: engine is already resident (e.g. started outside a
                    # clean switch, or owner was cleared after a failed re-wake) and no
                    # other engine is awake. Reclaim instead of waiting for free_mb that
                    # this engine itself is holding.
                    if (self.sleeping[engine] is False
                            and not any(self._maybe_holding(e)
                                        for e in self.engines if e != engine)):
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
                    # SwitchAborted means a victim would not sleep; the target is fine.
                    if error is not None and not isinstance(error, SwitchAborted):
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
            # Count as parked so require_idle / _comfy_blocks_wake can see us — /queue
            # already reports the hook's prompt as running while we sit here.
            st["comfy_parked"] += 1
            try:
                while st["training"]:
                    self.cond.wait(timeout=5)
            finally:
                st["comfy_parked"] -= 1
            st["comfy_active"] += 1
            st["comfy_waiting"] += 1
            try:
                while self.any_inflight() or self.loading_engines() or st["switching"]:
                    self.cond.wait(timeout=5)
            finally:
                st["comfy_waiting"] -= 1
            if st["owner"] == "comfy":
                return
        self.refresh_occupancy()
        with self.cond:
            victims = [e for e in self.engines if self._maybe_holding(e)]
            prev = st["owner"]
            self._begin_switch("comfy", victims)
        try:
            try:
                self._sleep_list(victims, "ComfyUI prompt", strict=True)
            except SwitchAborted:
                # The hook will not call /gpu/release on a refused acquire.
                with self.cond:
                    st["comfy_active"] = max(0, st["comfy_active"] - 1)
                    self.cond.notify_all()
                raise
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
            # Auto-restart may have set loading_until so probes stay soft. That must
            # NOT count as a renewal — otherwise a load races an active ComfyUI prompt.
            # Re-read from_restart each wait pass: the restart command may return (and
            # set the flag) only after this entrypoint has already started waiting.
            from_restart = engine in self._loading_from_restart
            renew = (not from_restart) and time.time() < st["loading_until"][engine]
            if not renew:
                # Restart claims: wait only for prompts that are actually running
                # (comfy_active - comfy_waiting) and for a ready training lease.
                # Waiting for comfy_waiting / a non-ready trainer deadlocks — those
                # sides are blocked on this loading claim clearing.
                # Keep the restart flag through this wait so peers still see us as a
                # pre-entrypoint claim (not a live load). Dropping it earlier makes
                # two waiters treat each other as live and deadlock until claims expire.
                while True:
                    from_restart = engine in self._loading_from_restart
                    # Another /gpu/loading for this engine already went live (discarded
                    # the flag and set loading_until). Treat this call as a renewal so
                    # we do not wait on comfy_waiting prompts that are blocked on us.
                    if not from_restart and time.time() < st["loading_until"][engine]:
                        renew = True
                        break
                    peers = self.loading_engines(engine)
                    if from_restart:
                        peers = [e for e in peers if e not in self._loading_from_restart]
                    other_loading = bool(peers)
                    inflight = self.any_inflight(engine)
                    switching = bool(st["switching"])
                    if from_restart:
                        running = st["comfy_active"] - st["comfy_waiting"]
                        training_ready = bool(st["training"] and st["training"].get("ready"))
                        if not (other_loading or inflight or switching
                                or running > 0 or training_ready):
                            break
                    else:
                        if not (other_loading or st["comfy_active"] > 0 or inflight
                                or switching or st["training"]):
                            break
                    self.cond.wait(timeout=5)
            # Claim is about to go live — peers must wait on us from here.
            from_restart = engine in self._loading_from_restart
            self._loading_from_restart.discard(engine)
            st["loading_until"][engine] = time.time() + self.s.get("loading_max_sec")
            # Tell startup_watcher this engine is (re)starting, so it ends the claim as
            # soon as the new backend is healthy instead of waiting out loading_max_sec.
            st["load_gen"][engine] += 1
            st["owner"] = None
            log(C, f"{engine} is loading")
        self.refresh_occupancy([e for e in self.engines if e != engine])
        with self.cond:
            victims = [e for e in self.engines if e != engine and self._maybe_holding(e)]
            self._begin_switch(engine, victims)
        try:
            self._sleep_list(victims, f"{engine} loading")
        finally:
            with self.cond:
                self._end_switch(engine)
        self._emit("load", engine, details={"renew": renew, "free_mb": self.free_mb(engine),
                                            "from_restart": from_restart})
        # Restart claims already waited for truly-running prompts above. Ordinary
        # loads still require_idle for hook-missed queue work; comfy_unload breaks
        # that wait if comfy_waiting or comfy_parked > 0 (those acquires are blocked
        # on this claim or on a pending trainer).
        self.comfy_unload(self.free_mb(engine),
                          require_idle=not renew and not from_restart)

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
                # Wait for every Comfy claim (including prompts still in comfy_acquire).
                # Those already passed the pre-count training check and never re-check
                # it; skipping them races unload(require_idle) against switching and
                # deadlocks, or gives the GPU to both. Restart deadlocks stay fixed
                # because engine_loading ignores a trainer that is not ready yet.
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
        self.refresh_occupancy()
        with self.cond:
            victims = [e for e in self.engines if self._maybe_holding(e)]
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

    def status(self, clients: bool = True) -> dict:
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
            if clients:
                engines[e]["clients"] = self.clients.view(e)
        room = self.usable()
        return {"owner": st["owner"], "comfy_active": st["comfy_active"],
                "comfy_waiting": st["comfy_waiting"], "comfy_parked": st["comfy_parked"],
                "comfy_queue": self.comfy_queue,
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
            # Healthy without /gpu/loading (e.g. shim cold start) — drop a stale
            # restart flag so a later ordinary load is not treated as a restart.
            self._loading_from_restart.discard(engine)
            # A new process is up — clear corrupted/stuck left by a failed wake.
            if engine in self.stuck:
                log(C, f"{engine} backend ready; clearing stuck after restart")
                self._clear_stuck_after_restart(engine)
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
        # An arbiter restart must not park an engine that is already serving.
        # Parking it used to force a 2-minute cold start on the next request,
        # which looked like the engine stayed asleep.
        if self.occupancy(engine) is False and not self.state["training"]:
            others_awake = False
            for other in self.engines:
                if other != engine and self.occupancy(other) is False:
                    others_awake = True
                    break
            # Unknown occupancy on another engine must not park a serving resident.
            if not others_awake:
                with self.cond:
                    if self.state["owner"] in (None, engine) and not self.state["switching"]:
                        self.state["owner"] = engine
                        self.sleeping[engine] = False
                        log(C, f"{engine} already awake; keeping it after backend ready")
                        self.cond.notify_all()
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
        """Backend answers /is_sleeping and reports healthy. Callers must not hold `self.cond`.

        Probes the backend controller directly. `probe_engine_health` stays "unhealthy"
        while the engine is marked corrupted, which would prevent recovery after a
        real process restart.
        """
        if self.is_sleeping(engine) is None:
            return False
        return self.ctl[engine].probe_health(self.s.get("health_timeout_sec"))[0] == "healthy"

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
        from .arbiter_http import health_monitor
        health_monitor(self)

    # ------------------------------------------------------------ HTTP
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
