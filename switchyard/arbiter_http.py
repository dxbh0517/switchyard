"""Arbiter HTTP handling: the engine listen-port handler, /gpu/* APIs and health monitor.

Split out of `arbiter.py` so the GPU policy (who owns the card, wake/sleep, training
leases) and the request plumbing can be read and tested separately. Everything here
talks to an `Arbiter` through its public-ish methods; it owns no GPU state.
"""
from __future__ import annotations

import json
import time
from urllib.parse import parse_qs, urlparse

from .attribution import Peer
from .events import log
from .httputil import Handler

INFER_PREFIXES = ("/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/responses",
                  "/v1/audio", "/v1/messages", "/tokenize", "/detokenize")
IMAGE_PART_TYPES = {"image_url", "input_image", "image", "video_url", "input_video"}
C = "arbiter"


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


def health_monitor(arb) -> None:
    """Probe engines and ComfyUI. HTTP runs outside `arb.cond`.

    After recording health, ask for an external restart when an engine is stuck
    or has failed enough consecutive probes (ENGINE_RESTART_CMD / COMFY_RESTART_CMD).
    """
    while True:
        results = {e: arb.probe_engine_health(e) for e in arb.engines}
        comfy = arb.probe_comfy_health()
        to_restart: list[tuple[str, str, int, bool]] = []
        with arb.cond:
            for e, (status, err) in results.items():
                if status != "healthy" and e in arb.waking:
                    continue
                arb._record_health(arb.health[e], e, status, err)
                if (arb.unavailable(e) and arb.state["owner"] == e
                        and arb.state["inflight"][e] == 0):
                    arb._release_owner(e)
                h = arb.health[e]
                stuck = e in arb.stuck
                # A KV-budget miss stays down until the serve flags change.
                # Restarting only stops an already-stopped container.
                unrecoverable = getattr(arb, "unrecoverable", None)
                if isinstance(unrecoverable, dict) and e in unrecoverable:
                    continue
                if stuck or arb.unavailable(e):
                    to_restart.append((e, h.get("last_error") or status,
                                       h["consecutive_failures"], stuck))
            arb._record_health(arb.comfy_health, "ComfyUI", *comfy)
            ch = arb.comfy_health
            # ComfyUI can look unreachable while merely busy; require ~2 minutes down.
            interval = max(0.1, float(arb.s.get("health_interval_sec")))
            comfy_need = max(int(arb.s.get("restart_after_failures")), int(120 / interval))
            if (ch["status"] in ("unhealthy", "unreachable") and ch.get("seen_up")
                    and ch["consecutive_failures"] >= comfy_need
                    and arb.state["comfy_active"] == 0):
                to_restart.append(("comfy", ch.get("last_error") or ch["status"],
                                   ch["consecutive_failures"], False))
            arb.cond.notify_all()
        for name, why, failures, stuck in to_restart:
            arb._request_restart(name, why, consecutive_failures=failures, stuck=stuck)
        time.sleep(arb.s.get("health_interval_sec"))


def make_handler(arb, engine: str):
    """The per-engine request handler: /gpu/* APIs plus an OpenAI streaming proxy."""
    from .arbiter import (EngineUnavailable, LeaseLost, TrainingConflict, TRAINING_TTL_DEFAULT)

    class EngineHandler(Handler):
        peer = None  # one handler instance serves one connection

        def _gpu_api(self, body: bytes) -> bool:
            u = urlparse(self.path)
            p = u.path
            if p == "/gpu/status":
                # Open to anyone who can reach an engine port, so it does not name the
                # programs using the engines; the dashboard API does.
                self.send_json(200, arb.status(clients=False))
            elif p == "/gpu/acquire" and self.command == "POST":
                try:
                    arb.comfy_acquire()
                except Exception as e:
                    log(C, f"ComfyUI acquire refused: {e}", "error")
                    self.send_json(503, {"error": {"message": str(e), "type": "server_error",
                                                   "code": "gpu_unavailable"}})
                    return True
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
                # OpenAI-shaped error so vllm-sr / Open WebUI can decode it.
                self.send_json(503, {"error": {"message": str(err), "type": "server_error",
                                               "code": "engine_unavailable",
                                               "param": engine}},
                               extra={"Retry-After": str(err.retry_after)})
                return
            if not infer:
                self._forward(body, infer)
                return
            if self.peer is None:
                self.peer = Peer(*self.client_address[:2], self.server.server_address[1])
            call = arb.clients.enter(engine, self.peer, self.headers)
            try:
                try:
                    arb.engine_enter(engine)
                except EngineUnavailable as e:
                    arb.stats[engine].inc("errors")
                    self.send_json(503, {"error": {"message": str(e), "type": "server_error",
                                                   "code": "engine_unavailable",
                                                   "param": e.engine}},
                                   extra={"Retry-After": str(e.retry_after)})
                    return
                except Exception as e:
                    arb.stats[engine].inc("errors")
                    self.send_json(503, {"error": {"message": str(e), "type": "server_error",
                                                   "code": "gpu_switch_failed"}},
                                   extra={"Retry-After": str(arb.retry_after())})
                    return
                arb.stats[engine].inc("requests")
                arb.clients.serve(call)
                self._forward(body, infer)
            finally:
                arb.clients.exit(call)

        def _forward(self, body: bytes | None, infer: bool) -> None:
            try:
                try:
                    conn, resp = arb.backend(engine, self.command, self.path, body=body,
                                             headers=self.forward_headers(), timeout=900)
                except Exception as e:
                    if infer:
                        arb.stats[engine].inc("errors")
                    self.send_json(502, {"error": {"message": f"{engine} backend unavailable: {e}",
                                                   "type": "server_error",
                                                   "code": "backend_unavailable"}})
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
