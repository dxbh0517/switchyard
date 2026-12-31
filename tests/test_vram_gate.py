"""Pre-wake VRAM gate, retry re-check, and still-asleep backends."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler
from unittest.mock import patch

import _ports
from switchyard import config
from switchyard.arbiter import Arbiter
from switchyard.events import since
from switchyard.httputil import Server

from test_health import fake_engine, get, http_json, serve


def fake_comfy(state):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, obj):
            raw = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/system_stats":
                free = int(state.get("free_mb", 30000))
                total = int(state.get("total_mb", 32768))
                self._send({"devices": [{"type": "cuda", "name": "cuda:0 Fake GPU : x",
                                         "vram_free": free * 2**20,
                                         "vram_total": total * 2**20}]})
            else:
                self._send({"queue_running": [], "queue_pending": []})

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if state.get("free_after_unload") is not None:
                state["free_mb"] = state["free_after_unload"]
            state["freed"] = state.get("freed", 0) + 1
            self._send({})

    return H


class VramGateTests(unittest.TestCase):
    def start(self, extra=None, comfy=None):
        self.tmp = tempfile.TemporaryDirectory()
        self.a_state, ha = fake_engine()
        self.comfy = {"free_mb": 30000, "total_mb": 32768, "freed": 0}
        if comfy:
            self.comfy.update(comfy)
        _, hc = None, fake_comfy(self.comfy)
        self.srv = [serve(ha), serve(hc)]
        (_, pa), (_, pc) = self.srv
        self.la = _ports.free_port()
        s = config.Settings(os.path.join(self.tmp.name, "s.json"))
        s.update({"engines": f"a=127.0.0.1:{pa}@{self.la}:5000",
                  "comfy_url": f"http://127.0.0.1:{pc}",
                  "listen_host": "127.0.0.1", "health_interval_sec": 60,
                  "health_timeout_sec": 0.5, "wake_attempts": 3, "wake_backoff_sec": 0.01,
                  "comfy_free_wait_sec": 0.4, "gpu_probe": "comfy",
                  **(extra or {})})
        self.arb = Arbiter(s)
        self.arb.start()
        time.sleep(0.3)

    def tearDown(self):
        servers = [s for s, _ in getattr(self, "srv", [])]
        if getattr(self, "arb", None):
            servers.extend(self.arb.servers)
        for srv in servers:
            srv.shutdown()
            srv.server_close()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def chat(self, timeout=8):
        return http_json(f"http://127.0.0.1:{self.la}/v1/chat/completions",
                         {"messages": [{"role": "user", "content": "hi"}]}, timeout=timeout)

    def test_abort_when_free_stays_below_need(self):
        self.start(comfy={"free_mb": 1000})
        code, body, hdrs = self.chat()
        self.assertEqual(code, 503, body)
        self.assertIn("needs", body["error"]["message"])
        self.assertIn("retry-after", hdrs)
        self.assertFalse(any(p.startswith("/wake_up") for p in self.a_state["calls"]),
                         "must not call /wake_up when the card is still too full")
        self.assertTrue(self.a_state["sleeping"])
        st = get(f"http://127.0.0.1:{self.la}/gpu/status")
        self.assertEqual(st["engines"]["a"]["state"], "asleep")

    def test_waits_until_unload_frees_enough(self):
        self.start(comfy={"free_mb": 1000, "free_after_unload": 8000})
        code, body, _ = self.chat()
        self.assertEqual(code, 200, body)
        self.assertFalse(self.a_state["sleeping"])
        self.assertGreaterEqual(self.comfy["freed"], 1)

    def test_vram_wake_failure_rechecks_before_retry(self):
        self.start()
        self.a_state["wake_fails"] = 1
        self.a_state["wake_error"] = (
            "GPU free 21826 MiB < 21911 MiB needed to start; "
            "another engine or a desktop app still holds the card")
        # After the first refused wake, drop reported free below the hard need so a
        # blind retry would call /wake_up again. The gate must abort instead.
        orig = self.arb.wake

        def wrapped(engine):
            try:
                return orig(engine)
            finally:
                if self.a_state["wake_fails"] == 0 and self.comfy["free_mb"] > 1000:
                    self.comfy["free_mb"] = 1000

        self.arb.wake = wrapped
        code, body, _ = self.chat()
        self.assertEqual(code, 503, body)
        wakes = [c for c in self.a_state["calls"] if c.startswith("/wake_up")]
        self.assertEqual(len(wakes), 1, wakes)
        self.assertTrue(self.a_state["sleeping"])

    def test_still_asleep_after_wake_is_a_failure(self):
        self.start({"wake_attempts": 1})
        # Leave the backend reporting asleep even after /wake_up returns 200.
        real_probe = self.arb.is_sleeping

        def probe(engine):
            val = real_probe(engine)
            if engine == "a" and any(c.startswith("/wake_up") for c in self.a_state["calls"]):
                self.arb.sleeping[engine] = True
                return True
            return val

        self.arb.is_sleeping = probe
        code, body, _ = self.chat()
        self.assertEqual(code, 503, body)
        self.assertIn("still asleep", body["error"]["message"])

    def test_driver_probe_unknown_does_not_wake_blind(self):
        self.start({"gpu_probe": "nvidia-smi", "comfy_free_wait_sec": 0.3})
        self.arb.gpu_free_mb = lambda fresh=False: None
        code, body, _ = self.chat()
        self.assertEqual(code, 503, body)
        self.assertIn("not waking blind", body["error"]["message"])
        self.assertFalse(any(p.startswith("/wake_up") for p in self.a_state["calls"]))

    def test_reserve_band_still_wakes(self):
        self.start({"vram_reserve_mb": 2000}, comfy={"free_mb": 6000})
        before = max((e["id"] for e in since(0)), default=0)
        code, body, _ = self.chat()
        self.assertEqual(code, 200, body)
        msgs = [e["msg"] for e in since(before)]
        self.assertTrue(any("proceeding" in m for m in msgs), msgs)

    def test_transient_unknown_occupancy_after_wake_retries_probe(self):
        self.start({"wake_attempts": 1})
        real_probe = self.arb.is_sleeping
        seen = {"n": 0}

        def probe(engine):
            val = real_probe(engine)
            if engine == "a" and any(c.startswith("/wake_up") for c in self.a_state["calls"]):
                seen["n"] += 1
                if seen["n"] == 1:
                    self.arb.sleeping[engine] = None
                    return None
            return val

        self.arb.is_sleeping = probe
        code, body, _ = self.chat()
        self.assertEqual(code, 200, body)
        self.assertFalse(self.a_state["sleeping"])
        self.assertEqual(self.arb.state["owner"], "a")

    def test_unknown_cache_reclaims_awake_engine_instead_of_vram_abort(self):
        """A timed-out occupancy probe must not 503 an engine that already holds VRAM."""
        self.start()
        self.assertEqual(self.chat()[0], 200)
        self.comfy["free_mb"] = 1000
        with self.arb.cond:
            self.arb.state["owner"] = None
            self.arb.sleeping["a"] = None
        self.a_state["calls"].clear()
        code, body, _ = self.chat()
        self.assertEqual(code, 200, body)
        self.assertFalse([c for c in self.a_state["calls"] if c.startswith("/wake_up")])
        self.assertEqual(self.arb.state["owner"], "a")

    def test_auto_comfy_fallback_does_not_wake(self):
        """auto must not treat ComfyUI's optimistic free VRAM as permission to wake."""
        self.start({"gpu_probe": "auto", "comfy_free_wait_sec": 0.3},
                   comfy={"free_mb": 30000})
        with patch("switchyard.gpu._read_nvml", return_value=None), \
             patch("switchyard.gpu._read_smi", return_value=None):
            self.arb.probe.invalidate()
            code, body, _ = self.chat()
        self.assertEqual(code, 503, body)
        self.assertIn("not waking blind", body["error"]["message"])
        self.assertFalse(any(p.startswith("/wake_up") for p in self.a_state["calls"]))
        self.assertTrue(self.a_state["sleeping"])

    def test_repeated_unknown_occupancy_after_wake_retries(self):
        self.start({"wake_attempts": 1})
        real_probe = self.arb.is_sleeping
        seen = {"n": 0}

        def probe(engine):
            val = real_probe(engine)
            if engine == "a" and any(c.startswith("/wake_up") for c in self.a_state["calls"]):
                seen["n"] += 1
                if seen["n"] <= 2:
                    self.arb.sleeping[engine] = None
                    return None
            return val

        self.arb.is_sleeping = probe
        code, body, _ = self.chat()
        self.assertEqual(code, 200, body)
        self.assertFalse(self.a_state["sleeping"])
        self.assertEqual(self.arb.state["owner"], "a")
