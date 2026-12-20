"""Auto-restart controller and sleep-failure abort during switches."""
from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from unittest import mock

from switchyard import config
from switchyard.arbiter import Arbiter
from switchyard.restart import RestartController

from test_health import fake_comfy, fake_engine, free_port, http_json, serve


class RestartControllerTests(unittest.TestCase):
    def settings(self, **extra):
        self.tmp = tempfile.TemporaryDirectory()
        # Restart commands are env-only (locked); set them via override for tests.
        s = config.Settings(os.path.join(self.tmp.name, "s.json"))
        s.override({
            "engine_restart_cmd": "echo restart-{name}",
            "comfy_restart_cmd": "echo restart-comfy",
            "restart_after_failures": 3,
            "restart_backoff_sec": 0.05,
            "restart_max": 2,
            "restart_window_sec": 60,
            **extra,
        })
        return s

    def test_restart_cmds_are_env_only(self):
        s = self.settings()
        with self.assertRaises(ValueError) as ctx:
            s.update({"engine_restart_cmd": "evil"})
        self.assertIn("environment only", str(ctx.exception))
        with self.assertRaises(ValueError):
            s.update({"comfy_restart_cmd": "evil"})

    def tearDown(self):
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def test_command_substitutes_name(self):
        s = self.settings()
        c = RestartController(s)
        self.assertEqual(c.command_for("qwen"), "echo restart-qwen")
        self.assertEqual(c.command_for("comfy"), "echo restart-comfy")

    def test_empty_command_disables(self):
        s = self.settings()
        s.override({"engine_restart_cmd": "", "comfy_restart_cmd": ""})
        c = RestartController(s)
        self.assertFalse(c.should_restart("qwen", consecutive_failures=99))
        self.assertFalse(c.maybe_restart("qwen", "down", consecutive_failures=99))

    def test_docker_scheme_posts_to_socket(self):
        from switchyard.restart import run_restart_command
        calls = []

        class FakeConn:
            def __init__(self, *a, **k):
                pass

            def request(self, method, path, **k):
                calls.append((method, path))

            def getresponse(self):
                class R:
                    status = 204

                    def read(self, n=-1):
                        return b""
                return R()

            def close(self):
                pass

        with mock.patch("switchyard.restart._UnixHTTPConnection", FakeConn):
            run_restart_command("docker:vllm-qwen")
        self.assertEqual(calls, [("POST", "/containers/vllm-qwen/restart?t=10")])

    def test_shim_posts_restart_via_http_client(self):
        from switchyard.restart import run_restart_command
        calls = []

        class FakeConn:
            def __init__(self, host, port, timeout=60):
                calls.append(("init", host, port))

            def request(self, method, path, body=None, headers=None):
                calls.append((method, path))

            def getresponse(self):
                class R:
                    status = 200

                    def read(self, n=-1):
                        return b'{"restarted":"qwen"}'
                return R()

            def close(self):
                pass

        with mock.patch("switchyard.restart.http.client.HTTPConnection", FakeConn):
            run_restart_command("shim", backend="127.0.0.1:8024")
        self.assertEqual(calls[0], ("init", "127.0.0.1", 8024))
        self.assertEqual(calls[1], ("POST", "/restart"))

    def test_failed_attempt_counts_toward_max(self):
        s = self.settings(restart_backoff_sec=0, restart_max=2)
        c = RestartController(s)

        def boom(cmd):
            raise RuntimeError("curl missing")

        self.assertFalse(c.restart("qwen", "a", runner=boom))
        self.assertFalse(c.restart("qwen", "b", runner=boom))
        # Both failures counted; third is blocked by restart_max.
        self.assertFalse(c.restart("qwen", "c", runner=lambda cmd: None))
        self.assertEqual(len(c._history.get("qwen", [])), 2)

    def test_stuck_restarts_immediately(self):
        s = self.settings(restart_after_failures=99)
        c = RestartController(s)
        calls = []
        self.assertTrue(c.maybe_restart("qwen", "stuck", stuck=True, runner=calls.append))
        self.assertEqual(calls, ["echo restart-qwen"])

    def test_backoff_and_max(self):
        s = self.settings(restart_backoff_sec=10, restart_max=2)
        c = RestartController(s)
        runs = []
        self.assertTrue(c.maybe_restart("qwen", "a", stuck=True, runner=runs.append))
        self.assertFalse(c.maybe_restart("qwen", "b", stuck=True, runner=runs.append))
        self.assertEqual(len(runs), 1)
        # Clear backoff; second restart still allowed under max=2.
        c._last_attempt["qwen"] = 0
        self.assertTrue(c.maybe_restart("qwen", "c", stuck=True, runner=runs.append))
        c._last_attempt["qwen"] = 0
        self.assertFalse(c.maybe_restart("qwen", "d", stuck=True, runner=runs.append),
                         "restart_max should block a third")
        self.assertEqual(len(runs), 2)

    def test_failures_threshold(self):
        s = self.settings(restart_after_failures=3)
        c = RestartController(s)
        runs = []
        self.assertFalse(c.maybe_restart("qwen", "x", consecutive_failures=2, runner=runs.append))
        self.assertTrue(c.maybe_restart("qwen", "x", consecutive_failures=3, runner=runs.append))
        self.assertEqual(len(runs), 1)


class SleepAbortTests(unittest.TestCase):
    def start(self, extra=None):
        self.tmp = tempfile.TemporaryDirectory()
        self.a_state, ha = fake_engine()
        self.b_state, hb = fake_engine()
        _, hc = fake_comfy()
        self.srv = [serve(ha), serve(hb), serve(hc)]
        (_, pa), (_, pb), (_, pc) = self.srv
        self.la, self.lb = free_port(), free_port()
        s = config.Settings(os.path.join(self.tmp.name, "s.json"))
        s.update({"engines": f"a=127.0.0.1:{pa}@{self.la}:1000,b=127.0.0.1:{pb}@{self.lb}:1000",
                  "text_only_engines": "a", "comfy_url": f"http://127.0.0.1:{pc}",
                  "listen_host": "127.0.0.1", "health_interval_sec": 60,
                  "health_timeout_sec": 0.5, "wake_attempts": 1, "wake_backoff_sec": 0,
                  "sleep_attempts": 1, "sleep_backoff_sec": 0,
                  **(extra or {})})
        # Locked fields: override, do not update().
        s.override({"engine_restart_cmd": "", "comfy_restart_cmd": "",
                    **{k: v for k, v in (extra or {}).items()
                       if k in ("engine_restart_cmd", "comfy_restart_cmd",
                                "restart_backoff_sec", "restart_after_failures")}})
        self.arb = Arbiter(s)
        self.arb.start()
        time.sleep(0.4)

    def tearDown(self):
        servers = [s for s, _ in getattr(self, "srv", [])]
        if getattr(self, "arb", None):
            servers.extend(self.arb.servers)
        for srv in servers:
            srv.shutdown()
            srv.server_close()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def chat(self, port, timeout=30):
        return http_json(f"http://127.0.0.1:{port}/v1/chat/completions",
                         {"messages": [{"role": "user", "content": "hi"}]}, timeout=timeout)

    def test_sleep_failure_aborts_switch_instead_of_waking(self):
        """If the victim cannot sleep, do not wake the other engine into an OOM."""
        self.start()
        # Wake a first so it is the exclusive owner / victim.
        code, _, _ = self.chat(self.la)
        self.assertEqual(code, 200)
        self.assertFalse(self.arb.sleeping["a"])
        self.a_state["sleep_fails"] = 5
        code_b, body_b, _ = self.chat(self.lb, timeout=10)
        self.assertEqual(code_b, 503)
        self.assertIn("could not sleep", body_b["error"]["message"])
        wake_calls = [c for c in self.b_state["calls"] if c.startswith("/wake_up")]
        self.assertEqual(wake_calls, [], f"b was woken despite sleep failure: {wake_calls}")
        self.assertTrue(self.b_state["sleeping"], "b must stay asleep after aborted switch")
        self.assertIn("a", self.arb.stuck)
        # Target must not be blamed for the victim's sleep failure.
        self.assertNotEqual(self.arb.health["b"]["status"], "unhealthy")

    def test_stuck_triggers_configured_restart(self):
        self.start()
        self.arb.s.override({"engine_restart_cmd": "echo restarted-{name}",
                             "restart_backoff_sec": 0, "restart_after_failures": 99})
        runs = []
        self.arb._soft_recover = mock.Mock(return_value=False)
        self.arb.restarts.maybe_restart = mock.Mock(
            side_effect=lambda name, reason, **kw: runs.append(name) or True)
        self.arb.stuck["a"] = "holding VRAM"
        self.arb._request_restart("a", "test", stuck=True)
        deadline = time.time() + 2
        while time.time() < deadline and not runs:
            time.sleep(0.05)
        self.assertEqual(runs, ["a"])

    def test_soft_recover_skips_hard_restart(self):
        self.start()
        self.arb.s.override({"engine_restart_cmd": "echo restarted-{name}"})
        hard = []
        self.arb._soft_recover = mock.Mock(return_value=True)
        self.arb.restarts.maybe_restart = mock.Mock(
            side_effect=lambda *a, **k: hard.append(1) or True)
        self.arb._request_restart("a", "test", stuck=True)
        deadline = time.time() + 2
        while time.time() < deadline and not self.arb._soft_recover.called:
            time.sleep(0.05)
        time.sleep(0.1)
        self.assertTrue(self.arb._soft_recover.called)
        self.assertEqual(hard, [])

    def test_exclusive_owner_still_wakes_when_asleep(self):
        """External stop can leave owner set while sleeping is True — must re-wake."""
        self.start()
        code, _, _ = self.chat(self.la)
        self.assertEqual(code, 200)
        self.assertEqual(self.arb.state["owner"], "a")
        # Simulate shim parking the container without Switchyard knowing.
        self.arb.sleeping["a"] = True
        self.a_state["sleeping"] = True
        self.a_state["calls"].clear()
        code2, _, _ = self.chat(self.la, timeout=10)
        self.assertEqual(code2, 200)
        wake_calls = [c for c in self.a_state["calls"] if c.startswith("/wake_up")]
        self.assertTrue(wake_calls, "must wake even when still the recorded owner")

    def test_awake_engine_without_an_owner_is_reclaimed(self):
        """It already holds its VRAM; waking it again would wait for what it occupies."""
        self.start()
        self.assertEqual(self.chat(self.la)[0], 200)
        with self.arb.cond:
            self.arb.state["owner"] = None
        self.a_state["calls"].clear()
        self.assertEqual(self.chat(self.la, timeout=10)[0], 200)
        self.assertEqual(self.arb.state["owner"], "a")
        self.assertFalse([c for c in self.a_state["calls"] if c.startswith("/wake_up")])


class HealthRestartTests(unittest.TestCase):
    def test_health_monitor_requests_restart_after_failures(self):
        from switchyard.arbiter_http import health_monitor

        arb = mock.Mock()
        arb.engines = {"a": {}}
        arb.waking = set()
        arb.stuck = {}
        arb.cond = threading.Condition()
        arb.health = {"a": {"status": "unreachable", "last_error": "down",
                            "consecutive_failures": 3, "checked_at": None, "seen_up": True}}
        arb.comfy_health = {"status": "healthy", "last_error": None,
                            "consecutive_failures": 0, "checked_at": None, "seen_up": True}
        arb.state = {"owner": None, "inflight": {"a": 0}}
        arb.s.get = mock.Mock(side_effect=lambda k, *a: {"health_interval_sec": 0.01}.get(k, 0))
        arb.probe_engine_health = mock.Mock(return_value=("unreachable", "down"))
        arb.probe_comfy_health = mock.Mock(return_value=("healthy", None))
        arb.unavailable = mock.Mock(return_value=arb.health["a"])
        calls = []
        arb._request_restart = lambda *a, **k: calls.append((a, k)) or True

        def _record(slot, name, status, err):
            slot["status"] = status
            slot["consecutive_failures"] = slot.get("consecutive_failures", 0) + (0 if status == "healthy" else 1)
            slot["last_error"] = err

        arb._record_health = _record
        arb._release_owner = mock.Mock()

        t = threading.Thread(target=health_monitor, args=(arb,), daemon=True)
        t.start()
        deadline = time.time() + 2
        while time.time() < deadline and not calls:
            time.sleep(0.02)
        self.assertTrue(calls)
        name, why = calls[0][0][0], calls[0][0][1]
        self.assertEqual(name, "a")
        self.assertEqual(why, "down")


class RestartLoadingDeadlockTests(unittest.TestCase):
    """Restart loading claims must not deadlock with a waiting Comfy acquire."""

    def tearDown(self):
        servers = [s for s, _ in getattr(self, "srv", [])]
        if getattr(self, "arb", None):
            servers.extend(self.arb.servers)
        for srv in servers:
            srv.shutdown()
            srv.server_close()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def _arb(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.a_state, ha = fake_engine()
        _, hc = fake_comfy()
        self.srv = [serve(ha), serve(hc)]
        (_, pa), (_, pc) = self.srv
        la = free_port()
        s = config.Settings(os.path.join(self.tmp.name, "s.json"))
        s.update({"engines": f"a=127.0.0.1:{pa}@{la}:1000",
                  "comfy_url": f"http://127.0.0.1:{pc}",
                  "listen_host": "127.0.0.1", "health_interval_sec": 60,
                  "health_timeout_sec": 0.5, "wake_attempts": 1, "wake_backoff_sec": 0,
                  "sleep_attempts": 1, "sleep_backoff_sec": 0})
        s.override({"engine_restart_cmd": "", "comfy_restart_cmd": ""})
        self.arb = Arbiter(s)
        self.arb.comfy_running = lambda: False
        self.arb.is_sleeping("a")
        return self.arb

    def test_restart_loading_does_not_deadlock_with_waiting_comfy(self):
        """Comfy waiting on a restart claim must not block /gpu/loading forever."""
        a = self._arb()
        with a.cond:
            a.state["loading_until"]["a"] = time.time() + 900
            a.state["load_gen"]["a"] += 1
            a._loading_from_restart.add("a")
        t_comfy = threading.Thread(target=a.comfy_acquire, daemon=True)
        t_comfy.start()
        time.sleep(0.3)
        self.assertTrue(t_comfy.is_alive(), "comfy_acquire should be waiting on the claim")
        self.assertGreater(a.state["comfy_waiting"], 0)
        t_load = threading.Thread(target=a.engine_loading, args=("a",), daemon=True)
        t_load.start()
        t_load.join(5)
        self.assertFalse(t_load.is_alive(),
                         "/gpu/loading must return while a Comfy prompt is only waiting")
        a.comfy_release()
        t_comfy.join(5)

    def test_normal_loading_still_waits_for_running_comfy(self):
        a = self._arb()
        with a.cond:
            a.state["comfy_active"] = 1  # already running (not waiting)
        t_load = threading.Thread(target=a.engine_loading, args=("a",), daemon=True)
        t_load.start()
        time.sleep(0.4)
        self.assertTrue(t_load.is_alive(), "normal load must wait for a running prompt")
        with a.cond:
            a.state["comfy_active"] = 0
            a.cond.notify_all()
        t_load.join(5)
        self.assertFalse(t_load.is_alive())

    def test_ordinary_load_does_not_stall_on_comfy_queued_during_claim(self):
        """Comfy acquire that arrives after the claim must not hang require_idle."""
        # Mirrors mid.py: slow sleep_list so acquire queues before unload polls.
        names = ("a", "c")
        self._multi_arb(names)
        self.arb.comfy_running = lambda: self.arb.state["comfy_active"] > 0
        orig_sleep = self.arb._sleep_list

        def slow_sleep(*args, **kwargs):
            time.sleep(0.4)
            return orig_sleep(*args, **kwargs)

        self.arb._sleep_list = slow_sleep
        self.arb.engine_enter("c")
        self.arb.engine_exit("c")
        t_load = threading.Thread(target=self.arb.engine_loading, args=("a",), daemon=True)
        t_load.start()
        time.sleep(0.15)
        t_comfy = threading.Thread(target=self.arb.comfy_acquire, daemon=True)
        t_comfy.start()
        deadline = time.time() + 5
        while time.time() < deadline and self.arb.state["comfy_waiting"] == 0:
            time.sleep(0.05)
        self.assertGreater(self.arb.state["comfy_waiting"], 0, "comfy should be waiting on the load")
        t_load.join(8)
        self.assertFalse(t_load.is_alive(),
                         "ordinary /gpu/loading must finish while Comfy is only waiting")
        with self.arb.cond:
            self.arb.state["loading_until"]["a"] = 0.0
            self.arb.cond.notify_all()
        t_comfy.join(5)
        self.assertFalse(t_comfy.is_alive())
        self.arb.comfy_release()

    def _queue_from_hook_entry(self):
        """Model Comfy /queue as running from hook entry until release (train.py)."""
        prompt = [False]
        self.arb.comfy_running = lambda: prompt[0]

        def run_comfy():
            prompt[0] = True
            self.arb.comfy_acquire()
            time.sleep(0.2)
            self.arb.comfy_release()
            prompt[0] = False

        return prompt, run_comfy

    def test_training_begin_does_not_stall_on_parked_comfy(self):
        """Chat in flight → training_begin → Comfy prompt → chat ends must not hang."""
        names = ("a", "c")
        self._multi_arb(names)
        _, run_comfy = self._queue_from_hook_entry()
        self.arb.engine_enter("c")
        t_train = threading.Thread(target=self.arb.training_begin, args=("x", 60), daemon=True)
        t_train.start()
        time.sleep(0.3)
        threading.Thread(target=run_comfy, daemon=True).start()
        deadline = time.time() + 5
        while time.time() < deadline and self.arb.state["comfy_parked"] == 0:
            time.sleep(0.05)
        self.assertGreater(self.arb.state["comfy_parked"], 0)
        self.arb.engine_exit("c")
        t_train.join(8)
        self.assertFalse(t_train.is_alive(),
                         "training_begin must finish while Comfy is only parked on the lease")
        lease = self.arb.state["training"]["lease"]
        self.arb.training_end(lease)

    def test_ordinary_load_does_not_stall_on_parked_comfy_behind_trainer(self):
        """Ordinary load live → training_begin → Comfy prompt must not hang require_idle."""
        names = ("a", "c")
        self._multi_arb(names)
        _, run_comfy = self._queue_from_hook_entry()
        orig_sleep = self.arb._sleep_list

        def slow_sleep(*args, **kwargs):
            time.sleep(0.5)
            return orig_sleep(*args, **kwargs)

        self.arb._sleep_list = slow_sleep
        self.arb.engine_enter("c")
        self.arb.engine_exit("c")
        t_load = threading.Thread(target=self.arb.engine_loading, args=("a",), daemon=True)
        t_load.start()
        time.sleep(0.2)
        threading.Thread(target=self.arb.training_begin, args=("x", 60), daemon=True).start()
        time.sleep(0.15)
        threading.Thread(target=run_comfy, daemon=True).start()
        deadline = time.time() + 5
        while time.time() < deadline and self.arb.state["comfy_parked"] == 0:
            time.sleep(0.05)
        self.assertGreater(self.arb.state["comfy_parked"], 0)
        t_load.join(8)
        self.assertFalse(t_load.is_alive(),
                         "engine_loading must finish while Comfy is parked behind training")
        with self.arb.cond:
            self.arb.state["loading_until"]["a"] = 0.0
            self.arb.cond.notify_all()

    def test_wake_does_not_stall_on_parked_comfy_behind_trainer(self):
        """Engine switch under way → training_begin → Comfy prompt must not hang wake."""
        names = ("a", "c")
        self._multi_arb(names)
        _, run_comfy = self._queue_from_hook_entry()
        orig_sleep = self.arb._sleep_list
        self.arb.engine_enter("c")
        self.arb.engine_exit("c")

        def slow_sleep(*args, **kwargs):
            time.sleep(0.5)
            return orig_sleep(*args, **kwargs)

        self.arb._sleep_list = slow_sleep
        t_wake = threading.Thread(target=self.arb.engine_enter, args=("a",), daemon=True)
        t_wake.start()
        time.sleep(0.2)
        threading.Thread(target=self.arb.training_begin, args=("x", 60), daemon=True).start()
        time.sleep(0.15)
        threading.Thread(target=run_comfy, daemon=True).start()
        deadline = time.time() + 5
        while time.time() < deadline and self.arb.state["comfy_parked"] == 0:
            time.sleep(0.05)
        self.assertGreater(self.arb.state["comfy_parked"], 0)
        t_wake.join(8)
        self.assertFalse(t_wake.is_alive(),
                         "engine_enter must finish while Comfy is parked behind training")
        try:
            self.arb.engine_exit("a")
        except Exception:
            pass

    def test_require_idle_waits_for_hook_missed_running_prompt(self):
        """require_idle must still wait when /queue is running and nothing is tracked."""
        names = ("a",)
        self._multi_arb(names)
        prompt = [True]
        self.arb.comfy_running = lambda: prompt[0]
        t_load = threading.Thread(target=self.arb.engine_loading, args=("a",), daemon=True)
        t_load.start()
        time.sleep(0.6)
        self.assertTrue(t_load.is_alive(),
                        "load must wait on an untracked running Comfy prompt")
        prompt[0] = False
        t_load.join(5)
        self.assertFalse(t_load.is_alive())

    def _multi_arb(self, names):
        self.tmp = tempfile.TemporaryDirectory()
        handlers = {}
        for name in names:
            _, h = fake_engine()
            handlers[name] = h
        _, hc = fake_comfy()
        self.srv = [serve(handlers[n]) for n in names] + [serve(hc)]
        ports = [p for _, p in self.srv]
        listens = [free_port() for _ in names]
        engines = ",".join(
            f"{n}=127.0.0.1:{ports[i]}@{listens[i]}:1000" for i, n in enumerate(names))
        s = config.Settings(os.path.join(self.tmp.name, "s.json"))
        s.update({"engines": engines, "comfy_url": f"http://127.0.0.1:{ports[-1]}",
                  "listen_host": "127.0.0.1", "health_interval_sec": 60,
                  "health_timeout_sec": 0.5, "wake_attempts": 1, "wake_backoff_sec": 0,
                  "sleep_attempts": 1, "sleep_backoff_sec": 0})
        s.override({"engine_restart_cmd": "", "comfy_restart_cmd": ""})
        self.arb = Arbiter(s)
        self.arb.comfy_running = lambda: False
        for e in names:
            self.arb.is_sleeping(e)
        return self.arb

    def _arm_restart_claims(self, names):
        with self.arb.cond:
            for e in names:
                self.arb.state["loading_until"][e] = time.time() + 900
                self.arb.state["load_gen"][e] += 1
                self.arb._loading_from_restart.add(e)

    def _run_loads_until_done(self, names, *, after_start=None, timeout=25):
        finished = []

        def run_load(name):
            self.arb.engine_loading(name)
            finished.append(name)

        ts = [threading.Thread(target=run_load, args=(e,), daemon=True) for e in names]
        for t in ts:
            t.start()
        time.sleep(0.3)
        if after_start:
            after_start()
        healed = set()
        deadline = time.time() + timeout
        while time.time() < deadline and len(finished) < len(names):
            for e in list(finished):
                if e not in healed:
                    healed.add(e)
                    with self.arb.cond:
                        self.arb.state["loading_until"][e] = 0.0
                        self.arb.cond.notify_all()
            time.sleep(0.05)
        for t in ts:
            t.join(2)
        return finished

    def test_two_restart_claims_do_not_deadlock_each_other(self):
        """Simultaneous health-driven restarts must serialize, not wait forever."""
        names = ("a", "b")
        self._multi_arb(names)
        self._arm_restart_claims(names)
        finished = self._run_loads_until_done(names)
        self.assertCountEqual(finished, list(names))

    def test_three_restart_claims_serialize_without_deadlock(self):
        """Three simultaneous restarts must all finish (two waiters must not deadlock)."""
        names = ("a", "b", "c")
        self._multi_arb(names)
        self._arm_restart_claims(names)
        finished = self._run_loads_until_done(names)
        self.assertCountEqual(finished, list(names))

    def test_two_restarts_waiting_behind_inflight_then_proceed(self):
        """Restarts that both wait on an in-flight request must not deadlock after it ends."""
        names = ("a", "b", "c")
        self._multi_arb(names)
        self.arb.engine_enter("c")
        self._arm_restart_claims(("a", "b"))

        def release():
            time.sleep(0.5)
            self.arb.engine_exit("c")

        threading.Thread(target=release, daemon=True).start()
        finished = self._run_loads_until_done(("a", "b"))
        self.assertCountEqual(finished, ["a", "b"])

    def test_two_restarts_waiting_behind_comfy_then_proceed(self):
        """Restarts that both wait on a running Comfy prompt must not deadlock after release."""
        names = ("a", "b")
        self._multi_arb(names)
        # Running prompt (not merely waiting): count as active without waiting loop.
        with self.arb.cond:
            self.arb.state["comfy_active"] = 1
        self._arm_restart_claims(names)

        def release():
            time.sleep(0.5)
            with self.arb.cond:
                self.arb.state["comfy_active"] = 0
                self.arb.cond.notify_all()

        threading.Thread(target=release, daemon=True).start()
        finished = self._run_loads_until_done(names)
        self.assertCountEqual(finished, list(names))

    def test_entrypoint_before_restart_returns_two_engines(self):
        """Entrypoint may call /gpu/loading before maybe_restart returns — no mutual wait."""
        names = ("a", "b", "c")
        self._multi_arb(names)
        self.arb._soft_recover = lambda n: False
        self.arb._backend_up = lambda n: n in up
        up, done = set(), []

        def cmd(name, *_, **k):
            # Container started and entrypoint called in before the restart cmd returns.
            threading.Thread(target=lambda n=name: (self.arb.engine_loading(n), done.append(n)),
                             daemon=True).start()
            time.sleep(0.3)
            return True

        self.arb.restarts.should_restart = lambda *a, **k: True
        self.arb.restarts.maybe_restart = cmd
        self.arb.engine_enter("c")
        self.arb._request_restart("a", "x", stuck=True)
        self.arb._request_restart("b", "x", stuck=True)
        time.sleep(0.8)
        self.arb.engine_exit("c")
        healed = set()
        deadline = time.time() + 10
        while time.time() < deadline and len(done) < 2:
            for e in list(done):
                if e not in healed:
                    healed.add(e)
                    with self.arb.cond:
                        self.arb.state["loading_until"][e] = 0.0
                        self.arb.cond.notify_all()
            time.sleep(0.05)
        self.assertCountEqual(done, ["a", "b"],
                              f"deadlocked: done={done} loading={self.arb.loading_engines()} "
                              f"flags={self.arb._loading_from_restart}")

    def test_late_restart_flag_during_live_load_keeps_serialization(self):
        """If a already claimed via entrypoint, gen_before skips re-flagging; peers wait."""
        names = ("a", "b")
        self._multi_arb(names)
        self.arb._soft_recover = lambda n: False
        self.arb._backend_up = lambda n: False
        cmd_done = threading.Event()

        def cmd(name, *_, **k):
            threading.Thread(target=self.arb.engine_loading, args=(name,), daemon=True).start()
            time.sleep(0.3)
            return True

        self.arb.restarts.should_restart = lambda *a, **k: True
        self.arb.restarts.maybe_restart = cmd

        def request():
            self.arb._request_restart("a", "x", stuck=True)
            cmd_done.set()

        threading.Thread(target=request, daemon=True).start()
        deadline = time.time() + 5
        while time.time() < deadline:
            if (time.time() < self.arb.state["loading_until"]["a"]
                    and "a" not in self.arb._loading_from_restart):
                break
            time.sleep(0.05)
        self.assertTrue(cmd_done.wait(5), "restart command should have returned")
        # Entrypoint claimed first — gen_before guard must not re-add the flag.
        self.assertNotIn("a", self.arb._loading_from_restart)
        with self.arb.cond:
            self.arb.state["loading_until"]["b"] = time.time() + 900
            self.arb._loading_from_restart.add("b")
        t_b = threading.Thread(target=self.arb.engine_loading, args=("b",), daemon=True)
        t_b.start()
        time.sleep(0.5)
        self.assertTrue(t_b.is_alive(), "b must wait on a's live load, not run in parallel")
        with self.arb.cond:
            self.arb.state["loading_until"]["a"] = 0.0
            self.arb.cond.notify_all()
        t_b.join(5)
        self.assertFalse(t_b.is_alive())

    def test_two_waiters_for_same_engine_renew_when_first_goes_live(self):
        """Second /gpu/loading for a must renew after the first claims, not wait on Comfy."""
        # Mirrors heal2.py dup_late: two waiters + queued Comfy behind an in-flight request.
        names = ("a", "b", "c")
        self._multi_arb(names)
        self.arb._soft_recover = lambda n: False
        up = set()
        self.arb._backend_up = lambda n: n in up
        done, comfy_done = [], []

        def load():
            self.arb.engine_loading("a")
            done.append("a")
            # Simulate healthy so on_backend_ready clears the claim for Comfy.
            time.sleep(0.05)
            up.add("a")
            self.arb.on_backend_ready("a")

        def cmd(name, *_, **k):
            threading.Thread(target=load, daemon=True).start()
            threading.Thread(target=load, daemon=True).start()
            time.sleep(0.3)
            return True

        self.arb.restarts.should_restart = lambda *a, **k: True
        self.arb.restarts.maybe_restart = cmd
        self.arb.engine_enter("c")
        self.arb._request_restart("a", "x", stuck=True)
        time.sleep(0.8)
        threading.Thread(target=lambda: (self.arb.comfy_acquire(), comfy_done.append(1)),
                         daemon=True).start()
        time.sleep(0.4)
        self.assertGreater(self.arb.state["comfy_waiting"], 0)
        self.arb.engine_exit("c")
        deadline = time.time() + 10
        while time.time() < deadline and (len(done) < 2 or not comfy_done):
            time.sleep(0.05)
        self.assertEqual(len(done), 2, f"second waiter hung: done={done} "
                         f"waiting={self.arb.state['comfy_waiting']} "
                         f"loading={self.arb.loading_engines()}")
        self.assertTrue(comfy_done, "Comfy must get the GPU after both loads renew/finish")
        self.arb.comfy_release()


class TrainingComfyRaceTests(unittest.TestCase):
    """training_begin must wait for waiting Comfy acquires (real queue behaviour)."""

    def tearDown(self):
        servers = [s for s, _ in getattr(self, "srv", [])]
        if getattr(self, "arb", None):
            servers.extend(self.arb.servers)
        for srv in servers:
            srv.shutdown()
            srv.server_close()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def test_training_waits_for_queued_comfy_when_queue_shows_running(self):
        self.tmp = tempfile.TemporaryDirectory()
        st, h = fake_engine()
        _, hc = fake_comfy()
        self.srv = [serve(h), serve(hc)]
        (_, pa), (_, pc) = self.srv
        la = free_port()
        s = config.Settings(os.path.join(self.tmp.name, "s.json"))
        s.update({"engines": f"a=127.0.0.1:{pa}@{la}:1000",
                  "comfy_url": f"http://127.0.0.1:{pc}",
                  "listen_host": "127.0.0.1", "health_interval_sec": 60,
                  "health_timeout_sec": 0.5, "wake_attempts": 1, "wake_backoff_sec": 0,
                  "sleep_attempts": 1, "sleep_backoff_sec": 0})
        s.override({"engine_restart_cmd": "", "comfy_restart_cmd": ""})
        self.arb = Arbiter(s)
        # Match ComfyUI: /queue reports running from before acquire until release.
        self.arb.comfy_running = lambda: self.arb.state["comfy_active"] > 0
        self.arb.is_sleeping("a")
        self.arb.engine_enter("a")
        got = {}
        t_comfy = threading.Thread(target=self.arb.comfy_acquire, daemon=True)
        t_comfy.start()
        time.sleep(0.3)
        self.assertGreater(self.arb.state["comfy_waiting"], 0)

        def train():
            got["lease"] = self.arb.training_begin("x", 60)

        t_train = threading.Thread(target=train, daemon=True)
        t_train.start()
        time.sleep(0.4)
        # Training must still be waiting — not inside comfy_unload while switching.
        self.assertTrue(t_train.is_alive())
        self.assertFalse(got, "training must not finish while a Comfy claim is waiting")
        self.arb.engine_exit("a")
        # Comfy can proceed once the chat request ends; then training after release.
        t_comfy.join(8)
        self.assertFalse(t_comfy.is_alive())
        self.arb.comfy_release()
        t_train.join(8)
        self.assertIn("lease", got)
        self.assertEqual(self.arb.state["owner"], "training")
        self.assertEqual(self.arb.state["comfy_active"], 0)


class RecomputeVictimDrainTests(unittest.TestCase):
    """After a Comfy yield, recomputed victims must drain before sleep."""

    def tearDown(self):
        servers = [s for s, _ in getattr(self, "srv", [])]
        if getattr(self, "arb", None):
            servers.extend(self.arb.servers)
        for srv in servers:
            srv.shutdown()
            srv.server_close()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def test_recompute_wake_plan_drains_inflight_victims(self):
        self.tmp = tempfile.TemporaryDirectory()
        states = {}
        handlers = {}
        for name in ("a", "b"):
            st, h = fake_engine()
            states[name] = st
            handlers[name] = h
        _, hc = fake_comfy()
        self.srv = [serve(handlers["a"]), serve(handlers["b"]), serve(hc)]
        (_, pa), (_, pb), (_, pc) = self.srv
        la, lb = free_port(), free_port()
        s = config.Settings(os.path.join(self.tmp.name, "s.json"))
        s.update({"engines": f"a=127.0.0.1:{pa}@{la}:1000,b=127.0.0.1:{pb}@{lb}:1000",
                  "comfy_url": f"http://127.0.0.1:{pc}",
                  "listen_host": "127.0.0.1", "health_interval_sec": 60,
                  "health_timeout_sec": 0.5, "wake_attempts": 1, "wake_backoff_sec": 0,
                  "sleep_attempts": 1, "sleep_backoff_sec": 0})
        s.override({"engine_restart_cmd": "", "comfy_restart_cmd": ""})
        self.arb = Arbiter(s)
        self.arb.comfy_running = lambda: False
        for e in ("a", "b"):
            self.arb.is_sleeping(e)
        # a is awake with an in-flight request (as after Comfy yields and a wins).
        self.arb.sleeping["a"] = False
        self.arb.state["owner"] = "a"
        self.arb.state["inflight"]["a"] = 1
        self.arb.state["switching"] = "b"
        done = threading.Event()
        result = {}

        def recompute():
            result["victims"] = self.arb._recompute_wake_plan("b")
            done.set()

        t = threading.Thread(target=recompute, daemon=True)
        t.start()
        time.sleep(0.3)
        self.assertFalse(done.is_set(), "must wait while victim a still has inflight")
        with self.arb.cond:
            self.arb.state["inflight"]["a"] = 0
            self.arb.cond.notify_all()
        self.assertTrue(done.wait(5))
        victims, _, _ = result["victims"]
        self.assertIn("a", victims)


class StuckUnavailableTests(unittest.TestCase):
    def tearDown(self):
        servers = [s for s, _ in getattr(self, "srv", [])]
        if getattr(self, "arb", None):
            servers.extend(self.arb.servers)
        for srv in servers:
            srv.shutdown()
            srv.server_close()
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def test_stuck_engine_is_unavailable(self):
        self.tmp = tempfile.TemporaryDirectory()
        st, h = fake_engine()
        _, hc = fake_comfy()
        self.srv = [serve(h), serve(hc)]
        (_, pa), (_, pc) = self.srv
        la = free_port()
        s = config.Settings(os.path.join(self.tmp.name, "s.json"))
        s.update({"engines": f"a=127.0.0.1:{pa}@{la}:1000",
                  "comfy_url": f"http://127.0.0.1:{pc}",
                  "listen_host": "127.0.0.1", "health_interval_sec": 60,
                  "health_timeout_sec": 0.5})
        s.override({"engine_restart_cmd": "", "comfy_restart_cmd": ""})
        self.arb = Arbiter(s)
        self.arb.is_sleeping("a")
        self.arb.stuck["a"] = "a is corrupted after a failed wake"
        self.arb.corrupted.add("a")
        snap = self.arb.unavailable("a")
        self.assertIsNotNone(snap)
        self.assertEqual(snap["status"], "unhealthy")
        self.assertIn("corrupted", snap["last_error"])


if __name__ == "__main__":
    unittest.main()
