"""Client attribution: naming programs, tracking requests, and the status/CLI output."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from switchyard import config
from switchyard.arbiter import Arbiter
from switchyard.attribution import Call, ClientTracker, Peer, ProcLookup, agent_name, clean, program_name
from switchyard.ctl import format_clients
from switchyard.httputil import Handler
from test_switchyard import fake_comfy, fake_engine, get, serve, wait_until


class NameTests(unittest.TestCase):
    def test_program_name(self):
        for argv, want in [
            (["/usr/bin/hermes", "--serve"], "hermes"),
            (["python3", "/opt/hermes/main.py"], "hermes"),
            (["/usr/bin/python3.12", "-u", "bot.py", "--api-key", "sk-secret"], "bot"),
            (["python3", "-X", "dev", "-m", "switchyard.tray"], "switchyard"),
            (["python", "/usr/local/bin/uvicorn", "open_webui.main:app", "--host", "0.0.0.0"], "open_webui"),
            (["python", "/usr/bin/gunicorn", "--bind", "localhost:8000"], "gunicorn"),
            (["node", "/srv/chat/dist/index.js"], "chat"),
            (["python3", "-c", "print('sk-secret')"], "python3"),
            (["python3"], "python3"),
            (["python3", "main.py"], "main"),
        ]:
            with self.subTest(argv=argv):
                self.assertEqual(program_name(argv), want)
        self.assertEqual(program_name(["nginx: worker process"], "nginx\n"), "nginx")
        self.assertEqual(program_name([], ""), "unknown")

    def test_agent_name_and_clean(self):
        self.assertEqual(agent_name("OpenAI/Python 1.55.0"), "OpenAI/Python")
        self.assertEqual(agent_name("python-requests/2.31.0"), "python-requests")
        self.assertEqual(agent_name("Mozilla/5.0 (X11; Linux) Chrome/140"), "browser")
        self.assertEqual(agent_name(None), "")
        self.assertEqual(clean("  a\x1b[31m\r\nb  "), "a [31m b")
        self.assertEqual(len(clean("x" * 500)), 64)


class FakeLookup:
    def __init__(self, result=None):
        self.result, self.gate, self.calls = result, threading.Event(), 0
        self.gate.set()

    def find(self, *a):
        self.calls += 1
        self.gate.wait(5)
        return self.result


class TrackerTests(unittest.TestCase):
    def test_waiting_active_then_recent(self):
        t = ClientTracker(FakeLookup({"name": "hermes", "pid": 7, "container": None}))
        peer = Peer("127.0.0.1", 1, 2)
        call = t.enter("qwen", peer, {"User-Agent": "curl/8"})
        self.assertTrue(wait_until(lambda: peer.resolved))
        row, = t.view("qwen")
        self.assertEqual((row["name"], row["pid"], row["waiting"], row["active"]), ("hermes", 7, 1, 0))
        self.assertEqual(row["agent"], "curl")
        t.serve(call)
        self.assertEqual(t.view("qwen")[0]["active"], 1)
        t.exit(call)
        row, = t.view("qwen")
        self.assertEqual((row["active"], row["waiting"], row["requests"]), (0, 0, 1))
        self.assertEqual(t.view("vision"), [])

    def test_request_finished_before_lookup_is_filed_under_the_program(self):
        look = FakeLookup({"name": "hermes", "pid": 7, "container": None})
        look.gate.clear()
        t = ClientTracker(look)
        peer = Peer("127.0.0.1", 1, 2)
        call = t.enter("qwen", peer, {"User-Agent": "curl/8"})
        t.serve(call)
        self.assertEqual(t.view("qwen")[0]["name"], "curl")  # named by agent meanwhile
        t.exit(call)
        look.gate.set()
        self.assertTrue(wait_until(lambda: t.view("qwen")))
        self.assertEqual([r["name"] for r in t.view("qwen")], ["hermes"])

    def test_keepalive_connection_is_looked_up_once(self):
        look = FakeLookup(None)
        t, peer = ClientTracker(look), Peer("192.0.2.9", 1, 2)
        for _ in range(3):
            call = t.enter("qwen", peer, {})
            t.serve(call)
            t.exit(call)
        self.assertTrue(wait_until(lambda: t.view("qwen") and t.view("qwen")[0]["requests"] == 3))
        self.assertEqual(look.calls, 1)
        self.assertEqual(t.view("qwen")[0]["name"], "192.0.2.9")

    def test_refused_request_is_not_a_user_and_old_rows_expire(self):
        t = ClientTracker(FakeLookup(None))
        peer = Peer("127.0.0.1", 1, 2)
        t.exit(t.enter("qwen", peer, {"User-Agent": "a"}))
        self.assertEqual(t.view("qwen"), [])
        self.assertTrue(wait_until(lambda: peer.resolved))
        call = t.enter("qwen", peer, {"User-Agent": "a"})
        t.serve(call)
        t.exit(call)
        self.assertEqual(len(t.view("qwen")), 1)
        t._recent["qwen"][("a", "")]["last"] -= 10_000
        self.assertEqual(t.view("qwen"), [])

    def test_header_wins(self):
        peer = Peer("127.0.0.1", 1, 2)
        peer.program = {"name": "envoy", "pid": 3, "container": None}
        self.assertEqual(Call("q", peer, {"X-Switchyard-Client": "my app"}).identity()["name"], "my app")
        self.assertEqual(Call("q", peer, {"X-Title": "Cline"}).identity()["source"], "header")
        self.assertEqual(Call("q", peer, {}).identity()["name"], "envoy")


CLIENT = """
import sys, urllib.request
urllib.request.urlopen(urllib.request.Request(sys.argv[1], data=b"{}", method="POST"), timeout=30).read()
"""


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.engine, eh = fake_engine()
        comfy, ch = fake_comfy()
        self.srvs = []
        (es, ep), (cs, cp) = serve(eh), serve(ch)
        self.tmp = tempfile.TemporaryDirectory()
        s = config.Settings(Path(self.tmp.name) / "settings.json")
        s.update({"engines": [{"name": "qwen", "backend": f"127.0.0.1:{ep}", "listen": 1, "free_mb": 1000}],
                  "comfy_url": f"http://127.0.0.1:{cp}"})
        self.arb = Arbiter(s)
        self.arb.sleeping["qwen"] = True
        fs, fp = serve(self.arb.make_handler("qwen"))
        self.url = f"http://127.0.0.1:{fp}"
        self.srvs = [es, cs, fs]

    def tearDown(self):
        if self.engine["hold"]:
            self.engine["hold"].set()
        for s in self.srvs:
            s.shutdown()
            s.server_close()
        self.tmp.cleanup()

    def rows(self):
        return self.arb.status()["engines"]["qwen"]["clients"]

    @unittest.skipUnless(ProcLookup().available, "needs Linux /proc")
    def test_names_a_real_process_while_it_is_served(self):
        self.engine["hold"] = threading.Event()
        script = Path(self.tmp.name) / "my_chatbot.py"
        script.write_text(CLIENT)
        proc = subprocess.Popen([sys.executable, str(script), self.url + "/v1/chat/completions"])
        try:
            self.assertTrue(wait_until(lambda: any(r["name"] == "my_chatbot" and r["active"]
                                                   for r in self.rows()), 15), self.rows())
            row, = self.rows()
            self.assertEqual((row["pid"], row["source"]), (proc.pid, "process"))
            # The unauthenticated engine port does not name programs.
            self.assertNotIn("clients", get(self.url + "/gpu/status")["engines"]["qwen"])
        finally:
            self.engine["hold"].set()
            self.assertEqual(proc.wait(15), 0)
        self.assertTrue(wait_until(lambda: self.rows()[0]["active"] == 0))
        self.assertEqual(self.rows()[0]["requests"], 1)

    def test_failed_wake_leaves_no_client_behind(self):
        def refuse(engine):
            raise RuntimeError("no")
        self.arb.engine_enter = refuse
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=b"{}", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(cm.exception.code, 503)
        cm.exception.close()
        self.assertTrue(wait_until(lambda: self.rows() == []))


class DockerNameTests(unittest.TestCase):
    def test_container_ip_is_named_from_the_docker_socket(self):
        import socketserver

        class H(Handler):
            def address_string(self):
                return "unix"

            def do_GET(self):  # noqa: N802
                self.send_json(200, [{"Id": "a" * 64, "Names": ["/open-webui"], "NetworkSettings":
                                      {"Networks": {"bridge": {"IPAddress": "198.51.100.7"}}}}])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "docker.sock")
            with socketserver.ThreadingUnixStreamServer(path, H) as srv:
                threading.Thread(target=srv.serve_forever, daemon=True).start()
                look = ProcLookup(lambda: path)
                self.assertEqual(look.find("198.51.100.7", 1, 2)["name"], "open-webui")
                self.assertIsNone(look.find("198.51.100.8", 1, 2))
                srv.shutdown()
        self.assertIsNone(ProcLookup(lambda: "/nonexistent").find("198.51.100.7", 1, 2))


class CtlClientsTests(unittest.TestCase):
    def test_format(self):
        self.assertIn("No program", format_clients({"engines": {"qwen": {"state": "asleep"}}}))
        text = format_clients({"engines": {"qwen": {"state": "awake", "clients": [
            {"name": "hermes", "active": 2, "waiting": 1, "busy_sec": 4.2, "requests": 9, "pid": 7},
            {"name": "curl", "active": 0, "waiting": 0, "last_seen_sec": 75, "address": "192.0.2.1"}]}}})
        for want in ("2 active, 1 waiting (4s)", "hermes", "1m 15s ago", "192.0.2.1"):
            self.assertIn(want, text)


if __name__ == "__main__":
    unittest.main()
