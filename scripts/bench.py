#!/usr/bin/env python3
"""Benchmark the arbiter hot paths: decision latency, HTTP proxy latency, cache effects.

Stdlib only, like the rest of switchyard. Spin up fake engines/ComfyUI in-process,
then measure:

  decision   arbiter.engine_enter/exit bookkeeping (no backend HTTP)
  http       end-to-end GET /v1/models through the arbiter's proxy handler
             (proxy overhead = proxied time minus fake-backend time)
  cache      backend health probes with a live backend: the second pass should be
             near-free when the backends cache their probes (TTL caching)

Usage: python3 scripts/bench.py [--runs N] [--json out.json]

Prints a small table; with --json also writes machine-readable results.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
if not (_ROOT / "switchyard").is_dir():  # running from a copy elsewhere
    _ROOT = __import__("pathlib").Path("/home/emul/.t3/worktrees/switchyard/t3-669326ad-a6894ae56a3cc6b9")
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "tests"))

from switchyard import analytics, config  # noqa: E402
from switchyard.arbiter import Arbiter  # noqa: E402
from switchyard.httputil import Server  # noqa: E402
from _ports import free_port  # noqa: E402


class FakeBackend(BaseHTTPRequestHandler):
    """Stands in for vLLM/ComfyUI: fixed-latency endpoints, no GPU."""

    LATENCY_S = 0.002  # per-request simulated latency

    def log_message(self, *a):  # quiet
        pass

    def _respond(self):
        time.sleep(self.LATENCY_S)
        raw = json.dumps({"data": [], "devices": [{"type": "cuda", "name": "cuda:0 Fake",
                                                  "vram_free": 8 * 2**30,
                                                  "vram_total": 24 * 2**30}],
                          "queue_running": [], "queue_pending": []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    do_GET = do_POST = do_PUT = _respond


def serve(handler_cls) -> tuple[ThreadingHTTPServer, int]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    srv.daemon_threads = True
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


def timed(fn, n: int) -> dict:
    """Run fn n times; return ms stats of per-call latency."""
    samples = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000)
    return {"runs": n, "mean_ms": round(statistics.fmean(samples), 3),
            "p50_ms": round(statistics.median(samples), 3),
            "p95_ms": round(sorted(samples)[max(0, int(0.95 * len(samples)) - 1)], 3),
            "min_ms": round(min(samples), 3)}


def curator_bench(workdir: str) -> dict:
    """Time a full curator run (8 files) at concurrency 1 and 4."""
    import sys as _sys
    tests = str(_ROOT / "tests")
    if tests not in _sys.path:
        _sys.path.insert(0, tests)
    import test_curator as tc
    from switchyard.curator import Curator
    from switchyard.hub import Hub

    # Charge a little latency per HTTP round trip so I/O-bound parallelism shows up.
    tc.FakeComfy.LATENCY_S = 0.004
    tc.FakeLLM.LATENCY_S = 0.004

    comfy, cport = tc.serve(tc.FakeComfy)
    llm, lport = tc.serve(tc.FakeLLM)
    tc.FakeLLM.calls = []
    root = Path(workdir) / "hubbench"
    (root / "models").mkdir(parents=True)
    (root / "models" / "flux2-klein.md").write_text(tc.KLEIN_GUIDE)
    s = config.Settings(Path(workdir) / "hubbench-settings.json")
    s.override({"hub_dir": str(root), "comfy_url": f"http://127.0.0.1:{cport}",
                "curator_llm_url": f"http://127.0.0.1:{lport}/v1", "curator_online": False})
    hub = Hub(s)
    out = {"workers": 4}
    try:
        for key, workers in (("sequential_s", 1), ("parallel_s", 4)):
            s.override({"curator_concurrency": workers})
            hub.curator = Curator(s, hub)
            for attempt in range(3):
                hub.scan(force=True)
                hub._inv, hub._inv_at = None, 0.0  # the fake server can drop a keep-alive conn
                t0 = time.perf_counter()
                try:
                    rep = hub.curator.run(limit=0)
                    break
                except RuntimeError as e:
                    if attempt == 2 or "inventory" not in str(e):
                        raise
            out[key] = round(time.perf_counter() - t0, 3)
            assert not rep["errors"], rep["errors"]
        out["speedup"] = round(out["sequential_s"] / max(out["parallel_s"], 1e-6), 2)
    finally:
        comfy.shutdown()
        llm.shutdown()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--json", help="write results here")
    args = ap.parse_args()

    tmp = tempfile.TemporaryDirectory()
    engine_srv, pe = serve(FakeBackend)
    comfy_srv, pc = serve(FakeBackend)
    listen = free_port()  # arbiter binds its own listener after we pick the port

    s = config.Settings(f"{tmp.name}/s.json")
    s.update({"engines": f"a=127.0.0.1:{pe}@{listen}:1000:20000",
              "comfy_url": f"http://127.0.0.1:{pc}", "listen_host": "127.0.0.1",
              "gpu_probe": "comfy", "sleep_level": 1, "ram_reserve_mb": 4096,
              "health_interval_sec": 0.1})
    arb = Arbiter(s)
    quiet = contextlib.redirect_stdout(open(os.devnull, "w"))
    quiet.__enter__()  # the arbiter logs startup lines; keep the table clean
    arb.start()
    time.sleep(0.3)

    results: dict = {"runs": args.runs}
    try:
        # ---------------------------------------------------- decision loop
        # engine_enter with no other occupants: the resident fast path is pure
        # bookkeeping (owner, inflight counters) under the condition lock.
        arb.sleeping["a"] = False
        arb.state["owner"] = "a"

        def decision_once():
            arb.engine_enter("a")
            arb.engine_exit("a")

        results["decision"] = timed(decision_once, args.runs)

        # ---------------------------------------------------- HTTP proxy path
        port = arb.servers[0].server_address[1]
        base = f"http://127.0.0.1:{port}"

        def via_proxy():
            with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as r:
                r.read()

        results["http_proxy"] = timed(via_proxy, args.runs)

        def direct():
            with urllib.request.urlopen(f"http://127.0.0.1:{pe}/v1/models", timeout=10) as r:
                r.read()

        results["http_direct"] = timed(direct, args.runs)

        # ---------------------------------------------------- backend probes
        # probe_health hits the backend every time; is_sleeping is TTL-cached, so
        # repeated calls within the TTL should be near-free.
        results["probe_cold"] = timed(lambda: arb.probe_engine_health("a"), 20)
        results["probe_warm"] = timed(lambda: arb.probe_engine_health("a"), 20)
        backend = arb.ctl["a"]
        results["sleep_probe_cold"] = timed(lambda: backend.is_sleeping(), 50)
        results["sleep_probe_cached"] = timed(lambda: backend.is_sleeping(), 50)
        results["sleep_probe_uncached"] = timed(
            lambda: backend.__class__(backend.host, backend.port, ttl_sec=0).is_sleeping(), 50)

        # ---------------------------------------------------- curator run
        # Same guide run at concurrency 1 vs 4 against a fake ComfyUI + LLM that
        # each charge a small per-request latency: the parallel run should finish
        # sooner when several files are due.
        results["curator"] = curator_bench(tmp.name)
    finally:
        analytics.reset()
        quiet.__exit__(None, None, None)
        for srv in (engine_srv, comfy_srv, *arb.servers):
            srv.shutdown()
            srv.server_close()
        tmp.cleanup()

    print(f"{'metric':<24}{'runs':>6}{'mean ms':>10}{'p50 ms':>10}{'p95 ms':>10}")
    for name in ("decision", "http_proxy", "http_direct", "probe_cold", "probe_warm",
                 "sleep_probe_cold", "sleep_probe_cached", "sleep_probe_uncached"):
        r = results[name]
        print(f"{name:<24}{r['runs']:>6}{r['mean_ms']:>10}{r['p50_ms']:>10}{r['p95_ms']:>10}")
    cur = results["curator"]
    print(f"\ncurator run (8 files, fake LLM + ComfyUI): sequential {cur['sequential_s']}s, "
          f"parallel(x{cur['workers']}) {cur['parallel_s']}s -> {cur['speedup']}x")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())