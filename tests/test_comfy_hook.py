"""ComfyUI gpu_arbiter hook: execute_async + fail-closed on 503."""
from __future__ import annotations

import asyncio
import os
import sys
import types
import unittest
from unittest import mock


HOOK_PATH = os.path.join(
    os.path.dirname(__file__), "..", "comfyui_node", "gpu_arbiter", "__init__.py")


class PromptRun:
    """Minimal stand-in for execution.PromptRun (ComfyUI worker contract)."""

    def __init__(self, prompt_id, client_id):
        self.prompt_id = prompt_id
        self.client_id = client_id
        self.success = True
        self.status_messages = []
        self.history_result = {}


def _load_hook(with_async=True):
    """Import a fresh copy of the hook against a stub `execution` module."""
    # Drop any prior import so re-hooking runs.
    for name in list(sys.modules):
        if name == "comfyui_node.gpu_arbiter" or name.endswith("gpu_arbiter"):
            del sys.modules[name]
        if name == "gpu_arbiter" or name.endswith(".gpu_arbiter"):
            del sys.modules[name]

    class PromptExecutor:
        def execute(self, *a, **k):
            return {"ok": "sync", "args": a}

        if with_async:
            async def execute_async(self, *a, **k):
                return {"ok": "async", "args": a}

    execution = types.ModuleType("execution")
    execution.PromptExecutor = PromptExecutor
    execution.PromptRun = PromptRun
    sys.modules["execution"] = execution

    import importlib.util
    spec = importlib.util.spec_from_file_location("gpu_arbiter_under_test", HOOK_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, PromptExecutor


class ComfyHookTests(unittest.TestCase):
    def tearDown(self):
        sys.modules.pop("execution", None)
        sys.modules.pop("gpu_arbiter_under_test", None)

    def test_hooks_execute_async_when_present(self):
        mod, PE = _load_hook(with_async=True)
        self.assertTrue(getattr(PE.execute_async, "_gpu_arbiter", False))
        self.assertTrue(getattr(PE.execute, "_gpu_arbiter", False))

    def test_async_acquire_then_release(self):
        mod, PE = _load_hook(with_async=True)
        posts = []

        def fake_post(path, timeout):
            posts.append(path)

        with mock.patch.object(mod, "_post", side_effect=fake_post):
            result = asyncio.run(PE().execute_async("prompt", "pid-1", {"client_id": "c1"}))
        self.assertEqual(result["ok"], "async")
        self.assertEqual(posts, ["/gpu/acquire", "/gpu/release"])

    def test_async_503_returns_failed_promptrun_without_running_prompt(self):
        mod, PE = _load_hook(with_async=True)
        import urllib.error

        def boom(path, timeout):
            raise urllib.error.HTTPError(
                path, 503, "no", hdrs=mock.Mock(get=lambda *a: "0"), fp=None)

        with mock.patch.object(mod, "_post", side_effect=boom):
            with mock.patch.object(mod, "RETRIES", 0):
                with mock.patch.object(mod, "time") as t:
                    t.sleep = lambda s: None
                    result = asyncio.run(
                        PE().execute_async("prompt", "pid-503", {"client_id": "c503"}))
        self.assertIsInstance(result, PromptRun)
        self.assertFalse(result.success)
        self.assertEqual(result.prompt_id, "pid-503")
        self.assertEqual(result.client_id, "c503")
        self.assertIsInstance(result.history_result, dict)
        self.assertIn("outputs", result.history_result)
        self.assertTrue(result.status_messages)
        self.assertEqual(result.status_messages[0][0], "execution_error")

    def test_connection_refused_fail_open(self):
        mod, PE = _load_hook(with_async=True)

        def boom(path, timeout):
            raise ConnectionRefusedError("down")

        with mock.patch.object(mod, "_post", side_effect=boom):
            result = asyncio.run(PE().execute_async("prompt", "pid-2", {}))
        self.assertEqual(result["ok"], "async")

    def test_timeout_does_not_fail_open(self):
        mod, PE = _load_hook(with_async=True)

        def boom(path, timeout):
            raise TimeoutError("timed out")

        with mock.patch.object(mod, "_post", side_effect=boom):
            with mock.patch.object(mod, "RETRIES", 0):
                with mock.patch.object(mod, "time") as t:
                    t.sleep = lambda s: None
                    result = asyncio.run(PE().execute_async("prompt", "pid-t", {}))
        self.assertIsInstance(result, PromptRun)
        self.assertFalse(result.success)


if __name__ == "__main__":
    unittest.main()
