"""Switchyard GPU arbiter hook for ComfyUI.

Before a prompt executes, POST /gpu/acquire puts every vLLM engine to sleep (waiting
for in-flight requests to finish). After it finishes, POST /gpu/release lets the
engines take the GPU back; Switchyard then calls ComfyUI's /free to unload models.

ComfyUI (2024-12+) drives prompts through PromptExecutor.execute_async. Older builds
use execute. This hook wraps whichever the worker actually calls.

If Switchyard is unreachable (connection refused), ComfyUI runs normally (fail-open).
If Switchyard refuses the acquire (HTTP 503), or other errors persist, the prompt is
marked failed via execution.PromptRun without raising into the worker loop (raising
from execute_async exits the worker).

GPU_ARBITER_URL: any engine port of Switchyard (default http://host.docker.internal:8000).
GPU_ARBITER_ACQUIRE_RETRIES: how many times to retry a 503 (default 6).
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
import urllib.error
import urllib.request

import execution

ARBITER = os.environ.get("GPU_ARBITER_URL", "http://host.docker.internal:8000").rstrip("/")
RETRIES = int(os.environ.get("GPU_ARBITER_ACQUIRE_RETRIES", "6"))
log = logging.getLogger("gpu_arbiter")


def _post(path, timeout):
    req = urllib.request.Request(f"{ARBITER}{path}", data=b"{}", method="POST",
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=timeout).read()


def _is_connection_refused(exc: BaseException) -> bool:
    if isinstance(exc, ConnectionRefusedError):
        return True
    reason = getattr(exc, "reason", None)
    if isinstance(reason, ConnectionRefusedError):
        return True
    msg = str(reason if reason is not None else exc).lower()
    return "connection refused" in msg or "errno 111" in msg


def _acquire() -> bool:
    """POST /gpu/acquire. True if claimed; False only on connection refused (fail-open).

    Raises RuntimeError after retrying HTTP 503 refusals (engines would not sleep).
    Timeouts and other errors also raise after retries — they must not fail-open, or
    the prompt would run without a GPU claim.
    """
    last: BaseException | None = None
    for i in range(RETRIES + 1):
        try:
            _post("/gpu/acquire", timeout=1800)
            return True
        except urllib.error.HTTPError as e:
            if e.code != 503:
                log.warning("gpu_arbiter: acquire skipped (HTTP %s)", e.code)
                return False
            last = e
            # Do not sleep after the final attempt — nothing left to wait for.
            if i >= RETRIES:
                break
            wait = min(60.0, float(e.headers.get("Retry-After") or 5) * (2 ** i))
            log.warning("gpu_arbiter: acquire refused (HTTP 503); retry in %.0fs", wait)
            time.sleep(wait)
        except Exception as e:
            if _is_connection_refused(e):
                log.warning("gpu_arbiter: acquire skipped (%s)", e)
                return False
            last = e
            if i >= RETRIES:
                break
            wait = min(60.0, 5.0 * (2 ** i))
            log.warning("gpu_arbiter: acquire error (%s); retry in %.0fs", e, wait)
            time.sleep(wait)
    raise RuntimeError(f"gpu_arbiter: Switchyard could not free the GPU: {last}")


def _release() -> None:
    try:
        _post("/gpu/release", timeout=10)
    except Exception as e:
        log.warning("gpu_arbiter: release failed (%s)", e)


def _failed_prompt_result(err: Exception, prompt_id=None, client_id=None):
    """Return an execution.PromptRun the worker can finish without raising."""
    run = execution.PromptRun(prompt_id or "gpu_arbiter", client_id)
    run.success = False
    run.status_messages.append(("execution_error", {
        "prompt_id": run.prompt_id,
        "exception_message": str(err),
        "exception_type": type(err).__name__,
        "traceback": [],
        "node_id": None,
        "node_type": None,
        "executed": [],
        "current_inputs": None,
        "current_outputs": [],
    }))
    # Worker reads run.history_result; leave outputs empty on refusal.
    run.history_result = {"outputs": {}}
    return run


def _client_id(extra_data) -> str | None:
    if isinstance(extra_data, dict):
        return extra_data.get("client_id")
    return None


def _wrap_sync(orig):
    def execute(self, prompt, prompt_id, extra_data={}, execute_outputs=[], *args, **kwargs):
        acquired = False
        try:
            acquired = _acquire()
        except RuntimeError as e:
            log.error("%s", e)
            return _failed_prompt_result(e, prompt_id, _client_id(extra_data))
        try:
            return orig(self, prompt, prompt_id, extra_data, execute_outputs, *args, **kwargs)
        finally:
            if acquired:
                _release()

    execute._gpu_arbiter = True
    return execute


def _wrap_async(orig):
    async def execute_async(self, prompt, prompt_id, extra_data={}, execute_outputs=[],
                            *args, **kwargs):
        acquired = False
        try:
            acquired = await asyncio.to_thread(_acquire)
        except RuntimeError as e:
            log.error("%s", e)
            return _failed_prompt_result(e, prompt_id, _client_id(extra_data))
        try:
            return await orig(self, prompt, prompt_id, extra_data, execute_outputs,
                              *args, **kwargs)
        finally:
            if acquired:
                await asyncio.to_thread(_release)

    execute_async._gpu_arbiter = True
    return execute_async


def _install():
    pe = execution.PromptExecutor
    hooked = []
    async_fn = getattr(pe, "execute_async", None)
    sync_fn = getattr(pe, "execute", None)
    log.info("gpu_arbiter: PromptExecutor attrs execute=%r execute_async=%r",
             None if sync_fn is None else getattr(sync_fn, "__name__", type(sync_fn)),
             None if async_fn is None else getattr(async_fn, "__name__", type(async_fn)))
    if async_fn is not None and not getattr(async_fn, "_gpu_arbiter", False):
        pe.execute_async = _wrap_async(async_fn)
        hooked.append("execute_async")
    elif async_fn is not None:
        log.info("gpu_arbiter: execute_async already hooked")
    if sync_fn is not None and not getattr(sync_fn, "_gpu_arbiter", False):
        pe.execute = _wrap_sync(sync_fn)
        hooked.append("execute")
    if not hooked:
        log.error("gpu_arbiter: neither execute_async nor execute is hookable on PromptExecutor; "
                  "ComfyUI will share VRAM with vLLM")
        return
    log.info("gpu_arbiter: hooked PromptExecutor.%s -> %s", "+".join(hooked), ARBITER)


_install()

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
