"""GitHub update check: mocked network, no pip install actually run."""
from __future__ import annotations

import contextlib
import io
import json
import urllib.error
import unittest
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlparse

from switchyard import __version__
from switchyard.update import (
    UpdateInfo,
    apply,
    check,
    detect_install,
    install,
    installed_version,
    newer_than,
    parse_version,
    pip_spec,
)


def _headers(d=None):
    m = Message()
    for k, v in (d or {}).items():
        m[k] = str(v)
    return m


class FakeResp:
    def __init__(self, payload, status=200, headers=None):
        self._raw = json.dumps(payload).encode() if not isinstance(payload, bytes) else payload
        self.status = status
        self.headers = _headers(headers)

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def gh(routes):
    """Map path -> (status, payload, headers?)."""
    def open_url(req, timeout=None):
        path = urlparse(req.full_url).path
        spec = routes.get(path)
        if spec is None:
            raise urllib.error.URLError("offline")
        if isinstance(spec, Exception):
            raise spec
        status, payload, *rest = spec
        headers = rest[0] if rest else {}
        raw = json.dumps(payload).encode() if not isinstance(payload, bytes) else payload
        if status >= 400:
            raise urllib.error.HTTPError(req.full_url, status, "err", _headers(headers), io.BytesIO(raw))
        return FakeResp(payload, status, headers)
    return open_url


class VersionTests(unittest.TestCase):
    def test_parse_and_compare(self):
        self.assertEqual(parse_version("v1.2.3"), (1, 2, 3))
        self.assertTrue(newer_than("0.2.0", "0.1.0"))
        self.assertFalse(newer_than("0.1.0", "0.1.0"))
        self.assertFalse(newer_than("0.1.0", "0.2.0"))
        self.assertTrue(newer_than("v0.1.1", "0.1.0"))


class DetectTests(unittest.TestCase):
    def test_env_override(self):
        self.assertEqual(detect_install({"SWITCHYARD_INSTALL": "pip"}), "pip")
        self.assertEqual(detect_install({"SWITCHYARD_INSTALL": "docker"}), "docker")

    def test_editable_install_is_source(self):
        from switchyard.update import _is_editable

        class Dist:
            def __init__(self, raw):
                self.raw = raw

            def read_text(self, name):
                return self.raw if name == "direct_url.json" else None

        self.assertTrue(_is_editable(Dist('{"url": "file:///x", "dir_info": {"editable": true}}')))
        self.assertFalse(_is_editable(Dist('{"url": "https://x", "vcs_info": {"vcs": "git"}}')))
        self.assertFalse(_is_editable(Dist(None)))

    def test_dockerenv_file(self):
        import tempfile
        with tempfile.NamedTemporaryFile() as f:
            self.assertEqual(detect_install({}, dockerenv=f.name), "docker")


class CheckTests(unittest.TestCase):
    def test_release_newer_installs_from_git_tag(self):
        o = gh({
            "/repos/dxbh0517/switchyard/releases/latest": (
                200, {"tag_name": "v0.9.0", "body": "fixed the GPU", "html_url": "https://example/r"}),
        })
        info = check(current="0.1.0", opener=o, install="pip")
        self.assertTrue(info.available)
        self.assertEqual(info.latest, "0.9.0")
        self.assertIn("fixed the GPU", info.notes)
        # Never PyPI: that name belongs to an unrelated project.
        self.assertEqual(pip_spec(info), "git+https://github.com/dxbh0517/switchyard.git@v0.9.0")

    def test_no_releases_uses_tags(self):
        o = gh({
            "/repos/dxbh0517/switchyard/releases/latest": (404, {"message": "Not Found"}),
            "/repos/dxbh0517/switchyard/tags": (200, [
                {"name": "v0.0.1"}, {"name": "v0.2.0"}, {"name": "not-a-version"},
            ]),
        })
        info = check(current="0.1.0", opener=o, install="pip")
        self.assertTrue(info.available)
        self.assertEqual(info.latest, "0.2.0")
        self.assertIn("No release notes", info.notes)
        self.assertIn("@v0.2.0", pip_spec(info))

    def test_no_releases_or_tags(self):
        o = gh({
            "/repos/dxbh0517/switchyard/releases/latest": (404, {"message": "Not Found"}),
            "/repos/dxbh0517/switchyard/tags": (200, []),
        })
        info = check(current="0.1.0", opener=o, install="pip")
        self.assertFalse(info.available)
        self.assertEqual(info.kind, "none")
        self.assertIn("No GitHub releases", info.message)

    def test_already_current(self):
        o = gh({
            "/repos/dxbh0517/switchyard/releases/latest": (
                200, {"tag_name": f"v{__version__}", "body": ""}),
        })
        info = check(current=__version__, opener=o, install="pip")
        self.assertFalse(info.available)
        self.assertIn("up to date", info.message.lower())

    def test_offline(self):
        o = gh({})
        info = check(current="0.1.0", opener=o, install="pip")
        self.assertEqual(info.kind, "error")
        self.assertIn("offline", info.message)

    def test_rate_limit(self):
        o = gh({
            "/repos/dxbh0517/switchyard/releases/latest": (
                403, {"message": "API rate limit exceeded"},
                {"X-RateLimit-Remaining": "0"}),
        })
        info = check(current="0.1.0", opener=o, install="pip")
        self.assertEqual(info.kind, "error")
        self.assertIn("rate limit", info.message.lower())

    def test_docker_does_not_get_a_pip_spec_install(self):
        o = gh({
            "/repos/dxbh0517/switchyard/releases/latest": (
                200, {"tag_name": "v9.0.0", "body": "big"}),
        })
        info = check(current="0.1.0", opener=o, install="docker")
        self.assertTrue(info.available)
        self.assertIn("Docker", info.message)


class ApplyTests(unittest.TestCase):
    def test_pip_install_only_after_confirm(self):
        info = UpdateInfo(current="0.1.0", latest="0.2.0", tag="v0.2.0",
                          available=True, install="pip")
        ran = []

        def fake_run(cmd, check=False, **kw):
            ran.append(cmd)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(apply(info, confirm=False, run=fake_run), 0)
            self.assertEqual(ran, [])
            self.assertEqual(apply(info, confirm=True, run=fake_run), 0)
        self.assertEqual(ran[0][1:4], ["-m", "pip", "install"])
        self.assertIn("--upgrade", ran[0])
        self.assertIn("git+https://github.com/dxbh0517/switchyard.git@v0.2.0", ran[0])

    def test_docker_never_runs_pip(self):
        info = UpdateInfo(current="0.1.0", latest="0.2.0", tag="v0.2.0",
                          available=True, install="docker")
        ran = []
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(apply(info, confirm=True, run=lambda *a, **k: ran.append(a) or SimpleNamespace(returncode=0)), 0)
        self.assertEqual(ran, [])

    def test_cli_yes_still_prints_and_confirms_explicitly(self):
        o = gh({
            "/repos/dxbh0517/switchyard/releases/latest": (
                200, {"tag_name": "v9.9.9", "body": "notes here"}),
        })
        ran = []
        info = check(current="0.1.0", opener=o, install="pip")
        self.assertIn("notes here", info.notes)
        with contextlib.redirect_stdout(io.StringIO()):
            rc = apply(info, confirm=True,
                       run=lambda cmd, check=False, **kw: ran.append(cmd) or SimpleNamespace(returncode=0, stdout="", stderr=""))
        self.assertEqual(rc, 0)
        self.assertTrue(any("v9.9.9" in str(c) for c in ran))


class InstallTests(unittest.TestCase):
    """install() never asks: the tray's Update click is the confirmation."""

    def _info(self, install="pip"):
        return UpdateInfo(current="0.1.0", latest="0.2.0", tag="v0.2.0", available=True, install=install)

    def _runner(self, results=None):
        ran = []

        def run(cmd, **kw):
            ran.append(cmd)
            line = " ".join(cmd) if isinstance(cmd, list) else cmd
            rc, out = next((v for k, v in (results or {}).items() if k in line), (0, ""))
            return SimpleNamespace(returncode=rc, stdout=out, stderr="boom" if rc else "")
        return run, ran

    def test_pip(self):
        run, ran = self._runner()
        ok, msg = install(self._info(), command="", run=run)
        self.assertTrue(ok, msg)
        self.assertIn("git+https://github.com/dxbh0517/switchyard.git@v0.2.0", ran[0])

    def test_update_command_wins_and_reports_failure(self):
        run, ran = self._runner()
        ok, _ = install(self._info("docker"), command="./rebuild.sh", run=run)
        self.assertTrue(ok)
        self.assertEqual(ran, [["/bin/sh", "-c", "./rebuild.sh"]])
        run, _ = self._runner({"-c ./rebuild.sh": (2, "")})
        ok, msg = install(self._info("docker"), command="./rebuild.sh", run=run)
        self.assertFalse(ok)
        self.assertIn("exit 2", msg)

    def test_docker_without_command_explains(self):
        run, ran = self._runner()
        ok, msg = install(self._info("docker"), command="", run=run)
        self.assertFalse(ok)
        self.assertEqual(ran, [])
        self.assertIn("update command", msg)

    def test_git_checkout_fast_forwards_only_when_clean(self):
        with patch("switchyard.update.source_root", return_value=Path("/repo")):
            run, ran = self._runner()
            ok, msg = install(self._info("source"), command="", run=run)
            self.assertTrue(ok, msg)
            self.assertEqual([c[3] for c in ran], ["status", "fetch", "merge"])
            self.assertIn("v0.2.0", ran[-1])
            run, ran = self._runner({"porcelain --untracked-files=no": (0, " M switchyard/arbiter.py\n")})
            ok, msg = install(self._info("source"), command="", run=run)
            self.assertFalse(ok)
            self.assertIn("uncommitted changes", msg)
            self.assertEqual(len(ran), 1)  # nothing fetched or merged

    def test_installed_version_reads_disk(self):
        from switchyard import __version__
        self.assertEqual(installed_version(), __version__)


if __name__ == "__main__":
    unittest.main()
