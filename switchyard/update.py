"""Check GitHub for a newer Switchyard and install it. Stdlib only.

`install()` updates without asking: the tray's Update click is the confirmation. It handles
pip installs (git tag), git checkouts (fast-forward to the tag, clean tree only), and any setup
with its own update command (`SWITCHYARD_UPDATE_CMD` / tray `update_command`, e.g. a script
that pulls and rebuilds a Docker image). `switchyard update` still asks first unless --yes.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__

GITHUB_REPO = "dxbh0517/switchyard"
RELEASES_LATEST = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
TAGS_URL = f"https://api.github.com/repos/{GITHUB_REPO}/tags?per_page=30"
# Always install from the GitHub tag. The "switchyard" name on PyPI belongs to an
# unrelated project (a networking framework), so a PyPI lookup could install the
# wrong package if a version number ever matched.
GIT_SPEC = f"git+https://github.com/{GITHUB_REPO}.git@{{tag}}"


class CheckError(Exception):
    """Lookup failed (offline, rate limit, bad payload)."""


@dataclass
class UpdateInfo:
    current: str
    latest: str | None = None
    tag: str | None = None
    notes: str = ""
    available: bool = False
    kind: str = "ok"          # ok | none | error
    message: str = ""
    install: str = "pip"      # pip | docker | source
    url: str = f"https://github.com/{GITHUB_REPO}/releases"

    def lines(self) -> str:
        bits = [f"Installed: {self.current} ({self.install})"]
        if self.latest:
            bits.append(f"Latest:    {self.latest}")
        if self.available and self.notes:
            bits.append("")
            bits.append("What's new:")
            bits.append(self.notes)
        if self.message:
            bits.append("")
            bits.append(self.message)
        return "\n".join(bits)


def parse_version(text: str) -> tuple[int, ...]:
    text = str(text or "").strip()
    if text.lower().startswith("v") and text[1:2].isdigit():
        text = text[1:]
    parts = []
    for chunk in text.split("."):
        digits = ""
        for ch in chunk:
            if ch.isdigit():
                digits += ch
            else:
                break
        parts.append(int(digits or 0))
    return tuple(parts) or (0,)


def newer_than(latest: str, current: str) -> bool:
    return parse_version(latest) > parse_version(current)


def detect_install(environ: dict | None = None, dockerenv: str = "/.dockerenv") -> str:
    env = environ if environ is not None else os.environ
    forced = (env.get("SWITCHYARD_INSTALL") or "").strip().lower()
    if forced in ("pip", "docker", "source"):
        return forced
    if os.path.exists(dockerenv):
        return "docker"
    try:
        cgroup = Path("/proc/1/cgroup").read_text(encoding="utf-8", errors="replace")
        if "docker" in cgroup or "containerd" in cgroup or "kubepods" in cgroup:
            return "docker"
    except OSError:
        pass
    if source_root() is not None:
        return "source"  # running from a git checkout, whatever pip recorded
    try:
        dist = importlib.metadata.distribution("switchyard")
    except importlib.metadata.PackageNotFoundError:
        return "source"
    return "source" if _is_editable(dist) else "pip"


def _is_editable(dist) -> bool:
    """`pip install -e .` records dir_info.editable in direct_url.json (PEP 610).

    Upgrading that from a git tag would replace the user's working tree install
    with a frozen copy, so editable installs are treated as source checkouts.
    """
    try:
        raw = dist.read_text("direct_url.json")
        return bool(raw and json.loads(raw).get("dir_info", {}).get("editable"))
    except (ValueError, AttributeError, OSError):
        return False


def installed_version() -> str:
    """The version on disk now, not the one imported at start-up (a long-running tray
    would otherwise keep offering an update that is already installed)."""
    try:
        text = Path(__file__).with_name("__init__.py").read_text(encoding="utf-8")
        m = re.search(r"__version__\s*=\s*[\"']([^\"']+)", text)
        if m:
            return m.group(1)
    except OSError:
        pass
    try:
        return importlib.metadata.version("switchyard")
    except importlib.metadata.PackageNotFoundError:
        return __version__


def source_root() -> Path | None:
    """The git checkout this package runs from, if any."""
    root = Path(__file__).resolve().parent.parent
    return root if (root / ".git").exists() else None


def update_command(environ: dict | None = None) -> str:
    env = environ if environ is not None else os.environ
    return (env.get("SWITCHYARD_UPDATE_CMD") or "").strip()


def _headers() -> dict:
    return {
        "User-Agent": f"switchyard/{__version__}",
        "Accept": "application/vnd.github+json",
    }


def _http_json(url: str, timeout: float = 10, opener=None) -> tuple[int, object, dict]:
    req = urllib.request.Request(url, headers=_headers())
    open_url = opener or urllib.request.urlopen
    try:
        with open_url(req, timeout=timeout) as resp:
            raw = resp.read()
            headers = {k.lower(): v for k, v in getattr(resp, "headers", {}).items()}
            status = getattr(resp, "status", 200)
            return status, json.loads(raw) if raw else None, headers
    except urllib.error.HTTPError as e:
        raw = e.read() if e.fp else b""
        headers = {k.lower(): v for k, v in (e.headers.items() if e.headers else [])}
        try:
            payload = json.loads(raw) if raw else None
        except ValueError:
            payload = None
        return e.code, payload, headers
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise CheckError(f"offline ({e})") from e
    except ValueError as e:
        raise CheckError(f"non-JSON response from {url}") from e


def _rate_limited(status: int, headers: dict, payload) -> str | None:
    if status not in (403, 429):
        return None
    remaining = headers.get("x-ratelimit-remaining")
    msg = ""
    if isinstance(payload, dict):
        msg = str(payload.get("message") or "")
    if remaining == "0" or "rate limit" in msg.lower() or status == 429:
        return "GitHub API rate limit reached; try again later."
    if status == 403:
        return msg or "GitHub refused the request (HTTP 403)."
    return None


def _clip(text: str, n: int = 2000) -> str:
    text = (text or "").strip()
    if len(text) > n:
        return text[:n].rstrip() + "\n…"
    return text


def _from_release(payload: dict) -> tuple[str, str, str, str]:
    tag = str(payload.get("tag_name") or payload.get("name") or "").strip()
    ver = tag[1:] if tag.lower().startswith("v") and tag[1:2].isdigit() else tag
    notes = _clip(str(payload.get("body") or ""))
    url = str(payload.get("html_url") or f"https://github.com/{GITHUB_REPO}/releases")
    return ver, tag or ver, notes, url


def _from_tags(payload) -> tuple[str, str] | None:
    if not isinstance(payload, list) or not payload:
        return None
    best = None
    for item in payload:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        ver = name[1:] if name.lower().startswith("v") and name[1:2].isdigit() else name
        key = parse_version(ver)
        if best is None or key > best[0]:
            best = (key, ver, name)
    if best is None:
        return None
    return best[1], best[2]


def check(current: str | None = None, opener=None, install: str | None = None) -> UpdateInfo:
    current = current or installed_version()
    info = UpdateInfo(current=current, install=install or detect_install())
    try:
        status, payload, headers = _http_json(RELEASES_LATEST, opener=opener)
    except CheckError as e:
        info.kind = "error"
        info.message = str(e)
        return info
    limited = _rate_limited(status, headers, payload)
    if limited:
        info.kind = "error"
        info.message = limited
        return info
    if status == 200 and isinstance(payload, dict) and payload.get("tag_name"):
        ver, tag, notes, url = _from_release(payload)
        info.latest, info.tag, info.notes, info.url = ver, tag, notes, url
    elif status in (404, 200):
        try:
            tstatus, tpayload, theaders = _http_json(TAGS_URL, opener=opener)
        except CheckError as e:
            info.kind = "error"
            info.message = str(e)
            return info
        limited = _rate_limited(tstatus, theaders, tpayload)
        if limited:
            info.kind = "error"
            info.message = limited
            return info
        picked = _from_tags(tpayload) if tstatus == 200 else None
        if not picked:
            info.kind = "none"
            info.message = "No GitHub releases or tags yet."
            return info
        ver, tag = picked
        info.latest, info.tag = ver, tag
        info.notes = f"No release notes (tag {tag})."
        info.url = f"https://github.com/{GITHUB_REPO}/releases/tag/{tag}"
    else:
        info.kind = "error"
        info.message = f"GitHub returned HTTP {status}."
        return info
    info.available = newer_than(info.latest or "0", current)
    if not info.available:
        info.message = f"Already up to date ({current})."
    else:
        if update_command():
            info.message = "A newer version is available. The update command will install it."
        elif info.install == "pip":
            info.message = f"A newer version is available. pip will install git tag {info.tag}."
        elif info.install == "docker":
            info.message = (
                "This looks like a Docker install. Rebuild the image or pull a new tag, or set "
                "SWITCHYARD_UPDATE_CMD to a command that does."
            )
        else:
            info.message = (
                f"This looks like a git checkout. It will be fast-forwarded to {info.tag} "
                "if it has no uncommitted changes."
            )
    return info


def pip_spec(info: UpdateInfo) -> str:
    tag = info.tag or info.latest
    if not tag:
        raise CheckError("no tag to install")
    return GIT_SPEC.format(tag=tag)


def _tail(proc) -> str:
    out = (getattr(proc, "stderr", None) or getattr(proc, "stdout", None) or "")
    if isinstance(out, bytes):
        out = out.decode("utf-8", "replace")
    lines = [ln for ln in str(out).strip().splitlines() if ln.strip()]
    return lines[-1][:200] if lines else ""


def install(info: UpdateInfo, *, command: str | None = None, run=subprocess.run,
            log=lambda msg: None, timeout: float = 3600) -> tuple[bool, str]:
    """Install the update without asking. Returns (ok, message).

    command: run this instead (shell syntax), for setups Switchyard cannot update itself
    (Docker, compose, a custom checkout). Otherwise pip installs get the git tag, and git
    checkouts are fast-forwarded to it when the tree is clean.
    """
    command = command if command is not None else update_command()
    kw = {"check": False, "capture_output": True, "text": True, "timeout": timeout}
    try:
        if command:
            log(f"running update command: {command}")
            proc = run(["/bin/sh", "-c", command] if os.name != "nt" else command, shell=os.name == "nt", **kw)
            if proc.returncode != 0:
                return False, f"update command failed (exit {proc.returncode}): {_tail(proc)}"
            return True, f"update command finished{': ' + _tail(proc) if _tail(proc) else ''}"
        if info.install == "pip":
            cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "--quiet", pip_spec(info)]
            log("running: " + " ".join(shlex.quote(c) for c in cmd))
            proc = run(cmd, **kw)
            if proc.returncode != 0:
                return False, f"pip failed (exit {proc.returncode}): {_tail(proc)}"
            return True, f"installed {info.tag or info.latest}"
        if info.install == "source":
            return _git_update(info, run, kw, log)
        return False, ("this is a Docker install, which cannot update itself; set an update command "
                       "(SWITCHYARD_UPDATE_CMD, or update_command in the tray config) that pulls and rebuilds it")
    except subprocess.TimeoutExpired:
        return False, f"update timed out after {int(timeout)} s"
    except (OSError, CheckError) as e:
        return False, str(e)


def _git_update(info: UpdateInfo, run, kw, log) -> tuple[bool, str]:
    root = source_root()
    tag = info.tag or info.latest
    if not root or not tag:
        return False, "not a git checkout; reinstall from the release page"
    git = ["git", "-C", str(root)]
    dirty = run(git + ["status", "--porcelain", "--untracked-files=no"], **kw)
    if dirty.returncode != 0:
        return False, f"git status failed: {_tail(dirty)}"
    if str(dirty.stdout or "").strip():
        return False, f"{root} has uncommitted changes; commit or stash them, then update again"
    log(f"git fetch + fast-forward {root} to {tag}")
    for step in (["fetch", "--quiet", "--tags", "origin"], ["merge", "--ff-only", "--quiet", tag]):
        proc = run(git + step, **kw)
        if proc.returncode != 0:
            return False, f"git {step[0]} failed: {_tail(proc)}"
    return True, f"{root} is now at {tag}"


def apply(info: UpdateInfo, *, confirm: bool, run=subprocess.run) -> int:
    """CLI path: install only after confirm=True."""
    if not info.available:
        return 0
    if info.install == "docker" and not update_command():
        print("\nNot installing automatically (Docker). Set SWITCHYARD_UPDATE_CMD to a rebuild command.")
        return 0
    if not confirm:
        print("\nCancelled.")
        return 0
    ok, msg = install(info, run=run, log=lambda m: print("\n" + m))
    print(msg)
    return 0 if ok else 1


def _confirm_tty(yes: bool) -> bool:
    if yes:
        return True
    if not sys.stdin.isatty():
        print("Re-run with --yes to install (pip installs only), or update manually.")
        return False
    try:
        answer = input("Install this update? [y/N] ").strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes")


def main(argv: list[str] | None = None, *, yes: bool | None = None, opener=None) -> int:
    if yes is None:
        parser = argparse.ArgumentParser(
            prog="switchyard update",
            description="Check GitHub releases/tags of dxbh0517/switchyard and optionally upgrade.",
        )
        parser.add_argument(
            "-y", "--yes", action="store_true",
            help="install after printing release notes (pip installs only; never silent)",
        )
        args = parser.parse_args(argv)
        yes = args.yes
    try:
        info = check(opener=opener)
    except CheckError as e:
        print(e, file=sys.stderr)
        return 1
    print(info.lines())
    if info.kind == "error":
        return 1
    if not info.available:
        return 0
    return apply(info, confirm=_confirm_tty(yes))


if __name__ == "__main__":
    raise SystemExit(main())
