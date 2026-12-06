"""python -m switchyard"""
from __future__ import annotations

import argparse
import signal
import sys
import time

from . import __version__, analytics
from .config import Settings
from .dashboard import Dashboard
from .events import log

_HELP_EPILOG = """\
Commands:
  (none)   Start the arbiter, shim, STT, hub and dashboard
  ctl      Control a running Switchyard (see `switchyard ctl --help`)
  train    Reserve the whole GPU for a trainer: `switchyard train -- python run.py cfg.yml`
  curate   Research new ComfyUI models and LoRAs and write hub guides for them
  tray     System tray / menu bar icon (pip install -e ".[tray]")
  update   Check GitHub for a newer version

Environment:
  SWITCHYARD_SETTINGS  Path to the settings file (default: /data/settings.json)
  ARBITER_ENABLED      Enable the GPU arbiter
  OVMS_SHIM_ENABLED    Enable the OVMS shim
  STT_ENABLED          Enable speech to text
  HUB_ENABLED          Enable the hub (model guides, skills, MCP gateway)
  DASHBOARD_HOST       Dashboard bind address (default: 127.0.0.1)
  LISTEN_HOST          Bind address for arbiter, OVMS shim, and STT
  SWITCHYARD_URL       Dashboard URL for ctl and tray (default: http://127.0.0.1:8100)
  SWITCHYARD_TOKEN     Bearer token the dashboard API requires (empty = no auth)

See the README for the full list.

Warning: the dashboard can change settings. Keep DASHBOARD_HOST on localhost,
or set SWITCHYARD_TOKEN before exposing it.
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="switchyard",
        description=f"Switchyard {__version__}: share one GPU between vLLM engines and ComfyUI, "
                    "with an OVMS shim, CPU speech to text, and a dashboard.",
        epilog=_HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"switchyard {__version__}")
    sub = parser.add_subparsers(dest="command")
    # `ctl` is dispatched before parsing (it has its own parser); listed here for --help.
    sub.add_parser("ctl", help="control a running Switchyard over its dashboard API", add_help=False)
    sub.add_parser("train", help="reserve the whole GPU, run a trainer, release it", add_help=False)
    tray = sub.add_parser("tray", help="system tray / menu bar (needs the [tray] extra)")
    tray.add_argument("--url", default=None,
                      help="dashboard URL (default: SWITCHYARD_URL or http://127.0.0.1:8100)")
    tray.add_argument("--check-updates", action="store_true",
                      help="enable periodic GitHub update checks (off by default)")
    cur = sub.add_parser("curate", help="write hub guides + example workflows for new ComfyUI models",
                         description="Detect installed ComfyUI models and LoRAs that no hand-written guide "
                                     "documents, research them, and write guides and example workflows into "
                                     "<hub dir>/models/auto and <hub dir>/workflows.")
    cur.add_argument("--hub-dir", help="hub library folder (default: HUB_DIR)")
    cur.add_argument("--comfy-url", help="ComfyUI URL (default: COMFY_URL)")
    cur.add_argument("--models-dir", help="ComfyUI models folder, for reading headers and hashes")
    cur.add_argument("--llm-url", help="OpenAI-compatible base URL (…/v1); 'off' for no LLM")
    cur.add_argument("--llm-model", help="model name at --llm-url")
    cur.add_argument("--only", help="only files matching this glob or substring")
    cur.add_argument("--force", action="store_true", help="redo files that already have a guide")
    cur.add_argument("--offline", action="store_true", help="no CivitAI / Hugging Face lookups")
    cur.add_argument("--limit", type=int, default=0, help="at most this many files (0 = all)")
    cur.add_argument("--dry-run", action="store_true", help="print the guides instead of writing them")
    upd = sub.add_parser("update", help="check GitHub for a newer Switchyard and optionally install")
    upd.add_argument("-y", "--yes", action="store_true",
                     help="install after printing release notes (pip installs only; never silent)")
    return parser


def serve() -> None:
    settings = Settings()
    analytics.configure(settings)
    log("switchyard", f"v{__version__}, settings file {settings.path}")
    components: dict = {"arbiter": None, "ovms": None, "stt": None, "hub": None}
    if settings.get("arbiter_enabled"):
        from .arbiter import Arbiter
        components["arbiter"] = Arbiter(settings)
    if settings.get("ovms_enabled"):
        from .ovms_shim import OvmsShim
        components["ovms"] = OvmsShim(settings)
    if settings.get("stt_enabled"):
        from .stt import Stt
        components["stt"] = Stt(settings)
    if settings.get("hub_enabled"):
        from .hub import Hub
        components["hub"] = Hub(settings)
    for comp in components.values():
        if comp:
            comp.start()
    Dashboard(settings, components).start()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    while True:
        time.sleep(3600)


def curate(args) -> int:
    from .hub import Hub
    settings = Settings()
    settings.override({k: v for k, v in {"hub_dir": args.hub_dir, "comfy_url": args.comfy_url,
                                          "curator_models_dir": args.models_dir, "curator_llm_url": args.llm_url,
                                          "curator_llm_model": args.llm_model}.items() if v})
    hub = Hub(settings)
    report = hub.curator.run(force=args.force, only=args.only, online=False if args.offline else None,
                             dry_run=args.dry_run, limit=args.limit)
    if args.dry_run:
        state = report.get("previews") or {}
        for slug, md in state.items():
            print(f"===== {slug}.md\n{md}")
    print(f"{len(report['written'])} written, {len(report['kept'])} kept (edited by hand), "
          f"{len(report['removed'])} removed, {len(report['errors'])} errors, {report['deferred']} deferred "
          f"({report['seconds']} s). Library: {hub.root()}")
    for item, err in report["errors"].items():
        print(f"  error {item}: {err}")
    return 1 if report["errors"] else 0


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "ctl":
        from .ctl import main as ctl_main
        raise SystemExit(ctl_main(argv[1:], prog="switchyard ctl"))
    if argv and argv[0] == "train":
        from .train import main as train_main
        raise SystemExit(train_main(argv[1:]))
    args = _parser().parse_args(argv)
    if args.command == "tray":
        from .tray import run
        run(url=args.url, check_updates=True if args.check_updates else None)
        return
    if args.command == "curate":
        raise SystemExit(curate(args))
    if args.command == "update":
        from .update import main as update_main
        raise SystemExit(update_main(yes=args.yes))
    serve()


if __name__ == "__main__":
    main()
