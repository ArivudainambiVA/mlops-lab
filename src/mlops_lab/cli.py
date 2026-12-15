"""Command line entry point: ``mlops-lab up | demo | reset``."""

from __future__ import annotations

import argparse
import threading
import webbrowser
from collections.abc import Sequence

import mlops_lab
from mlops_lab import demo as demo_module
from mlops_lab.server import LOOPBACK_HOSTS
from mlops_lab.workspace import Workspace, default_home


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mlops-lab", description="A complete MLOps stack on your laptop, for learning."
    )
    parser.add_argument("--version", action="version", version=f"mlops-lab {mlops_lab.__version__}")
    parser.add_argument("--home", help=f"workspace folder (default: {default_home()})")
    commands = parser.add_subparsers(dest="command", required=True)

    up = commands.add_parser("up", help="start the web UI")
    up.add_argument(
        "--host", default="127.0.0.1", help="address to listen on (default: %(default)s)"
    )
    up.add_argument("--port", type=int, default=8080, help="port (default: %(default)s)")
    up.add_argument("--no-browser", action="store_true", help="do not open the browser")

    commands.add_parser("demo", help="add sample runs to the workspace")

    reset = commands.add_parser("reset", help="delete all data in the workspace")
    reset.add_argument("--yes", action="store_true", help="confirm the deletion")

    args = parser.parse_args(argv)
    if args.command == "up":
        return _up(args)
    if args.command == "demo":
        return _demo(args)
    return _reset(args)


def _up(args: argparse.Namespace) -> int:
    # Imported here so that `demo`, `reset` and `--version` start instantly.
    import uvicorn

    from mlops_lab.server.app import create_app

    workspace = Workspace(args.home)
    local = args.host in LOOPBACK_HOSTS
    app = create_app(workspace, allowed_hosts=LOOPBACK_HOSTS if local else None)
    url = f"http://{args.host}:{args.port}"
    print(f"mlops-lab {mlops_lab.__version__}  workspace: {workspace.home}")
    print(f"  UI: {url}  (Ctrl+C to stop)")
    if not local:
        print(
            "  Warning: there is no authentication; anyone who can reach this address has access."
        )
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def _demo(args: argparse.Namespace) -> int:
    workspace = mlops_lab.set_workspace(args.home)
    try:
        count = demo_module.run_demo()
    finally:
        mlops_lab.close()
    print(f"Logged {count} demo runs to {workspace.home}\nNow run: mlops-lab up")
    return 0


def _reset(args: argparse.Namespace) -> int:
    workspace = Workspace(args.home)
    try:
        if not args.yes:
            print(f"This deletes all runs, models and artifacts in {workspace.home}.")
            print("Run again with --yes to confirm.")
            return 1
        workspace.reset()
        print(f"Workspace {workspace.home} has been reset.")
        return 0
    finally:
        workspace.close()
