"""Command line entry point: ``mlops-lab up | demo | reset | search | serve | predict | ...``."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
import threading
import webbrowser
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlops_lab
from mlops_lab import demo as demo_module
from mlops_lab.errors import InvalidInputError, NotFoundError
from mlops_lab.export import export_workspace, import_workspace
from mlops_lab.scheduling import schedule_command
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

    search = commands.add_parser("search", help="find runs with a filter")
    search.add_argument(
        "filter_string",
        nargs="?",
        default="",
        metavar="FILTER",
        help="e.g. \"metrics.loss < 0.5 and tags.team = 'data'\"",
    )
    search.add_argument("--experiment", help="only search this experiment")
    search.add_argument("--order-by", help="sort by a field, e.g. metrics.loss")
    search.add_argument("--descending", action="store_true", help="sort from high to low")
    search.add_argument(
        "--limit", type=int, default=20, help="most runs to show (default: %(default)s)"
    )
    search.add_argument("--json", action="store_true", help="print JSON instead of a table")

    serve = commands.add_parser("serve", help="serve a model over HTTP on this machine")
    serve.add_argument("uri", help="e.g. models:/churn@production or runs:/<id>/model")
    serve.add_argument("--host", default="127.0.0.1", help="address (default: %(default)s)")
    serve.add_argument("--port", type=int, default=5001, help="port (default: %(default)s)")

    predict = commands.add_parser("predict", help="score a CSV file with a model")
    predict.add_argument("uri", help="e.g. models:/churn@production")
    predict.add_argument("--input", required=True, help="CSV with a header row")
    predict.add_argument("--output", help="where to write the result (default: print)")

    schedule = commands.add_parser("schedule", help="print a command that runs a pipeline daily")
    schedule.add_argument("target", help="e.g. myproject.pipelines:train_pipeline")
    schedule.add_argument("--at", default="02:00", help="time of day, HH:MM (default: %(default)s)")

    run_pipeline = commands.add_parser("run-pipeline", help="run a @pipeline function once")
    run_pipeline.add_argument("target", help="e.g. myproject.pipelines:train_pipeline")
    run_pipeline.add_argument(
        "--param", action="append", default=[], metavar="KEY=VALUE", help="a pipeline argument"
    )

    export = commands.add_parser("export", help="save the whole workspace to a zip file")
    export.add_argument("destination")

    imported = commands.add_parser("import", help="restore a workspace from a zip file")
    imported.add_argument("archive")
    imported.add_argument("--force", action="store_true", help="replace the existing workspace")

    args = parser.parse_args(argv)
    handlers = {
        "up": _up,
        "demo": _demo,
        "reset": _reset,
        "search": _search,
        "serve": _serve,
        "predict": _predict,
        "schedule": _schedule,
        "run-pipeline": _run_pipeline,
        "export": _export,
        "import": _import,
    }
    try:
        return handlers[args.command](args)
    except (InvalidInputError, NotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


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


def _search(args: argparse.Namespace) -> int:
    workspace = Workspace(args.home)
    try:
        runs = workspace.tracking.search_runs(
            args.filter_string, args.experiment, args.order_by, args.descending, args.limit
        )
        if args.json:
            print(json.dumps([asdict(run) for run in runs], indent=2))
            return 0
        if not runs:
            print("No runs match.")
        for run in runs:
            line = f"{run.id[:8]}  {run.status:<8}  {run.name}"
            if run.metrics:
                line += "  " + ", ".join(f"{k}={v:.4g}" for k, v in sorted(run.metrics.items()))
            if run.tags:
                line += "  [" + ", ".join(f"{k}={v}" for k, v in sorted(run.tags.items())) + "]"
            print(line)
        return 0
    finally:
        workspace.close()


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from mlops_lab.serving import create_serving_app

    workspace = Workspace(args.home)
    try:
        app = create_serving_app(workspace, args.uri)  # loads the model; errors come first
    finally:
        workspace.close()
    print(f"Serving {args.uri} at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    print('  POST /invocations with {"inputs": [...]}   GET /health')
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def _predict(args: argparse.Namespace) -> int:
    from mlops_lab.serving import batch_predict

    with Path(args.input).open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            raise InvalidInputError("The input CSV has no header row.")
        rows = [[_number(cell) for cell in row] for row in reader if row]
    workspace = Workspace(args.home)
    try:
        predictions = batch_predict(workspace, args.uri, rows)
    finally:
        workspace.close()
    lines = [[*header, "prediction"]]
    lines += [[*row, _text(value)] for row, value in zip(rows, predictions, strict=True)]
    if args.output:
        with Path(args.output).open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(lines)
        print(f"Wrote {len(rows)} predictions to {args.output}")
    else:
        csv.writer(sys.stdout).writerows(lines)
    return 0


def _schedule(args: argparse.Namespace) -> int:
    print(schedule_command(args.target, args.at))
    print("Run the line above in a terminal to register the daily job.", file=sys.stderr)
    return 0


def _run_pipeline(args: argparse.Namespace) -> int:
    from mlops_lab.pipelines import Pipeline, run_pipeline

    module_name, _, attribute = args.target.partition(":")
    if not attribute:
        raise InvalidInputError("Use the form package.module:function.")
    target = getattr(importlib.import_module(module_name), attribute, None)
    if not isinstance(target, Pipeline):
        raise InvalidInputError(f"{args.target} is not a function decorated with @pipeline.")
    params = dict(_key_value(item) for item in args.param)
    workspace = Workspace(args.home)
    workspace.close()
    mlops_lab.set_workspace(args.home)
    try:
        run_pipeline(target, **params)
    finally:
        mlops_lab.close()
    print(f"Pipeline {target.name!r} finished.")
    return 0


def _export(args: argparse.Namespace) -> int:
    workspace = Workspace(args.home)
    try:
        count = export_workspace(workspace, args.destination)
    finally:
        workspace.close()
    print(f"Exported {count} files to {args.destination}")
    return 0


def _import(args: argparse.Namespace) -> int:
    count = import_workspace(args.archive, args.home or default_home(), force=args.force)
    print(f"Imported {count} files into {args.home or default_home()}")
    return 0


def _key_value(text: str) -> tuple[str, Any]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise InvalidInputError(f"Expected KEY=VALUE, got {text!r}.")
    return key, _number(value)


def _number(text: str) -> Any:
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _text(value: Any) -> str:
    return json.dumps(value) if isinstance(value, (list, dict)) else str(value)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
