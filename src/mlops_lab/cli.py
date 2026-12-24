"""Command line entry point: ``mlops-lab up | demo | reset | search | serve | predict | ...``."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import sys
import threading
import webbrowser
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlops_lab
from mlops_lab import assistant
from mlops_lab import demo as demo_module
from mlops_lab.errors import AIError, InvalidInputError, NotFoundError
from mlops_lab.export import export_workspace, import_workspace
from mlops_lab.models import Run
from mlops_lab.scheduling import schedule_command
from mlops_lab.server import LOOPBACK_HOSTS
from mlops_lab.workspace import HOME_ENV_VAR, Workspace, default_home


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

    ask = commands.add_parser(
        "ask", help="find runs with a question in plain English (needs Ollama)"
    )
    ask.add_argument("question", help='e.g. "failed runs with learning rate above 0.1"')
    ask.add_argument("--experiment", help="only search this experiment")
    ask.add_argument("--limit", type=int, default=20, help="most runs to show")

    explain = commands.add_parser("explain", help="explain or compare runs with AI (needs Ollama)")
    explain.add_argument("run", nargs="+", help="run id, or the start of one as shown by search")
    explain.add_argument("--metric", help="compare runs by this metric")
    direction = explain.add_mutually_exclusive_group()
    direction.add_argument(
        "--higher-is-better", dest="higher", action="store_true", default=None, help="for --metric"
    )
    direction.add_argument(
        "--lower-is-better", dest="higher", action="store_false", default=None, help="for --metric"
    )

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
    run_pipeline.add_argument("--dir", help="project folder to run in (default: the current one)")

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
        "ask": _ask,
        "explain": _explain,
        "serve": _serve,
        "predict": _predict,
        "schedule": _schedule,
        "run-pipeline": _run_pipeline,
        "export": _export,
        "import": _import,
    }
    try:
        return handlers[args.command](args)
    except (InvalidInputError, NotFoundError, AIError) as exc:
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
        _print_runs(runs)
        return 0
    finally:
        workspace.close()


def _print_runs(runs: Sequence[Run]) -> None:
    if not runs:
        print("No runs match.")
    for run in runs:
        line = f"{run.id[:8]}  {run.status:<8}  {run.name}"
        if run.metrics:
            line += "  " + ", ".join(f"{k}={v:.4g}" for k, v in sorted(run.metrics.items()))
        if run.tags:
            line += "  [" + ", ".join(f"{k}={v}" for k, v in sorted(run.tags.items())) + "]"
        print(line)


def _ask(args: argparse.Namespace) -> int:
    workspace = Workspace(args.home)
    try:
        answer = assistant.search(workspace, args.question, args.experiment, args.limit)
        print(f"Filter: {answer.filter}  (written by {answer.model}; check it)")
        _print_runs(answer.runs)
        return 0
    finally:
        workspace.close()


def _explain(args: argparse.Namespace) -> int:
    workspace = Workspace(args.home)
    try:
        ids = [_full_run_id(workspace, text) for text in args.run]
        answer = assistant.explain(workspace, ids, args.metric, args.higher)
    finally:
        workspace.close()
    print("Facts, calculated by mlops-lab:")
    for fact in answer.facts:
        print(f"  - {fact}")
    print(f"\nExplanation by {answer.model} (AI-generated, may be wrong):\n{answer.text}")
    return 0


def _full_run_id(workspace: Workspace, start: str) -> str:
    """``search`` prints the first characters of a run id, so accept those."""
    found = [r.id for r in workspace.tracking.list_runs(limit=None) if r.id.startswith(start)]
    if len(found) != 1:
        problem = "No run has" if not found else f"{len(found)} runs have"
        raise NotFoundError(f"{problem} an id starting with {start!r}.")
    return found[0]


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from mlops_lab.serving import create_serving_app

    _import_from_current_folder()
    workspace = Workspace(args.home)
    try:
        app = create_serving_app(workspace, args.uri)  # loads the model; errors come first
        print(f"Serving {args.uri} at http://{args.host}:{args.port}  (Ctrl+C to stop)")
        print('  POST /invocations with {"inputs": [...]}   GET /health')
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        workspace.close()  # only now: every request records its prediction
    return 0


def _predict(args: argparse.Namespace) -> int:
    from mlops_lab.serving import batch_predict

    if not Path(args.input).is_file():
        raise NotFoundError(f"No such file: {args.input}")
    try:
        with Path(args.input).open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if not header:
                raise InvalidInputError("The input CSV has no header row.")
            rows = [[_number(cell) for cell in row] for row in reader if row]
    except UnicodeDecodeError as exc:
        raise InvalidInputError(f"{args.input} is not UTF-8 text; save it as UTF-8.") from exc
    _import_from_current_folder()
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
    home = args.home or os.environ.get(HOME_ENV_VAR)
    home = str(Path(home).expanduser().resolve()) if home else None
    print(schedule_command(args.target, args.at, home=home, folder=str(Path.cwd())))
    if sys.platform.startswith("win"):
        hint = "Run the line above in Command Prompt (not PowerShell) to register the daily job."
    else:
        hint = "Add the line above to your crontab (crontab -e) to register the daily job."
    print(hint, file=sys.stderr)
    return 0


def _run_pipeline(args: argparse.Namespace) -> int:
    from mlops_lab.pipelines import Pipeline, run_pipeline

    module_name, _, attribute = args.target.partition(":")
    if not attribute:
        raise InvalidInputError("Use the form package.module:function.")
    home = Path(args.home or default_home()).expanduser().resolve()  # before changing folder
    if args.dir:
        if not Path(args.dir).is_dir():
            raise NotFoundError(f"No such folder: {args.dir}")
        os.chdir(args.dir)
    _import_from_current_folder()
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name is None or not f"{module_name}.".startswith(f"{exc.name}."):
            raise  # the module exists, but something it imports does not
        raise NotFoundError(f"No module named {module_name!r} in {Path.cwd()}.") from exc
    target = getattr(module, attribute, None)
    if not isinstance(target, Pipeline):
        raise InvalidInputError(f"{args.target} is not a function decorated with @pipeline.")
    params = dict(_key_value(item) for item in args.param)
    mlops_lab.set_workspace(home)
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


def _import_from_current_folder() -> None:
    """Find the user's own modules, as ``python -m`` does. The ``mlops-lab`` script does not."""
    if not {"", str(Path.cwd())} & set(sys.path):
        sys.path.insert(0, str(Path.cwd()))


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
