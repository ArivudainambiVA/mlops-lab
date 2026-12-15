"""The web UI: server-rendered pages over the workspace, with no JavaScript required."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import FastAPI, Form, Query, Request
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import mlops_lab
from mlops_lab.errors import InvalidInputError, NotFoundError
from mlops_lab.models import Run
from mlops_lab.server import LOOPBACK_HOSTS
from mlops_lab.server import format as fmt
from mlops_lab.server.charts import line_chart
from mlops_lab.tracking import MODEL_FILE
from mlops_lab.workspace import Workspace

HERE = Path(__file__).parent

MAX_COMPARED_RUNS = 6
NAV = (
    ("overview", "Overview", "/"),
    ("experiments", "Experiments", "/experiments"),
    ("models", "Models", "/models"),
    ("lab", "Lab", "/lab"),
)


def create_app(
    workspace: Workspace | None = None,
    allowed_hosts: frozenset[str] | None = LOOPBACK_HOSTS,
) -> FastAPI:
    """Build the UI for ``workspace``.

    ``allowed_hosts`` is matched against the request's Host header, which blocks DNS-rebinding
    attacks on a local server. Pass ``None`` to disable the check (e.g. when binding to a LAN).
    """
    ws = workspace or Workspace()
    tracking, registry = ws.tracking, ws.registry

    app = FastAPI(title="mlops-lab", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.filters.update(when=fmt.when, duration=fmt.duration, number=fmt.number)
    templates.env.globals.update(
        nav=NAV, version=mlops_lab.__version__, workspace_path=str(ws.home), line_chart=line_chart
    )

    def render(
        request: Request, template: str, status_code: int = 200, **context: object
    ) -> Response:
        return templates.TemplateResponse(request, template, context, status_code=status_code)

    # -- protection for a server that runs on your own machine ---------------

    @app.middleware("http")
    async def local_only(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if allowed_hosts is not None and request.url.hostname not in allowed_hosts:
            return Response("Host not allowed.", status_code=403)
        origin = request.headers.get("origin")
        if (
            request.method not in ("GET", "HEAD", "OPTIONS")
            and origin
            and urlsplit(origin).netloc != request.headers.get("host")
        ):  # blocks cross-site form posts (CSRF) from other web pages
            return Response("Cross-origin request blocked.", status_code=403)
        return await call_next(request)

    @app.exception_handler(NotFoundError)
    async def not_found(request: Request, exc: NotFoundError) -> Response:
        return render(request, "error.html", 404, title="Not found", message=str(exc))

    @app.exception_handler(InvalidInputError)
    async def bad_request(request: Request, exc: InvalidInputError) -> Response:
        return render(request, "error.html", 400, title="Invalid request", message=str(exc))

    def get_run(run_id: str) -> Run:
        run = tracking.get_run(run_id)
        if run is None:
            raise NotFoundError(f"Run {run_id!r} does not exist.")
        return run

    # -- overview ------------------------------------------------------------

    @app.get("/")
    def overview(request: Request) -> Response:
        experiments = tracking.list_experiments()
        return render(
            request,
            "overview.html",
            active="overview",
            experiments=experiments,
            experiment_names={e.id: e.name for e in experiments},
            run_count=tracking.count_runs(),
            recent_runs=tracking.list_runs(limit=6),
            models=registry.list_models(),
        )

    # -- experiments and runs ------------------------------------------------

    @app.get("/experiments")
    def experiments_page(request: Request) -> Response:
        return render(
            request,
            "experiments.html",
            active="experiments",
            experiments=tracking.list_experiments(),
        )

    @app.get("/experiments/{experiment_id}")
    def experiment_page(request: Request, experiment_id: int) -> Response:
        experiment = tracking.get_experiment(experiment_id)
        if experiment is None:
            raise NotFoundError(f"Experiment {experiment_id} does not exist.")
        runs = tracking.list_runs(experiment_id)
        return render(
            request,
            "experiment.html",
            active="experiments",
            experiment=experiment,
            runs=runs,
            param_keys=sorted({k for r in runs for k in r.params}),
            metric_keys=sorted({k for r in runs for k in r.metrics}),
        )

    @app.get("/runs/{run_id}")
    def run_page(request: Request, run_id: str) -> Response:
        run = get_run(run_id)
        artifacts = tracking.list_artifacts(run.id)
        histories = {key: tracking.metric_history(run.id, key) for key in sorted(run.metrics)}
        charts = {
            key: line_chart([(key, [(p.step, p.value) for p in points])])
            for key, points in histories.items()
            if len(points) > 1  # a metric logged once is just a number
        }
        return render(
            request,
            "run.html",
            active="experiments",
            run=run,
            experiment=tracking.get_experiment(run.experiment_id),
            charts=charts,
            artifacts=artifacts,
            logged_models=[a.rsplit("/", 1)[0] for a in artifacts if a.endswith(f"/{MODEL_FILE}")],
            registered=[
                v for m in registry.list_models() for v in m.versions if v.run_id == run.id
            ],
        )

    @app.get("/runs/{run_id}/artifacts/{path:path}")
    def download_artifact(run_id: str, path: str) -> FileResponse:
        file = tracking.artifact_path(get_run(run_id).id, path)
        if not file.is_file():
            raise NotFoundError(f"Artifact {path!r} does not exist.")
        # Always a download: an uploaded HTML file must never render on this origin.
        return FileResponse(file, filename=file.name, content_disposition_type="attachment")

    @app.post("/runs/{run_id}/register")
    def register_model(
        run_id: str, name: Annotated[str, Form()], model: Annotated[str, Form()] = "model"
    ) -> RedirectResponse:
        registry.register(name.strip(), f"runs:/{get_run(run_id).id}/{model}")
        return RedirectResponse(f"/models/{name.strip()}", status_code=303)

    @app.get("/compare")
    def compare(request: Request, run: Annotated[list[str] | None, Query()] = None) -> Response:
        ids = list(dict.fromkeys(run or []))
        if not 1 <= len(ids) <= MAX_COMPARED_RUNS:
            raise InvalidInputError(f"Select between 1 and {MAX_COMPARED_RUNS} runs to compare.")
        runs = [get_run(run_id) for run_id in ids]
        metric_keys = sorted({k for r in runs for k in r.metrics})
        charts = {}
        for key in metric_keys:
            series = [
                (r.name, [(p.step, p.value) for p in tracking.metric_history(r.id, key)])
                for r in runs
            ]
            if any(len(points) > 1 for _, points in series):  # single values live in the table
                charts[key] = line_chart(series)
        return render(
            request,
            "compare.html",
            active="experiments",
            runs=runs,
            param_rows=[
                (key, [r.params.get(key, "-") for r in runs])
                for key in sorted({k for r in runs for k in r.params})
            ],
            metric_rows=[(key, [r.metrics.get(key) for r in runs]) for key in metric_keys],
            charts=charts,
        )

    # -- models --------------------------------------------------------------

    @app.get("/models")
    def models_page(request: Request) -> Response:
        return render(request, "models.html", active="models", models=registry.list_models())

    @app.get("/models/{name}")
    def model_page(request: Request, name: str) -> Response:
        model = registry.get_model(name)
        if model is None:
            raise NotFoundError(f"No registered model named {name!r}.")
        return render(request, "model.html", active="models", model=model)

    @app.post("/models/{name}/aliases")
    def add_alias(
        name: str, alias: Annotated[str, Form()], version: Annotated[int, Form()]
    ) -> RedirectResponse:
        registry.set_alias(name, alias.strip(), version)
        return RedirectResponse(f"/models/{name}", status_code=303)

    @app.post("/models/{name}/aliases/{alias}/delete")
    def remove_alias(name: str, alias: str) -> RedirectResponse:
        registry.delete_alias(name, alias)
        return RedirectResponse(f"/models/{name}", status_code=303)

    # -- guided lab ----------------------------------------------------------

    @app.get("/lab")
    def lab_page(request: Request) -> Response:
        return render(request, "lab.html", active="lab")

    return app
