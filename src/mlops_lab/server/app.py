"""The web UI: server-rendered pages over the workspace. Forms work without JavaScript."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlencode, urlsplit

from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.background import BackgroundTask

import mlops_lab
from mlops_lab import (
    assistant,
    audit,
    datasets,
    features,
    llm,
    monitoring,
    ollama,
    pipelines,
    promotion,
)
from mlops_lab.errors import AIError, InvalidInputError, NotFoundError
from mlops_lab.export import export_workspace
from mlops_lab.learn import LESSONS, ROSETTA
from mlops_lab.models import FAILED, Run
from mlops_lab.server import LOOPBACK_HOSTS
from mlops_lab.server import format as fmt
from mlops_lab.server.charts import line_chart
from mlops_lab.tracking import MODEL_FILE
from mlops_lab.workspace import Workspace

HERE = Path(__file__).parent

MAX_COMPARED_RUNS = 6
# key, label, path, one-line description, icon name
NAV = (
    ("overview", "Overview", "/", "What is happening in this workspace", "grid"),
    ("experiments", "Experiments", "/experiments", "Runs, sweeps and comparisons", "flask"),
    ("pipelines", "Pipelines", "/pipelines", "Steps that feed each other, and their runs", "flow"),
    ("models", "Models", "/models", "Versions, aliases, promotion and lineage", "cube"),
    ("monitoring", "Monitoring", "/monitoring", "Served predictions and data drift", "pulse"),
    ("datasets", "Datasets", "/datasets", "Fingerprinted data and validation rules", "database"),
    ("features", "Features", "/features", "A feature store with point-in-time lookups", "layers"),
    ("llm", "Prompts", "/llm", "Prompt versions and traces of model calls", "chat"),
    ("audit", "Audit", "/audit", "Who changed what, and when", "list"),
    ("learn", "Learn", "/learn", "How these ideas map to other tools, with lessons", "book"),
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
        nav=NAV,
        version=mlops_lab.__version__,
        workspace_path=str(ws.home),
        line_chart=line_chart,
        ai_status=ollama.status,
        json_pretty=lambda v: json.dumps(v, indent=2, default=str),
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

    def error_response(request: Request, status_code: int, title: str, exc: Exception) -> Response:
        if request.url.path.startswith("/api/"):
            return JSONResponse({"detail": str(exc)}, status_code=status_code)
        return render(request, "error.html", status_code, title=title, message=str(exc))

    @app.exception_handler(NotFoundError)
    async def not_found(request: Request, exc: NotFoundError) -> Response:
        return error_response(request, 404, "Not found", exc)

    @app.exception_handler(InvalidInputError)
    async def bad_request(request: Request, exc: InvalidInputError) -> Response:
        return error_response(request, 400, "Invalid request", exc)

    @app.exception_handler(AIError)
    async def no_ai(request: Request, exc: AIError) -> Response:
        return error_response(request, 503, "AI help could not answer", exc)

    def get_run(run_id: str) -> Run:
        run = tracking.get_run(run_id)
        if run is None:
            raise NotFoundError(f"Run {run_id!r} does not exist.")
        return run

    def run_datasets(run_id: str) -> list[str]:
        with ws.db.connect() as conn:
            rows = conn.execute(
                "SELECT dataset FROM run_inputs WHERE run_id = ? ORDER BY dataset", (run_id,)
            ).fetchall()
        return [r["dataset"] for r in rows]

    # -- overview ------------------------------------------------------------

    @app.get("/")
    def overview(request: Request) -> Response:
        experiments = tracking.list_experiments()
        served = monitoring.served_models(ws)
        return render(
            request,
            "overview.html",
            active="overview",
            experiments=experiments,
            experiment_names={e.id: e.name for e in experiments},
            run_count=tracking.count_runs(),
            recent_runs=tracking.list_runs(limit=6),
            models=registry.list_models(),
            pipeline_summaries=[
                pipelines.summarize(ws, r) for r in pipelines.pipeline_runs(ws, limit=4)
            ],
            prediction_count=sum(s["count"] for s in served),
            dataset_count=len(datasets.list_datasets(ws)),
            activity=audit.list_entries(ws.db, limit=8),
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

    @app.post("/experiments")
    def create_experiment(name: Annotated[str, Form()]) -> RedirectResponse:
        experiment = tracking.get_or_create_experiment(name)
        return RedirectResponse(f"/experiments/{experiment.id}", status_code=303)

    @app.get("/experiments/{experiment_id}")
    def experiment_page(
        request: Request,
        experiment_id: int,
        q: Annotated[str, Query()] = "",
        asked: Annotated[str, Query()] = "",
    ) -> Response:
        experiment = tracking.get_experiment(experiment_id)
        if experiment is None:
            raise NotFoundError(f"Experiment {experiment_id} does not exist.")
        if q.strip():
            runs = tracking.search_runs(q, experiment=experiment.name, limit=None)
        else:
            runs = [r for r in tracking.list_runs(experiment_id) if r.parent_run_id is None]
        return render(
            request,
            "experiment.html",
            active="experiments",
            experiment=experiment,
            runs=runs,
            q=q,
            asked=asked,
            param_keys=sorted({k for r in runs for k in r.params}),
            metric_keys=sorted({k for r in runs for k in r.metrics}),
        )

    @app.post("/experiments/{experiment_id}/ask")
    def ask_experiment(experiment_id: int, question: Annotated[str, Form()]) -> RedirectResponse:
        experiment = tracking.get_experiment(experiment_id)
        if experiment is None:
            raise NotFoundError(f"Experiment {experiment_id} does not exist.")
        filter_string, _ = assistant.to_filter(ws, question, experiment.name)
        query = urlencode({"q": filter_string, "asked": question.strip()})
        return RedirectResponse(f"/experiments/{experiment_id}?{query}", status_code=303)

    @app.post("/experiments/{experiment_id}/rename")
    def rename_experiment(experiment_id: int, name: Annotated[str, Form()]) -> RedirectResponse:
        tracking.rename_experiment(experiment_id, name)
        return RedirectResponse(f"/experiments/{experiment_id}", status_code=303)

    @app.post("/experiments/{experiment_id}/tags")
    def experiment_tag(
        experiment_id: int, key: Annotated[str, Form()], value: Annotated[str, Form()]
    ) -> RedirectResponse:
        tracking.set_experiment_tags(experiment_id, {key: value})
        return RedirectResponse(f"/experiments/{experiment_id}", status_code=303)

    def show_run(
        request: Request,
        run: Run,
        explanation: assistant.Explanation | None = None,
        draft: assistant.Explanation | None = None,
    ) -> Response:
        artifacts = tracking.list_artifacts(run.id)
        histories = {key: tracking.metric_history(run.id, key) for key in sorted(run.metrics)}
        charts = {
            key: line_chart([(key, [(p.step, p.value) for p in points])])
            for key, points in histories.items()
            if len(points) > 1  # a metric logged once is just a number
        }
        children = tracking.list_child_runs(run.id)
        error = assistant.find_error(ws, run) if run.status == FAILED else None
        return render(
            request,
            "run.html",
            active="experiments",
            run=run,
            experiment=tracking.get_experiment(run.experiment_id),
            charts=charts,
            artifacts=artifacts,
            children=children,
            pipeline=pipelines.summarize(ws, run) if "pipeline" in run.tags else None,
            datasets_used=run_datasets(run.id),
            logged_models=[a.rsplit("/", 1)[0] for a in artifacts if a.endswith(f"/{MODEL_FILE}")],
            registered=[
                v for m in registry.list_models() for v in m.versions if v.run_id == run.id
            ],
            error=error,
            explanation=explanation,
            draft=draft,
        )

    @app.get("/runs/{run_id}")
    def run_page(request: Request, run_id: str) -> Response:
        return show_run(request, get_run(run_id))

    @app.post("/runs/{run_id}/explain")
    def explain_run(request: Request, run_id: str) -> Response:
        return show_run(request, get_run(run_id), explanation=assistant.explain(ws, run_id))

    @app.post("/runs/{run_id}/draft-notes")
    def draft_run_notes(request: Request, run_id: str) -> Response:
        return show_run(request, get_run(run_id), draft=assistant.draft_notes(ws, run_id))

    @app.post("/runs/{run_id}/notes")
    def run_notes(run_id: str, notes: Annotated[str, Form()]) -> RedirectResponse:
        tracking.set_notes(get_run(run_id).id, notes)
        return RedirectResponse(f"/runs/{run_id}", status_code=303)

    @app.post("/runs/{run_id}/tags")
    def run_tag(
        run_id: str, key: Annotated[str, Form()], value: Annotated[str, Form()]
    ) -> RedirectResponse:
        tracking.set_tags(get_run(run_id).id, {key: value})
        return RedirectResponse(f"/runs/{run_id}", status_code=303)

    @app.post("/runs/{run_id}/delete")
    def run_delete(run_id: str) -> RedirectResponse:
        run = get_run(run_id)
        tracking.delete_run(run.id)
        return RedirectResponse(f"/experiments/{run.experiment_id}", status_code=303)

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

    def runs_to_compare(run_ids: list[str] | None) -> list[Run]:
        ids = list(dict.fromkeys(run_ids or []))
        if not 1 <= len(ids) <= MAX_COMPARED_RUNS:
            raise InvalidInputError(f"Select between 1 and {MAX_COMPARED_RUNS} runs to compare.")
        return [get_run(run_id) for run_id in ids]

    @app.get("/compare")
    def compare(request: Request, run: Annotated[list[str] | None, Query()] = None) -> Response:
        return show_comparison(request, runs_to_compare(run))

    @app.post("/compare/explain")
    def explain_comparison(
        request: Request,
        run: Annotated[list[str] | None, Form()] = None,
        metric: Annotated[str, Form()] = "",
    ) -> Response:
        runs = runs_to_compare(run)
        explanation = assistant.explain(ws, [r.id for r in runs], metric or None)
        return show_comparison(request, runs, explanation, metric)

    def show_comparison(
        request: Request,
        runs: list[Run],
        explanation: assistant.Explanation | None = None,
        metric: str = "",
    ) -> Response:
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
            explanation=explanation,
            metric=metric,
        )

    # -- pipelines -----------------------------------------------------------

    @app.get("/pipelines")
    def pipelines_page(request: Request) -> Response:
        return render(
            request,
            "pipelines.html",
            active="pipelines",
            summaries=[pipelines.summarize(ws, r) for r in pipelines.pipeline_runs(ws)],
        )

    @app.get("/pipelines/{run_id}")
    def pipeline_page(request: Request, run_id: str) -> Response:
        run = get_run(run_id)
        if "pipeline" not in run.tags or run.parent_run_id is not None:
            raise NotFoundError(f"Run {run_id!r} is not a pipeline run.")
        return render(
            request,
            "pipeline.html",
            active="pipelines",
            run=run,
            summary=pipelines.summarize(ws, run),
            graph=json.loads(run.tags.get("pipeline.dag", "{}")),
        )

    # -- models --------------------------------------------------------------

    @app.get("/models")
    def models_page(request: Request) -> Response:
        return render(request, "models.html", active="models", models=registry.list_models())

    @app.get("/models/{name}")
    def model_page(request: Request, name: str, result: Annotated[str, Query()] = "") -> Response:
        return show_model(request, name, result)

    @app.post("/models/{name}/description")
    def describe_model(name: str, description: Annotated[str, Form()] = "") -> RedirectResponse:
        registry.set_description(name, description)
        return RedirectResponse(f"/models/{name}", status_code=303)

    @app.post("/models/{name}/draft-description")
    def draft_model_description(request: Request, name: str) -> Response:
        return show_model(request, name, draft=assistant.draft_description(ws, name))

    def show_model(
        request: Request,
        name: str,
        result: str = "",
        draft: assistant.Explanation | None = None,
    ) -> Response:
        model = registry.get_model(name)
        if model is None:
            raise NotFoundError(f"No registered model named {name!r}.")
        lineages = {v.version: registry.lineage(name, v.version) for v in model.versions}
        return render(
            request,
            "model.html",
            active="models",
            model=model,
            lineages=lineages,
            result=result,
            draft=draft,
        )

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

    @app.post("/models/{name}/promote")
    def promote_model(
        name: str,
        version: Annotated[int, Form()],
        metric: Annotated[str, Form()] = "accuracy",
        alias: Annotated[str, Form()] = "production",
        lower_is_better: Annotated[bool, Form()] = False,
    ) -> RedirectResponse:
        outcome = promotion.promote(
            ws, name, version, alias.strip(), metric.strip(), higher_is_better=not lower_is_better
        )
        return RedirectResponse(
            f"/models/{name}?{urlencode({'result': outcome.reason})}", status_code=303
        )

    # -- monitoring ----------------------------------------------------------

    @app.get("/monitoring")
    def monitoring_page(
        request: Request,
        reference: Annotated[str, Query()] = "",
        current: Annotated[str, Query()] = "",
        threshold: Annotated[float, Query(gt=0)] = monitoring.DEFAULT_THRESHOLD,
    ) -> Response:
        return show_monitoring(request, reference, current, threshold)

    @app.post("/monitoring/explain")
    def explain_drift(
        request: Request,
        reference: Annotated[str, Form()],
        current: Annotated[str, Form()],
        threshold: Annotated[float, Form(gt=0)] = monitoring.DEFAULT_THRESHOLD,
    ) -> Response:
        explanation = assistant.explain_drift(ws, reference, current, threshold)
        return show_monitoring(request, reference, current, threshold, explanation)

    def show_monitoring(
        request: Request,
        reference: str,
        current: str,
        threshold: float,
        explanation: assistant.Explanation | None = None,
    ) -> Response:
        served = monitoring.served_models(ws)
        names = sorted({s["model_name"] for s in served})
        drift = None
        if reference and current:
            drift = monitoring.drift_report(ws, reference, current, threshold)
        return render(
            request,
            "monitoring.html",
            active="monitoring",
            served=served,
            summaries={n: monitoring.prediction_summary(ws, n) for n in names},
            datasets=datasets.list_datasets(ws),
            reference=reference,
            current=current,
            threshold=threshold,
            drift=drift,
            drifted=bool(drift and monitoring.has_drift(drift)),
            explanation=explanation,
        )

    # -- datasets and features -----------------------------------------------

    @app.get("/datasets")
    def datasets_page(request: Request) -> Response:
        return render(
            request, "datasets.html", active="datasets", datasets=datasets.list_datasets(ws)
        )

    @app.post("/datasets")
    async def upload_dataset(
        file: Annotated[UploadFile, File()], name: Annotated[str, Form()] = ""
    ) -> RedirectResponse:
        folder = Path(tempfile.mkdtemp(prefix="mlops-lab-upload-"))
        try:
            # The browser chooses the file name: keep only its last part, never a path.
            filename = Path((file.filename or "").replace("\\", "/")).name
            source = folder / (filename if filename.strip(". ") else "upload.csv")
            source.write_bytes(await file.read())
            dataset = datasets.log_dataset(ws, source, name.strip() or None)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        return RedirectResponse(f"/datasets/{dataset.name}", status_code=303)

    @app.get("/datasets/{name}")
    def dataset_page(request: Request, name: str) -> Response:
        dataset = datasets.get_dataset(ws, name)
        rows = datasets.dataset_rows(ws, name)
        return render(
            request,
            "dataset.html",
            active="datasets",
            dataset=dataset,
            preview=rows[:10],
            report=None,
            rules_text="",
        )

    @app.post("/datasets/{name}/validate")
    def validate_page(request: Request, name: str, rules: Annotated[str, Form()] = "") -> Response:
        dataset = datasets.get_dataset(ws, name)
        report = datasets.validate_dataset(ws, name, datasets.parse_rules(rules))
        return render(
            request,
            "dataset.html",
            active="datasets",
            dataset=dataset,
            preview=datasets.dataset_rows(ws, name)[:10],
            report=report,
            rules_text=rules,
        )

    @app.get("/features")
    def features_page(
        request: Request,
        group: Annotated[str, Query()] = "",
        entity: Annotated[str, Query()] = "",
        as_of: Annotated[str, Query()] = "",
    ) -> Response:
        lookup = None
        if group and entity:
            lookup = features.get_features(ws, group, entity, as_of or None)
        return render(
            request,
            "features.html",
            active="features",
            groups=features.list_feature_groups(ws),
            group=group,
            entity=entity,
            as_of=as_of,
            lookup=lookup,
            looked_up=bool(group and entity),
        )

    @app.post("/features")
    def write_feature(
        group: Annotated[str, Form()],
        entity: Annotated[str, Form()],
        values: Annotated[str, Form()],
        event_time: Annotated[str, Form()] = "",
    ) -> RedirectResponse:
        try:
            parsed = json.loads(values)
        except json.JSONDecodeError as exc:
            raise InvalidInputError(f'Values must be JSON, e.g. {{"orders": 3}}: {exc}') from exc
        if not isinstance(parsed, dict):
            raise InvalidInputError('Values must be a JSON object, e.g. {"orders": 3}.')
        group, entity = group.strip(), entity.strip()
        features.write_features(ws, group, entity, parsed, event_time or None)
        return RedirectResponse(
            f"/features?{urlencode({'group': group, 'entity': entity})}", status_code=303
        )

    # -- prompts and traces --------------------------------------------------

    @app.get("/llm")
    def llm_page(request: Request) -> Response:
        prompts = [
            {**item, "template": llm.get_prompt(ws, item["name"])["template"]}
            for item in llm.list_prompts(ws)
        ]
        return render(
            request,
            "llm.html",
            active="llm",
            prompts=prompts,
            traces=llm.list_traces(ws, limit=30),
        )

    @app.post("/llm/prompts")
    def create_prompt(
        name: Annotated[str, Form()], template: Annotated[str, Form()]
    ) -> RedirectResponse:
        llm.register_prompt(ws, name.strip(), template)
        return RedirectResponse("/llm", status_code=303)

    # -- audit, learn, lab, export -------------------------------------------

    @app.get("/audit")
    def audit_page(request: Request) -> Response:
        return render(request, "audit.html", active="audit", entries=audit.list_entries(ws.db, 200))

    @app.get("/learn")
    def learn_page(request: Request) -> Response:
        return render(request, "learn.html", active="learn", rosetta=ROSETTA, lessons=LESSONS)

    @app.get("/lab")
    def lab_page(request: Request) -> Response:
        return render(request, "lab.html", active="learn")

    @app.get("/export")
    def export_page() -> FileResponse:
        folder = Path(tempfile.mkdtemp(prefix="mlops-lab-export-"))
        target = folder / "mlops-lab-workspace.zip"
        export_workspace(ws, target)
        return FileResponse(
            target,
            filename=target.name,
            media_type="application/zip",
            background=BackgroundTask(shutil.rmtree, folder, ignore_errors=True),
        )

    # -- JSON API for scripts and other tools --------------------------------

    @app.get("/api/experiments")
    def api_experiments() -> list[dict[str, Any]]:
        return [asdict(e) for e in tracking.list_experiments()]

    @app.get("/api/runs")
    def api_runs(
        filter_string: Annotated[str, Query(alias="filter")] = "",
        experiment: str | None = None,
        order_by: str | None = None,
        descending: bool = False,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    ) -> list[dict[str, Any]]:
        runs = tracking.search_runs(filter_string, experiment, order_by, descending, limit)
        return [asdict(r) for r in runs]

    @app.get("/api/runs/{run_id}")
    def api_run(run_id: str) -> dict[str, Any]:
        run = get_run(run_id)
        return {**asdict(run), "artifacts": tracking.list_artifacts(run.id)}

    @app.get("/api/models")
    def api_models() -> list[dict[str, Any]]:
        return [asdict(m) for m in registry.list_models()]

    @app.get("/api/models/{name}/versions/{version}/lineage")
    def api_lineage(name: str, version: int) -> dict[str, Any]:
        return registry.lineage(name, version)

    @app.get("/api/datasets")
    def api_datasets() -> list[dict[str, Any]]:
        return [asdict(d) for d in datasets.list_datasets(ws)]

    @app.get("/api/audit")
    def api_audit(limit: Annotated[int, Query(ge=1, le=500)] = 100) -> list[dict[str, Any]]:
        return audit.list_entries(ws.db, limit)

    return app
