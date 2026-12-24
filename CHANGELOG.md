# Changelog

All notable changes are documented here. The project follows [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-24

### Added
- Tags and notes on runs; tags on experiments. Rename experiments; delete runs (refused when a run backs a registered model).
- Search: `search_runs("metrics.loss < 0.5 and tags.team = 'data'", order_by=...)` in the SDK, `mlops-lab search` in the CLI, and `/api/runs`.
- `log_text`, `log_dict`, `log_environment()` (Python, platform, git commit, command line, installed packages).
- Nested runs (`start_run(nested=True)`) and hyperparameter sweeps: `lab.sweep(train, space, method="grid" | "random")`.
- Pipelines: `@lab.step` (with `retries`, `cache`) and `@lab.pipeline`, run with `lab.run_pipeline` or `mlops-lab run-pipeline`. Steps are cached by name, code and arguments. Scheduling prints the Windows Task Scheduler or cron command.
- Model signatures from `input_example`, saved in `MLmodel.json`; `lab.autolog()` records estimator parameters.
- Serving: `mlops-lab serve models:/name@production` (POST `/invocations`) and `mlops-lab predict` for CSV files. Every call is recorded for monitoring.
- Promotion gate: `lab.promote(name, version, metric=...)` moves an alias only when the metric improves.
- Lineage view for each model version, and `/api/models/{name}/versions/{v}/lineage`.
- Datasets: CSV fingerprinting (SHA-256), linking to runs, and validation rules (`lab.validate_dataset`).
- Local feature store with point-in-time lookups (`lab.write_features`, `get_features`, `point_in_time_join`).
- Drift detection with PSI and KS statistics, and a Monitoring page.
- Prompt registry, traces and `lab.evaluate`.
- Audit log of changes, shown on the Audit page.
- Export and import of a whole workspace as a zip (`mlops-lab export` / `import`), with checks against unsafe paths.
- AI help with a local model through Ollama (optional): `lab.ai`, `mlops-lab ask` and `mlops-lab explain`, and buttons in the UI. Search in plain English, explain runs, failures and drift, and draft notes and descriptions.
- The traceback of a failed run is saved as `error/traceback.txt` and shown on its page.
- Descriptions of registered models can be edited in the UI.
- Learn page: a table mapping mlops-lab calls to MLflow and W&B, and guided lessons.
- New web UI: dark top bar with section tabs, stat cards, pipeline progress, and forms for every feature.
- JSON API for experiments, runs, models, datasets and the audit log.

### Changed
- The database schema is versioned with migrations. Existing workspaces are upgraded automatically the first time they are opened.
- Models are saved with an `MLmodel.json` file next to the pickle.
- `start_run()` still refuses a second run unless `nested=True` is passed.
- `mlops-lab reset` also removes datasets and cached steps.
- `mlops-lab demo` models accept a list of inputs as well as one number, so they can be served.

### Fixed
- Models logged under a name with a space can be registered and loaded.

## [0.1.0] - 2026-12-15

### Added
- Experiment tracking: experiments, runs, params, metrics, artifacts.
- Model registry: registered models, versions, aliases.
- Web UI: overview, experiments, run detail with charts, run comparison, models, guided lab.
- CLI: `up`, `demo`, `reset`.
