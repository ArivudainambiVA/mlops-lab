# mlops-lab

**Learn MLOps by doing it, on your laptop.** One `pip install` gives you experiment tracking,
a model registry and a clean web UI. There is no cloud, Docker or Kubernetes involved.

```bash
pip install mlops-lab
mlops-lab demo     # fills your workspace with sample training runs
mlops-lab up       # opens http://127.0.0.1:8080
```

## Why this exists

Tools like MLflow and MLRun are powerful, but they are hard to set up and hard to read when
you are learning. `mlops-lab` keeps the same concepts and vocabulary (experiments, runs,
params, metrics, artifacts, model versions, aliases) in a small codebase you can read in an
afternoon. Whatever you learn here transfers to the real tools.

It is a **learning tool**, not a production system: single user, one SQLite file, no
authentication. See [What this is not](#what-this-is-not).

## Use it from Python

```python
import mlops_lab as lab

lab.set_experiment("house-prices")

with lab.start_run(name="baseline") as run:
    lab.log_params({"learning_rate": 0.01, "epochs": 50})
    for epoch in range(50):
        lab.log_metric("loss", train_one_epoch(), step=epoch)
    uri = lab.log_model(model)  # runs:/<run_id>/model

version = lab.register_model(uri, "house-price")
lab.set_alias("house-price", "production", version.version)

model = lab.load_model("models:/house-price@production")
```

Open the UI to browse runs, compare them side by side, see metric charts and move model
aliases. The **Lab** page walks you through the whole workflow step by step: compare runs,
register the best model, and promote it with an alias.

## What is in v0.1

| Area | What you get |
|---|---|
| Tracking | Experiments, runs, write-once params, step-based metrics, artifacts |
| Registry | Registered models, numbered versions, aliases such as `staging` / `production` |
| UI | Overview, experiments, run detail with charts, run comparison, models, guided lab |
| CLI | `mlops-lab up`, `mlops-lab demo`, `mlops-lab reset` |

Planned next: pipelines and one-click model serving, a feature store, drift monitoring, and an
optional team mode with users and audit logs. See the [changelog](https://github.com/Arivudainambi03/mlops-lab/blob/master/CHANGELOG.md).

## Where your data lives

Everything is stored in one folder, `~/.mlops-lab` by default (override it with the
`MLOPS_LAB_HOME` environment variable): a SQLite database plus an `artifacts/` directory.
Delete the folder, or run `mlops-lab reset --yes`, to start fresh.

## What this is not

- Not production software: no authentication, no multi-user safety, no scaling.
- Models are saved with `pickle`. Only load models from a workspace you trust.
- The UI listens on `127.0.0.1` only by default. Do not expose it to a network.

## Development

```bash
python -m venv .venv && .venv\Scripts\activate    # source .venv/bin/activate on macOS/Linux
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check . && mypy
```

## License

MIT