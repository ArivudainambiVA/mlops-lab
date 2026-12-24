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

## What you get

| Area | Features |
|---|---|
| Tracking | Experiments, runs, write-once params, step-based metrics, artifacts |
| Registry | Registered models, numbered versions, aliases such as `staging` / `production` |
| UI | Overview, experiments, run detail with charts, run comparison, models, guided lab |
| Training | Hyperparameter sweeps, cached pipelines with retries, daily schedules |
| Serving | An HTTP API and CSV scoring for any model, promotion only when a metric improves |
| Data | Dataset fingerprints and validation, a feature store, drift monitoring |
| LLM | Prompt versions, traces, evaluation, and AI help from a local model |
| Workspace | Search, lineage, an audit log, export and import |

See the [changelog](https://github.com/ArivudainambiVA/mlops-lab/blob/master/CHANGELOG.md) for what is new.

## Serve a model and run pipelines

```bash
mlops-lab serve models:/house-price@production      # POST /invocations {"inputs": [[0.5]]}
mlops-lab predict models:/house-price@production --input new.csv
mlops-lab run-pipeline my_pipelines:train --param learning_rate=0.1
mlops-lab schedule my_pipelines:train --at 02:00    # prints a daily job for this folder
```

Run these from your project folder, so your own modules can be found. Define model classes in a
module rather than in the training script itself: a pickled model stores only where its class lives.

## AI help (optional)

With [Ollama](https://ollama.com) running on your machine, a small language model can answer
questions about your work. It is free, needs no API key, and your data stays on your computer.

```bash
ollama pull llama3.2:3b                                # once, about 2 GB
mlops-lab ask "failed runs with learning rate above 0.1"
mlops-lab explain 31096ea3 dd032d5c                    # compare runs by the ids search prints
```

```python
lab.ai.search("runs with loss below 0.5").runs
print(lab.ai.explain(run_id).text)  # also says why a failed run failed
```

The same help appears as buttons in the UI: ask for runs, explain a run, a comparison or data
drift, and draft notes or model descriptions. Without Ollama the buttons are hidden and everything
else works as usual.

Small models make mistakes, so mlops-lab works out the facts itself (such as which run is best) and
shows them next to the AI's text. Searches show the filter that was used, and the AI never changes
anything: drafts are only saved when you save them.

| Variable | Meaning |
|---|---|
| `MLOPS_LAB_AI_MODEL` | Model to use (default: the first one installed) |
| `MLOPS_LAB_AI_URL` | Where Ollama listens (default `http://127.0.0.1:11434`), or `off`. Your run data is sent to this address |

## Where your data lives

Everything is stored in one folder, `~/.mlops-lab` by default (override it with the
`MLOPS_LAB_HOME` environment variable): a SQLite database plus `artifacts/`,
`datasets/` and `cache/` directories.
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