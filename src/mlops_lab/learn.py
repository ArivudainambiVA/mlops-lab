"""Content for the Learn page: how mlops-lab calls map to other tools, and guided lessons.

The mapping is approximate: each tool has its own concepts, and the table only shows the
closest equivalent.
"""

from __future__ import annotations

ROSETTA: list[dict[str, str]] = [
    {
        "lab": 'lab.set_experiment("churn")',
        "mlflow": 'mlflow.set_experiment("churn")',
        "wandb": 'wandb.init(project="churn")',
        "concept": "Group related runs",
    },
    {
        "lab": 'with lab.start_run(name="baseline"):',
        "mlflow": 'with mlflow.start_run(run_name="baseline"):',
        "wandb": 'run = wandb.init(name="baseline")',
        "concept": "One training attempt",
    },
    {
        "lab": 'lab.log_params({"lr": 0.1})',
        "mlflow": 'mlflow.log_params({"lr": 0.1})',
        "wandb": 'wandb.config.update({"lr": 0.1})',
        "concept": "Settings that do not change",
    },
    {
        "lab": 'lab.log_metric("loss", 0.4, step=3)',
        "mlflow": 'mlflow.log_metric("loss", 0.4, step=3)',
        "wandb": 'wandb.log({"loss": 0.4}, step=3)',
        "concept": "Numbers that change over time",
    },
    {
        "lab": 'lab.set_tag("team", "data")',
        "mlflow": 'mlflow.set_tag("team", "data")',
        "wandb": "run.tags += ('data',)",
        "concept": "Labels to find runs by",
    },
    {
        "lab": 'lab.search_runs("metrics.loss < 0.5")',
        "mlflow": 'mlflow.search_runs(filter_string="metrics.loss < 0.5")',
        "wandb": 'api.runs(filters={"summary_metrics.loss": {"$lt": 0.5}})',
        "concept": "Find the good runs",
    },
    {
        "lab": "lab.log_model(model, input_example=X[:5])",
        "mlflow": "mlflow.sklearn.log_model(model, ...)",
        "wandb": "wandb.log_artifact(...)",
        "concept": "Save a trained model with its input shape",
    },
    {
        "lab": 'lab.register_model(uri, "churn")',
        "mlflow": 'mlflow.register_model(uri, "churn")',
        "wandb": "run.link_artifact(...)",
        "concept": "Give the model a name and a version",
    },
    {
        "lab": 'lab.set_alias("churn", "production", 2)',
        "mlflow": 'client.set_registered_model_alias("churn", "production", 2)',
        "wandb": "artifact.aliases.append('production')",
        "concept": "Point a stable name at a version",
    },
    {
        "lab": 'lab.load_model("models:/churn@production")',
        "mlflow": 'mlflow.pyfunc.load_model("models:/churn@production")',
        "wandb": "artifact.download()",
        "concept": "Load the version an alias points to",
    },
    {
        "lab": "lab.sweep(train, {...}, method='random', n_trials=20)",
        "mlflow": "(Optuna or Ray Tune)",
        "wandb": "wandb.sweep(...)",
        "concept": "Try many settings and keep the best",
    },
    {
        "lab": "@lab.step / @lab.pipeline",
        "mlflow": "(MLflow Pipelines, now retired)",
        "wandb": "(use a workflow tool)",
        "concept": "Steps that feed each other, run in order",
    },
    {
        "lab": "lab.log_dataset('data.csv')",
        "mlflow": "mlflow.data.from_pandas(df)",
        "wandb": "wandb.Artifact('data', type='dataset')",
        "concept": "Record exactly which data was used",
    },
    {
        "lab": "lab.promote('churn', 3, metric='accuracy')",
        "mlflow": "(a CI check, then set_registered_model_alias)",
        "wandb": "(registry approval workflow)",
        "concept": "Only move 'production' if it is better",
    },
    {
        "lab": "lab.evaluate(cases, predict)",
        "mlflow": "mlflow.evaluate(...)",
        "wandb": "weave.Evaluation(...)",
        "concept": "Score a model or prompt on test cases",
    },
    {
        "lab": "lab.register_prompt('qa', 'Answer: {question}')",
        "mlflow": "(prompts in MLflow 3 GenAI)",
        "wandb": "weave.publish(...)",
        "concept": "Version the prompt text, not just code",
    },
]

LESSONS: list[dict[str, str]] = [
    {
        "title": "Track your first run",
        "page": "/experiments",
        "goal": "Log params and metrics so you can see what happened.",
        "code": (
            'with lab.start_run(name="first"):\n'
            '    lab.log_params({"lr": 0.1})\n'
            '    lab.log_metric("loss", 0.5, step=0)'
        ),
    },
    {
        "title": "Compare runs",
        "page": "/experiments",
        "goal": "Put runs side by side and see which settings won.",
        "code": 'mlops-lab search "params.lr >= 0.1" --order-by metrics.loss',
    },
    {
        "title": "Register and alias a model",
        "page": "/models",
        "goal": "Name a model, version it, and point 'production' at it.",
        "code": (
            'version = lab.register_model(uri, "churn")\n'
            'lab.set_alias("churn", "production", version.version)'
        ),
    },
    {
        "title": "Serve the model",
        "page": "/monitoring",
        "goal": "Call the model over HTTP, the way an app would.",
        "code": "mlops-lab serve models:/churn@production --port 5001",
    },
    {
        "title": "Run a sweep",
        "page": "/experiments",
        "goal": "Try many settings automatically and keep the best.",
        "code": 'lab.sweep(train, {"lr": [0.01, 0.1]}, metric="loss")',
    },
    {
        "title": "Build a pipeline",
        "page": "/pipelines",
        "goal": "Chain steps so each one feeds the next, with caching.",
        "code": (
            "@lab.step\n"
            "def prepare(path): ...\n\n"
            "@lab.pipeline\n"
            "def train(path='data.csv'):\n"
            "    return fit(prepare(path))"
        ),
    },
    {
        "title": "Check your data",
        "page": "/datasets",
        "goal": "Fingerprint a dataset and reject rows that break the rules.",
        "code": (
            'lab.log_dataset("churn.csv")\n'
            'lab.validate_dataset("churn", {"age": {"type": "number", "min": 0}})'
        ),
    },
    {
        "title": "Build training data without peeking",
        "page": "/features",
        "goal": "Use only the features known at the time of each event.",
        "code": 'lab.write_features("customers", "c1", {"orders": 3}, event_time="2024-01-01")',
    },
    {
        "title": "Detect drift",
        "page": "/monitoring",
        "goal": "Compare new data with the data the model was trained on.",
        "code": 'drift_report(ws, reference="train", current="march")',
    },
    {
        "title": "Version prompts and trace calls",
        "page": "/llm",
        "goal": "Keep prompt versions and a log of every call.",
        "code": "v = lab.register_prompt('qa', 'Answer: {question}')",
    },
    {
        "title": "Ask AI about your runs",
        "page": "/experiments",
        "goal": "Search in plain English and get results explained. Needs Ollama (ollama.com).",
        "code": ('mlops-lab ask "runs with loss below 0.5"\nprint(lab.ai.explain(run_id).text)'),
    },
    {
        "title": "Read the audit trail",
        "page": "/audit",
        "goal": "See who changed what, and when.",
        "code": "# Open the Audit page after making a few changes",
    },
]
