"""mlops-lab: a complete MLOps stack on your laptop, for learning."""

from mlops_lab.sdk import (
    close,
    end_run,
    get_workspace,
    load_model,
    log_artifact,
    log_metric,
    log_model,
    log_param,
    log_params,
    register_model,
    set_alias,
    set_experiment,
    set_workspace,
    start_run,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "close",
    "end_run",
    "get_workspace",
    "load_model",
    "log_artifact",
    "log_metric",
    "log_model",
    "log_param",
    "log_params",
    "register_model",
    "set_alias",
    "set_experiment",
    "set_workspace",
    "start_run",
]
