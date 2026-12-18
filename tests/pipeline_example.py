"""A pipeline the command line tests run with ``mlops-lab run-pipeline``."""

from mlops_lab import pipeline, step


@step
def double(x: int) -> int:
    return x * 2


@pipeline(name="cli-demo")
def demo_pipeline(x: int = 1) -> int:
    return double(x)
