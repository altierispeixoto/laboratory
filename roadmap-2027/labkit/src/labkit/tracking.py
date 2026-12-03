"""Optional local MLflow logging for an eval summary (``uv sync --extra mlflow``)."""

from __future__ import annotations

import os
from typing import Any

from labkit.harness import EvalResult
from labkit.paths import roadmap_root


def default_tracking_uri() -> str:
    """Return ``$MLFLOW_TRACKING_URI``, or a local SQLite store in ``roadmap-2027/mlruns/``."""
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if uri:
        return uri
    store = roadmap_root() / "mlruns"
    store.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{store / 'mlflow.db'}"


def log_eval(result: EvalResult, experiment: str, params: dict[str, Any] | None = None) -> str:
    """Log metrics, metadata and the result files of an eval to MLflow; return the run id."""
    try:
        import mlflow
    except ImportError as exc:
        raise ImportError("MLflow is not installed; run `uv sync --extra mlflow`") from exc

    mlflow.set_tracking_uri(default_tracking_uri())
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=result.metadata.get("run_name")) as run:
        mlflow.log_params({**(params or {}), "seed": result.metadata.get("seed")})
        mlflow.log_metrics(result.metrics)
        mlflow.set_tags({k: str(v) for k, v in result.metadata.items() if v is not None})
        mlflow.log_artifacts(str(result.out_dir))
        return run.info.run_id
