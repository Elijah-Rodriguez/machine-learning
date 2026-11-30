"""Experiment tracking: every tuning, training, evaluation and refresh run is
logged to MLflow and to reports/runs.csv.

- MLflow (``mlflow ui --backend-store-uri sqlite:///mlflow.db``) is the full
  record: params, metrics, tags and artifacts (charts, model files) per run,
  plus the model registry used by roy.promote.
- reports/runs.csv is a small committed copy of the same rows, read by the
  Streamlit app and anywhere MLflow isn't available.

Each run records what was run (stage, model, params), what it was run on
(git commit + a hash of the dataset) and how it scored.
"""

import hashlib
import json
import math
import os
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

from roy import config

RUNS_FILE = config.REPORTS_DIR / "runs.csv"
MLFLOW_URI = f"sqlite:///{(config.PROJECT_ROOT / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT = "roy-predictor"

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # quiet MLflow's startup message

try:
    import mlflow
except ImportError:  # the app can run without MLflow installed
    mlflow = None


def git_commit() -> str:
    """Short hash of the current commit, marked "-dirty" if there are uncommitted changes."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=config.PROJECT_ROOT, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], capture_output=True, text=True,
                               cwd=config.PROJECT_ROOT).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def data_hash(path=config.PROCESSED_DIR / "rookies.csv") -> str:
    """First 10 characters of the dataset's MD5, so runs on different data are easy to spot."""
    return hashlib.md5(path.read_bytes()).hexdigest()[:10]


def setup_mlflow() -> bool:
    """Point MLflow at the project's local database. Returns False if MLflow isn't installed."""
    if mlflow is None:
        return False
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    return True


def _log_to_mlflow(row: dict, params: dict, metrics: dict, artifacts: list[Path]) -> str | None:
    if not setup_mlflow():
        return None
    with mlflow.start_run(run_name=f"{row['stage']}: {row['model']}") as run:
        mlflow.set_tags({key: row[key] for key in ("stage", "model", "git_commit", "data_hash", "notes")})
        # MLflow params are strings with a length limit; long lists (feature names) are stored as JSON
        mlflow.log_params({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                           for key, value in params.items()})
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()
                            if isinstance(value, (int, float)) and not math.isnan(value)})
        for path in artifacts:
            if Path(path).exists():
                mlflow.log_artifact(str(path))
        return run.info.run_id


def log_run(stage: str, model: str, params: dict, metrics: dict, notes: str = "",
            artifacts: list[Path] = ()) -> dict:
    """Log one run to MLflow and append it to reports/runs.csv. Returns the CSV row."""
    row = {
        "run_id": datetime.now().strftime("%Y%m%d-%H%M%S"),
        "stage": stage,
        "model": model,
        "git_commit": git_commit(),
        "data_hash": data_hash(),
        **{f"metric_{name}": value for name, value in metrics.items()},
        "params": json.dumps(params, sort_keys=True, default=str),
        "notes": notes,
    }
    row["mlflow_run_id"] = _log_to_mlflow(row, params, metrics, list(artifacts))

    RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(RUNS_FILE) if RUNS_FILE.exists() else pd.DataFrame()
    pd.concat([runs, pd.DataFrame([row])], ignore_index=True).to_csv(RUNS_FILE, index=False)
    return row
