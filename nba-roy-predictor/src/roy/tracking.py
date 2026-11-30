"""Lightweight experiment tracking: every tuning, training and evaluation run
appends one row to reports/runs.csv.

Each row records what was run (stage, model, params), what it was run on
(git commit + a hash of the dataset) and how it scored. That is enough to
answer "did this change make the model better?" and to reproduce any run.
"""

import hashlib
import json
import subprocess
from datetime import datetime

import pandas as pd

from roy import config

RUNS_FILE = config.REPORTS_DIR / "runs.csv"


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


def log_run(stage: str, model: str, params: dict, metrics: dict, notes: str = "") -> dict:
    """Append one run to reports/runs.csv and return the row."""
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
    RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(RUNS_FILE) if RUNS_FILE.exists() else pd.DataFrame()
    pd.concat([runs, pd.DataFrame([row])], ignore_index=True).to_csv(RUNS_FILE, index=False)
    return row
