"""Project paths and season constants, shared by every pipeline stage."""

from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
HTML_DIR = DATA_DIR / "html"            # raw scraped pages (gitignored)
RAW_DIR = DATA_DIR / "raw"              # tables parsed straight from HTML
PROCESSED_DIR = DATA_DIR / "processed"  # cleaned, merged modeling dataset
PREDICTIONS_DIR = DATA_DIR / "predictions"  # current season ladders + weekly history
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

FIRST_SEASON = 1980
# Seasons are named by the year they end in: the 2026-27 season is 2027.
# A new season starts in October.
CURRENT_SEASON = date.today().year + 1 if date.today().month >= 10 else date.today().year

# the most recent finished seasons are kept out of tuning so they can be
# used as a clean test set
HOLDOUT_SEASONS = 5
# first season of the walk-forward backtest (needs ~20 seasons of history before it)
BACKTEST_START = 2001
RANDOM_STATE = 42
