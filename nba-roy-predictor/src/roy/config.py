"""Project paths and season constants, shared by every pipeline stage."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
HTML_DIR = DATA_DIR / "html"            # raw scraped pages (gitignored)
RAW_DIR = DATA_DIR / "raw"              # tables parsed straight from HTML
PROCESSED_DIR = DATA_DIR / "processed"  # cleaned, merged modeling dataset
REFERENCE_DIR = DATA_DIR / "reference"  # hand-maintained lookup tables
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

FIRST_SEASON = 1980
# Seasons are named by the year they end in: the 2026-27 season is 2027.
CURRENT_SEASON = 2027
