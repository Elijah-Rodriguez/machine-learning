"""Cached loaders for the CSVs the app reads. Call ``clear()`` after a refresh."""

import json

import pandas as pd
import streamlit as st

from roy import config
from roy.diagnostics import DIAGNOSTICS_DIR
from roy.predict import HISTORY_FILE, uncertainty_file
from roy.tracking import RUNS_FILE
from roy.train import CHAMPION_FILE, MODEL_CARD_FILE


def _read(path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs) if path.exists() else pd.DataFrame()


@st.cache_data
def history() -> pd.DataFrame:
    """Every saved in-season ladder snapshot."""
    return _read(HISTORY_FILE)


@st.cache_data
def processed() -> pd.DataFrame:
    return _read(config.PROCESSED_DIR / "rookies.csv")


@st.cache_data
def report(name: str) -> pd.DataFrame:
    """A CSV from reports/, e.g. report("backtest_summary")."""
    return _read(config.REPORTS_DIR / f"{name}.csv")


@st.cache_data
def runs() -> pd.DataFrame:
    return _read(RUNS_FILE)


@st.cache_data
def model_card() -> dict:
    return json.loads(MODEL_CARD_FILE.read_text()) if MODEL_CARD_FILE.exists() else {}


@st.cache_data
def champion() -> dict:
    return json.loads(CHAMPION_FILE.read_text()) if CHAMPION_FILE.exists() else {}


@st.cache_data
def uncertainty(season: int) -> pd.DataFrame:
    """Share range and chance of finishing #1 for the season's latest ladder."""
    return _read(uncertainty_file(season))


@st.cache_data
def diagnostics(name: str) -> pd.DataFrame:
    """A CSV from reports/diagnostics/, e.g. diagnostics("confidence_intervals")."""
    return _read(DIAGNOSTICS_DIR / f"{name}.csv")


@st.cache_data
def health_checks() -> list[dict]:
    path = DIAGNOSTICS_DIR / "health_checks.json"
    return json.loads(path.read_text()) if path.exists() else []


def clear() -> None:
    st.cache_data.clear()
