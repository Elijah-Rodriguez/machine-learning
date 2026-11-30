"""Smoke test: every page of the Streamlit app renders without errors."""

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))


@pytest.mark.parametrize("page", [None, "views/past_seasons.py", "views/model_performance.py"])
def test_page_renders(page):
    at = AppTest.from_file(str(APP_DIR / "streamlit_app.py"), default_timeout=60)
    at.run()
    if page:
        at.switch_page(page)
        at.run()
    assert not at.exception
    assert at.title  # every page has a title
