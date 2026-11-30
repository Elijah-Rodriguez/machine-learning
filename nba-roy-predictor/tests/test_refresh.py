from datetime import date

import pandas as pd

from roy import config, refresh
from roy.scrape import BlockedError


def test_pages_include_current_season_and_seasons_waiting_on_votes(monkeypatch):
    monkeypatch.setattr(config, "CURRENT_SEASON", 2027)
    stats = pd.DataFrame({"season": [2025, 2026, 2027], "voting_complete": [True, False, False]})
    pages = refresh.pages_to_refresh(stats)

    assert ("rookies", 2027) in pages and ("standings", 2027) in pages
    assert {("rookies", 2026), ("standings", 2026), ("roy", 2026)} <= set(pages)
    assert not any(season == 2025 for _, season in pages)  # finished seasons are never re-downloaded
    if date.today().month not in range(4, 10):
        assert ("roy", 2027) not in pages  # no award page mid-season


def test_blocked_download_leaves_data_untouched(monkeypatch):
    stats = pd.DataFrame({"season": [2027], "voting_complete": [False]})
    monkeypatch.setattr(refresh, "load_processed", lambda: stats)

    def blocked(*args, **kwargs):
        raise BlockedError("bot check")

    rebuilt = []
    monkeypatch.setattr(refresh, "fetch_many", blocked)
    monkeypatch.setattr(refresh.parse, "build_raw", lambda: rebuilt.append("parse"))

    assert refresh.main() == 1
    assert rebuilt == []


def test_invalid_data_is_not_saved(monkeypatch):
    stats = pd.DataFrame({"season": [2027], "voting_complete": [False]})
    monkeypatch.setattr(refresh, "load_processed", lambda: stats)
    monkeypatch.setattr(refresh, "fetch_many", lambda pages, force: [])
    monkeypatch.setattr(refresh.parse, "build_raw", lambda: {})
    monkeypatch.setattr(refresh.dataset, "build_from_raw", lambda raw: stats)
    monkeypatch.setattr(refresh, "log_run", lambda *args, **kwargs: None)

    def invalid(df, previous):
        raise refresh.DataValidationError("season 2026 dropped from 100 to 3 rookies")

    saved = []
    monkeypatch.setattr(refresh, "validate", invalid)
    monkeypatch.setattr(refresh.parse, "save_raw", lambda raw: saved.append("raw"))
    monkeypatch.setattr(refresh.dataset, "save", lambda df: saved.append("processed"))

    assert refresh.main() == 2
    assert saved == []
