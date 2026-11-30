import pandas as pd
import pytest

from roy import config
from roy.validate import DataValidationError, validate


@pytest.fixture
def dataset(monkeypatch):
    """A small valid processed dataset: one finished season (20 rookies) and the current one (6)."""
    monkeypatch.setattr(config, "CURRENT_SEASON", 2027)
    rows = []
    for season, n in [(2026, 20), (2027, 6)]:
        for i in range(n):
            rows.append({
                "player_id": f"rookie{chr(97 + i)}{season % 100:02d}",  # BBRef style, e.g. "rookiea26"
                "player": f"Rookie {i}", "season": season, "team_id": "BOS", "age": 20.0, "g": 50.0,
                "pts_per_g": 10.0, "trb_per_g": 4.0, "ast_per_g": 2.0, "mp_per_g": 25.0,
                "fg_pct": 0.45, "fg3_pct": 0.35, "ft_pct": 0.75, "team_games": 82.0, "team_wins": 41.0,
                "team_win_pct": 0.5, "dbpm": 0.0, "stl_pct": 1.5, "blk_pct": 1.0, "drb_pct": 12.0,
                "voting_complete": season == 2026,
                "award_share": (0.9 if i == 0 else 0.0) if season == 2026 else None,
                "won_roy": season == 2026 and i == 0,
            })
    return pd.DataFrame(rows)


def test_valid_dataset_passes(dataset):
    validate(dataset, previous=dataset)


@pytest.mark.parametrize("break_it, message", [
    (lambda df: pd.concat([df, df.head(1)]), "duplicate player-season"),
    (lambda df: df.assign(fg_pct=df["fg_pct"].where(df.index != 3, 45.0)), "fg_pct"),
    (lambda df: df.assign(team_wins=df["team_wins"].where(df.index != 3, None)), "did not match a team"),
    (lambda df: df.assign(won_roy=False), "ROY winners"),
    (lambda df: df[(df["season"] != 2026) | (df.index < 10)], "season 2026"),
])
def test_broken_dataset_fails(dataset, break_it, message):
    with pytest.raises(DataValidationError, match=message):
        validate(break_it(dataset), previous=dataset)
