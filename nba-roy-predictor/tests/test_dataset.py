import pandas as pd
import pytest

from roy.dataset import build_dataset


@pytest.fixture
def raw_tables():
    rookies = pd.DataFrame({
        "player_id": ["a01", "b01", "c01", "a02"],
        "player": ["Same Name", "Star*", "Bench", "Same Name"],  # two players share a name
        "debut": ["", "", "", ""],
        "team_id": ["BOS", "BOS", "LAL", "LAL"],
        "g": ["70", "82", "10", "60"],
        "pts": ["700", "1700", "20", "300"],
        "season": [2025, 2025, 2025, 2026],
    })
    votes = pd.DataFrame({
        "player_id": ["b01", "a01"], "player": ["Star", "Same Name"], "team_id": ["BOS", "BOS"],
        "votes_first": [90, 10], "points_won": [480, 100], "points_max": [500, 500],
        "award_share": [0.96, 0.2], "season": [2025, 2025],
    })
    standings = pd.DataFrame({
        "team_name": ["Boston Celtics", "Los Angeles Lakers", "Los Angeles Lakers"],
        "wins": [60, 40, 10], "losses": [22, 42, 5], "win_loss_pct": [.732, .488, .667],
        "gb": ["—", "20.0", "1.0"], "pts_per_g": [110, 105, 112], "opp_pts_per_g": [100, 106, 108],
        "srs": [8.0, -1.0, 3.0], "team_id": ["BOS", "LAL", "LAL"], "season": [2025, 2025, 2026],
    })
    return rookies, votes, standings


def test_keeps_players_who_share_a_name(raw_tables):
    df = build_dataset(*raw_tables)
    assert len(df) == 4
    assert (df["player"] == "Same Name").sum() == 2


def test_vote_share_zero_for_finished_seasons_and_missing_for_current(raw_tables):
    df = build_dataset(*raw_tables).set_index("player_id")
    assert df.loc["c01", "award_share"] == 0          # 2025 voting is known: no votes
    assert pd.isna(df.loc["a02", "award_share"])       # 2026 voting not announced yet
    assert not df.loc["a02", "voting_complete"]


def test_winner_and_team_record(raw_tables):
    df = build_dataset(*raw_tables).set_index("player_id")
    assert df["won_roy"].sum() == 1 and df.loc["b01", "won_roy"]
    assert df.loc["b01", "team_wins"] == 60
    assert df.loc["b01", "team_gb"] == 0              # leader's dash becomes 0
    assert df.loc["a02", "team_games"] == 15          # partial season record
    assert df.loc["b01", "player"] == "Star"           # Hall of Fame asterisk removed
