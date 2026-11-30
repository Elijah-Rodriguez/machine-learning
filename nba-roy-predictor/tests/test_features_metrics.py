import pandas as pd
import pytest

from roy.features import FEATURES, build_features
from roy.metrics import add_ranks, season_metrics


@pytest.fixture
def season():
    # one finished season: B won, A second, C no votes
    return pd.DataFrame({
        "season": [2025] * 3,
        "player": ["A", "B", "C"],
        "g": [80, 40, 10], "team_games": [82, 82, 82],
        "pts": [1600, 1000, 30], "fga": [1300, 700, 30], "fta": [300, 200, 5],
        "tov": [160, 80, 10], "fg3": [100, 40, 2],
        "mp_per_g": [34, 30, 8], "pts_per_g": [20, 25, 3], "trb_per_g": [5, 6, 1], "ast_per_g": [4, 3, 1],
        "stl_per_g": [1, 1, 0], "blk_per_g": [0.5, 1, 0],
        "award_share": [0.4, 0.9, 0.0], "won_roy": [False, True, False], "voting_complete": [True] * 3,
    })


def test_features_ignore_season_totals(season):
    stats = build_features(season)
    # a 40-game season and an 80-game season with the same per-game numbers look the same
    assert stats.loc[1, "pts_rank"] == 1
    assert stats.loc[1, "games_pct"] == pytest.approx(40 / 82)
    assert stats["pts_per_g_ratio"].mean() == pytest.approx(1)
    assert not {"g", "mp", "pts", "season"} & set(FEATURES)


def test_add_ranks_compares_predicted_and_actual_order(season):
    season["prediction"] = [0.7, 0.5, 0.1]
    ladder = add_ranks(season, "prediction").set_index("player")
    assert ladder.loc["A", "predicted_rank"] == 1 and ladder.loc["A", "actual_rank"] == 2
    assert ladder.loc["B", "predicted_rank"] == 2 and ladder.loc["B", "actual_rank"] == 1
    assert pd.isna(ladder.loc["C", "actual_rank"])  # no votes, no real rank


def test_season_metrics_miss_and_hit(season):
    season["prediction"] = [0.7, 0.5, 0.1]
    miss = season_metrics(season, "prediction")
    assert (miss["top1_hit"], miss["top3_hit"], miss["winner_pred_rank"]) == (False, True, 2)
    assert miss["predicted_winner"] == "A" and miss["actual_winner"] == "B"

    season["prediction"] = [0.4, 0.9, 0.0]
    perfect = season_metrics(season, "prediction")
    assert perfect["top1_hit"] and perfect["ndcg_at_5"] == pytest.approx(1)
    assert perfect["mae_share"] == pytest.approx(0)


def test_points_per_team_game_penalizes_missed_games(season):
    stats = build_features(season).set_index("player")
    # B scores more per game (25 vs 20) but played 40 of 82 games
    assert stats.loc["B", "pts_rank"] == 1
    assert stats.loc["B", "pts_per_team_g"] == pytest.approx(1000 / 82)
    assert stats.loc["A", "pts_per_team_g_rank"] == 1
