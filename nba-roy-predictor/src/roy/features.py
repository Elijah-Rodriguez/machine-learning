"""Turn the processed rookie table into model features.

Every feature is a per-game rate, a percentage, or a comparison against the
other rookies in the same season. Season totals (points, minutes, games) are
left out on purpose: the model is trained on finished seasons but is also
used partway through a season, when totals are still small. Per-game and
relative stats look the same in week 10 as they do in April.
"""

import numpy as np
import pandas as pd

# stats compared against the rest of that season's rookie class
RELATIVE_STATS = ["pts_per_g", "trb_per_g", "ast_per_g", "stl_per_g", "blk_per_g", "fg3_per_g", "mp_per_g"]

FEATURES = [
    # player availability and role
    "age", "games_pct", "mp_per_g",
    # per game production
    "pts_per_g", "trb_per_g", "ast_per_g", "stl_per_g", "blk_per_g", "tov_per_g", "fg3_per_g", "fta_per_g",
    # efficiency
    "fg_pct", "fg3_pct", "ft_pct", "ts_pct",
    # team success
    "team_win_pct", "team_srs",
    # compared to the rest of the rookie class
    *[f"{stat}_ratio" for stat in RELATIVE_STATS],
    "pts_rank", "pts_rank_pct",
]

TARGET = "award_share"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add feature columns to a processed rookie table (one row per rookie season)."""
    stats = df.copy()

    # per game stats that BBRef only gives as totals
    stats["tov_per_g"] = stats["tov"] / stats["g"]
    stats["fg3_per_g"] = stats["fg3"] / stats["g"]
    stats["fta_per_g"] = stats["fta"] / stats["g"]

    # true shooting % = points per shooting possession
    shooting_possessions = 2 * (stats["fga"] + 0.44 * stats["fta"])
    stats["ts_pct"] = (stats["pts"] / shooting_possessions).replace([np.inf, -np.inf], np.nan)

    # share of the team's games the rookie played (traded players can go over 1)
    stats["games_pct"] = (stats["g"] / stats["team_games"]).clip(upper=1)

    # each stat divided by the rookie class average for that season
    season_means = stats.groupby("season")[RELATIVE_STATS].transform("mean")
    for stat in RELATIVE_STATS:
        stats[f"{stat}_ratio"] = stats[stat] / season_means[stat]

    # scoring rank among rookies that season (1 = leading scorer)
    stats["pts_rank"] = stats.groupby("season")["pts_per_g"].rank(ascending=False, method="min")
    stats["pts_rank_pct"] = stats.groupby("season")["pts_per_g"].rank(pct=True)

    return stats
