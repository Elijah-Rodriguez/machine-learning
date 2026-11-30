"""Compare a predicted ROY ladder with the real voting results.

Metrics are computed one season at a time (a season is one "ranking
problem") and then averaged across seasons:

    top1_hit          predicted #1 actually won the award
    top3_hit          the winner was somewhere in the predicted top 3
    winner_pred_rank  where the model ranked the actual winner (1 is best)
    ndcg_at_5         quality of the predicted top 5, weighted by real vote share (1.0 is perfect)
    spearman          rank correlation between predicted and real order among players who got votes
    mae_share         average vote-share error among players who got votes (models only)
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score


def add_ranks(season_df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    """Rank one season's rookies by prediction and by real vote share."""
    ladder = season_df.copy()
    ladder["predicted_rank"] = ladder[pred_col].rank(ascending=False, method="first").astype(int)
    # only players who received votes get a real rank
    ladder["actual_rank"] = ladder["award_share"].where(ladder["award_share"] > 0).rank(ascending=False, method="min")
    return ladder.sort_values("predicted_rank")


def season_metrics(season_df: pd.DataFrame, pred_col: str, is_share: bool = True) -> dict:
    """Score one season's predictions. ``is_share`` is False for baselines that only rank (e.g. PPG)."""
    ladder = add_ranks(season_df, pred_col)
    winners = ladder[ladder["won_roy"]]
    vote_getters = ladder[ladder["award_share"] > 0]

    winner_pred_rank = winners["predicted_rank"].min()  # co-winners: best ranked one counts

    if len(vote_getters) >= 3:
        spearman = spearmanr(vote_getters["award_share"], vote_getters[pred_col]).statistic
    else:
        spearman = np.nan

    return {
        "season": int(ladder["season"].iloc[0]),
        "predicted_winner": ladder["player"].iloc[0],
        "actual_winner": " / ".join(winners["player"]),
        "top1_hit": bool(winner_pred_rank == 1),
        "top3_hit": bool(winner_pred_rank <= 3),
        "winner_pred_rank": int(winner_pred_rank),
        "ndcg_at_5": ndcg_score([ladder["award_share"]], [ladder[pred_col]], k=5),
        "spearman": spearman,
        "mae_share": (vote_getters[pred_col] - vote_getters["award_share"]).abs().mean() if is_share else np.nan,
    }


def score_seasons(df: pd.DataFrame, pred_col: str, is_share: bool = True) -> pd.DataFrame:
    """Run ``season_metrics`` on every season with finished voting."""
    finished = df[df["voting_complete"]]
    rows = [season_metrics(season_df, pred_col, is_share) for _, season_df in finished.groupby("season")]
    return pd.DataFrame(rows)


def summarize(season_scores: pd.DataFrame) -> dict:
    """Average the per-season metrics into one row."""
    numeric = ["top1_hit", "top3_hit", "winner_pred_rank", "ndcg_at_5", "spearman", "mae_share"]
    summary = season_scores[numeric].astype(float).mean().round(4).to_dict()
    summary["n_seasons"] = len(season_scores)
    return summary
