"""Display names for columns and metrics, plus the glossary shown in the app.

Code uses Basketball-Reference's column names (``pts_per_g``); charts and
tables show the short label ("PPG"). Each entry is (short label, meaning).
"""

GLOSSARY = {
    # player stats
    "age": ("Age", "Player's age during the season"),
    "g": ("G", "Games played"),
    "games_pct": ("G%", "Share of the team's games the rookie has played"),
    "mp_per_g": ("MPG", "Minutes per game"),
    "pts_per_g": ("PPG", "Points per game"),
    "trb_per_g": ("RPG", "Rebounds per game"),
    "ast_per_g": ("APG", "Assists per game"),
    "stl_per_g": ("SPG", "Steals per game"),
    "blk_per_g": ("BPG", "Blocks per game"),
    "tov_per_g": ("TOV", "Turnovers per game"),
    "fg3_per_g": ("3PM", "Three-pointers made per game"),
    "fta_per_g": ("FTA", "Free throw attempts per game"),
    "fg_pct": ("FG%", "Field goal percentage"),
    "fg3_pct": ("3P%", "Three-point percentage"),
    "ft_pct": ("FT%", "Free throw percentage"),
    "ts_pct": ("TS%", "True shooting %: points per shooting attempt, counting threes and free throws"),
    # team
    "team_id": ("Team", "Team the rookie debuted with"),
    "team_win_pct": ("Team W%", "Team winning percentage"),
    "team_srs": ("Team SRS", "Simple Rating System: team point differential adjusted for schedule (0 = average)"),
    # compared with the rest of the rookie class that season
    "pts_per_g_ratio": ("PPG vs class", "PPG divided by the average rookie's PPG that season (2.0 = twice the average)"),
    "trb_per_g_ratio": ("RPG vs class", "RPG divided by the average rookie's RPG that season"),
    "ast_per_g_ratio": ("APG vs class", "APG divided by the average rookie's APG that season"),
    "stl_per_g_ratio": ("SPG vs class", "SPG divided by the average rookie's SPG that season"),
    "blk_per_g_ratio": ("BPG vs class", "BPG divided by the average rookie's BPG that season"),
    "fg3_per_g_ratio": ("3PM vs class", "3PM divided by the average rookie's 3PM that season"),
    "mp_per_g_ratio": ("MPG vs class", "MPG divided by the average rookie's MPG that season"),
    "pts_rank": ("PPG rank", "Scoring rank among that season's rookies (1 = leading rookie scorer)"),
    "pts_rank_pct": ("PPG percentile", "Scoring percentile among that season's rookies (1.0 = top)"),
    "pts_per_team_g": ("PTS per team game", "Total points divided by games the team has played, so missed games count against the player"),
    "pts_per_team_g_ratio": ("PTS/team G vs class", "Points per team game divided by the rookie-class average that season"),
    "pts_per_team_g_rank": ("PTS/team G rank", "Rank in points per team game among that season's rookies (1 = top)"),
    # defense (Basketball-Reference advanced stats)
    "dbpm": ("DBPM", "Defensive Box Plus/Minus: defensive points per 100 possessions vs an average player (0 = average)"),
    "dws_per_48": ("DWS/48", "Defensive win shares per 48 minutes"),
    "stl_pct": ("STL%", "Share of opponent possessions ending in a steal by the player while on court"),
    "blk_pct": ("BLK%", "Share of opponent two-point shots blocked by the player while on court"),
    "drb_pct": ("DRB%", "Share of available defensive rebounds the player grabbed while on court"),
    # target and predictions
    "award_share": ("Actual share", "Share of the ROY vote received: points won / maximum possible points"),
    "prediction": ("Predicted share", "Model's estimate of the player's ROY vote share"),
    "predicted_rank": ("Pred. rank", "Rank on the model's ladder"),
    "actual_rank": ("Actual rank", "Rank in the real ROY voting"),
}

METRICS = {
    "top1_hit": ("Top-1 hit rate", "Share of seasons where the model's #1 won the award"),
    "top3_hit": ("Top-3 hit rate", "Share of seasons where the winner was in the model's top 3"),
    "winner_pred_rank": ("Winner's predicted rank", "Where the model ranked the actual winner, averaged over seasons (1 is best)"),
    "ndcg_at_5": ("NDCG@5", "Quality of the predicted top 5, weighted by real vote share (1.0 = perfect order)"),
    "spearman": ("Spearman", "Rank correlation between predicted and real order of vote-getters (1.0 = same order)"),
    "mae_share": ("Share error (MAE)", "Average gap between predicted and real vote share for vote-getters (lower is better)"),
}


def label(column: str) -> str:
    """Short display name for a column or metric (falls back to the column name)."""
    name = column.removeprefix("metric_")
    if name in GLOSSARY:
        return GLOSSARY[name][0]
    if name in METRICS:
        return METRICS[name][0]
    return column
