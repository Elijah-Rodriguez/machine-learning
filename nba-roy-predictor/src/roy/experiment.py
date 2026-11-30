"""Compare feature sets with everything else held fixed.

    python -m roy.experiment

Every feature set in FEATURE_SETS is trained with the same tuned parameters
and scored four ways:

1. Cross-validation on the tuning seasons (season-grouped, like roy.train)
2. Walk-forward backtest, reported for all seasons and for the holdout
3. The 2024-25 in-season snapshots (Wayback Machine), scored against the real voting
4. The current season's ladder, to see how the picks and shares move

Results go to reports/experiments/ and every feature set is logged to reports/runs.csv.
"""

import pandas as pd

from roy import config, plots
from roy.backfill import build_snapshots, score_snapshots
from roy.evaluate import save_figure
from roy.features import FEATURE_SETS
from roy.metrics import add_ranks, season_metrics, summarize
from roy.tracking import log_run
from roy.train import cross_validate, fit_predict, load_best_params, load_stats, split_seasons

EXPERIMENT_DIR = config.REPORTS_DIR / "experiments"
SNAPSHOT_SEASON = 2025


def walk_forward(stats: pd.DataFrame, params: dict, features: list[str]) -> pd.DataFrame:
    """Per-season metrics, each season predicted by a model trained on the seasons before it."""
    finished = sorted(stats.loc[stats["voting_complete"], "season"].unique())
    rows = []
    for season in [s for s in finished if s >= config.BACKTEST_START]:
        train = stats[stats["voting_complete"] & (stats["season"] < season)]
        test = stats[stats["season"] == season].copy()
        test["prediction"] = fit_predict(params, train, test, features)
        rows.append(season_metrics(test, "prediction"))
    return pd.DataFrame(rows)


def current_ladder(stats: pd.DataFrame, params: dict, features: list[str]) -> pd.DataFrame:
    """The open season's ladder from a model trained on every finished season."""
    train = stats[stats["voting_complete"]]
    current = stats[stats["season"] == config.CURRENT_SEASON].copy()
    current["prediction"] = fit_predict(params, train, current, features).clip(min=0)
    return add_ranks(current, "prediction")


def main() -> None:
    stats = load_stats()
    params = load_best_params()
    tuning_seasons, holdout = split_seasons(stats)
    tuning_stats = stats[stats["season"].isin(tuning_seasons)].reset_index(drop=True)
    snapshots = build_snapshots(SNAPSHOT_SEASON)

    summaries, seasons, snapshot_rows, ladders = [], [], [], []
    for name, features in FEATURE_SETS.items():
        print(f"\n== {name} ({len(features)} features)")

        cv = cross_validate(params, tuning_stats, features=features)
        backtest = walk_forward(stats, params, features).assign(feature_set=name)
        holdout_scores = summarize(backtest[backtest["season"].isin(holdout)])
        all_scores = summarize(backtest)

        snapshot_ladders = score_snapshots(snapshots, features)
        results = stats.loc[stats["season"] == SNAPSHOT_SEASON, ["player_id", "award_share", "won_roy"]]
        snapshot_scores = pd.DataFrame([
            {"as_of": as_of, **season_metrics(ladder.merge(results, on="player_id"), "prediction")}
            for as_of, ladder in snapshot_ladders.groupby("as_of")
        ]).assign(feature_set=name)

        ladder = current_ladder(stats, params, features).assign(feature_set=name)

        summary = {
            "feature_set": name, "n_features": len(features),
            "cv_ndcg_at_5": cv["ndcg_at_5"], "cv_top1_hit": cv["top1_hit"],
            **{f"holdout_{k}": v for k, v in holdout_scores.items() if k != "n_seasons"},
            **{f"backtest_{k}": v for k, v in all_scores.items() if k != "n_seasons"},
            "snapshots_top1_hit": snapshot_scores["top1_hit"].mean(),
            "snapshots_winner_rank": snapshot_scores["winner_pred_rank"].mean(),
            "snapshots_ndcg_at_5": snapshot_scores["ndcg_at_5"].mean(),
            f"{config.CURRENT_SEASON}_top_pick": ladder["player"].iloc[0],
        }
        summaries.append(summary)
        seasons.append(backtest)
        snapshot_rows.append(snapshot_scores)
        ladders.append(ladder)
        log_run("experiment", name, {"features": features, **params},
                {k: v for k, v in summary.items() if isinstance(v, float)},
                notes=f"feature-set comparison; snapshots = {SNAPSHOT_SEASON} weekly")
        print(f"  holdout top-1 {holdout_scores['top1_hit']:.2f}  NDCG@5 {holdout_scores['ndcg_at_5']:.3f} | "
              f"{SNAPSHOT_SEASON} weeks with winner #1: {snapshot_scores['top1_hit'].mean():.2f} | "
              f"{config.CURRENT_SEASON} #1: {ladder['player'].iloc[0]}")

    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summaries)
    snapshot_scores = pd.concat(snapshot_rows, ignore_index=True)
    ladders = pd.concat(ladders, ignore_index=True)
    summary.to_csv(EXPERIMENT_DIR / "summary.csv", index=False)
    pd.concat(seasons, ignore_index=True).to_csv(EXPERIMENT_DIR / "backtest_seasons.csv", index=False)
    snapshot_scores.to_csv(EXPERIMENT_DIR / f"snapshots_{SNAPSHOT_SEASON}.csv", index=False)
    ladders[["feature_set", "predicted_rank", "player", "team_id", "g", "pts_per_g", "prediction"]] \
        .to_csv(EXPERIMENT_DIR / f"ladder_{config.CURRENT_SEASON}.csv", index=False)

    save_figure(plots.experiment_metrics(summary), "experiment_metrics")
    save_figure(plots.experiment_snapshots(snapshot_scores), f"experiment_snapshots_{SNAPSHOT_SEASON}")
    save_figure(plots.experiment_ladder(ladders), f"experiment_ladder_{config.CURRENT_SEASON}")
    print("\n" + summary.round(3).T.to_string())


if __name__ == "__main__":
    main()
