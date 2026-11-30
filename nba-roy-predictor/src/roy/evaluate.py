"""Evaluate the model the way it is actually used.

    python -m roy.evaluate

1. Walk-forward backtest: for every season from BACKTEST_START on, train only
   on the seasons before it and predict its ladder. Compared against
   XGBoost with default settings and a "highest PPG wins" baseline.
   Results are reported for all backtest seasons and, separately, for the
   holdout seasons that were never used in tuning (the honest number).

2. In-season monitoring: once a season's voting is published, score every
   weekly prediction snapshot made during that season (data/predictions/history.csv).
   This shows how early in the season the model's ladder was right.

Writes CSVs and charts to reports/ and logs every result to reports/runs.csv.
"""

import pandas as pd

from roy import config, plots
from roy.metrics import add_ranks, season_metrics, score_seasons, summarize
from roy.predict import HISTORY_FILE
from roy.tracking import RUNS_FILE, log_run
from roy.train import DEFAULT_PARAMS, fit_predict, load_stats, production_params, split_seasons


def backtest(stats: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward backtest. Returns (per-season scores for every model, tuned model predictions)."""
    finished = sorted(stats.loc[stats["voting_complete"], "season"].unique())
    test_seasons = [s for s in finished if s >= config.BACKTEST_START]

    scores, predictions = [], []
    for season in test_seasons:
        # only seasons that were finished before this one can be used for training
        train = stats[stats["voting_complete"] & (stats["season"] < season)]
        test = stats[stats["season"] == season].copy()

        test["prediction"] = fit_predict(params, train, test)
        test["default_prediction"] = fit_predict(DEFAULT_PARAMS, train, test)

        scores.append({"model": "xgb_tuned", **season_metrics(test, "prediction")})
        scores.append({"model": "xgb_default", **season_metrics(test, "default_prediction")})
        scores.append({"model": "ppg_leader", **season_metrics(test, "pts_per_g", is_share=False)})

        ladder = add_ranks(test, "prediction")
        predictions.append(ladder[["season", "player_id", "player", "team_id", "pts_per_g", "prediction",
                                   "award_share", "won_roy", "predicted_rank", "actual_rank"]])
        print(f"  {season}: predicted {ladder['player'].iloc[0]:<24} actual {scores[-3]['actual_winner']}")

    return pd.DataFrame(scores), pd.concat(predictions, ignore_index=True)


def summarize_backtest(season_scores: pd.DataFrame, holdout: list[int]) -> pd.DataFrame:
    """Average metrics per model, for all backtest seasons and for the holdout seasons only."""
    rows = []
    windows = {"all_backtest": season_scores, "holdout": season_scores[season_scores["season"].isin(holdout)]}
    for window, scores in windows.items():
        for model, model_scores in scores.groupby("model", sort=False):
            rows.append({"window": window, "model": model, **summarize(model_scores)})
    return pd.DataFrame(rows)


def evaluate_snapshots(stats: pd.DataFrame) -> pd.DataFrame:
    """Score saved in-season predictions for seasons whose voting is now known."""
    if not HISTORY_FILE.exists():
        return pd.DataFrame()
    history = pd.read_csv(HISTORY_FILE)
    results = stats.loc[stats["voting_complete"], ["player_id", "season", "award_share", "won_roy", "voting_complete"]]
    scored = history.merge(results, on=["player_id", "season"], how="inner")

    rows = [{"as_of": as_of, **season_metrics(snapshot, "prediction")}
            for (season, as_of), snapshot in scored.groupby(["season", "as_of"])]
    return pd.DataFrame(rows)


def save_figure(fig, name: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_html(config.FIGURES_DIR / f"{name}.html", include_plotlyjs="cdn")
    try:
        fig.write_image(config.FIGURES_DIR / f"{name}.png", width=1000, height=550, scale=2)
    except Exception as error:  # PNG export needs kaleido + Chrome; HTML is always written
        print(f"  (skipped {name}.png: {error})")


def main() -> None:
    stats = load_stats()
    params = production_params()
    _, holdout = split_seasons(stats)

    # 1. walk-forward backtest
    print(f"Walk-forward backtest {config.BACKTEST_START}-{holdout[-1]} (holdout: {holdout[0]}-{holdout[-1]})")
    season_scores, predictions = backtest(stats, params)
    summary = summarize_backtest(season_scores, holdout)

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    season_scores.to_csv(config.REPORTS_DIR / "backtest_seasons.csv", index=False)
    predictions.to_csv(config.REPORTS_DIR / "backtest_predictions.csv", index=False)
    summary.to_csv(config.REPORTS_DIR / "backtest_summary.csv", index=False)

    for row in summary.to_dict("records"):
        metrics = {k: v for k, v in row.items() if k not in ("window", "model")}
        model_params = {"xgb_tuned": params, "xgb_default": DEFAULT_PARAMS}.get(row["model"], {})
        log_run(f"backtest_{row['window']}", row["model"], model_params, metrics)

    print("\n" + summary.to_string(index=False))

    # 2. in-season monitoring
    snapshot_scores = evaluate_snapshots(stats)
    if not snapshot_scores.empty:
        snapshot_scores.to_csv(config.REPORTS_DIR / "snapshot_scores.csv", index=False)
        for row in snapshot_scores.to_dict("records"):
            log_run("monitor", "xgb_tuned", {}, {k: row[k] for k in ("top1_hit", "top3_hit", "ndcg_at_5", "spearman")},
                    notes=f"season {row['season']} snapshot as of {row['as_of']}")
        save_figure(plots.snapshot_accuracy(snapshot_scores), "snapshot_accuracy")
        print("\nIn-season snapshots:\n" + snapshot_scores[["season", "as_of", "predicted_winner", "actual_winner", "ndcg_at_5"]].to_string(index=False))

    # 3. charts
    save_figure(plots.metric_summary(summary[summary["window"] == "holdout"],
                                     title=f"Holdout seasons {holdout[0]}-{holdout[-1]}: metrics by model"), "holdout_metrics")
    save_figure(plots.metric_summary(summary[summary["window"] == "all_backtest"],
                                     title=f"Backtest {config.BACKTEST_START}-{holdout[-1]}: metrics by model"), "backtest_metrics")
    save_figure(plots.winner_rank_by_season(season_scores), "winner_rank_by_season")
    save_figure(plots.predicted_vs_actual(predictions), "predicted_vs_actual")
    save_figure(plots.ladder_comparison(predictions[predictions["season"] == holdout[-1]]), f"ladder_{holdout[-1]}")

    importance = pd.read_csv(config.REPORTS_DIR / "feature_importance.csv")
    save_figure(plots.feature_importance(importance), "feature_importance")
    tuning_file = config.REPORTS_DIR / "tuning_results.csv"
    if tuning_file.exists():
        save_figure(plots.tuning_results(pd.read_csv(tuning_file)), "tuning_results")
    save_figure(plots.run_history(pd.read_csv(RUNS_FILE)), "run_history")
    print(f"\nCharts saved to {config.FIGURES_DIR.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
