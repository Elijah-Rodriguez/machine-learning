"""Overfitting and uncertainty checks for the production (champion) model.

    python -m roy.diagnostics

Overfitting: is the model memorizing training seasons instead of learning patterns?
1. Train vs validation gap  - season-grouped CV, scored on the training seasons and the held-out ones
2. Fold spread              - how much the validation score moves between CV folds
3. Learning curve           - training and validation error after each added tree

Uncertainty: how much should the numbers be trusted?
4. Confidence intervals     - bootstrap over backtest seasons (95% range for each metric)
5. Model vs baseline        - paired bootstrap: how often the model beats the highest-PPG rule
6. Seed stability           - holdout scores retrained with different random seeds
7. Ladder uncertainty       - current ladder from models trained on resampled seasons:
                              likely share range and chance of finishing #1 for each rookie

Each check gets a PASS/WARN status. Results are saved to reports/diagnostics/,
charted in reports/figures/, and logged to MLflow.
"""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from roy import config, plots
from roy.metrics import add_ranks, score_seasons, season_metrics, summarize
from roy.tracking import log_run
from roy.train import (TARGET, fit_predict, load_champion, load_stats, make_model, production_features,
                       split_seasons)

DIAGNOSTICS_DIR = config.REPORTS_DIR / "diagnostics"
N_BOOTSTRAP = 2000
LADDER_MODELS = 30
SEEDS = [0, 1, 2, 3, 4]

# health check thresholds
MAX_NDCG_GAP = 0.10        # training NDCG@5 minus validation NDCG@5
MAX_FOLD_STD = 0.05        # spread of validation NDCG@5 across CV folds
MAX_SEED_STD = 0.02        # spread of holdout NDCG@5 across random seeds
MIN_BEAT_BASELINE = 0.90   # share of bootstrap resamples where the model beats the PPG rule


def train_vs_validation(stats: pd.DataFrame, params: dict, features: list[str], n_splits: int = 5) -> pd.DataFrame:
    """Season-grouped CV on the tuning seasons, scored on both the training and the validation seasons."""
    rows = []
    for fold, (train_idx, valid_idx) in enumerate(GroupKFold(n_splits=n_splits).split(stats, groups=stats["season"])):
        train, valid = stats.iloc[train_idx].copy(), stats.iloc[valid_idx].copy()
        model = make_model(params).fit(train[features], train[TARGET])
        for split, df in (("train", train), ("validation", valid)):
            df["prediction"] = model.predict(df[features])
            rows.append({"fold": fold + 1, "split": split, **summarize(score_seasons(df, "prediction"))})
    return pd.DataFrame(rows)


def learning_curve(stats: pd.DataFrame, params: dict, features: list[str], n_valid_seasons: int = 5) -> pd.DataFrame:
    """Mean absolute error after each tree, on the training seasons and the last few tuning seasons."""
    seasons = sorted(stats["season"].unique())
    valid_seasons = seasons[-n_valid_seasons:]
    train = stats[~stats["season"].isin(valid_seasons)]
    valid = stats[stats["season"].isin(valid_seasons)]

    model = make_model(params).set_params(eval_metric="mae")
    model.fit(train[features], train[TARGET], eval_set=[(train[features], train[TARGET]), (valid[features], valid[TARGET])],
              verbose=False)
    history = model.evals_result()
    return pd.DataFrame({
        "trees": range(1, len(history["validation_0"]["mae"]) + 1),
        "train_mae": history["validation_0"]["mae"],
        "validation_mae": history["validation_1"]["mae"],
    })


def bootstrap_ci(season_scores: pd.DataFrame, metrics: list[str], n: int = N_BOOTSTRAP, seed: int = 0) -> pd.DataFrame:
    """95% confidence interval for each metric's season average, resampling seasons with replacement."""
    rng = np.random.default_rng(seed)
    values = season_scores[metrics].astype(float).to_numpy()
    samples = rng.integers(0, len(values), size=(n, len(values)))
    means = np.nanmean(values[samples], axis=1)
    return pd.DataFrame({
        "metric": metrics,
        "mean": np.nanmean(values, axis=0),
        "ci_low": np.nanpercentile(means, 2.5, axis=0),
        "ci_high": np.nanpercentile(means, 97.5, axis=0),
    })


def compare_to_baseline(model_scores: pd.DataFrame, baseline_scores: pd.DataFrame, metric: str,
                        n: int = N_BOOTSTRAP, seed: int = 0) -> dict:
    """Paired bootstrap over seasons: average improvement over the baseline and how often it's positive."""
    paired = model_scores[["season", metric]].merge(baseline_scores[["season", metric]], on="season",
                                                    suffixes=("_model", "_baseline"))
    diff = (paired[f"{metric}_model"].astype(float) - paired[f"{metric}_baseline"].astype(float)).to_numpy()
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n, len(diff)))].mean(axis=1)
    return {"metric": metric, "mean_improvement": diff.mean(), "ci_low": np.percentile(means, 2.5),
            "ci_high": np.percentile(means, 97.5), "share_better": (means > 0).mean()}


def walk_forward(stats: pd.DataFrame, params: dict, features: list[str], seasons: list[int]) -> pd.DataFrame:
    rows = []
    for season in seasons:
        train = stats[stats["voting_complete"] & (stats["season"] < season)]
        test = stats[stats["season"] == season].copy()
        test["prediction"] = fit_predict(params, train, test, features)
        test["ppg"] = test["pts_per_g"]
        rows.append({"model": "champion", **season_metrics(test, "prediction")})
        rows.append({"model": "ppg_leader", **season_metrics(test, "ppg", is_share=False)})
    return pd.DataFrame(rows)


def seed_stability(stats: pd.DataFrame, params: dict, features: list[str], holdout: list[int]) -> pd.DataFrame:
    """Holdout scores with different random seeds (row and column sampling change with the seed)."""
    rows = []
    for seed in SEEDS:
        scores = []
        for season in holdout:
            train = stats[stats["voting_complete"] & (stats["season"] < season)]
            test = stats[stats["season"] == season].copy()
            model = make_model(params).set_params(random_state=seed).fit(train[features], train[TARGET])
            test["prediction"] = model.predict(test[features])
            scores.append(season_metrics(test, "prediction"))
        rows.append({"seed": seed, **summarize(pd.DataFrame(scores))})
    return pd.DataFrame(rows)


def ladder_uncertainty(stats: pd.DataFrame, params: dict, features: list[str], season: int,
                       n_models: int = LADDER_MODELS, seed: int = 0) -> pd.DataFrame:
    """Current ladder from models trained on resampled seasons: share range and chance of finishing #1."""
    rng = np.random.default_rng(seed)
    finished = stats[stats["voting_complete"]]
    seasons = finished["season"].unique()
    current = stats[stats["season"] == season].copy()

    predictions = []
    for i in range(n_models):
        # resample whole seasons, so each model sees a different mix of past rookie classes
        sample = rng.choice(seasons, size=len(seasons), replace=True)
        train = pd.concat([finished[finished["season"] == s] for s in sample], ignore_index=True)
        model = make_model(params).set_params(random_state=i).fit(train[features], train[TARGET])
        ranked = add_ranks(current.assign(prediction=model.predict(current[features]).clip(min=0)), "prediction")
        predictions.append(ranked[["player_id", "prediction", "predicted_rank"]].assign(model=i))

    draws = pd.concat(predictions, ignore_index=True)
    summary = draws.groupby("player_id").agg(
        share_mean=("prediction", "mean"),
        share_p10=("prediction", lambda s: s.quantile(0.10)),
        share_p90=("prediction", lambda s: s.quantile(0.90)),
        chance_first=("predicted_rank", lambda r: (r == 1).mean()),
        chance_top3=("predicted_rank", lambda r: (r <= 3).mean()),
    ).reset_index()
    info = current[["player_id", "player", "team_id", "g", "pts_per_g"]]
    return info.merge(summary, on="player_id").sort_values("share_mean", ascending=False).reset_index(drop=True)


def health_checks(gap: pd.DataFrame, curve: pd.DataFrame, n_estimators: int, versus: pd.DataFrame,
                  seeds: pd.DataFrame) -> list[dict]:
    """PASS/WARN status for each check, with the number behind it."""
    pivot = gap.pivot(index="fold", columns="split", values="ndcg_at_5")
    ndcg_gap = (pivot["train"] - pivot["validation"]).mean()
    fold_std = pivot["validation"].std()
    best_trees = int(curve.loc[curve["validation_mae"].idxmin(), "trees"])
    beat = versus.set_index("metric").loc["ndcg_at_5", "share_better"]
    seed_std = seeds["ndcg_at_5"].std()

    def check(name, ok, value, rule):
        return {"check": name, "status": "PASS" if ok else "WARN", "value": value, "rule": rule}

    return [
        check("Train vs validation gap (NDCG@5)", ndcg_gap <= MAX_NDCG_GAP, round(ndcg_gap, 3),
              f"gap <= {MAX_NDCG_GAP}"),
        check("Validation spread across folds (NDCG@5 std)", fold_std <= MAX_FOLD_STD, round(fold_std, 3),
              f"std <= {MAX_FOLD_STD}"),
        check("Trees vs best validation point", 0.5 * n_estimators <= best_trees or best_trees >= n_estimators - 10,
              f"best at {best_trees} of {n_estimators}", "validation error bottoms out in the second half of the trees"),
        check("Beats highest-PPG rule (backtest NDCG@5)", beat >= MIN_BEAT_BASELINE, round(beat, 3),
              f"better in >= {MIN_BEAT_BASELINE:.0%} of resamples"),
        check("Seed stability (holdout NDCG@5 std)", seed_std <= MAX_SEED_STD, round(seed_std, 4),
              f"std <= {MAX_SEED_STD}"),
    ]


def main() -> None:
    stats = load_stats()
    champion = load_champion()
    params, features = champion["params"], production_features()
    tuning_seasons, holdout = split_seasons(stats)
    tuning_stats = stats[stats["season"].isin(tuning_seasons)].reset_index(drop=True)
    finished = sorted(stats.loc[stats["voting_complete"], "season"].unique())
    backtest_seasons = [s for s in finished if s >= config.BACKTEST_START]
    print(f"Diagnostics for champion '{champion['feature_set']}' ({len(features)} features)\n")

    print("1-2. Train vs validation (season-grouped CV)...")
    gap = train_vs_validation(tuning_stats, params, features)
    print("3.   Learning curve...")
    curve = learning_curve(tuning_stats, params, features)
    print("4-5. Bootstrap confidence intervals and baseline comparison...")
    backtest = walk_forward(stats, params, features, backtest_seasons)
    metrics = ["top1_hit", "top3_hit", "winner_pred_rank", "ndcg_at_5", "spearman"]
    ci = pd.concat([
        bootstrap_ci(backtest[(backtest["model"] == model) & backtest["season"].isin(window)], metrics)
        .assign(model=model, window=name)
        for model in ("champion", "ppg_leader")
        for name, window in (("backtest", backtest_seasons), ("holdout", holdout))
    ], ignore_index=True)
    versus = pd.DataFrame([compare_to_baseline(backtest[backtest["model"] == "champion"],
                                               backtest[backtest["model"] == "ppg_leader"], metric)
                           for metric in ("top1_hit", "top3_hit", "ndcg_at_5", "spearman")])
    print("6.   Seed stability...")
    seeds = seed_stability(stats, params, features, holdout)
    print(f"7.   Ladder uncertainty ({LADDER_MODELS} resampled models)...")
    ladder = ladder_uncertainty(stats, params, features, config.CURRENT_SEASON)

    checks = health_checks(gap, curve, params["n_estimators"], versus, seeds)

    DIAGNOSTICS_DIR.mkdir(parents=True, exist_ok=True)
    gap.to_csv(DIAGNOSTICS_DIR / "train_vs_validation.csv", index=False)
    curve.to_csv(DIAGNOSTICS_DIR / "learning_curve.csv", index=False)
    ci.to_csv(DIAGNOSTICS_DIR / "confidence_intervals.csv", index=False)
    versus.to_csv(DIAGNOSTICS_DIR / "vs_baseline.csv", index=False)
    seeds.to_csv(DIAGNOSTICS_DIR / "seed_stability.csv", index=False)
    ladder.to_csv(DIAGNOSTICS_DIR / f"ladder_uncertainty_{config.CURRENT_SEASON}.csv", index=False)
    (DIAGNOSTICS_DIR / "health_checks.json").write_text(json.dumps(checks, indent=2, default=str))

    from roy.evaluate import save_figure
    figures = {
        "diagnostics_train_vs_validation": plots.train_vs_validation(gap),
        "diagnostics_learning_curve": plots.learning_curve(curve, params["n_estimators"]),
        "diagnostics_confidence_intervals": plots.confidence_intervals(ci[ci["window"] == "backtest"]),
        "diagnostics_ladder_uncertainty": plots.ladder_uncertainty(ladder, config.CURRENT_SEASON),
    }
    for name, fig in figures.items():
        save_figure(fig, name)

    pivot = gap.pivot(index="fold", columns="split", values="ndcg_at_5")
    log_run("diagnostics", champion["feature_set"], params, {
        "train_ndcg_at_5": pivot["train"].mean(), "validation_ndcg_at_5": pivot["validation"].mean(),
        "fold_std_ndcg_at_5": pivot["validation"].std(),
        "best_trees": float(curve.loc[curve["validation_mae"].idxmin(), "trees"]),
        "seed_std_ndcg_at_5": seeds["ndcg_at_5"].std(),
        **{f"vs_ppg_share_better_{row.metric}": row.share_better for row in versus.itertuples()},
        "checks_passed": float(sum(c["status"] == "PASS" for c in checks)),
    }, notes=f"{sum(c['status'] == 'PASS' for c in checks)}/{len(checks)} health checks passed",
        artifacts=[DIAGNOSTICS_DIR / "health_checks.json", *[config.FIGURES_DIR / f"{n}.png" for n in figures]])

    print("\nHealth checks")
    for c in checks:
        print(f"  {c['status']:<4}  {c['check']:<46} {str(c['value']):<18} ({c['rule']})")
    print("\nBacktest 95% confidence intervals (champion)")
    print(ci[(ci["model"] == "champion") & (ci["window"] == "backtest")][["metric", "mean", "ci_low", "ci_high"]]
          .round(3).to_string(index=False))
    print("\nChampion vs highest-PPG rule (paired bootstrap, backtest)")
    print(versus.round(3).to_string(index=False))
    print(f"\n{config.CURRENT_SEASON} ladder uncertainty (top 6)")
    print(ladder.head(6)[["player", "share_mean", "share_p10", "share_p90", "chance_first", "chance_top3"]]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    main()
