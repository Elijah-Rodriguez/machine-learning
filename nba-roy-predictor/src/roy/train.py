"""Tune and train the XGBoost vote-share model.

    python -m roy.train --tune     # random search, then train the final model
    python -m roy.train            # train the final model with the saved best params

Tuning only uses seasons before the holdout window (the last
HOLDOUT_SEASONS finished seasons), and splits folds by season so a
season is never partly in training and partly in validation.
"""

import argparse
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, uniform
from sklearn.model_selection import GroupKFold, ParameterSampler
from xgboost import XGBRegressor

from roy import config
from roy.features import FEATURE_SETS, TARGET, build_features
from roy.metrics import score_seasons, summarize
from roy.tracking import log_run

BEST_PARAMS_FILE = config.MODELS_DIR / "best_params.json"
MODEL_FILE = config.MODELS_DIR / "roy_xgb.joblib"
MODEL_CARD_FILE = config.MODELS_DIR / "model_card.json"
# which feature set + params are in production; changed only by roy.promote
CHAMPION_FILE = config.MODELS_DIR / "champion.json"

# XGBoost's own defaults, written out so the baseline is explicit
DEFAULT_PARAMS = {
    "objective": "reg:squarederror",
    "n_estimators": 100,
    "learning_rate": 0.3,
    "max_depth": 6,
}

# every key is a real XGBRegressor argument (``booster``, not ``boosting_type``)
SEARCH_SPACE = {
    "objective": ["reg:squarederror", "reg:squaredlogerror"],
    "n_estimators": [100, 200, 300, 500, 800],
    "learning_rate": loguniform(0.01, 0.3),
    "max_depth": [2, 3, 4, 5, 6],
    "min_child_weight": [1, 2, 5, 10],
    "subsample": uniform(0.6, 0.4),          # 0.6 - 1.0
    "colsample_bytree": uniform(0.5, 0.5),   # 0.5 - 1.0
    "reg_lambda": loguniform(0.1, 10),
}


def load_stats() -> pd.DataFrame:
    stats = pd.read_csv(config.PROCESSED_DIR / "rookies.csv")
    return build_features(stats)


def split_seasons(stats: pd.DataFrame) -> tuple[list[int], list[int]]:
    """Return (tuning seasons, holdout seasons) from the seasons with finished voting."""
    finished = sorted(stats.loc[stats["voting_complete"], "season"].unique())
    return finished[:-config.HOLDOUT_SEASONS], finished[-config.HOLDOUT_SEASONS:]


def make_model(params: dict) -> XGBRegressor:
    return XGBRegressor(**params, random_state=config.RANDOM_STATE, n_jobs=-1)


def fit_predict(params: dict, train: pd.DataFrame, test: pd.DataFrame, features: list[str] | None = None) -> np.ndarray:
    features = features or production_features()
    model = make_model(params)
    model.fit(train[features], train[TARGET])
    return model.predict(test[features])


def cross_validate(params: dict, stats: pd.DataFrame, n_splits: int = 5, features: list[str] | None = None) -> dict:
    """Season-grouped CV: each fold holds out whole seasons and scores them as ladders."""
    folds = GroupKFold(n_splits=n_splits)
    fold_scores = []
    for train_idx, valid_idx in folds.split(stats, groups=stats["season"]):
        train, valid = stats.iloc[train_idx], stats.iloc[valid_idx].copy()
        valid["prediction"] = fit_predict(params, train, valid, features)
        fold_scores.append(score_seasons(valid, "prediction"))
    return summarize(pd.concat(fold_scores))


def tune(stats: pd.DataFrame, n_iter: int = 40) -> pd.DataFrame:
    """Random search over SEARCH_SPACE. Returns one row per candidate, best first."""
    tuning_seasons, _ = split_seasons(stats)
    tuning_stats = stats[stats["season"].isin(tuning_seasons)].reset_index(drop=True)
    print(f"Tuning on {len(tuning_seasons)} seasons ({tuning_seasons[0]}-{tuning_seasons[-1]}), {n_iter} candidates")

    candidates = [DEFAULT_PARAMS] + list(ParameterSampler(SEARCH_SPACE, n_iter=n_iter, random_state=config.RANDOM_STATE))
    results = []
    for i, params in enumerate(candidates):
        params = {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in params.items()}
        scores = cross_validate(params, tuning_stats)
        results.append({**scores, "params": params})
        print(f"  [{i:>2}] ndcg@5={scores['ndcg_at_5']:.3f}  top1={scores['top1_hit']:.2f}  top3={scores['top3_hit']:.2f}")

    # rank on NDCG@5 (rewards getting the whole top 5 right), break ties with top-1 hit rate
    results = pd.DataFrame(results).sort_values(["ndcg_at_5", "top1_hit"], ascending=False).reset_index(drop=True)
    results.assign(params=results["params"].map(json.dumps)).to_csv(config.REPORTS_DIR / "tuning_results.csv", index=False)
    return results


def load_best_params() -> dict:
    """Latest tuning result (a candidate; production params come from the champion)."""
    if BEST_PARAMS_FILE.exists():
        return json.loads(BEST_PARAMS_FILE.read_text())
    return DEFAULT_PARAMS


def load_champion() -> dict:
    """The production model's configuration (feature set + params)."""
    if CHAMPION_FILE.exists():
        return json.loads(CHAMPION_FILE.read_text())
    return {"feature_set": "baseline", "params": load_best_params()}


def production_features() -> list[str]:
    return FEATURE_SETS[load_champion()["feature_set"]]


def production_params() -> dict:
    return load_champion()["params"]


def train_final(stats: pd.DataFrame, params: dict | None = None, feature_set: str | None = None) -> XGBRegressor:
    """Fit on every season with finished voting and save the model + a model card.

    Defaults to the champion's feature set and params.
    """
    champion = load_champion()
    params = params or champion["params"]
    feature_set = feature_set or champion["feature_set"]
    features = FEATURE_SETS[feature_set]

    train = stats[stats["voting_complete"]]
    model = make_model(params)
    model.fit(train[features], train[TARGET])

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)

    importance = pd.Series(model.get_booster().get_score(importance_type="gain")).reindex(features).fillna(0)
    importance.sort_values(ascending=False).rename("gain").to_csv(config.REPORTS_DIR / "feature_importance.csv",
                                                                  index_label="feature")
    card = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "train_seasons": [int(train["season"].min()), int(train["season"].max())],
        "n_rows": len(train),
        "feature_set": feature_set,
        "features": features,
        "target": TARGET,
        "params": params,
    }
    MODEL_CARD_FILE.write_text(json.dumps(card, indent=2))
    print(f"Saved model trained on {card['train_seasons'][0]}-{card['train_seasons'][1]} ({len(train)} rookies, "
          f"{feature_set} features)")
    log_run("train", feature_set, params, {"n_rows": len(train)},
            notes=f"seasons {card['train_seasons'][0]}-{card['train_seasons'][1]}",
            artifacts=[MODEL_CARD_FILE, config.REPORTS_DIR / "feature_importance.csv", MODEL_FILE])
    return model


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tune", action="store_true", help="run the random search before training")
    parser.add_argument("--n-iter", type=int, default=40)
    args = parser.parse_args(argv)

    stats = load_stats()
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.tune:
        results = tune(stats, n_iter=args.n_iter)
        best = results.iloc[0]
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        BEST_PARAMS_FILE.write_text(json.dumps(best["params"], indent=2))
        default_row = results[results["params"].map(lambda p: p == DEFAULT_PARAMS)].iloc[0]
        print(f"\nBest CV ndcg@5 {best['ndcg_at_5']:.3f} (XGBoost defaults: {default_row['ndcg_at_5']:.3f})")
        print(json.dumps(best["params"], indent=2))
        metric_cols = ["top1_hit", "top3_hit", "winner_pred_rank", "ndcg_at_5", "spearman", "mae_share"]
        log_run("tune", "xgb_tuned", best["params"], best[metric_cols].to_dict(), notes=f"season-grouped 5-fold CV, {args.n_iter} candidates")

    train_final(stats)


if __name__ == "__main__":
    main()
