"""Champion/challenger check: replace the production model only if a candidate is better.

    python -m roy.promote --feature-set availability_defense --dry-run   # compare only
    python -m roy.promote --feature-set availability_defense             # promote if it passes

The current champion (models/champion.json) and the challenger are scored on
the same data, the same way:

- holdout:   walk-forward predictions for the last HOLDOUT_SEASONS finished seasons
- in-season: the saved weekly snapshots (data/processed/snapshots.csv), each
             predicted by a model trained only on earlier seasons

Promotion rule (both must hold):
1. Ladder quality improves by at least MIN_GAIN, where ladder quality is the
   average of holdout NDCG@5 and in-season NDCG@5 (how good the ladder is at
   the end of the season and during it).
2. Guardrail: the challenger picks at least as many holdout winners (top-1 hit rate).

On promotion the final model is retrained with the challenger's configuration,
registered in the MLflow model registry with the "champion" alias, and the
current season's ladder is re-scored.
"""

import argparse
import json
from datetime import datetime

import pandas as pd

from roy import config, diagnostics, predict
from roy.backfill import SNAPSHOT_FEATURES_FILE, load_snapshots, score_snapshots
from roy.features import FEATURE_SETS
from roy.metrics import season_metrics, summarize
from roy.tracking import log_run, mlflow, setup_mlflow
from roy.train import (CHAMPION_FILE, fit_predict, load_best_params, load_champion, load_stats, split_seasons,
                       train_final)

MIN_GAIN = 0.01
REGISTERED_MODEL = "roy-xgb"


def evaluate_config(stats: pd.DataFrame, feature_set: str, params: dict) -> dict:
    """Holdout and in-season scores for one feature set + params."""
    features = FEATURE_SETS[feature_set]
    _, holdout = split_seasons(stats)

    rows = []
    for season in holdout:
        train = stats[stats["voting_complete"] & (stats["season"] < season)]
        test = stats[stats["season"] == season].copy()
        test["prediction"] = fit_predict(params, train, test, features)
        rows.append(season_metrics(test, "prediction"))
    holdout_scores = summarize(pd.DataFrame(rows))

    # in-season snapshots for every season that has them and whose voting is known
    snapshot_rows = []
    snapshot_seasons = pd.read_csv(SNAPSHOT_FEATURES_FILE, usecols=["season"])["season"].unique() \
        if SNAPSHOT_FEATURES_FILE.exists() else []
    for season in snapshot_seasons:
        results = stats.loc[stats["season"] == season, ["player_id", "award_share", "won_roy"]]
        ladders = score_snapshots(load_snapshots(season), features, params)
        snapshot_rows += [season_metrics(ladder.merge(results, on="player_id"), "prediction")
                          for _, ladder in ladders.groupby("as_of")]
    snapshot_scores = summarize(pd.DataFrame(snapshot_rows))

    scores = {
        "holdout_top1_hit": holdout_scores["top1_hit"],
        "holdout_top3_hit": holdout_scores["top3_hit"],
        "holdout_ndcg_at_5": holdout_scores["ndcg_at_5"],
        "in_season_top1_hit": snapshot_scores["top1_hit"],
        "in_season_ndcg_at_5": snapshot_scores["ndcg_at_5"],
    }
    scores["ladder_quality"] = round((scores["holdout_ndcg_at_5"] + scores["in_season_ndcg_at_5"]) / 2, 4)
    return scores


def decide(champion: dict, challenger: dict) -> tuple[bool, list[str]]:
    """Apply the promotion rule. Returns (promote?, reasons)."""
    gain = challenger["ladder_quality"] - champion["ladder_quality"]
    better = gain >= MIN_GAIN
    guardrail = challenger["holdout_top1_hit"] >= champion["holdout_top1_hit"]
    reasons = [
        f"{'PASS' if better else 'FAIL'}: ladder quality {champion['ladder_quality']:.3f} -> "
        f"{challenger['ladder_quality']:.3f} ({gain:+.3f}, needs {MIN_GAIN:+.2f})",
        f"{'PASS' if guardrail else 'FAIL'}: holdout top-1 hit rate {champion['holdout_top1_hit']:.2f} -> "
        f"{challenger['holdout_top1_hit']:.2f} (must not drop)",
    ]
    return better and guardrail, reasons


def register_champion(feature_set: str) -> int | None:
    """Log the newly trained model to the MLflow registry and point the "champion" alias at it."""
    if not setup_mlflow():
        return None
    from roy.train import MODEL_FILE
    import joblib

    model = joblib.load(MODEL_FILE)
    with mlflow.start_run(run_name=f"promote: {feature_set}"):
        mlflow.set_tag("stage", "promote")
        info = mlflow.xgboost.log_model(model, name="model", registered_model_name=REGISTERED_MODEL)
    version = int(info.registered_model_version)
    mlflow.MlflowClient().set_registered_model_alias(REGISTERED_MODEL, "champion", version)
    return version


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feature-set", choices=list(FEATURE_SETS), required=True)
    parser.add_argument("--dry-run", action="store_true", help="compare without promoting")
    args = parser.parse_args(argv)

    stats = load_stats()
    champion_config = load_champion()
    challenger_config = {"feature_set": args.feature_set, "params": load_best_params()}

    print(f"Champion:   {champion_config['feature_set']}")
    print(f"Challenger: {challenger_config['feature_set']}\n")
    champion = evaluate_config(stats, champion_config["feature_set"], champion_config["params"])
    challenger = evaluate_config(stats, challenger_config["feature_set"], challenger_config["params"])

    table = pd.DataFrame({"champion": champion, "challenger": challenger})
    table["change"] = table["challenger"] - table["champion"]
    print(table.round(3).to_string())
    promote, reasons = decide(champion, challenger)
    print("\n" + "\n".join(reasons))

    decision = "promoted" if promote and not args.dry_run else ("would promote" if promote else "rejected")
    print(f"\nDecision: {decision}")
    log_run("promotion_check", challenger_config["feature_set"], challenger_config["params"],
            {f"challenger_{k}": v for k, v in challenger.items()} | {f"champion_{k}": v for k, v in champion.items()},
            notes=f"{decision} vs champion {champion_config['feature_set']}" + (" (dry run)" if args.dry_run else ""))

    if promote and not args.dry_run:
        train_final(stats, challenger_config["params"], challenger_config["feature_set"])
        version = register_champion(challenger_config["feature_set"])
        CHAMPION_FILE.write_text(json.dumps({
            **challenger_config,
            "promoted_at": datetime.now().isoformat(timespec="seconds"),
            "previous": champion_config["feature_set"],
            "scores": challenger,
            "mlflow_registry_version": version,
            "reasons": reasons,
        }, indent=2))
        print(f"Champion is now '{challenger_config['feature_set']}' (MLflow {REGISTERED_MODEL} v{version})")
        predict.save(predict.predict_open_seasons(datetime.now().date().isoformat()))
        print("\nRunning overfitting and uncertainty checks on the new champion...")
        diagnostics.main()


if __name__ == "__main__":
    main()
