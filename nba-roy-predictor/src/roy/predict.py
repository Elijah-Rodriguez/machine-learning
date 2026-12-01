"""Predict the ROY ladder for seasons whose voting hasn't been announced.

    python -m roy.predict                     # snapshot dated today
    python -m roy.predict --as-of 2026-02-27  # date of the stats being used

Writes the latest ladder to data/predictions/ladder_<season>.csv and appends
it to data/predictions/history.csv, so the in-season predictions can be
scored once the real voting is published (see roy.evaluate).
"""

import argparse
from datetime import date

import joblib
import pandas as pd

from roy import config
from roy.features import build_features
from roy.metrics import add_ranks
from roy.train import MODEL_FILE, load_stats, production_features, production_params

HISTORY_FILE = config.PREDICTIONS_DIR / "history.csv"
LADDER_COLUMNS = ["season", "as_of", "predicted_rank", "player_id", "player", "team_id", "g", "games_pct",
                  "pts_per_g", "trb_per_g", "ast_per_g", "team_win_pct", "prediction"]


def predict_open_seasons(as_of: str) -> list[pd.DataFrame]:
    model = joblib.load(MODEL_FILE)
    stats = build_features(pd.read_csv(config.PROCESSED_DIR / "rookies.csv"))
    open_seasons = stats[~stats["voting_complete"]]

    ladders = []
    for season, season_stats in open_seasons.groupby("season"):
        season_stats = season_stats.copy()
        season_stats["prediction"] = model.predict(season_stats[production_features()]).clip(min=0)
        season_stats["as_of"] = as_of
        ladder = add_ranks(season_stats, "prediction")[LADDER_COLUMNS]
        ladders.append(ladder)
    return ladders


def save(ladders: list[pd.DataFrame]) -> None:
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    history = pd.read_csv(HISTORY_FILE) if HISTORY_FILE.exists() else pd.DataFrame(columns=LADDER_COLUMNS)
    for ladder in ladders:
        season, as_of = int(ladder["season"].iloc[0]), ladder["as_of"].iloc[0]
        ladder.to_csv(config.PREDICTIONS_DIR / f"ladder_{season}.csv", index=False)
        # re-running on the same day replaces that day's snapshot instead of duplicating it
        history = history[~((history["season"] == season) & (history["as_of"] == as_of))]
        history = pd.concat([history, ladder], ignore_index=True)
        top = ladder.head(5)
        print(f"{season} ladder as of {as_of}:")
        for row in top.itertuples():
            print(f"  {row.predicted_rank}. {row.player:<24} {row.team_id}  {row.pts_per_g:>4.1f} PPG  share {row.prediction:.3f}")
    history.sort_values(["season", "as_of", "predicted_rank"]).to_csv(HISTORY_FILE, index=False)


def uncertainty_file(season: int):
    return config.PREDICTIONS_DIR / f"uncertainty_{season}.csv"


def save_uncertainty(ladders: list[pd.DataFrame]) -> None:
    """Share range and chance of finishing #1 / top 3 for each open season (30 resampled models)."""
    from roy.diagnostics import LADDER_MODELS, ladder_uncertainty

    stats = load_stats()
    for ladder in ladders:
        season, as_of = int(ladder["season"].iloc[0]), ladder["as_of"].iloc[0]
        uncertainty = ladder_uncertainty(stats, production_params(), production_features(), season)
        uncertainty.assign(as_of=as_of).to_csv(uncertainty_file(season), index=False)
        leader = uncertainty.iloc[0]
        print(f"{season} uncertainty ({LADDER_MODELS} models): {leader['player']} finishes #1 in "
              f"{leader['chance_first']:.0%} of them")


def run(as_of: str) -> list[pd.DataFrame]:
    """Today's ladder for every open season, its snapshot history, and its uncertainty."""
    ladders = predict_open_seasons(as_of)
    save(ladders)
    save_uncertainty(ladders)
    return ladders


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--as-of", default=date.today().isoformat(), help="date of the stats (YYYY-MM-DD)")
    args = parser.parse_args(argv)
    run(args.as_of)


if __name__ == "__main__":
    main()
