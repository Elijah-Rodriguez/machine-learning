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
from roy.train import MODEL_FILE, production_features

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


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--as-of", default=date.today().isoformat(), help="date of the stats (YYYY-MM-DD)")
    args = parser.parse_args(argv)
    save(predict_open_seasons(args.as_of))


if __name__ == "__main__":
    main()
