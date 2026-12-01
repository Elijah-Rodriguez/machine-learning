"""Weekly refresh: download the latest stats and update the ROY ladder.

    python -m roy.refresh

1. Download this season's rookie stats and standings. For any earlier season
   that is still waiting on ROY voting, also download its final stats and
   the awards page.
2. Re-parse the cached pages and rebuild the dataset.
3. If a season's voting was just published, retrain the model on it and
   re-run the evaluation (which also scores that season's weekly snapshots).
4. Save today's ladder snapshot for every season still waiting on voting.

Only a handful of pages are downloaded per run, with a pause between each.
If the site blocks the request, nothing on disk is changed.
"""

import sys
from datetime import date

import pandas as pd

from roy import config, dataset, diagnostics, evaluate, parse, predict, train
from roy.scrape import BlockedError, fetch_many
from roy.tracking import log_run
from roy.validate import DataValidationError, validate


def load_processed() -> pd.DataFrame:
    return pd.read_csv(config.PROCESSED_DIR / "rookies.csv")


def pages_to_refresh(stats: pd.DataFrame) -> list[tuple[str, int]]:
    """Pages that can have changed since the last run."""
    pages = [("rookies", config.CURRENT_SEASON), ("standings", config.CURRENT_SEASON), ("advanced", config.CURRENT_SEASON)]

    # earlier seasons that finished but whose ROY voting we don't have yet
    waiting = sorted(set(stats.loc[~stats["voting_complete"], "season"]) - {config.CURRENT_SEASON})
    for season in waiting:
        pages += [("rookies", season), ("standings", season), ("advanced", season), ("roy", season)]

    # the current season's award page once the regular season is over (April-September)
    if date.today().month in range(4, 10):
        pages.append(("roy", config.CURRENT_SEASON))
    return pages


def main() -> int:
    today = date.today().isoformat()
    before = load_processed()
    voted_before = set(before.loc[before["voting_complete"], "season"])

    # 1. download
    pages = pages_to_refresh(before)
    print(f"[{today}] Refreshing {len(pages)} pages for season {config.CURRENT_SEASON}")
    try:
        downloaded = fetch_many(pages, force=True)
    except BlockedError as error:
        print(f"Stopped: {error}. Existing data was left unchanged; try again later.")
        return 1

    # 2. rebuild the tables in memory and validate them before anything is saved
    raw = parse.build_raw()
    after = dataset.build_from_raw(raw)
    try:
        validate(after, previous=before)
    except DataValidationError as error:
        print(f"Stopped: {error}\nExisting data was left unchanged.")
        log_run("refresh", "xgb_tuned", {}, {"pages_downloaded": len(downloaded)}, notes="failed data validation")
        return 2
    parse.save_raw(raw)
    dataset.save(after)

    # 3. retrain when new voting results arrived
    newly_voted = sorted(set(after.loc[after["voting_complete"], "season"]) - voted_before)
    if newly_voted:
        print(f"New ROY voting for {newly_voted}: retraining and re-evaluating")
        stats = train.load_stats()
        train.train_final(stats)
        evaluate.main()
        diagnostics.main()

    # 4. today's ladder for every season without voting
    ladders = predict.predict_open_seasons(today)
    predict.save(ladders)

    top_picks = {int(ladder["season"].iloc[0]): ladder["player"].iloc[0] for ladder in ladders}
    log_run("refresh", "xgb_tuned", {}, {"pages_downloaded": len(downloaded)},
            notes=f"new voting: {newly_voted or 'none'}; top pick: {top_picks}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
