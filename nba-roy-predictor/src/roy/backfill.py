"""Rebuild in-season ladder snapshots for a past season from the Wayback Machine.

    python -m roy.backfill --season 2025

The weekly refresh only started saving snapshots in 2026, so earlier seasons
have none. The Internet Archive kept dated copies of Basketball-Reference's
league-wide totals and standings pages, which is enough to recreate what the
rookie ladder looked like on those dates.

For each archived date the rookies' totals are turned into per-game stats,
paired with the closest archived standings, and scored by a model trained
only on seasons *before* the backfilled one, so the snapshots are as honest
as if they had been made live. The results are added to
data/predictions/history.csv; `python -m roy.evaluate` then scores them.
"""

import argparse
import random
import time
from datetime import datetime

import pandas as pd
import requests

from roy import config
from roy.dataset import build_dataset
from roy.features import build_features
from roy.metrics import add_ranks
from roy.parse import parse_advanced, parse_standings, parse_table
from roy.predict import HISTORY_FILE, LADDER_COLUMNS
from roy.train import fit_predict, load_stats, production_params

ARCHIVE_DIR = config.HTML_DIR / "archive"
CDX_URL = "https://web.archive.org/cdx/search/cdx"
PAGES = {
    "totals": "www.basketball-reference.com/leagues/NBA_{season}_totals.html",
    "standings": "www.basketball-reference.com/leagues/NBA_{season}_standings.html",
    "advanced": "www.basketball-reference.com/leagues/NBA_{season}_advanced.html",
}
PER_GAME = {"mp_per_g": "mp", "pts_per_g": "pts", "trb_per_g": "trb", "ast_per_g": "ast",
            "stl_per_g": "stl", "blk_per_g": "blk"}


def list_snapshots(page: str, season: int) -> list[str]:
    """Timestamps (YYYYMMDDhhmmss) of archived copies taken during the regular season."""
    params = {"url": PAGES[page].format(season=season), "from": f"{season - 1}1020", "to": f"{season}0415",
              "output": "json", "fl": "timestamp", "filter": "statuscode:200", "collapse": "timestamp:8"}
    rows = _get_with_retries(requests.Request("GET", CDX_URL, params=params).prepare().url).json()
    return [row[0] for row in rows[1:]]  # first row is the header


def weekly(timestamps: list[str], min_days: int = 7) -> list[str]:
    """Keep at most one snapshot per week."""
    kept = []
    for ts in timestamps:
        if not kept or (_date(ts) - _date(kept[-1])).days >= min_days:
            kept.append(ts)
    return kept


def _date(ts: str) -> datetime:
    return datetime.strptime(ts[:8], "%Y%m%d")


def fetch_archived(page: str, season: int, ts: str) -> str:
    """Download one archived page (cached). The ``id_`` flag returns the original HTML without the archive toolbar."""
    path = ARCHIVE_DIR / str(season) / f"{page}_{ts}.html"
    if not path.exists():
        url = f"https://web.archive.org/web/{ts}id_/https://{PAGES[page].format(season=season)}"
        response = _get_with_retries(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(response.content.decode("utf-8", errors="replace"), encoding="utf-8")
        time.sleep(random.uniform(3, 6))
    return path.read_text(encoding="utf-8")


def _get_with_retries(url: str, attempts: int = 5) -> requests.Response:
    """The archive refuses connections when hit too often; wait longer after each failure."""
    for attempt in range(attempts):
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == attempts - 1:
                raise
            wait = 30 * (attempt + 1)
            print(f"  archive busy, retrying in {wait}s")
            time.sleep(wait)


def rookies_from_totals(html: str, season: int, final_rookies: pd.DataFrame) -> pd.DataFrame:
    """Rookie rows from the league-wide totals page, in the same shape as the rookies table."""
    totals = parse_table(html, "totals_stats")
    # traded players have a combined row (e.g. "2TM") listed first, then one per team
    totals = totals.drop_duplicates("player_id", keep="first")
    totals = totals.rename(columns={"name_display": "player", "games": "g"})

    # keep this season's rookies; debut and team come from the final rookies table
    rookie_info = final_rookies.loc[final_rookies["season"] == season, ["player_id", "debut", "team_id"]]
    rookies = totals.merge(rookie_info, on="player_id")

    stat_cols = ["age", "g", "mp", "fg", "fga", "fg3", "fg3a", "ft", "fta", "orb", "trb", "ast", "stl", "blk",
                 "tov", "pf", "pts", "fg_pct", "fg3_pct", "ft_pct"]
    rookies[stat_cols] = rookies[stat_cols].apply(pd.to_numeric, errors="coerce")
    for per_game, total in PER_GAME.items():
        rookies[per_game] = (rookies[total] / rookies["g"]).round(1)
    rookies["season"] = season
    return rookies[["player_id", "player", "debut", "team_id", "season", *stat_cols, *PER_GAME]]


def build_snapshots(season: int) -> list[pd.DataFrame]:
    """One feature table per archived week of the season (no predictions yet)."""
    final_rookies = pd.read_csv(config.RAW_DIR / "rookies.csv")
    votes = pd.read_csv(config.RAW_DIR / "roy.csv")

    totals_dates = weekly(list_snapshots("totals", season))
    other_dates = {page: list_snapshots(page, season) for page in ("standings", "advanced")}
    print(f"{season}: {len(totals_dates)} weekly totals snapshots, "
          + ", ".join(f"{len(d)} {page}" for page, d in other_dates.items()))

    snapshots = []
    for ts in totals_dates:
        # closest standings / advanced copies to this date
        closest = {page: min(dates, key=lambda d: abs((_date(d) - _date(ts)).days)) for page, dates in other_dates.items()}
        rookies = rookies_from_totals(fetch_archived("totals", season, ts), season, final_rookies)
        standings = parse_standings(fetch_archived("standings", season, closest["standings"]), season)
        advanced = parse_advanced(fetch_archived("advanced", season, closest["advanced"]), season)

        snapshot = build_features(build_dataset(rookies, votes[votes["season"] == season], standings, advanced))
        snapshot["as_of"] = _date(ts).date().isoformat()
        snapshots.append(snapshot)

        gaps = ", ".join(f"{page} {abs((_date(d) - _date(ts)).days)}d" for page, d in closest.items())
        print(f"  {snapshot['as_of'].iloc[0]}: {len(snapshot):>3} rookies (closest copies: {gaps})")
    return snapshots


SNAPSHOT_FEATURES_FILE = config.PROCESSED_DIR / "snapshots.csv"


def load_snapshots(season: int) -> list[pd.DataFrame]:
    """Saved snapshot feature tables for a season, built from the archive the first time.

    Saving them keeps experiments and the promotion check reproducible offline.
    """
    saved = pd.read_csv(SNAPSHOT_FEATURES_FILE) if SNAPSHOT_FEATURES_FILE.exists() else pd.DataFrame()
    if saved.empty or season not in set(saved["season"]):
        snapshots = build_snapshots(season)
        others = saved[saved["season"] != season] if not saved.empty else saved
        pd.concat([others, *snapshots], ignore_index=True).to_csv(SNAPSHOT_FEATURES_FILE, index=False)
        return snapshots
    season_rows = saved[saved["season"] == season]
    return [snapshot.reset_index(drop=True) for _, snapshot in season_rows.groupby("as_of")]


def score_snapshots(snapshots: list[pd.DataFrame], features: list[str] | None = None,
                    params: dict | None = None) -> pd.DataFrame:
    """Ladders for each snapshot from a model trained only on seasons before the snapshot's season."""
    season = int(snapshots[0]["season"].iloc[0])
    stats = load_stats()
    train = stats[stats["voting_complete"] & (stats["season"] < season)]
    params = params or production_params()

    ladders = []
    for snapshot in snapshots:
        snapshot = snapshot.copy()
        snapshot["prediction"] = fit_predict(params, train, snapshot, features).clip(min=0)
        ladders.append(add_ranks(snapshot, "prediction")[LADDER_COLUMNS])
    return pd.concat(ladders, ignore_index=True)


def backfill(season: int) -> pd.DataFrame:
    ladders = score_snapshots(load_snapshots(season))
    for as_of, ladder in ladders.groupby("as_of"):
        print(f"  {as_of}: #1 {ladder['player'].iloc[0]}")
    return ladders


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int, required=True)
    args = parser.parse_args(argv)

    snapshots = backfill(args.season)
    history = pd.read_csv(HISTORY_FILE) if HISTORY_FILE.exists() else pd.DataFrame(columns=LADDER_COLUMNS)
    history = history[history["season"] != args.season]  # re-running replaces the season's backfill
    pd.concat([history, snapshots], ignore_index=True).sort_values(["season", "as_of", "predicted_rank"]) \
        .to_csv(HISTORY_FILE, index=False)
    print(f"Saved {snapshots['as_of'].nunique()} snapshots for {args.season} to {HISTORY_FILE.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
