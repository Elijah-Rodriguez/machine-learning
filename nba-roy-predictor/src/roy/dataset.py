"""Clean the raw tables and merge them into one row per rookie season.

    python -m roy.dataset

Output: data/processed/rookies.csv with each rookie's stats, their debut
team's record, and their ROY vote share (0 if they received no votes).
"""

from __future__ import annotations

import pandas as pd

from roy import config
from roy.validate import validate

ID_COLUMNS = ["player_id", "player", "season", "team_id", "debut"]


def clean_rookies(rookies: pd.DataFrame) -> pd.DataFrame:
    df = rookies.copy()
    df["player"] = df["player"].str.replace("*", "", regex=False)  # Hall of Fame marker
    df = df.drop(columns=["years"], errors="ignore")
    stat_cols = [c for c in df.columns if c not in ID_COLUMNS]
    df[stat_cols] = df[stat_cols].apply(pd.to_numeric, errors="coerce")
    return df


def clean_standings(standings: pd.DataFrame) -> pd.DataFrame:
    df = standings.copy()
    for col in ["wins", "losses", "win_loss_pct", "pts_per_g", "opp_pts_per_g", "srs"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Division leaders show a dash for games back; treat it as 0.
    df["gb"] = pd.to_numeric(df["gb"], errors="coerce").fillna(0.0)
    df["team_games"] = df["wins"] + df["losses"]
    df = df.rename(columns={"pts_per_g": "team_pts_per_g", "opp_pts_per_g": "team_opp_pts_per_g",
                            "srs": "team_srs", "gb": "team_gb", "win_loss_pct": "team_win_pct",
                            "wins": "team_wins", "losses": "team_losses"})
    return df


def clean_votes(votes: pd.DataFrame) -> pd.DataFrame:
    df = votes[["player_id", "season", "votes_first", "points_won", "points_max", "award_share"]].copy()
    for col in ["votes_first", "points_won", "points_max", "award_share"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def clean_advanced(advanced: pd.DataFrame) -> pd.DataFrame:
    df = advanced.copy()
    stat_cols = ["adv_mp", "dbpm", "dws", "stl_pct", "blk_pct", "drb_pct"]
    df[stat_cols] = df[stat_cols].apply(pd.to_numeric, errors="coerce")
    # defensive win shares per 48 minutes, so it doesn't grow with time on court
    df["dws_per_48"] = df["dws"] * 48 / df["adv_mp"]
    return df.drop(columns=["adv_mp"])


def build_dataset(rookies: pd.DataFrame, votes: pd.DataFrame, standings: pd.DataFrame,
                  advanced: pd.DataFrame | None = None) -> pd.DataFrame:
    df = clean_rookies(rookies)
    df = df.merge(clean_standings(standings), on=["team_id", "season"], how="left", validate="many_to_one")
    if advanced is not None and not advanced.empty:
        df = df.merge(clean_advanced(advanced), on=["player_id", "season"], how="left", validate="one_to_one")
    df = df.merge(clean_votes(votes), on=["player_id", "season"], how="left", validate="one_to_one")

    voted_seasons = set(votes["season"].unique())
    df["voting_complete"] = df["season"].isin(voted_seasons)
    vote_cols = ["votes_first", "points_won", "award_share"]
    df.loc[df["voting_complete"], vote_cols] = df.loc[df["voting_complete"], vote_cols].fillna(0)

    max_share = df.groupby("season")["award_share"].transform("max")
    df["won_roy"] = df["voting_complete"] & (df["award_share"] == max_share)
    return df.sort_values(["season", "award_share", "pts"], ascending=[True, False, False]).reset_index(drop=True)


def build_from_raw(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Processed dataset from the parsed tables returned by roy.parse.build_raw (or read from data/raw)."""
    return build_dataset(raw["rookies"], raw["roy"], raw["standings"], raw.get("advanced"))


def load_raw() -> dict[str, pd.DataFrame]:
    return {path.stem: pd.read_csv(path) for path in config.RAW_DIR.glob("*.csv")}


def load_processed() -> pd.DataFrame | None:
    path = config.PROCESSED_DIR / "rookies.csv"
    return pd.read_csv(path) if path.exists() else None


def save(df: pd.DataFrame) -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = config.PROCESSED_DIR / "rookies.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} rookie seasons, {df['won_roy'].sum()} ROY winners -> {out.relative_to(config.PROJECT_ROOT)}")


def main() -> None:
    df = build_from_raw(load_raw())
    validate(df, previous=load_processed())
    save(df)


if __name__ == "__main__":
    main()
