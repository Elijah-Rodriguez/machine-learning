"""Data validation for the processed rookie dataset.

Run before anything is saved, so a page that changed format or a broken
download stops the refresh instead of quietly producing bad predictions.

Two kinds of checks:
1. A pandera schema: column types and value ranges for every row.
2. Dataset checks the schema can't express: one row per player-season,
   enough rookies per season, team and advanced stats joined, one ROY
   winner (or co-winners) per finished season, and no finished season
   losing rookies compared with the previous dataset.
"""

import pandas as pd
import pandera.pandas as pa

from roy import config


class DataValidationError(ValueError):
    """Raised with every failed check listed in the message."""


def _pct(nullable: bool = True) -> pa.Column:
    return pa.Column(float, pa.Check.in_range(0, 1), nullable=nullable)


SCHEMA = pa.DataFrameSchema(
    {
        "player_id": pa.Column(str, pa.Check.str_matches(r"^[a-z.'-]+\d{2}$")),
        "player": pa.Column(str),
        "season": pa.Column(int, pa.Check.in_range(config.FIRST_SEASON, config.CURRENT_SEASON)),
        "team_id": pa.Column(str, pa.Check.str_matches(r"^[A-Z]{3}$")),
        "age": pa.Column(float, pa.Check.in_range(17, 40), nullable=True),
        "g": pa.Column(float, pa.Check.in_range(1, 90)),
        "pts_per_g": pa.Column(float, pa.Check.in_range(0, 45), nullable=True),
        "trb_per_g": pa.Column(float, pa.Check.in_range(0, 25), nullable=True),
        "ast_per_g": pa.Column(float, pa.Check.in_range(0, 15), nullable=True),
        "mp_per_g": pa.Column(float, pa.Check.in_range(0, 48), nullable=True),
        "fg_pct": _pct(), "fg3_pct": _pct(), "ft_pct": _pct(),
        "team_games": pa.Column(float, pa.Check.in_range(1, 82)),
        "team_win_pct": _pct(nullable=False),
        "award_share": _pct(),
        # per-100-possession stats swing wildly for 1-2 minute rookies (e.g. Bruce Bowen 1997: +59.8)
        "dbpm": pa.Column(float, pa.Check.in_range(-100, 100), nullable=True),
        "stl_pct": pa.Column(float, pa.Check.in_range(0, 100), nullable=True),
        "blk_pct": pa.Column(float, pa.Check.in_range(0, 100), nullable=True),
        "drb_pct": pa.Column(float, pa.Check.in_range(0, 100), nullable=True),
    },
    coerce=True,
    strict=False,  # other columns are allowed
)

MIN_ROOKIES_FINISHED = 15  # fewest rookies in any finished season since 1980 is ~40
MIN_ROOKIES_CURRENT = 5    # early in the season only a few have debuted
MIN_ADVANCED_COVERAGE = 0.95


def dataset_problems(df: pd.DataFrame, previous: pd.DataFrame | None = None) -> list[str]:
    """Checks across rows. Returns a list of problems (empty = passed)."""
    problems = []

    duplicates = df.duplicated(["player_id", "season"]).sum()
    if duplicates:
        problems.append(f"{duplicates} duplicate player-season rows")

    counts = df.groupby("season").size()
    for season, n in counts.items():
        minimum = MIN_ROOKIES_CURRENT if season == config.CURRENT_SEASON else MIN_ROOKIES_FINISHED
        if n < minimum:
            problems.append(f"season {season} has only {n} rookies (expected at least {minimum})")

    missing_team = df["team_wins"].isna().sum()
    if missing_team:
        problems.append(f"{missing_team} rookies did not match a team in the standings")

    if "dbpm" in df:
        coverage = df.groupby("season")["dbpm"].apply(lambda s: s.notna().mean())
        for season, share in coverage[coverage < MIN_ADVANCED_COVERAGE].items():
            problems.append(f"season {season}: only {share:.0%} of rookies have advanced stats")

    winners = df[df["voting_complete"]].groupby("season")["won_roy"].sum()
    for season, n in winners[(winners < 1) | (winners > 2)].items():
        problems.append(f"season {season} has {n} ROY winners")

    # finished seasons don't change, so losing rows means a parsing problem
    if previous is not None:
        before = previous[previous["voting_complete"]].groupby("season").size()
        after = counts.reindex(before.index, fill_value=0)
        for season in before.index[after < before]:
            problems.append(f"season {season} dropped from {before[season]} to {after[season]} rookies")

    return problems


def validate(df: pd.DataFrame, previous: pd.DataFrame | None = None) -> None:
    """Raise DataValidationError listing every problem found."""
    problems = []
    try:
        SCHEMA.validate(df, lazy=True)
    except pa.errors.SchemaErrors as errors:
        failures = errors.failure_cases
        for (column, check), group in failures.groupby(["column", "check"], dropna=False):
            examples = ", ".join(map(str, group["failure_case"].head(3)))
            problems.append(f"{column}: failed {check} ({len(group)} rows, e.g. {examples})")
    problems += dataset_problems(df, previous)
    if problems:
        raise DataValidationError("Data validation failed:\n  - " + "\n  - ".join(problems))
