"""Parse Basketball-Reference HTML pages into tidy DataFrames.

Rows are read cell by cell using each cell's ``data-stat`` attribute, so
column names come straight from the site (``pts_per_g``, ``fg3_pct`` ...)
and parsing does not depend on multi-row headers. Player and team IDs are
taken from the links in each row; joining on IDs instead of display names
avoids problems with accents and players who share a name.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup, Comment

from roy import config

PLAYER_LINK = re.compile(r"/players/\w/(\w+)\.html")
TEAM_LINK = re.compile(r"/teams/(\w{3})/\d{4}\.html")
DEBUT_TEAM = re.compile(r"([A-Z]{3}) (?:@|vs\.) [A-Z]{3}\s*$")


MOJIBAKE = re.compile(r"[ÃÄÅÐÑ][\x80-\xbf]")


def fix_mojibake(text: str) -> str:
    """Repair UTF-8 text that was decoded as Latin-1 ("DonÄiÄ" -> "Dončić").

    Older cached award pages were saved this way. Text that is already
    correct is returned unchanged.
    """
    if not MOJIBAKE.search(text):
        return text
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def _find_table(soup: BeautifulSoup, table_id: str):
    """Return the table with ``table_id``, including tables BBRef hides in HTML comments."""
    table = soup.find("table", id=table_id)
    if table is not None:
        return table
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        if f'id="{table_id}"' in comment:
            return BeautifulSoup(comment, "lxml").find("table", id=table_id)
    return None


def parse_table(html: str, table_id: str) -> pd.DataFrame:
    """Extract the data rows of one stats table as strings keyed by ``data-stat``.

    Adds ``player_id`` / ``team_id`` columns when the row links to a player or team page.
    Returns an empty DataFrame if the table is missing (e.g. a 404 page).
    """
    table = _find_table(BeautifulSoup(html, "lxml"), table_id)
    if table is None:
        return pd.DataFrame()

    records = []
    for row in table.find_all("tr"):
        classes = row.get("class") or []
        if "thead" in classes or "over_header" in classes:
            continue
        cells = row.find_all(["th", "td"], attrs={"data-stat": True})
        if not row.find("td"):  # header rows have only <th> cells
            continue
        record = {cell["data-stat"]: fix_mojibake(cell.get_text(strip=True)) for cell in cells}
        for link in row.find_all("a", href=True):
            if m := PLAYER_LINK.search(link["href"]):
                record.setdefault("player_id", m.group(1))
            elif m := TEAM_LINK.search(link["href"]):
                record.setdefault("team_link_id", m.group(1))
        records.append(record)
    return pd.DataFrame(records)


def parse_rookies(html: str, season: int) -> pd.DataFrame:
    """Rookie season stats (totals + per game). The team is the one the player debuted with."""
    df = parse_table(html, "rookies")
    if df.empty:
        return df
    df = df.drop(columns=["ranker"], errors="ignore")
    df["team_id"] = df["debut"].str.extract(DEBUT_TEAM, expand=False)
    df["season"] = season
    return df


def parse_roy_votes(html: str, season: int) -> pd.DataFrame:
    """Rookie of the Year voting results: one row per player who received votes."""
    df = parse_table(html, "roy")
    if df.empty:
        return df
    df = df[["player_id", "player", "team_id", "votes_first", "points_won", "points_max", "award_share"]]
    df["season"] = season
    return df


def parse_standings(html: str, season: int) -> pd.DataFrame:
    """Team records for one season, from the East and West division tables."""
    frames = [parse_table(html, f"divs_standings_{conf}") for conf in ("E", "W")]
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        return df
    df["team_id"] = df.pop("team_link_id")
    # "Boston Celtics* (2)" -> "Boston Celtics": drop playoff asterisk and seed.
    df["team_name"] = (
        df["team_name"].str.replace(r"\*|\(\d+\)", "", regex=True).str.replace("\xa0", " ").str.strip()
    )
    df["season"] = season
    return df


ADVANCED_COLUMNS = {"mp": "adv_mp", "dbpm": "dbpm", "dws": "dws", "stl_pct": "stl_pct", "blk_pct": "blk_pct",
                    "drb_pct": "drb_pct"}


def parse_advanced(html: str, season: int) -> pd.DataFrame:
    """Advanced stats for every player that season (defensive columns only).

    Traded players have a combined row (e.g. "2TM") listed before their
    per-team rows; that combined row is the one kept.
    """
    df = parse_table(html, "advanced")
    if df.empty:  # pages from before BBRef's late-2024 redesign use a different table id
        df = parse_table(html, "advanced_stats")
    if df.empty:
        return df
    df = df.drop_duplicates("player_id", keep="first")
    df = df[["player_id", *ADVANCED_COLUMNS]].rename(columns=ADVANCED_COLUMNS)
    df["season"] = season
    return df


PARSERS = {
    "rookies": parse_rookies,
    "roy": parse_roy_votes,
    "standings": parse_standings,
    "advanced": parse_advanced,
}


def parse_cached(kind: str, seasons: list[int], html_dir: Path = config.HTML_DIR) -> pd.DataFrame:
    """Parse every cached page of one kind and stack the seasons together."""
    from roy.scrape import cache_path

    frames = []
    for season in seasons:
        path = cache_path(kind, season, html_dir)
        if not path.exists():
            continue
        df = PARSERS[kind](path.read_text(encoding="utf-8", errors="replace"), season)
        if not df.empty:
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_raw() -> dict[str, pd.DataFrame]:
    """Parse every cached page into one table per page type (nothing is written)."""
    seasons = list(range(config.FIRST_SEASON, config.CURRENT_SEASON + 1))
    return {kind: parse_cached(kind, seasons) for kind in PARSERS}


def save_raw(raw: dict[str, pd.DataFrame]) -> None:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for kind, df in raw.items():
        out = config.RAW_DIR / f"{kind}.csv"
        df.to_csv(out, index=False)
        n_seasons = df["season"].nunique() if not df.empty else 0
        print(f"{kind:>9}: {len(df):>5} rows across {n_seasons} seasons -> {out.relative_to(config.PROJECT_ROOT)}")


def main() -> None:
    """Rebuild data/raw/*.csv from the cached HTML pages."""
    save_raw(build_raw())


if __name__ == "__main__":
    main()
