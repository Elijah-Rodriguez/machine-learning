"""Download Basketball-Reference pages into a local HTML cache.

Pages are cached under data/html/<kind>/ so parsing and modeling never
hit the network. Requests are spaced out with a random delay to respect
the site's rate limits (roughly 20 requests per minute).

    python -m roy.scrape --seasons 2026 2027 --force
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import cloudscraper

from roy import config

URLS = {
    "rookies": "https://www.basketball-reference.com/leagues/NBA_{season}_rookies-season-stats.html",
    "roy": "https://www.basketball-reference.com/awards/awards_{season}.html",
    "standings": "https://www.basketball-reference.com/leagues/NBA_{season}_standings.html",
}
# Keeps the original cache file names so older downloads can be reused.
FILENAMES = {
    "rookies": "rookie_stats_{season}.html",
    "roy": "roy_{season}.html",
    "standings": "standings_{season}.html",
}


class BlockedError(RuntimeError):
    """Raised when the site serves a bot-check page instead of content."""


def cache_path(kind: str, season: int, html_dir: Path = config.HTML_DIR) -> Path:
    return html_dir / kind / FILENAMES[kind].format(season=season)


def fetch(kind: str, season: int, scraper=None, force: bool = False) -> Path:
    """Download one page unless it is already cached. Returns the cache path."""
    path = cache_path(kind, season)
    if path.exists() and not force:
        return path

    scraper = scraper or cloudscraper.create_scraper()
    response = scraper.get(URLS[kind].format(season=season), timeout=30)
    if "Just a moment" in response.text or response.status_code == 429:
        raise BlockedError(f"Blocked while fetching {kind} {season} (HTTP {response.status_code})")
    if response.status_code == 404:
        # Normal for award pages before voting is announced.
        print(f"  {kind} {season}: not published yet (404)")
        return path
    response.raise_for_status()

    path.parent.mkdir(parents=True, exist_ok=True)
    # Decode the bytes ourselves: the server omits a charset, so `response.text`
    # falls back to Latin-1 and turns "Dončić" into "DonÄiÄ".
    path.write_text(response.content.decode("utf-8", errors="replace"), encoding="utf-8")
    return path


def fetch_many(kinds: list[str], seasons: list[int], force: bool = False,
               min_delay: float = 4.0, max_delay: float = 8.0) -> None:
    scraper = cloudscraper.create_scraper()
    first = True
    for season in seasons:
        for kind in kinds:
            if cache_path(kind, season).exists() and not force:
                continue
            if not first:
                time.sleep(random.uniform(min_delay, max_delay))
            first = False
            fetch(kind, season, scraper=scraper, force=True)
            print(f"  fetched {kind} {season}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seasons", type=int, nargs="+", default=[config.CURRENT_SEASON])
    parser.add_argument("--kinds", nargs="+", choices=list(URLS), default=list(URLS))
    parser.add_argument("--force", action="store_true", help="re-download pages that are already cached")
    args = parser.parse_args(argv)
    fetch_many(args.kinds, args.seasons, force=args.force)


if __name__ == "__main__":
    main()
