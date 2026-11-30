import pytest

from roy.parse import fix_mojibake, parse_advanced, parse_roy_votes, parse_rookies, parse_standings, parse_table


@pytest.mark.parametrize("garbled, expected", [
    ("Luka DonÄ\x8diÄ\x87", "Luka Dončić"),
    ("Kristaps PorziÅ\x86Ä£is", "Kristaps Porziņģis"),
    ("Dario Å\xa0ariÄ\x87", "Dario Šarić"),
    ("NenÃª", "Nenê"),
])
def test_fix_mojibake_repairs_latin1_decoded_names(garbled, expected):
    assert fix_mojibake(garbled) == expected


@pytest.mark.parametrize("text", ["Luka Dončić", "Nikola Jović", "Larry Bird", "Oct 22, '25"])
def test_fix_mojibake_leaves_correct_text_alone(text):
    assert fix_mojibake(text) == text

ROOKIES_HTML = """
<table id="rookies">
  <thead><tr><th data-stat="ranker">Rk</th><th data-stat="player">Player</th></tr></thead>
  <tbody>
    <tr class="full_table">
      <th data-stat="ranker">1</th>
      <td data-stat="player" data-append-csv="baileac01"><a href="/players/b/baileac01.html">Ace Bailey</a></td>
      <td data-stat="debut">Oct 22, '25, UTA vs. LAC</td>
      <td data-stat="g">52</td><td data-stat="pts_per_g">13.1</td>
    </tr>
    <tr class="over_header thead"><th></th><th>Totals</th></tr>
    <tr class="thead"><th data-stat="ranker">Rk</th><th data-stat="player">Player</th></tr>
    <tr class="full_table">
      <th data-stat="ranker">2</th>
      <td data-stat="player"><a href="/players/b/birdla01.html">Larry Bird*</a></td>
      <td data-stat="debut">Oct 12, '79, BOS @ HOU</td>
      <td data-stat="g">82</td><td data-stat="pts_per_g">21.3</td>
    </tr>
  </tbody>
</table>
"""

STANDINGS_HTML = """
<table id="divs_standings_E"><tbody>
  <tr class="thead"><th>Atlantic Division</th></tr>
  <tr class="full_table">
    <th data-stat="team_name"><a href="/teams/BOS/2026.html">Boston Celtics</a>*&nbsp;(2)&nbsp;</th>
    <td data-stat="wins">38</td><td data-stat="losses">20</td><td data-stat="gb">—</td>
  </tr>
</tbody></table>
<!--
<table id="divs_standings_W"><tbody>
  <tr class="full_table">
    <th data-stat="team_name"><a href="/teams/OKC/2026.html">Oklahoma City Thunder</a></th>
    <td data-stat="wins">45</td><td data-stat="losses">12</td><td data-stat="gb">—</td>
  </tr>
</tbody></table>
-->
"""

ROY_HTML = """
<table id="roy"><tbody>
  <tr>
    <th data-stat="rank">1</th>
    <td data-stat="player"><a href="/players/c/castlst01.html">Stephon Castle</a></td>
    <td data-stat="team_id"><a href="/teams/SAS/2025.html">SAS</a></td>
    <td data-stat="votes_first">92</td><td data-stat="points_won">482</td>
    <td data-stat="points_max">500</td><td data-stat="award_share">.964</td>
  </tr>
</tbody></table>
"""


def test_parse_table_skips_repeated_header_rows():
    df = parse_table(ROOKIES_HTML, "rookies")
    assert list(df["player"]) == ["Ace Bailey", "Larry Bird*"]


def test_parse_table_missing_table_returns_empty():
    assert parse_table("<html><title>404</title></html>", "roy").empty


def test_parse_rookies_extracts_ids_and_debut_team():
    df = parse_rookies(ROOKIES_HTML, season=2026)
    assert list(df["player_id"]) == ["baileac01", "birdla01"]
    assert list(df["team_id"]) == ["UTA", "BOS"]  # home ("vs.") and away ("@") debuts
    assert "ranker" not in df.columns
    assert (df["season"] == 2026).all()


def test_parse_standings_reads_both_conferences_and_cleans_names():
    df = parse_standings(STANDINGS_HTML, season=2026)
    assert list(df["team_id"]) == ["BOS", "OKC"]  # West table is inside an HTML comment
    assert list(df["team_name"]) == ["Boston Celtics", "Oklahoma City Thunder"]


def test_parse_roy_votes():
    df = parse_roy_votes(ROY_HTML, season=2025)
    row = df.iloc[0]
    assert (row["player_id"], row["team_id"], row["award_share"]) == ("castlst01", "SAS", ".964")


ADVANCED_HTML = """
<table id="advanced"><tbody>
  <tr><th data-stat="ranker">1</th>
    <td data-stat="name_display"><a href="/players/b/beekmre01.html">Reece Beekman</a></td>
    <td data-stat="team_name_abbr">2TM</td><td data-stat="mp">300</td><td data-stat="dbpm">1.2</td>
    <td data-stat="dws">0.5</td><td data-stat="stl_pct">2.5</td><td data-stat="blk_pct">0.8</td><td data-stat="drb_pct">11.0</td></tr>
  <tr><th data-stat="ranker">1</th>
    <td data-stat="name_display"><a href="/players/b/beekmre01.html">Reece Beekman</a></td>
    <td data-stat="team_name_abbr">GSW</td><td data-stat="mp">20</td><td data-stat="dbpm">-3.0</td>
    <td data-stat="dws">0.0</td><td data-stat="stl_pct">0.0</td><td data-stat="blk_pct">0.0</td><td data-stat="drb_pct">5.0</td></tr>
</tbody></table>
"""


def test_parse_advanced_keeps_combined_row_for_traded_players():
    df = parse_advanced(ADVANCED_HTML, season=2025)
    assert len(df) == 1
    row = df.iloc[0]
    assert (row["player_id"], row["adv_mp"], row["dbpm"]) == ("beekmre01", "300", "1.2")
