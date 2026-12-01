# Changelog: NBA Rookie of the Year Predictor v2

A record of the rebuild from the original notebooks (v1, early 2025) into a
tested, monitored pipeline with a live dashboard (v2, Nov–Dec 2026). Work
happened on the `refresh/updates` branch; `main` still holds v1.

Rollback points (git tags): `pre-refactor` (v1), `milestone-1-layout`,
`milestone-2-data`, `milestone-3-model`, `milestone-4-refresh`, `milestone-5-app`.

---

## Summary

| | v1 (original notebooks) | v2 (now) |
|---|---|---|
| Code | 2 notebooks + 2 scripts, hard-coded paths | `src/roy` package (scrape → parse → validate → features → train → evaluate → predict), 39 tests |
| Data joins | Player names (broke on accents and shared names) | Basketball-Reference player IDs |
| Seasons | 1980–2025 | 1980–2027, refreshed on demand |
| Features | Season totals, year, team dummies | Per-game, efficiency, team record, rookie-class comparisons, points per team game |
| Tuning | Grid search that scored every option `nan` | Random search, cross-validated by season |
| Evaluation | One season's top 10 by eye | 26-season walk-forward backtest, 5-season holdout, in-season snapshots, baselines, confidence intervals |
| MLOps | None | MLflow tracking + model registry, data validation, champion/challenger promotion, overfitting/uncertainty health checks |
| Interface | Static charts in a notebook | Streamlit app: ladder with chance of #1, model performance, model health, glossary |

**Current champion model** (`availability` feature set): holdout 2022–2026
top-1 0.80, top-3 0.80, NDCG@5 0.87; backtest 2001–2026 NDCG@5 0.92 (95% range
0.88–0.96); 2024-25 winner ranked #1 from Feb 6 onward. Beats the
"top rookie scorer wins" rule on ladder order, ties it on picking the winner.

---

## Milestone 1: repo layout (`milestone-1-layout`)

- Renamed project folders to `nba-roy-predictor/` and `nba-match-predictor/` (no spaces).
- Added `src/roy` package, `pyproject.toml`, pinned `requirements.txt`, `.gitignore`.
- Moved v1 notebooks and scraper to `notebooks/legacy/` and `scripts/legacy/`, using the
  newer local copies that covered the 2026 season; images to `docs/images/`.
- Project-specific virtual environment (`.venv`), leaving existing conda environments untouched.

## Milestone 2: data pipeline (`milestone-2-data`)

- `scrape.py`: cached downloads with polite random delays and bot-check detection.
- `parse.py`: reads tables cell-by-cell via `data-stat` attributes; takes player and team IDs from links.
- `dataset.py`: one row per rookie season with team record and ROY vote share.

Bugs fixed from v1:
- **Accented names.** Award pages were saved with the wrong text encoding ("Luka DonÄiÄ").
  v1 joined votes to rookies by name, so all 11 accented vote-getters — including 2019
  winner Luka Dončić and runners-up Porziņģis, Mirotić and Šarić — were trained with a
  vote share of 0. Fixed at the source (decode bytes as UTF-8) and for cached pages.
- **Players sharing a name** were dropped by a name-based de-duplication (22 rookie
  seasons; the wrong Tony Mitchell was kept for 2014).
- **Unannounced seasons** were treated as "nobody got votes"; now marked unknown.
- Playoff seeds weren't stripped from team names under pandas 2; hand-maintained team
  nickname table replaced by team IDs from links.

Checks: rebuilt dataset matched v1 on every stat; regenerating from scratch is byte-identical.

## Milestone 3: model, tuning and evaluation (`milestone-3-model`)

- `features.py`: per-game, percentage and within-season comparison features only, so a
  rookie 20 games in is on the same scale as a finished season.
- `train.py`: random search over valid XGBoost settings, cross-validated by whole season,
  ranked by NDCG@5; holdout of the last 5 finished seasons never used for tuning.
- `metrics.py`: per-season ladder metrics (top-1/top-3 hit, winner's rank, NDCG@5,
  Spearman, share error); `predicted_rank` vs `actual_rank` replaces v1's `Rank` column.
- `evaluate.py`: walk-forward backtest against XGBoost defaults and a highest-PPG rule.
- `predict.py`: current-season ladder with dated snapshot history.
- `docs/MODELING.md`: tuning guidance and experiment ideas.

v1 tuning problems fixed: `scoring='accuracy'` on a regressor (every candidate `nan`, so
the "best" settings were simply the first ones tried); `boosting_type='dart'` is a
LightGBM argument XGBoost ignored; the tuned model silently dropped its objective;
cross-validation mixed seasons; scaler and cutoffs were fit on test data.

Finding: the ROY ballot changed in 2003 (one pick → 5-3-1 ranking), so vote shares sum to
1.0 before and 1.8 after.

## Milestone 4: refresh (`milestone-4-refresh`)

- `refresh.py`: downloads only pages that can change (current season, plus final stats
  and award page for seasons awaiting voting), rebuilds, retrains when new voting
  arrives, saves a dated snapshot. A blocked download changes nothing.
- Current season derived from the date (rolls over each October).
- First live run: downloaded 2025-26 final stats and voting. The Feb 27, 2026 snapshot
  had **Cooper Flagg #1, and he won** (NDCG@5 0.997).
- Windows Task Scheduler script added, then removed in favor of a manual trigger now and
  GitHub Actions later.

## Milestone 5: Streamlit app (`milestone-5-app`)

- Pages: current ladder (movement since last snapshot, trend chart), past seasons, model
  performance; sidebar **Refresh data** button running the same code as the CLI.
- Pages live in `app/views/` (a `pages/` folder switches Streamlit to legacy navigation).
- Headless smoke tests for every page.

## Post-milestone improvements

**Labels and glossary**
- `labels.py`: one dictionary of short labels and meanings (PPG, APG, NDCG@5 …) used by
  every chart and table; new Glossary page. Past seasons page hidden behind a flag.

**2024-25 in-season backfill**
- `backfill.py`: rebuilt 12 weekly snapshots from Internet Archive copies of
  Basketball-Reference's totals, standings and advanced pages, each scored by a model
  trained only on earlier seasons.
- Revealed the model's biggest weakness: injured Jared McCain (23 games) stayed #1
  until April, and a one-game rookie briefly ranked #1.

**Defensive stats and feature experiment**
- Added Basketball-Reference advanced stats 1980–2027 (DBPM, DWS/48, STL%, BLK%, DRB%).
- Added availability features: points per team game (+ class ratio and rank).
- `experiment.py`: four feature sets compared with everything else fixed:

  | Feature set | Holdout NDCG@5 | Backtest NDCG@5 | 2024-25 weeks winner #1 |
  |---|---|---|---|
  | Baseline | 0.853 | 0.897 | 1 of 12 |
  | + Availability | 0.866 | 0.922 | 6 of 12 |
  | + Defense | 0.828 | 0.878 | 0 of 12 |
  | + Both | 0.859 | 0.925 | 6 of 12 |

**MLOps**
- **MLflow tracking**: every tune/train/backtest/monitor/promotion/diagnostics run with
  params, metrics, git commit, data hash and artifacts; `reports/runs.csv` mirrors it.
- **Data validation** (`validate.py`, pandera): types, ranges, duplicates, rookies per
  season, joins, one winner per season, no finished season losing rows. The refresh saves
  nothing unless validation passes.
- **Champion/challenger** (`promote.py`): promote only if ladder quality (average of
  holdout and in-season NDCG@5) gains ≥ 0.01 and holdout top-1 doesn't drop. Promotion
  retrains, registers in the MLflow model registry (`roy-xgb`, alias `champion`) and
  re-scores the ladder.
  - Result: **availability promoted** (ladder quality 0.665 → 0.796); availability + defense
    passed but scored lower (0.752); defense alone rejected (0.597).
  - Trade-off accepted: holdout top-3 1.00 → 0.80, entirely from 2022, a close race
    where Scottie Barnes (two-way forward on a winning team) dropped from #2 to #5 behind
    durable scorers on losing teams.

**Overfitting and uncertainty diagnostics** (`diagnostics.py`)
- Five health checks, all passing: train vs validation gap 0.063 (≤ 0.10), fold spread
  0.012, best validation point at 224 of 300 trees, beats the PPG rule on NDCG@5 in 100%
  of resamples, seed spread 0.016.
- 95% bootstrap intervals over seasons; paired comparison with the PPG rule: better ladder
  order (NDCG@5 +0.07, Spearman +0.08), **same top-1 hit rate**.
- Ladder uncertainty from 30 models trained on resampled seasons (share range, chance of
  #1 / top 3); runs automatically after retraining and promotion.

**App updates**
- Ladder: "Chance of winning" headline, Likely share / Chance #1 / Top 3 columns, and a
  "How sure is the model?" range chart, refreshed with every prediction run.
- Model performance: **Model health** tab (checks, model vs PPG rule, confidence
  intervals, overfitting charts); Model tab shows the champion and why it was promoted.

---

## Open items

1. Re-tune parameters for the availability feature set (current ones were tuned for the
   baseline set), then run the promotion check.
2. Feature work for races like 2022 (team success × production; softer than raw ranks).
3. Milestone 6: GitHub Actions schedule + Streamlit Community Cloud deployment.
4. README rewrite for v2; SHAP explanations per player; drift monitoring.
5. Optional: re-enable the Past seasons page; add NBA.com tracking/defense data.
