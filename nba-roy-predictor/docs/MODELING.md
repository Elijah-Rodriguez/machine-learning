# Modeling, Tuning and Evaluation Guide

How the ROY model is trained, tuned and evaluated, what went wrong in the
original notebook, and which experiments are most likely to improve it.

## 1. Workflow

```
python -m roy.train --tune     # random search (season-grouped CV) -> models/best_params.json, final model
python -m roy.evaluate         # walk-forward backtest + in-season monitoring -> reports/
python -m roy.predict          # current season ladder -> data/predictions/
```

```
python -m roy.experiment                                   # compare feature sets
python -m roy.promote --feature-set <name> --dry-run       # champion vs challenger
python -m roy.promote --feature-set <name>                 # promote if it passes
mlflow ui --backend-store-uri sqlite:///mlflow.db          # browse runs + model registry
```

**Tracking.** Every tune / train / backtest / monitor / promotion run is logged to
MLflow (params, metrics, git commit, data hash, charts and model files as artifacts)
and appended to `reports/runs.csv`, the committed summary the app reads.

**Data validation.** `roy.validate` checks the rebuilt dataset (pandera schema for
types and ranges, plus duplicates, rookies per season, team/advanced joins, one
winner per season, and finished seasons never losing rows). The refresh saves
nothing unless validation passes.

**Champion/challenger.** `models/champion.json` names the production feature set
and params. `roy.promote` scores the champion and a challenger on the same holdout
seasons and in-season snapshots and promotes only if **ladder quality** (average of
holdout and in-season NDCG@5) improves by at least 0.01 **and** holdout top-1 does
not drop. A promotion retrains the model, registers it in the MLflow model
registry (`roy-xgb`, alias `champion`) and re-scores the current ladder.

## 2. How the data is split

| Seasons | Used for | Why |
|---|---|---|
| 1980-2020 | Tuning (5-fold CV, folds split **by season**) | A season is one ranking problem. Splitting rookies from the same season across folds leaks the season-relative features. |
| 2021-2025 | Holdout, never seen during tuning | The honest score. Report this number. |
| 2001-2025 | Walk-forward backtest | Each season is predicted by a model trained only on earlier seasons, the same way the live model is used. |

Seasons 2001-2020 of the backtest were also used for tuning, so their scores are
slightly optimistic. That's why the holdout window is reported separately.

## 3. Metrics

Ranking the right player first matters more than the exact vote share, so
the main metrics are ranking metrics computed per season and then averaged:

| Metric | Question it answers |
|---|---|
| `top1_hit` | Did the predicted #1 win? |
| `top3_hit` | Was the winner in the predicted top 3? |
| `winner_pred_rank` | Where did the model rank the winner? (lower is better) |
| `ndcg_at_5` | How good is the predicted top 5, weighted by real vote share? **Used to pick tuning parameters**, because it changes smoothly while top-1 jumps in steps of 1/n_seasons. |
| `spearman` | Does the predicted order of vote-getters match the real order? |
| `mae_share` | How far off are the predicted shares for vote-getters? |

With only 5 holdout seasons, one season moves top-1 by 0.20. Read the
holdout numbers alongside the 25-season backtest, not in isolation.

## 4. What was wrong with the original tuning

| Problem | Effect | Fix |
|---|---|---|
| `GridSearchCV(scoring='accuracy')` on a regressor | Every candidate scored `nan`; the "best" params were just the first grid point | Custom season-grouped CV scored with ranking metrics |
| `boosting_type='dart'` | LightGBM argument; XGBoost ignored it (DART was never on) | Only real `XGBRegressor` arguments in the search space |
| `XGBRegressor(**best_params)` | Dropped `objective='reg:squaredlogerror'` from the tuned model | Objective is part of the searched params and saved with them |
| Default KFold over rows | Same season in train and validation | `GroupKFold` by season |
| `MinMaxScaler` fit on all data | Test seasons leaked into scaling (and trees don't need scaling) | Removed |
| PPG/MPG cutoffs computed from all seasons | Leakage | Removed; the model sees every rookie |
| Season totals as features | Mid-season rookies looked like bench players | Per-game, percentage and within-season relative features only |
| Accented names joined by name | Dončić 2019 etc. trained with 0 vote share | Join on Basketball-Reference player IDs |

## 5. Tuning guidance for this dataset

The data is small (~3,500 rookie seasons, ~260 with votes) and the target is
mostly zeros. That favors **shallow, heavily regularized trees with many
small steps**:

| Parameter | Search range | Guidance |
|---|---|---|
| `learning_rate` + `n_estimators` | 0.01-0.3, 100-800 | Tune together; lower rate needs more trees. Next step: fix the rate (~0.03) and pick trees with early stopping on a validation season block. |
| `max_depth` | 2-6 | The interactions that matter (scoring × team record × games played) are shallow. Deep trees memorize individual seasons. |
| `min_child_weight` | 1-10 | Higher = a leaf needs more evidence. Important here because only a few rows per season have votes. |
| `subsample`, `colsample_bytree` | 0.6-1, 0.5-1 | Row/feature sampling; reduces variance on small data. |
| `reg_lambda` | 0.1-10 | L2 on leaf weights; shrinks extreme predictions. |
| `objective` | squared vs squared-log error | Keep searching it rather than assuming one. |

Process: run a wide random search (40 candidates), look at
`reports/figures/tuning_results.html` to see which ranges score well, then
narrow the ranges and search again. Check the gain against XGBoost defaults
and the PPG baseline, not just the absolute score.

## 6. Next experiments, most promising first

1. **Account for the 2003 ballot change.** Before 2003 each voter named one
   rookie, so a season's shares sum to 1.0; since 2003 voters rank three (5-3-1 points)
   and shares sum to 1.8. The target means different things in the two eras.
   Try training on `award_share / season total`, or only on 2003+, and compare
   in the run log.
2. **Learning to rank.** The real task is ordering players within a season.
   `XGBRanker(objective="rank:pairwise")` with `qid=season` optimizes that
   directly. Compare its NDCG@5 against the regressor.
3. **Games played.** In 2025 the model ranked Jared McCain #2 on per-game
   numbers from ~23 games; voters penalize short seasons. Try a
   `games_pct * pts_per_g` interaction, or a monotone constraint
   (`monotone_constraints`) so more games and more points can only help.
4. **Rescale predicted shares per season.** Predictions shrink toward zero
   (2025: Castle predicted 0.36, actual 0.96). Scaling each season's predictions
   to sum to the known total (1.8) improves `mae_share` without changing ranks.
5. **New signal.** Draft position (No. 1 picks get early hype) and
   team record improvement vs. the previous season are both scrapeable
   and not in the data yet.
6. **Seed variance.** Re-run tuning with 3 random seeds; if the best score
   moves more than the gap between candidates, the "best" params are noise.

## 7. Experiment: availability and defensive features (2026-11-30)

`python -m roy.experiment` trains each feature set with the **same tuned
parameters** (tuned on the baseline set) so differences come from the features.

| Feature set | Holdout top-1 | Holdout NDCG@5 | Backtest top-1 | Backtest NDCG@5 | 2024-25 weeks winner #1 |
|---|---|---|---|---|---|
| Baseline | 0.80 | 0.853 | 0.69 | 0.897 | 1 of 12 |
| + Availability (points per team game) | 0.80 | 0.866 | 0.62 | 0.922 | 6 of 12 |
| + Defense (DBPM, DWS/48, STL%, BLK%, DRB%) | 0.80 | 0.828 | 0.62 | 0.878 | 0 of 12 |
| + Availability + Defense | 0.80 | 0.859 | 0.69 | **0.925** | **6 of 12** |

Findings:
- **Availability fixes the in-season problem.** Baseline kept injured Jared McCain
  #1 until April 2025; with points per team game the eventual winner (Castle) is
  #1 from Feb 6 on. Ladder order across the backtest also improves (NDCG@5
  0.897 -> 0.922, Spearman 0.705 -> 0.745).
- **It costs some winner picks.** Durable volume scorers on mediocre teams get
  pushed up: 2022 Scottie Barnes drops from #2 to #5 (Franz Wagner #1), 2005
  Okafor and 2009 Rose drop from #1 to #2.
- **Defense alone adds noise** (every metric slightly worse), but **combined with
  availability** it wins back 2010 (Tyreke Evans) and 2019 (Dončić) and gives the
  best backtest ladder quality and vote-share error.
- 2026-27 ladder: Lendeborg stays #1 in every set; Cameron Boozer (9.2 RPG big)
  rises from 0.24 to 0.40 predicted share with availability + defense.

Caveats: parameters were tuned for the baseline set, so the new sets may improve
further with re-tuning; and the holdout is only 5 seasons.

**Promotion check result:** availability passed (ladder quality 0.665 -> 0.796,
holdout top-1 unchanged at 0.80) and became the champion; availability + defense
also passed but scored lower (0.752); defense alone was rejected (0.597). Trade-off
accepted: holdout top-3 drops from 1.00 to 0.80 (2022 Scottie Barnes ranked #5).
Next: re-tune parameters for the availability set (XGBoost defaults now beat the
old tuned params on backtest top-1, 0.73 vs 0.62).

## 8. Overfitting and uncertainty checks

`python -m roy.diagnostics` (also runs automatically after a retrain in the weekly
refresh and after a promotion). Results: `reports/diagnostics/`, charts in
`reports/figures/diagnostics_*`, and an MLflow run with PASS/WARN health checks.

| Check | What it catches | Rule | Result (availability champion) |
|---|---|---|---|
| Train vs validation gap | Memorizing training seasons | NDCG@5 gap <= 0.10 | PASS (0.063) |
| Fold spread | Results depending on which seasons were held out | std <= 0.05 | PASS (0.012) |
| Learning curve | Too many / too few trees | validation error bottoms out in the second half | PASS (best at 224 of 300) |
| Beats the PPG rule | Model not adding value over a simple rule | better in >= 90% of bootstrap resamples (NDCG@5) | PASS (100%) |
| Seed stability | Results depending on random chance in training | holdout NDCG@5 std <= 0.02 | PASS (0.016) |

Uncertainty (backtest 2001-2026, 95% bootstrap intervals over seasons):

| Metric | Champion | Range | vs PPG rule |
|---|---|---|---|
| Top-1 hit rate | 0.62 | 0.42-0.81 | same (0.00) |
| Top-3 hit rate | 0.92 | 0.81-1.00 | slightly worse (-0.04) |
| NDCG@5 | 0.92 | 0.88-0.96 | better (+0.07, in 100% of resamples) |
| Spearman | 0.75 | 0.63-0.84 | better (+0.08, in 98% of resamples) |

What this says: the model is not overfitting, and its advantage over "the top
rookie scorer wins" is in **ordering the whole ladder**, not in picking the
winner. Picking the winner is as good as the PPG rule, and the top-1 range
(42-81%) is wide because there are only 26 seasons.

The current-season ladder also gets a range: 30 models trained on resampled
seasons give each rookie a 10th-90th percentile share range and a chance of
finishing #1 (`reports/diagnostics/ladder_uncertainty_<season>.csv`).
