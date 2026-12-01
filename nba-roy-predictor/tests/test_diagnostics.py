import pandas as pd
import pytest

from roy.diagnostics import bootstrap_ci, compare_to_baseline, health_checks


def test_bootstrap_ci_contains_the_mean_and_is_zero_width_for_constant_scores():
    scores = pd.DataFrame({"ndcg_at_5": [0.8, 0.9, 1.0, 0.7, 0.85], "top1_hit": [1.0] * 5})
    ci = bootstrap_ci(scores, ["ndcg_at_5", "top1_hit"]).set_index("metric")
    assert ci.loc["ndcg_at_5", "ci_low"] <= ci.loc["ndcg_at_5", "mean"] <= ci.loc["ndcg_at_5", "ci_high"]
    assert ci.loc["top1_hit", "ci_low"] == ci.loc["top1_hit", "ci_high"] == 1.0


def test_compare_to_baseline_is_paired_by_season():
    model = pd.DataFrame({"season": [2001, 2002, 2003], "ndcg_at_5": [0.9, 0.8, 0.95]})
    baseline = pd.DataFrame({"season": [2001, 2002, 2003], "ndcg_at_5": [0.8, 0.7, 0.85]})
    result = compare_to_baseline(model, baseline, "ndcg_at_5")
    assert result["mean_improvement"] == pytest.approx(0.1)
    assert result["share_better"] == 1.0


def test_health_checks_flag_overfitting():
    gap = pd.DataFrame({"fold": [1, 1, 2, 2], "split": ["train", "validation"] * 2,
                        "ndcg_at_5": [1.0, 0.7, 1.0, 0.72]})  # big train/validation gap
    curve = pd.DataFrame({"trees": range(1, 301), "train_mae": 0.01, "validation_mae": [0.02] * 300})
    curve.loc[49, "validation_mae"] = 0.001  # best after 50 of 300 trees
    versus = pd.DataFrame([{"metric": "ndcg_at_5", "share_better": 0.95}])
    seeds = pd.DataFrame({"ndcg_at_5": [0.85, 0.86, 0.85]})
    status = {c["check"]: c["status"] for c in health_checks(gap, curve, 300, versus, seeds)}
    assert status["Train vs validation gap (NDCG@5)"] == "WARN"
    assert status["Trees vs best validation point"] == "WARN"
    assert status["Beats highest-PPG rule (backtest NDCG@5)"] == "PASS"
