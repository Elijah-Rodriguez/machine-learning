import pandas as pd
import streamlit as st

import data
from roy import plots
from roy.labels import METRICS, label

st.title("📈 Model Performance")

summary = data.report("backtest_summary")
season_scores = data.report("backtest_seasons")
if summary.empty:
    st.info("No evaluation results yet. Run `python -m roy.evaluate`.")
    st.stop()

holdout_seasons = season_scores[season_scores["model"] == "xgb_tuned"]["season"].nlargest(5).sort_values()
holdout_label = f"{holdout_seasons.min()}-{holdout_seasons.max()}"

# headline: tuned model vs the PPG baseline on the holdout seasons (never used in tuning)
holdout = summary[summary["window"] == "holdout"].set_index("model")
st.subheader(f"Holdout seasons {holdout_label}")
st.caption("These seasons were never used for tuning. Each one is predicted by a model trained only on earlier seasons.")
col1, col2, col3, col4 = st.columns(4)
for col, metric in zip([col1, col2, col3, col4], ["top1_hit", "top3_hit", "ndcg_at_5", "spearman"]):
    tuned, baseline = holdout.loc["xgb_tuned", metric], holdout.loc["ppg_leader", metric]
    col.metric(label(metric), f"{tuned:.2f}", f"{tuned - baseline:+.2f} vs PPG baseline", help=METRICS[metric][1])

tab_backtest, tab_health, tab_monitor, tab_model, tab_runs = st.tabs(
    ["Backtest", "Model health", "In-season monitoring", "Model", "Run history"])

with tab_backtest:
    window = st.radio("Window", ["holdout", "all_backtest"], horizontal=True,
                      format_func=lambda w: f"Holdout {holdout_label}" if w == "holdout" else "All backtest seasons")
    st.plotly_chart(plots.metric_summary(summary[summary["window"] == window], title=""), width="stretch")
    st.plotly_chart(plots.winner_rank_by_season(season_scores), width="stretch")
    st.plotly_chart(plots.predicted_vs_actual(data.report("backtest_predictions")), width="stretch")

with tab_health:
    checks = data.health_checks()
    if not checks:
        st.info("No diagnostics yet. Run `python -m roy.diagnostics`.")
    else:
        passed = sum(c["status"] == "PASS" for c in checks)
        st.markdown(f"**{passed} of {len(checks)} health checks passed.** These run after every retrain and promotion "
                    "to catch overfitting (memorizing past seasons) and results that depend on luck.")
        st.dataframe(
            pd.DataFrame(checks).assign(status=lambda d: d["status"].map({"PASS": "✅ PASS", "WARN": "⚠️ WARN"}),
                                        value=lambda d: d["value"].astype(str)),
            hide_index=True, width="stretch",
            column_config={"status": "Status", "check": "Check", "value": "Result", "rule": "Passes when"},
        )

        st.subheader("Does the model beat the simple rule?")
        st.caption("Paired comparison with \"the top rookie scorer wins\", season by season over the backtest. "
                   "\"Better in\" is the share of 2,000 resamples of the seasons where the model scores higher.")
        versus = data.diagnostics("vs_baseline")
        if not versus.empty:
            st.dataframe(
                versus.assign(metric=versus["metric"].map(label)),
                hide_index=True, width="stretch",
                column_config={
                    "metric": "Metric",
                    "mean_improvement": st.column_config.NumberColumn("Average gain", format="%+.3f"),
                    "ci_low": st.column_config.NumberColumn("Range low", format="%+.3f"),
                    "ci_high": st.column_config.NumberColumn("Range high", format="%+.3f"),
                    "share_better": st.column_config.NumberColumn("Better in", format="percent"),
                },
            )
            st.caption("The model's edge is ordering the ladder (NDCG@5, Spearman), not picking the winner: "
                       "its top-1 hit rate is the same as the PPG rule's.")

        ci = data.diagnostics("confidence_intervals")
        if not ci.empty:
            st.plotly_chart(plots.confidence_intervals(ci[ci["window"] == "backtest"]), width="stretch")

        st.subheader("Overfitting checks")
        left, right = st.columns(2)
        with left:
            gap = data.diagnostics("train_vs_validation")
            if not gap.empty:
                st.plotly_chart(plots.train_vs_validation(gap), width="stretch")
        with right:
            curve = data.diagnostics("learning_curve")
            if not curve.empty:
                st.plotly_chart(plots.learning_curve(curve, int(curve["trees"].max())), width="stretch")

with tab_monitor:
    st.markdown("Every refresh saves a dated ladder. Once the real voting is published, each snapshot is scored "
                "to show how early in the season the model had the right answer.")
    snapshot_scores = data.report("snapshot_scores")
    if snapshot_scores.empty:
        st.info("No scored snapshots yet: they appear after a season's voting is published.")
    else:
        st.plotly_chart(plots.snapshot_accuracy(snapshot_scores), width="stretch")
        st.dataframe(
            snapshot_scores[["season", "as_of", "predicted_winner", "actual_winner", "winner_pred_rank", "ndcg_at_5", "spearman"]],
            hide_index=True, width="stretch",
            column_config={
                "season": st.column_config.NumberColumn("Season", format="%d"),
                "as_of": "Snapshot date",
                "predicted_winner": "Model's #1",
                "actual_winner": "Actual winner",
                "winner_pred_rank": st.column_config.NumberColumn("Winner's rank", help=METRICS["winner_pred_rank"][1]),
                "ndcg_at_5": st.column_config.NumberColumn("NDCG@5", format="%.3f", help=METRICS["ndcg_at_5"][1]),
                "spearman": st.column_config.NumberColumn("Spearman", format="%.2f", help=METRICS["spearman"][1]),
            },
        )

with tab_model:
    champion = data.champion()
    if champion:
        st.markdown(f"**Production model (champion):** `{champion['feature_set']}` feature set, promoted "
                    f"{champion.get('promoted_at', '')[:10]}"
                    + (f" (replaced `{champion['previous']}`)" if champion.get("previous") else ""))
        with st.expander("Why it was promoted"):
            st.markdown("A new model replaces the champion only if ladder quality (average of holdout and "
                        "in-season NDCG@5) improves by at least 0.01 and it picks at least as many holdout winners.")
            for reason in champion.get("reasons", []):
                st.markdown(f"- {reason}")
    card = data.model_card()
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(plots.feature_importance(data.report("feature_importance")), width="stretch")
    with right:
        st.markdown(f"**Trained:** {card.get('trained_at', 'n/a')}  \n"
                    f"**Seasons:** {card.get('train_seasons', ['?', '?'])[0]}-{card.get('train_seasons', ['?', '?'])[1]} "
                    f"({card.get('n_rows', '?')} rookies)  \n**Target:** {card.get('target', '')}")
        st.markdown("**Tuned parameters**")
        st.json(card.get("params", {}))
    tuning = data.report("tuning_results")
    if not tuning.empty:
        st.plotly_chart(plots.tuning_results(tuning), width="stretch")

with tab_runs:
    runs = data.runs()
    if runs.empty:
        st.info("No runs logged yet.")
    else:
        metric_cols = [c for c in runs.columns if c.startswith("metric_")]
        metric = st.selectbox("Metric", metric_cols, index=metric_cols.index("metric_ndcg_at_5") if "metric_ndcg_at_5" in metric_cols else 0,
                              format_func=label)
        st.plotly_chart(plots.run_history(runs, metric), width="stretch")
        st.dataframe(runs.sort_values("run_id", ascending=False), hide_index=True, width="stretch")
