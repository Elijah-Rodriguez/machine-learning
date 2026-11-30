import pandas as pd
import streamlit as st

import data
from roy import plots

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
for col, metric, label in [(col1, "top1_hit", "Top-1 hit rate"), (col2, "top3_hit", "Top-3 hit rate"),
                           (col3, "ndcg_at_5", "NDCG@5"), (col4, "spearman", "Spearman")]:
    tuned, baseline = holdout.loc["xgb_tuned", metric], holdout.loc["ppg_leader", metric]
    col.metric(label, f"{tuned:.2f}", f"{tuned - baseline:+.2f} vs PPG baseline")

tab_backtest, tab_monitor, tab_model, tab_runs = st.tabs(["Backtest", "In-season monitoring", "Model", "Run history"])

with tab_backtest:
    window = st.radio("Window", ["holdout", "all_backtest"], horizontal=True,
                      format_func=lambda w: f"Holdout {holdout_label}" if w == "holdout" else "All backtest seasons")
    st.plotly_chart(plots.metric_summary(summary[summary["window"] == window], title=""), width="stretch")
    st.plotly_chart(plots.winner_rank_by_season(season_scores), width="stretch")
    st.plotly_chart(plots.predicted_vs_actual(data.report("backtest_predictions")), width="stretch")

with tab_monitor:
    st.markdown("Every refresh saves a dated ladder. Once the real voting is published, each snapshot is scored "
                "to show how early in the season the model had the right answer.")
    snapshot_scores = data.report("snapshot_scores")
    if snapshot_scores.empty:
        st.info("No scored snapshots yet: they appear after a season's voting is published.")
    else:
        st.dataframe(snapshot_scores[["season", "as_of", "predicted_winner", "actual_winner", "winner_pred_rank",
                                      "ndcg_at_5", "spearman"]], hide_index=True, width="stretch")
        if snapshot_scores["as_of"].nunique() > 1:
            st.plotly_chart(plots.snapshot_accuracy(snapshot_scores), width="stretch")

with tab_model:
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
                              format_func=lambda c: c.removeprefix("metric_"))
        st.plotly_chart(plots.run_history(runs, metric), width="stretch")
        st.dataframe(runs.sort_values("run_id", ascending=False), hide_index=True, width="stretch")
