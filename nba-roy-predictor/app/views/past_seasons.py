import streamlit as st

import data
from roy import plots
from roy.metrics import add_ranks, season_metrics

st.title("📅 Past Seasons: Predicted vs Actual")
st.caption("Each season is predicted by a model trained only on the seasons before it (walk-forward backtest).")

predictions = data.report("backtest_predictions")
if predictions.empty:
    st.info("No backtest results yet. Run `python -m roy.evaluate`.")
    st.stop()

seasons = sorted(predictions["season"].unique(), reverse=True)
season = st.selectbox("Season", seasons, format_func=lambda s: f"{s - 1}-{str(s)[-2:]}")
ladder = predictions[predictions["season"] == season].sort_values("predicted_rank")
scores = season_metrics(ladder, "prediction")

# headline numbers
col1, col2, col3, col4 = st.columns(4)
col1.metric("Predicted winner", scores["predicted_winner"])
col2.metric("Actual winner", scores["actual_winner"])
col3.metric("Winner's predicted rank", f"#{scores['winner_pred_rank']}", "✓ correct" if scores["top1_hit"] else "missed",
            delta_color="normal" if scores["top1_hit"] else "inverse", delta_arrow="off")
col4.metric("NDCG@5", f"{scores['ndcg_at_5']:.3f}", help="Quality of the predicted top 5 (1.0 = perfect)")

left, right = st.columns([3, 2])
with left:
    st.plotly_chart(plots.ladder_comparison(ladder), width="stretch")
with right:
    # side-by-side ranks: everyone in the predicted top 10 or who actually got votes
    compare = ladder[(ladder["predicted_rank"] <= 10) | (ladder["actual_rank"].notna())]
    st.dataframe(
        compare[["predicted_rank", "actual_rank", "player", "team_id", "pts_per_g", "prediction", "award_share"]],
        hide_index=True,
        width="stretch",
        column_config={
            "predicted_rank": st.column_config.NumberColumn("Pred. rank", format="%d"),
            "actual_rank": st.column_config.NumberColumn("Actual rank", format="%d"),
            "player": "Player",
            "team_id": "Team",
            "pts_per_g": st.column_config.NumberColumn("PPG", format="%.1f"),
            "prediction": st.column_config.NumberColumn("Pred. share", format="%.3f"),
            "award_share": st.column_config.NumberColumn("Actual share", format="%.3f"),
        },
    )

# in-season snapshots for this season, if any were saved before the voting
history = data.history()
snapshots = history[history["season"] == season] if not history.empty else history
if not snapshots.empty:
    st.subheader("In-season predictions")
    results = data.processed()[["player_id", "season", "award_share", "won_roy"]]
    scored = snapshots.merge(results, on=["player_id", "season"])
    for as_of, snapshot in scored.groupby("as_of"):
        snap_scores = season_metrics(snapshot, "prediction")
        top5 = add_ranks(snapshot, "prediction").head(5)
        st.markdown(f"**As of {as_of}:** predicted {snap_scores['predicted_winner']}, actual "
                    f"{snap_scores['actual_winner']} · NDCG@5 {snap_scores['ndcg_at_5']:.3f}")
        st.dataframe(top5[["predicted_rank", "actual_rank", "player", "team_id", "g", "pts_per_g", "prediction", "award_share"]],
                     hide_index=True, width="stretch")
