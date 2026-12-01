import pandas as pd
import streamlit as st

import data
from roy import plots

st.title("🏆 Rookie of the Year Ladder")

history = data.history()
if history.empty:
    st.info("No predictions yet. Use **Refresh data** in the sidebar to build the first ladder.")
    st.stop()

# only seasons still waiting on voting are "current"; finished ones live on the Past seasons page
voted = set(data.processed().query("voting_complete")["season"])
open_seasons = sorted(set(history["season"]) - voted, reverse=True)
if not open_seasons:
    st.info("Every season with predictions has finished voting. See **Past seasons**.")
    st.stop()

season = st.selectbox("Season", open_seasons, format_func=lambda s: f"{s - 1}-{str(s)[-2:]}")
season_history = history[history["season"] == season]
snapshots = sorted(season_history["as_of"].unique())
latest = season_history[season_history["as_of"] == snapshots[-1]].sort_values("predicted_rank")

# movement since the previous snapshot (positive = moved up)
if len(snapshots) > 1:
    previous = season_history[season_history["as_of"] == snapshots[-2]].set_index("player_id")["predicted_rank"]
    latest["change"] = latest["player_id"].map(previous) - latest["predicted_rank"]
else:
    latest["change"] = pd.NA

# uncertainty from 30 models trained on resampled seasons (if it matches this snapshot)
uncertainty = data.uncertainty(season)
has_uncertainty = not uncertainty.empty and uncertainty["as_of"].iloc[0] == snapshots[-1]
if has_uncertainty:
    latest = latest.merge(uncertainty[["player_id", "share_p10", "share_p90", "chance_first", "chance_top3"]],
                          on="player_id", how="left")
    # whole percentages: 30 models can only give multiples of ~3%
    latest[["chance_first", "chance_top3"]] = (latest[["chance_first", "chance_top3"]] * 100).round()
    latest["likely_range"] = latest["share_p10"].map("{:.2f}".format) + " – " + latest["share_p90"].map("{:.2f}".format)

# headline numbers
leader = latest.iloc[0]
col1, col2, col3 = st.columns(3)
col1.metric("Projected winner", leader["player"], f"{leader['team_id']} · {leader['pts_per_g']:.1f} PPG",
            delta_color="off", delta_arrow="off")
if has_uncertainty:
    col2.metric("Chance of winning", f"{leader['chance_first']:.0f}%",
                f"predicted share {leader['prediction']:.2f} ({leader['likely_range']})", delta_color="off",
                delta_arrow="off", help="Share of 30 models, each trained on a different resample of past seasons, "
                                         "that rank this player #1")
else:
    col2.metric("Predicted vote share", f"{leader['prediction']:.2f}",
                f"{leader['prediction'] - latest.iloc[1]['prediction']:+.2f} vs #2", delta_color="off", delta_arrow="off")
col3.metric("As of", snapshots[-1], f"{len(snapshots)} weekly snapshot{'s' if len(snapshots) > 1 else ''}",
            delta_color="off", delta_arrow="off")

# ladder table
top_n = st.slider("Players shown", 5, 30, 15)
columns = ["predicted_rank", "change", "player", "team_id", "g", "pts_per_g", "trb_per_g", "ast_per_g",
           "team_win_pct", "prediction", "likely_range", "chance_first", "chance_top3"]
if len(snapshots) == 1:
    columns.remove("change")  # nothing to compare against yet
if not has_uncertainty:
    columns = [c for c in columns if c not in ("likely_range", "chance_first", "chance_top3")]
st.dataframe(
    latest.head(top_n)[columns],
    hide_index=True,
    width="stretch",
    column_config={
        "predicted_rank": st.column_config.NumberColumn("Rank", format="%d"),
        "change": st.column_config.NumberColumn("Move", help="Places moved since the previous snapshot", format="%+d"),
        "player": "Player",
        "team_id": "Team",
        "g": st.column_config.NumberColumn("G", format="%d"),
        "pts_per_g": st.column_config.NumberColumn("PPG", format="%.1f"),
        "trb_per_g": st.column_config.NumberColumn("RPG", format="%.1f"),
        "ast_per_g": st.column_config.NumberColumn("APG", format="%.1f"),
        "team_win_pct": st.column_config.NumberColumn("Team W%", format="%.3f"),
        "prediction": st.column_config.ProgressColumn("Predicted share", min_value=0, max_value=1, format="%.3f"),
        "likely_range": st.column_config.TextColumn("Likely share", help="10th to 90th percentile across 30 models"),
        "chance_first": st.column_config.NumberColumn("Chance #1", format="%d%%",
                                                      help="Share of 30 models that rank this player #1"),
        "chance_top3": st.column_config.NumberColumn("Top 3", format="%d%%",
                                                     help="Share of 30 models that rank this player in the top 3"),
    },
)
st.caption("Predicted share estimates each rookie's share of the ROY vote from per-game stats, efficiency, "
           "availability and team record (since 2003, shares across all rookies add up to about 1.8). "
           "See the **Glossary** page for what each column means.")

# how sure is the model?
if has_uncertainty:
    st.subheader("How sure is the model?")
    st.caption("Each bar is the range of predicted shares from 30 models trained on different resamples of past "
               "seasons. Narrow bars that don't overlap mean a clear order; overlapping bars mean a close race.")
    st.plotly_chart(plots.ladder_uncertainty(uncertainty, season), width="stretch")

# week-by-week movement of today's top 5
st.subheader("Ladder movement")
if len(snapshots) > 1:
    st.plotly_chart(plots.ladder_trend(season_history, latest.head(5)["player"].tolist()), width="stretch")
else:
    st.info("Ladder movement appears here after the next weekly snapshot.")
