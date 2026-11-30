"""Plotly charts for model evaluation. Each function returns a figure so the
same charts can be saved to reports/figures/ or shown in the Streamlit app."""

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

TEMPLATE = "simple_white"
MODEL_LABELS = {"xgb_tuned": "XGBoost (tuned)", "xgb_default": "XGBoost (defaults)", "ppg_leader": "Highest PPG baseline"}
MODEL_COLORS = {"XGBoost (tuned)": "#2a6fdb", "XGBoost (defaults)": "#9db8e8", "Highest PPG baseline": "#e8833a"}


def _label_models(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(model=df["model"].map(MODEL_LABELS).fillna(df["model"]))


def metric_summary(summary: pd.DataFrame, title: str = "Backtest metrics by model") -> go.Figure:
    """Grouped bars of the main metrics (higher is better for all of them)."""
    metrics = {"top1_hit": "Top-1 hit rate", "top3_hit": "Top-3 hit rate", "ndcg_at_5": "NDCG@5", "spearman": "Spearman"}
    long = _label_models(summary).melt(id_vars="model", value_vars=list(metrics), var_name="metric", value_name="score")
    long["metric"] = long["metric"].map(metrics)
    fig = px.bar(long, x="metric", y="score", color="model", barmode="group", text_auto=".2f",
                 color_discrete_map=MODEL_COLORS, template=TEMPLATE, title=title)
    fig.update_layout(yaxis_range=[0, 1.05], xaxis_title=None, yaxis_title=None, legend_title=None)
    return fig


def winner_rank_by_season(season_scores: pd.DataFrame) -> go.Figure:
    """Where each model ranked the real winner, season by season (1 = picked the winner)."""
    fig = px.line(_label_models(season_scores), x="season", y="winner_pred_rank", color="model", markers=True,
                  hover_data=["predicted_winner", "actual_winner"], color_discrete_map=MODEL_COLORS,
                  template=TEMPLATE, title="Predicted rank of the actual ROY winner")
    fig.update_yaxes(autorange="reversed", title="Winner's predicted rank", dtick=1)
    fig.update_layout(legend_title=None, xaxis_title=None)
    return fig


def predicted_vs_actual(predictions: pd.DataFrame) -> go.Figure:
    """Predicted vs real vote share for every rookie who got votes. Points on the line are perfect."""
    voted = predictions[predictions["award_share"] > 0]
    fig = px.scatter(voted, x="award_share", y="prediction", color="won_roy", hover_data=["player", "season"],
                     color_discrete_map={True: "#2a6fdb", False: "#9aa0a6"}, template=TEMPLATE,
                     labels={"award_share": "Actual vote share", "prediction": "Predicted vote share", "won_roy": "Won ROY"},
                     title="Predicted vs actual vote share (backtest)")
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
    return fig


def feature_importance(importance: pd.DataFrame, top_n: int = 15) -> go.Figure:
    top = importance.head(top_n).sort_values("gain")
    fig = px.bar(top, x="gain", y="feature", orientation="h", template=TEMPLATE,
                 title="XGBoost feature importance (gain)")
    fig.update_traces(width=0.6)
    fig.update_layout(yaxis_title=None, height=500)
    return fig


def ladder_comparison(ladder: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Predicted top N next to their real vote share for one season."""
    top = ladder.sort_values("predicted_rank").head(top_n)
    labels = top["predicted_rank"].astype(str) + ". " + top["player"]
    fig = go.Figure()
    fig.add_bar(y=labels, x=top["prediction"], name="Predicted share", orientation="h", marker_color="#2a6fdb")
    if top["award_share"].notna().any():
        fig.add_bar(y=labels, x=top["award_share"], name="Actual share", orientation="h", marker_color="#e8833a")
    fig.update_layout(template=TEMPLATE, barmode="group", yaxis_autorange="reversed",
                      title=f"{int(top['season'].iloc[0])} ROY ladder: predicted vs actual", height=450)
    return fig


def ladder_trend(history: pd.DataFrame, players: list[str]) -> go.Figure:
    """Predicted rank of the given players across weekly snapshots of one season."""
    trend = history[history["player"].isin(players)]
    fig = px.line(trend, x="as_of", y="predicted_rank", color="player", markers=True,
                  hover_data=["pts_per_g", "prediction"], template=TEMPLATE, title="Ladder movement by week")
    fig.update_yaxes(autorange="reversed", title="Predicted rank", dtick=1)
    fig.update_layout(xaxis_title="Snapshot date", legend_title=None)
    return fig


def tuning_results(results: pd.DataFrame) -> go.Figure:
    """Each tuning candidate's CV score against its learning rate and tree depth."""
    params = results["params"].map(lambda p: json.loads(p) if isinstance(p, str) else p).apply(pd.Series)
    df = pd.concat([results.drop(columns="params"), params], axis=1)
    fig = px.scatter(df, x="learning_rate", y="ndcg_at_5", color="max_depth", size="n_estimators",
                     symbol="objective", log_x=True, hover_data=["top1_hit", "min_child_weight", "subsample"],
                     template=TEMPLATE, title="Random search: CV NDCG@5 by candidate")
    fig.update_layout(legend=dict(orientation="h", y=-0.2, title=None), coloraxis_colorbar=dict(title="max_depth"))
    return fig


def run_history(runs: pd.DataFrame, metric: str = "metric_ndcg_at_5") -> go.Figure:
    """How a metric changed across logged runs (one line per stage/model)."""
    runs = runs.dropna(subset=[metric]).assign(series=runs["stage"] + ": " + runs["model"])
    fig = px.line(runs, x="run_id", y=metric, color="series", markers=True, hover_data=["git_commit", "data_hash", "notes"],
                  template=TEMPLATE, title=f"Run history: {metric.removeprefix('metric_')}")
    fig.update_layout(xaxis_title="Run", legend_title=None)
    return fig


def snapshot_accuracy(snapshot_scores: pd.DataFrame) -> go.Figure:
    """In-season monitoring: how good each weekly prediction was once the real voting came out."""
    long = snapshot_scores.melt(id_vars=["season", "as_of"], value_vars=["ndcg_at_5", "spearman"],
                                var_name="metric", value_name="score")
    fig = px.line(long, x="as_of", y="score", color="metric", facet_col="season", markers=True,
                  template=TEMPLATE, title="Accuracy of in-season predictions by snapshot date")
    fig.update_layout(yaxis_range=[0, 1.05], xaxis_title="Prediction date")
    return fig
