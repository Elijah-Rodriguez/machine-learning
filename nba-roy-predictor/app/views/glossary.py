import pandas as pd
import streamlit as st

from roy.features import FEATURES
from roy.labels import GLOSSARY, METRICS

st.title("📖 Glossary")

st.subheader("Stats and model features")
st.caption("Columns marked as model features are the inputs the model uses to predict vote share.")
stats = pd.DataFrame(
    [{"Label": short, "Meaning": meaning, "Model feature": "✓" if column in FEATURES else "", "Column": column}
     for column, (short, meaning) in GLOSSARY.items()]
)
st.dataframe(stats, hide_index=True, width="stretch", height=35 * (len(stats) + 1) + 3,  # show every row
             column_config={"Column": st.column_config.TextColumn("Column name in data", width="small")})

st.subheader("Evaluation metrics")
st.caption("Computed one season at a time (each season is one ladder), then averaged across seasons.")
metrics = pd.DataFrame([{"Metric": short, "Meaning": meaning, "Column": column}
                        for column, (short, meaning) in METRICS.items()])
st.dataframe(metrics, hide_index=True, width="stretch",
             column_config={"Column": st.column_config.TextColumn("Column name in data", width="small")})

st.subheader("Terms")
st.markdown("""
- **Vote share**: points a player received in ROY voting divided by the maximum possible
  (every voter ranking them first). Since 2003 voters rank three rookies (5-3-1 points),
  so shares across all rookies add up to about 1.8; before 2003 each voter picked one rookie and shares add up to 1.0.
- **Snapshot**: the ladder as predicted on a given date. Snapshots are saved weekly and scored once the real voting is published.
- **Holdout seasons**: the most recent finished seasons, kept out of model tuning so they give an unbiased score.
- **Walk-forward backtest**: each past season is predicted by a model trained only on the seasons before it.
- **Baseline**: a simple rule to beat. Here, "the rookie with the highest PPG wins".
- **Chance #1 / Top 3**: the share of 30 models, each trained on a different resample of past seasons,
  that rank the player first (or in the top 3). A way to show how settled the race is.
- **Likely share**: the 10th to 90th percentile of those 30 models' predicted shares.
- **Overfitting**: when a model memorizes the seasons it learned from instead of general patterns, so it
  scores much better on those seasons than on new ones. Checked by comparing training and validation scores.
- **Confidence interval (95% range)**: the range a metric would likely fall in with a different set of
  seasons, found by resampling seasons 2,000 times. Wide ranges mean few seasons to judge by.
- **Champion**: the model currently in production. A challenger replaces it only if it passes the
  promotion rule (better ladder quality without picking fewer winners).
""")
