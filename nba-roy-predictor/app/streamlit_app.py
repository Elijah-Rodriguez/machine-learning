"""NBA Rookie of the Year predictor dashboard.

    streamlit run app/streamlit_app.py
"""

import contextlib
import io
import os

import streamlit as st

import data
from roy import refresh

st.set_page_config(page_title="ROY Predictor", page_icon="🏀", layout="wide")

pages = st.navigation([
    st.Page("views/current_ladder.py", title="Current ladder", icon="🏆", default=True),
    st.Page("views/past_seasons.py", title="Past seasons", icon="📅"),
    st.Page("views/model_performance.py", title="Model performance", icon="📈"),
])

# sidebar: data freshness and the manual refresh trigger
with st.sidebar:
    history = data.history()
    if not history.empty:
        st.caption(f"Latest snapshot: **{history['as_of'].max()}**")

    # turned off on hosted deployments, where the scheduled job refreshes the data
    if os.environ.get("ROY_DISABLE_REFRESH") != "1":
        if st.button("Refresh data", help="Download the latest stats from Basketball-Reference and update the ladder"):
            log = io.StringIO()
            with st.status("Refreshing data...", expanded=True) as status:
                with contextlib.redirect_stdout(log):
                    exit_code = refresh.main()
                st.code(log.getvalue(), language=None)
                if exit_code == 0:
                    status.update(label="Refresh complete", state="complete")
                else:
                    status.update(label="Refresh stopped (data unchanged)", state="error")
            data.clear()

    st.caption("Data: [Basketball-Reference](https://www.basketball-reference.com)")

pages.run()
