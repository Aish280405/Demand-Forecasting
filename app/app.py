"""Celeris Planning Control Tower.  Run from the repo root:  streamlit run app/app.py"""
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Celeris · Planning Control Tower", page_icon="🛰️", layout="wide",
                   initial_sidebar_state="expanded")

import data as D  # noqa: E402
import ui  # noqa: E402

ui.inject_css()
B = D.load()


# ----------------------------------------------------------------------------- shared filters
def _keys():
    cols = [c for c, _ in D.FILTERS]
    return pd.concat([B["hist"][cols], B["fc"][cols]]).drop_duplicates()


KEYS = _keys()


def _reset():
    for c, _ in D.FILTERS:
        st.session_state[f"f_{c}"] = []


pages = {
    "Control tower": [
        st.Page("views/overview.py", title="Executive overview", icon="🛰️", default=True),
    ],
    "Training data · what happened": [
        st.Page("views/data_health.py", title="Data health", icon="🩺"),
        st.Page("views/explorer.py", title="Demand explorer", icon="🔎"),
        st.Page("views/anomalies.py", title="Anomaly monitor", icon="🚨"),
        st.Page("views/stockouts.py", title="Stockouts & lost sales", icon="📦"),
        st.Page("views/macro.py", title="Macro lead / lag", icon="🌡️"),
    ],
    "Prediction · what will happen": [
        st.Page("views/forecast.py", title="Forecast & accuracy", icon="📈"),
        st.Page("views/whatif.py", title="What-if scenarios", icon="🎛️"),
        st.Page("views/procurement.py", title="Procurement plan (P90)", icon="🏭"),
        st.Page("views/lifecycle.py", title="Lifecycle: EOL & launches", icon="🔁"),
        st.Page("views/exceptions.py", title="Planner exceptions", icon="⚠️"),
    ],
    "Resources": [
        st.Page("views/downloads.py", title="Data download", icon="⬇️"),
        st.Page("views/method.py", title="How it works", icon="🧠"),
    ],
}
nav = st.navigation(pages)

with st.sidebar:
    st.markdown("### 🎚️ Filters")
    st.caption("Shared by every page: training-data and prediction views.")
    sel = {}
    for c, lbl in D.FILTERS:
        k = KEYS
        for c2, v2 in sel.items():                 # cascade: options narrow with earlier choices
            if v2:
                k = k[k[c2].isin(v2)]
        opts = sorted(set(k[c].dropna()) | set(st.session_state.get(f"f_{c}", [])))
        sel[c] = st.multiselect(lbl, opts, key=f"f_{c}", placeholder="All")
    st.button("Reset filters", on_click=_reset, width="stretch", type="secondary")
    n = len(D.apply(KEYS[["SKU_ID", "Region"] + [c for c, _ in D.FILTERS if c not in ("SKU_ID", "Region")]],
                    D.current_filters())[["SKU_ID", "Region"]].drop_duplicates())
    st.caption(f"**{n:,}** SKU-region series in scope")
    st.divider()
    ui.glossary()
    st.caption("History 2019-01 → 2026-10 · Forecast 2026-11 → 2028-05. All numbers are read from the "
               "pipeline outputs in `data/processed`, `reports` and `models`.")

nav.run()
