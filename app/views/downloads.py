import json

import streamlit as st

import data as D
import ui

B = D.load()
f = D.current_filters()
ui.hero("Data download", "Every pipeline output, filtered to the current scope where that makes sense.",
        [f"Scope: <b>{D.filter_label(f)}</b>"])

ui.intro("Take the data with you: the submission file, the forecast with its range, the cleaned history, the anomaly register "
         "and the backtest. Files follow the sidebar filters, so you can export just one family or region.")
fc = D.apply(B["fc"], f)
h = D.apply(B["hist"], f)
bt = D.apply(B["bt"], f)
sub = fc[["Date", "SKU_ID", "Region"]].assign(Units_Sold_Forecast=fc.P50.round().astype(int))

items = [
    ("Submission (Units_Sold_Forecast = rounded P50)", sub, "submission_filtered.csv",
     "Same format as sample_submission.csv. With no filters this is the full 58,219-row submission."),
    ("Forecast with P10 / P50 / P90 and revenue", fc.drop(columns=["ds"]), "forecast_p10_p50_p90.csv",
     "One row per Date-SKU-Region, with the rule that produced it (model / EOL / launch)."),
    ("Clean history with unconstrained demand", h.drop(columns=["ds"]), "history_clean_unconstrained.csv",
     "One row per Date-SKU-Region, 2019-01 → 2026-10, with anomaly flags."),
    ("Anomaly register", h[h.Anomaly_Type != ""][["Date", "SKU_ID", "Region", "Customer_Name", "Anomaly_Type",
                                                   "Anomaly_Reason", "Anomaly_Action", "Units_Sold", "Units_Clean",
                                                   "Units_Unconstrained"]], "anomaly_register.csv", "Type, reason and action per flagged point."),
    ("Backtest predictions", bt.drop(columns=["ds"]), "backtest_predictions.csv",
     "Rolling-origin backtest rows: actual, LightGBM, seasonal naive, moving average."),
    ("Stockouts (cleaned)", D.apply(B["stock"], f).drop(columns=["ds"]), "stockouts_clean.csv", "Listed supply-constrained months."),
]
@st.cache_data(show_spinner=False)
def to_csv(df):
    return df.to_csv(index=False).encode()


for title, df, name, desc in items:
    c1, c2, c3 = st.columns([3, 1, 1])
    c1.markdown(f"**{title}**  \n<span style='color:{ui.MUTED};font-size:.86rem'>{desc}</span>", unsafe_allow_html=True)
    c2.metric("Rows", f"{len(df):,}")
    c3.download_button("⬇ CSV", to_csv(df), name, "text/csv", key=name, width="stretch")
    st.divider()

c1, c2 = st.columns(2)
c1.download_button("⬇ Data-quality report (JSON)", json.dumps(B["dq"], indent=2).encode(), "data_quality_report.json",
                   "application/json", width="stretch")
c2.download_button("⬇ Model experiments (CSV)", B["exps"].to_csv(index=False).encode(), "model_experiments.csv",
                   "text/csv", width="stretch")
