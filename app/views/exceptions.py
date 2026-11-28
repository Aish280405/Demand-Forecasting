import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import data as D
import ui

B = D.load()
f = D.current_filters()
h, fc, bt = D.apply(B["hist"], f), D.apply(B["fc"], f), D.apply(B["bt"], f)

ui.hero("Planner exceptions", "Series that need a human look before the plan is released, ranked by units at stake.",
        [f"Scope: <b>{D.filter_label(f)}</b>", "Rules computed from the forecast, backtest and events calendar"])


ui.intro("A planner cannot review 3,000 forecasts one by one. This page applies simple rules to every series and lists only "
         "the ones that need a human decision before the plan is released, with the most units at stake first.",
         "Open “What the rules mean” to see why an item is listed; filter by severity and download the work list.")


@st.cache_data(show_spinner="Scanning series ...")
def build(h, fc, bt):
    key = ["SKU_ID", "Region"]
    s = fc.groupby(key).agg(Family=("Product_Family", "first"), Customer=("Customer_Name", "first"),
                            P10=("P10", "sum"), P50=("P50", "sum"), P90=("P90", "sum"), Source=("Source", "first"),
                            Intermittency=("Intermittency", "first"), EOL=("EOL_Date", "first")).reset_index()
    nxt = D.window(fc, D.FC_START, D.shift_month(D.FC_START, 11)).groupby(key).P50.sum()
    last = D.window(h, D.shift_month(D.HIST_END, -11), D.HIST_END).groupby(key)
    lst, nobs = last.Units_Unconstrained.sum(), last.Units_Unconstrained.count()
    s["Next 12m"] = [nxt.get(k, 0) for k in zip(s.SKU_ID, s.Region)]
    s["Last 12m"] = [lst.get(k, np.nan) for k in zip(s.SKU_ID, s.Region)]
    s["Months of history"] = [int(nobs.get(k, 0)) for k in zip(s.SKU_ID, s.Region)]
    # compare monthly rates, so a product launched 3 months ago is not read as a +300% jump
    rate_last = s["Last 12m"] / s["Months of history"].where(s["Months of history"] > 0)
    s["Change"] = (s["Next 12m"] / 12) / rate_last.where(rate_last > 0) - 1
    s["Range ratio"] = (s.P90 - s.P10) / s.P50.where(s.P50 > 0)
    e = bt.groupby(key).apply(lambda d: pd.Series({"bt_wape": D.wape(d.actual, d.lgbm), "bt_vol": d.actual.sum()}),
                              include_groups=False)
    s = s.join(e, on=key)
    rec = h[h.Date >= D.shift_month(D.HIST_END, -5)]
    an = rec[rec.Anomaly_Type != ""].groupby(key).Anomaly_Type.agg(lambda x: ", ".join(sorted(set(x))))
    s["Recent anomalies"] = [an.get(k, "") for k in zip(s.SKU_ID, s.Region)]

    rules = []
    for _, r in s.iterrows():
        out = []
        full = r["Months of history"] >= 6
        if full and pd.notna(r.Change) and r.Change > 0.5 and r["Next 12m"] > 200:
            out.append(("Forecast jump", "High", f"monthly rate {r.Change:+.0%} vs the last 12 months", "Confirm with the account team"))
        if full and pd.notna(r.Change) and r.Change < -0.4 and r["Last 12m"] > 200 and r.Source == "model":
            out.append(("Forecast drop", "High", f"monthly rate {r.Change:+.0%} vs the last 12 months", "Check for lost account / cycle change"))
        if 0 < r["Months of history"] < 6 and r.Source == "model":
            out.append(("Short history", "Medium", f"only {r['Months of history']} months of sales", "Review the ramp-up assumption"))
        if pd.notna(r["Range ratio"]) and r["Range ratio"] > 1.5 and r.P50 > 200:
            out.append(("Wide uncertainty", "Medium", f"P90−P10 = {r['Range ratio']:.1f}× P50", "Hold extra buffer or firm up orders"))
        if pd.notna(r.bt_wape) and r.bt_wape > 0.6 and r.bt_vol > 500:
            out.append(("Poor backtest accuracy", "Medium", f"series WAPE {r.bt_wape:.2f}", "Review manually; consider overrides"))
        if isinstance(r.EOL, str) and D.FC_START <= r.EOL <= D.FC_END:
            out.append(("EOL in window", "Medium", f"EOL {r.EOL}", "Plan last-time buy and run-down"))
        if str(r.Source).startswith("launch"):
            out.append(("New launch (no history)", "Medium", r.Source, "Validate the predecessor-based volume"))
        if r.Intermittency in ("lumpy", "erratic") and r.P50 > 100:
            out.append(("Lumpy demand", "Low", r.Intermittency, "Use order-driven planning, not the monthly P50"))
        if r["Recent anomalies"]:
            out.append(("Recent anomaly", "Low", r["Recent anomalies"], "Check the anomaly monitor"))
        for rule, sev, why, act in out:
            rules.append({"Severity": sev, "Exception": rule, "SKU_ID": r.SKU_ID, "Region": r.Region, "Family": r.Family,
                          "Customer": r.Customer, "Detail": why, "Suggested action": act, "Units at stake (19m P50)": r.P50,
                          "Last 12m": r["Last 12m"], "Next 12m": r["Next 12m"]})
    return pd.DataFrame(rules)


ex = build(h, fc, bt)
if ex.empty:
    st.success("No exceptions in the current scope.")
    st.stop()
sev_order = {"High": 0, "Medium": 1, "Low": 2}
ex = ex.sort_values(["Severity", "Units at stake (19m P50)"], key=lambda c: c.map(sev_order) if c.name == "Severity" else -c)
cnt = ex.Severity.value_counts()
ui.kpis([
    ("Exceptions", f"{len(ex):,}", f"{ex[['SKU_ID', 'Region']].drop_duplicates().shape[0]:,} series", None),
    ("High", f"{cnt.get('High', 0):,}", "forecast jumps and drops", "down" if cnt.get("High", 0) else None),
    ("Medium", f"{cnt.get('Medium', 0):,}", "uncertainty, accuracy, lifecycle", None),
    ("Low", f"{cnt.get('Low', 0):,}", "lumpy demand, recent anomalies", None),
    ("Units behind High items", ui.fmt(ex[ex.Severity == "High"]["Units at stake (19m P50)"].sum()), "19-month P50", None),
])

hi = ex[ex.Severity == "High"].head(3)
ui.takeaways([
    f"**{len(ex):,} items** across {ex[['SKU_ID', 'Region']].drop_duplicates().shape[0]:,} series need a look; "
    f"**{cnt.get('High', 0)} are high priority**.",
    *[f"**{r.SKU_ID} · {r.Region}** ({r.Family}): {r.Exception.lower()}, {r.Detail}. → {r['Suggested action']}."
      for _, r in hi.iterrows()],
    f"Most common rule: **{ex.Exception.value_counts().index[0]}** ({ex.Exception.value_counts().iloc[0]} items).",
], title="Start here")
with st.expander("📋 What the rules mean"):
    st.markdown("""
| Rule | Triggered when | Why it matters |
|---|---|---|
| **Forecast jump / drop** | the forecast monthly rate differs from the last 12 months' rate by more than +50% / −40% | a big change should be confirmed with the account team |
| **Short history** | fewer than 6 months of sales (recently launched) | the forecast rests on very little data |
| **Wide uncertainty** | the P10–P90 range is more than 1.5× the central forecast | hold extra buffer or firm up orders |
| **Poor backtest accuracy** | the series missed by more than 60% in testing | the model struggles here; consider a manual override |
| **EOL in window** | the product ends before May 2028 | plan the last-time buy and run-down |
| **New launch** | no history, forecast copied from the predecessor | validate the starting volume |
| **Lumpy demand** | orders are irregular in timing and size | plan on totals, not on the monthly number |
| **Recent anomaly** | something unusual in the last 6 months | check the Anomaly monitor |
""")
c1, c2 = st.columns([2, 3])
fig = px.bar(ex.groupby(["Exception", "Severity"]).size().reset_index(name="n").sort_values("n"), x="n", y="Exception",
             color="Severity", orientation="h", color_discrete_map={"High": ui.RED, "Medium": ui.AMBER, "Low": ui.BLUE})
fig.update_layout(height=360, title="Exceptions by rule", yaxis_title=None, xaxis_title="Series")
c1.plotly_chart(fig, width="stretch")
sc = ex.groupby(["Family", "Severity"])["Units at stake (19m P50)"].sum().reset_index()
fig = px.bar(sc, x="Units at stake (19m P50)", y="Family", color="Severity", orientation="h",
             color_discrete_map={"High": ui.RED, "Medium": ui.AMBER, "Low": ui.BLUE})
fig.update_layout(height=360, title="Units at stake by family", yaxis_title=None)
c2.plotly_chart(fig, width="stretch")

ui.section("Work list")
c1, c2 = st.columns([1, 2])
sv = c1.multiselect("Severity", ["High", "Medium", "Low"], default=["High", "Medium"], key="ex_sev")
rl = c2.multiselect("Rule", sorted(ex.Exception.unique()), key="ex_rule", placeholder="All rules")
v = ex[ex.Severity.isin(sv) & (ex.Exception.isin(rl) if rl else True)]
st.dataframe(v, hide_index=True, width="stretch", height=460,
             column_config={c: st.column_config.NumberColumn(format="%,.0f") for c in ["Units at stake (19m P50)", "Last 12m", "Next 12m"]})
st.download_button("⬇ Download work list", v.to_csv(index=False).encode(), "planner_exceptions.csv", "text/csv")
