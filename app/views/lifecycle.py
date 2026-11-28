import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data as D
import ui

B = D.load()
f = D.current_filters()
sku = B["sku"]
h, fc = D.apply(B["hist"], f), D.apply(B["fc"], f)

ui.hero("Lifecycle: EOL & launches", "Products leaving and entering the range. No sales are forecast after EOL; "
        "planned launches with no history inherit their predecessor's forecast (Replaces_SKU) with a 4-month ramp.",
        [f"Scope: <b>{D.filter_label(f)}</b>", "Source: <b>sku_master.csv</b> + src/make_submission.py"])

ui.intro("Products do not live forever. When a product reaches its **end of life (EOL)**, its forecast drops to zero. "
         "When a **new product launches** without any sales history, it takes over the demand of the product it replaces, "
         "starting at 40% and reaching 100% after 4 months. Getting these hand-overs right avoids being stuck with stock of "
         "an old part, or short of the new one.")
ev = sku[(sku.EOL_Date.notna() & (sku.EOL_Date >= "2024-01")) | (sku.Launch_Date >= "2024-01") | sku.Replaces_SKU.notna()]
scope = set(h.SKU_ID) | set(fc.SKU_ID) | set(f["SKU_ID"])
ev = ev[ev.SKU_ID.isin(scope) | ev.Replaces_SKU.isin(scope)]
ui.kpis([
    ("EOL in forecast window", f"{(sku.EOL_Date.between(D.FC_START, D.FC_END)).sum()}", "EOL Announced", None),
    ("Planned launches", f"{(sku.Lifecycle_Status == 'Planned Launch').sum()}", "no history, via Replaces_SKU", None),
    ("Rows zeroed after EOL", f"{(B['fc'].Source == 'zero: after EOL').sum():,}", "rule 5", None),
    ("Launch rows from predecessor", f"{B['fc'].Source.str.startswith('launch').sum():,}", "ramp 40 / 60 / 80 / 100%", None),
])

sk_ = sku.set_index("SKU_ID")
eol = sku[sku.EOL_Date.between(D.FC_START, D.FC_END)].sort_values("EOL_Date")
lau = sku[sku.Lifecycle_Status == "Planned Launch"].sort_values("Launch_Date")
fcall = B["fc"]
items = [f"**{len(eol)} products end** during the forecast window: "
         + ", ".join(f"**{r.SKU_ID}** in {ui.month_name(r.EOL_Date)}" for _, r in eol.iterrows()) + "." if len(eol) else None,
         f"**{len(lau)} products launch**: "
         + ", ".join(f"**{r.SKU_ID}** in {ui.month_name(r.Launch_Date)} (replaces {r.Replaces_SKU})" for _, r in lau.iterrows())
         + "." if len(lau) else None]
for _, r in lau.iterrows():
    new_u = fcall[fcall.SKU_ID == r.SKU_ID].P50.sum()
    old_u = fcall[fcall.SKU_ID == r.Replaces_SKU].P50.sum()
    items.append(f"{r.SKU_ID} is forecast at **{ui.fmt(new_u)} units** from launch to May 2028; its predecessor "
                 f"{r.Replaces_SKU} at {ui.fmt(old_u)} units until its end of life.")
items.append(f"**{(fcall.Source == 'zero: after EOL').sum():,} forecast rows** are set to zero because they fall after an EOL date (business rule 5).")
ui.takeaways(items)
ui.section("Lifecycle timeline", "Each bar runs from launch to EOL (or to the end of the forecast). Arrows link a successor to the SKU it replaces.")
t = ev.copy()
t["start"] = pd.to_datetime(t.Launch_Date.clip(lower="2018-01"))
t["end"] = pd.to_datetime(t.EOL_Date.fillna(D.FC_END)) + pd.offsets.MonthEnd(0)
t["label"] = t.SKU_ID + " · " + t.SKU_Description.str.slice(0, 32)
t = t.sort_values(["Product_Family", "Launch_Date"])
fig = px.timeline(t, x_start="start", x_end="end", y="label", color="Lifecycle_Status",
                  color_discrete_map={"Active": ui.GREEN, "EOL Announced": ui.AMBER, "Discontinued": ui.RED,
                                      "Planned Launch": ui.VIOLET}, hover_data=["Replaces_SKU", "Powertrain_Application"])
lab = t.set_index("SKU_ID").label
for _, r in t[t.Replaces_SKU.notna()].iterrows():
    if r.Replaces_SKU in lab.index:
        fig.add_annotation(x=r.start, y=r.label, ax=r.start, ay=lab[r.Replaces_SKU], xref="x", yref="y", axref="x",
                           ayref="y", arrowcolor=ui.LILAC, arrowwidth=1.5, arrowhead=2, text="")
ui.mark_forecast(fig)
fig.add_vline(x=pd.Timestamp("2026-11-01"), line=dict(color=ui.VIOLET, dash="dot"))
fig.update_layout(height=max(360, 28 * len(t) + 80), yaxis_title=None, xaxis_title=None)
fig.update_yaxes(autorange="reversed")
st.plotly_chart(fig, width="stretch")
ui.explain("each bar runs from launch to end of life (or to May 2028 if none is planned). Colour = status. "
           "Arrows point from a new product back to the one it replaces. The shaded area is the forecast window.")

ui.section("Hand-over: predecessor → successor", "Pick a pair to see the predecessor run down to EOL and the successor ramp up.")
pairs = ev[ev.Replaces_SKU.notna()]
if len(pairs):
    opts = [f"{r.Replaces_SKU} → {r.SKU_ID}  ({r.Lifecycle_Status})" for _, r in pairs.iterrows()]
    pick = st.selectbox("Pair", opts, key="lc_pair")
    old, new = pick.split("  (")[0].split(" → ")
    allh, allf = D.apply(B["hist"], f, skip=("SKU_ID",)), D.apply(B["fc"], f, skip=("SKU_ID",))
    fig = go.Figure()
    for s, c, nm in [(old, ui.AMBER, "Predecessor"), (new, ui.GREEN, "Successor")]:
        hh = allh[allh.SKU_ID == s].groupby("ds").Units_Unconstrained.sum()
        ff = allf[allf.SKU_ID == s].groupby("ds").P50.sum()
        fig.add_trace(go.Scatter(x=hh.index, y=hh.values, name=f"{nm} {s} · history", line=dict(color=c, width=2.2)))
        fig.add_trace(go.Scatter(x=ff.index, y=ff.values, name=f"{nm} {s} · forecast", line=dict(color=c, width=2.2, dash="dash")))
        for d, lbl in [(sku.set_index("SKU_ID").EOL_Date.get(s), "EOL"), (sku.set_index("SKU_ID").Launch_Date.get(s), "Launch")]:
            if isinstance(d, str) and d >= "2019-01":
                fig.add_vline(x=pd.Timestamp(d), line=dict(color=c, width=1, dash="dot"))
                fig.add_annotation(x=pd.Timestamp(d), y=0.99, yref="paper", yanchor="top", text=f"{lbl} {s}", showarrow=False,
                                   font=dict(color=c, size=11), textangle=-90, xanchor="right")
    ui.mark_forecast(fig)
    fig.update_layout(height=420, hovermode="x unified", yaxis_title="Units")
    st.plotly_chart(fig, width="stretch")
    ui.explain("solid = history, dashed = forecast. **Amber** = old product, **green** = its successor.",
               "the old product's forecast stops at its end of life; the new one ramps up from its launch month.")

ui.section("Lifecycle register")
st.dataframe(ev[["SKU_ID", "SKU_Description", "Product_Family", "Powertrain_Application", "Lifecycle_Status",
                 "Launch_Date", "EOL_Date", "Replaces_SKU"]].sort_values("Lifecycle_Status"),
             hide_index=True, width="stretch")
