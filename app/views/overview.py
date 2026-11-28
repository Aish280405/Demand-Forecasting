import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data as D
import ui

B = D.load()
f = D.current_filters()
h, fc, bt = D.apply(B["hist"], f), D.apply(B["fc"], f), D.apply(B["bt"], f)

ui.hero("Celeris Planning Control Tower",
        "What demand did from 2019 to 2026, and what we expect for the next 19 months.",
        ["History <b>Jan 2019 → Oct 2026</b>", "Forecast <b>Nov 2026 → May 2028</b>", f"Scope: <b>{D.filter_label(f)}</b>"])
ui.intro("The one-page summary for managers. It shows how much customers will ask for over the next 19 months, how that "
         "compares with the recent past, where the demand comes from, and how far the forecast can be trusted.",
         "Use the filters on the left to focus on a product family, SKU, region, channel or customer. Every number updates.")
if fc.empty and h.empty:
    st.warning("No rows match the current filters.")
    st.stop()

# ----------------------------------------------------------------------------- numbers
f19, f19r = fc.P50.sum(), fc.Rev_P50.sum()
prev = D.window(h, D.shift_month(D.HIST_END, -18), D.HIST_END)
p19, p19r = prev.Units_Unconstrained.sum(), prev.Rev_Unconstrained.sum()
g19 = f19 / p19 - 1 if p19 else np.nan
g19r = f19r / p19r - 1 if p19r else np.nan
lost = (h.Units_Unconstrained - h.Units_Clean).clip(lower=0).sum()
w = D.wape(bt.actual, bt.lgbm) if len(bt) else np.nan
wn = D.wape(bt.actual, bt.seasonal_naive) if len(bt) else np.nan
lv = D.wape_by_level(bt) if len(bt) else pd.DataFrame()

ui.kpis([
    ("Forecast · next 19 months", ui.fmt(f19) + " units", f"{ui.pct(g19)} vs previous 19 months", ui.direction(g19)),
    ("Forecast revenue", ui.fmt(f19r, True), f"{ui.pct(g19r)} (includes announced price rises)", ui.direction(g19r)),
    ("Demand hidden by stockouts", ui.fmt(lost) + " units", "added back to the history", None),
    ("Forecast error in testing", f"{w:.0%}" if pd.notna(w) else "–", "WAPE per SKU-region-month · lower is better", None),
    ("vs simple benchmark", f"{1 - w / wn:.0%} better" if pd.notna(w) and wn else "–", "than repeating last year", "up"),
])

# ----------------------------------------------------------------------------- takeaways
def growth(dim):
    a = fc.groupby(dim).P50.sum()
    b = prev.groupby(dim).Units_Unconstrained.sum().reindex(a.index)
    return pd.DataFrame({"fc": a, "prev": b, "g": a / b.where(b > 0) - 1}).dropna(subset=["g"])


items = [f"We expect **{ui.fmt(f19)} units** over the next 19 months, worth about **{ui.fmt(f19r, True)}**. "
         f"That is **{ui.pct(g19)}** compared with the previous 19 months."]
gf = growth("Product_Family")
if len(gf) > 1:
    top, bot = gf.g.idxmax(), gf.g.idxmin()
    items.append(f"Fastest-growing family: **{top}** ({ui.pct(gf.g[top])}). Weakest: **{bot}** ({ui.pct(gf.g[bot])}).")
gr = fc.groupby("Region").P50.sum()
if len(gr) > 1:
    items.append(f"**{gr.idxmax()}** is the largest region with **{gr.max() / gr.sum():.0%}** of forecast units; "
                 f"**{gr.idxmin()}** is the smallest ({gr.min() / gr.sum():.0%}).")
if lost > 0:
    items.append(f"Stockouts hid **{ui.fmt(lost)} units** of real demand in the history ({lost / max(h.Units_Unconstrained.sum(), 1):.1%}). "
                 "They are added back, so the forecast shows what customers will ask for, not what the warehouse could ship.")
if len(lv):
    items.append(f"In testing on 2024–2026 data the forecast missed by **{lv.WAPE.iloc[0]:.0%}** of volume for a single "
                 f"SKU in one region and month, but only **{lv.WAPE.iloc[3]:.0%}** for a whole family in a month. "
                 "Plan families and totals with confidence; treat single SKU-months as a range.")
ui.takeaways(items)

# ----------------------------------------------------------------------------- timeline
ui.section("History flowing into the forecast")
c1, c2 = st.columns([1, 3])
measure = c1.segmented_control("Measure", ["Units", "Revenue"], default="Units", key="ov_measure")
shipped = c2.toggle("Also show what was actually shipped", value=True, key="ov_ship")
hm = D.monthly_history(h)
fm, method = D.monthly_forecast(fc, bt, D.single_series(f))
st.plotly_chart(ui.timeline(hm, fm, revenue=measure == "Revenue", show_shipped=shipped), width="stretch")
avg_f = fm.P50.mean()
avg_h = hm.tail(12).Unconstrained.mean()
lo, hi = fm.loc[fm.P50.idxmin()], fm.loc[fm.P50.idxmax()]
ui.explain("left of the dotted line is history, right is the forecast (shaded). **Cyan** = what customers asked for, "
           "**grey dots** = what was shipped (lower during stockouts), **violet** = forecast, **violet band** = likely range (P10–P90).",
           f"the forecast averages **{ui.fmt(avg_f)} units a month**, against **{ui.fmt(avg_h)}** over the last 12 months "
           f"({ui.pct(avg_f / avg_h - 1 if avg_h else np.nan)}). It is lowest in **{lo.ds:%b %Y}** and highest in "
           f"**{hi.ds:%b %Y}**, following the usual seasonal pattern.")
ui.tech(f"Range method: {method}. Per-row P10/P90 cannot simply be added up (that would make the band far too wide), "
        "so for several series the band comes from how far actuals fell from the forecast in the backtest at the same level. "
        "Forecast revenue = P50 units × 2026 list price × the January price increases announced in the events calendar.")

# ----------------------------------------------------------------------------- detail tabs
ui.section("Where the demand comes from")
t1, t2, t3 = st.tabs(["Mix by family, region and channel", "Month by month", "How each forecast row was made"])
with t1:
    cols = st.columns(3)
    for col, (d, lbl) in zip(cols, [("Product_Family", "Family"), ("Region", "Region"), ("Sales_Channel", "Channel")]):
        t = growth(d).reindex(fc.groupby(d).P50.sum().index).fillna({"prev": 0})
        t["fc"] = fc.groupby(d).P50.sum()
        t = t.sort_values("fc")
        t["share"] = t.fc / t.fc.sum()
        colors = [ui.FAMILY_COLORS.get(i, ui.PALETTE[k % 8]) for k, i in enumerate(t.index)]
        fig = go.Figure(go.Bar(y=t.index, x=t.fc, orientation="h", marker_color=colors,
                               text=[f"{s:.0%} · {ui.pct(g) if pd.notna(g) else 'new'}" for s, g in zip(t.share, t.g)],
                               textposition="auto",
                               hovertemplate="%{y}<br>Next 19 months: %{x:,.0f} units<extra></extra>"))
        fig.update_layout(title=lbl, height=320, xaxis_title="Forecast units", yaxis_title=None)
        col.plotly_chart(fig, width="stretch")
    ui.explain("bar length = forecast units for the next 19 months. Label = share of the total · change vs the previous 19 months.")
with t2:
    pv = fc.pivot_table(index="Product_Family", columns="Date", values="P50", aggfunc="sum").fillna(0)
    fig = px.imshow(pv, aspect="auto", color_continuous_scale=["#121A2E", "#4C1D95", "#8B5CF6", "#22D3EE"],
                    labels=dict(color="Units"))
    fig.update_layout(height=60 + 42 * len(pv), xaxis_title=None, yaxis_title=None, coloraxis_colorbar=dict(thickness=10))
    st.plotly_chart(fig, width="stretch")
    ui.explain("each cell is one family in one month; brighter = more units. Hover for the exact number.")
    yr = fc.assign(Year=fc.Date.str[:4]).groupby("Year").agg(Units=("P50", "sum"), Revenue=("Rev_P50", "sum"),
                                                             Months=("Date", "nunique"))
    yr["Units per month"] = yr.Units / yr.Months
    st.dataframe(yr.style.format({"Units": "{:,.0f}", "Revenue": "${:,.0f}", "Units per month": "{:,.0f}"}), width="stretch")
with t3:
    src = fc.groupby("Source").P50.agg(["size", "sum"]).rename(columns={"size": "Rows", "sum": "Units"})
    src.index = [D.SOURCE_TEXT.get(i, i) for i in src.index]
    st.dataframe(src.style.format({"Rows": "{:,}", "Units": "{:,.0f}"}), width="stretch")
    ui.explain("most rows come from the machine-learning model. Products past their end-of-life date are set to zero, "
               "and new products with no history follow the product they replace, ramping up over 4 months.",
               "every total on this dashboard is the sum of these rows, so forecasts add up across products, regions and families.")
