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
MODELS = {"lgbm": "Our model (LightGBM)", "seasonal_naive": "Same month last year", "moving_average": "12-month average"}
cm = {v: c for v, c in zip(MODELS.values(), [ui.VIOLET, ui.PINK, ui.MUTED])}

ui.hero("Forecast & accuracy", "The 19-month forecast, and how much it can be trusted.",
        [f"Scope: <b>{D.filter_label(f)}</b>", "Tested from <b>Mar 2024 · Sep 2024 · Mar 2025</b>"])
ui.intro("To know whether a forecast is any good, we test it on the past. We pretend it is March 2024 (then Sept 2024, "
         "then March 2025), forecast the next 19 months using only what was known then, and compare with what really "
         "happened. Accuracy is measured with **WAPE**: the total miss as a share of total demand (0.28 = missed by 28% "
         "of volume; lower is better). **Bias** says whether the forecast tends to be too high (+) or too low (−).",
         "Two simple benchmarks are tested the same way. A useful model has to beat them.")
if fc.empty:
    st.warning("No forecast rows match the current filters.")
    st.stop()

wl, wn, wm = (D.wape(bt.actual, bt[m]) if len(bt) else np.nan for m in MODELS)
bl = D.bias(bt.actual, bt.lgbm) if len(bt) else np.nan
lv = D.wape_by_level(bt)
ui.kpis([
    ("Our model's error", f"{wl:.0%}", "WAPE per SKU × region × month", None),
    ("Same month last year", f"{wn:.0%}", "simple benchmark", None),
    ("12-month average", f"{wm:.0%}", "simple benchmark", None),
    ("Improvement", f"{1 - wl / wn:.0%}", "less error than the best benchmark", "up" if wl < wn else "down"),
    ("Bias", ui.pct(bl), "+ too high · − too low · 0 is ideal", None),
])

fam = bt.groupby("Product_Family").apply(lambda d: D.wape(d.actual, d.lgbm), include_groups=False).sort_values()
hz = bt.groupby("h").apply(lambda d: D.wape(d.actual, d.lgbm), include_groups=False)
items = [
    f"Our model misses by **{wl:.0%}** of volume for a single SKU in one region and month, versus **{wn:.0%}** for "
    f"“same month last year”: **{1 - wl / wn:.0%} less error**.",
    (f"Errors cancel out when you add up: at **family × month** level the miss is only **{lv.WAPE.iloc[3]:.0%}**, and "
     f"**{lv.WAPE.iloc[4]:.0%}** for the total. Plans at family or total level can rely on the number; single SKU-months "
     "should be read as a range (P10–P90).") if bt[["SKU_ID", "Region"]].drop_duplicates().shape[0] > 1 else
    "This is a single series, so its monthly numbers are noisy: read them as a range (P10–P90) and rely more on totals.",
    f"Bias is **{ui.pct(bl)}**: overall the forecast is "
    + ("about right." if abs(bl) < 0.03 else "too high." if bl > 0 else "too low."),
]
if len(fam) > 1:
    items.append(f"Most accurate family: **{fam.index[0]}** ({fam.iloc[0]:.0%}); least accurate: **{fam.index[-1]}** ({fam.iloc[-1]:.0%}).")
if len(hz) >= 19:
    e1, e2 = hz.loc[1:3].mean(), hz.loc[16:19].mean()
    items.append(("Accuracy holds over the horizon: " if e2 / e1 - 1 < 0.15 else "Error grows with distance: ")
                 + f"**{e1:.0%}** for 1–3 months ahead vs **{e2:.0%}** for 16–19 months ahead.")
ui.takeaways(items)

# ----------------------------------------------------------------------------- forecast vs history
ui.section("The forecast as a continuation of history")
c1, c2 = st.columns([1, 2])
measure = c1.segmented_control("Measure", ["Units", "Revenue"], default="Units", key="fa_measure")
overlay = c2.selectbox("Also show the test forecast made in …", ["None"] + sorted(bt.Origin.unique()), key="fa_origin",
                       help="Shows what the model would have predicted from that month, next to what actually happened.")
hm = D.monthly_history(h)
fm, method = D.monthly_forecast(fc, bt, D.single_series(f))
fig = ui.timeline(hm, fm, revenue=measure == "Revenue", height=460)
if overlay != "None" and measure == "Units":
    o = bt[bt.Origin == overlay].groupby("ds")[["lgbm", "seasonal_naive"]].sum().reset_index()
    fig.add_trace(go.Scatter(x=o.ds, y=o.lgbm, name=f"Test forecast made in {overlay}", line=dict(color=ui.AMBER, width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=o.ds, y=o.seasonal_naive, name="Benchmark: same month last year", line=dict(color=ui.PINK, width=1, dash="dot")))
    fig.add_vline(x=pd.Timestamp(overlay), line=dict(color=ui.AMBER, width=1))
st.plotly_chart(fig, width="stretch")
ui.explain("history on the left, forecast (shaded) on the right; the **violet band** is the likely range (P10–P90). "
           "Pick a test date above to see an old forecast (amber dashes) laid over what really happened (cyan).",
           "the forecast picks up the level and the seasonal shape of recent history and carries them forward.")

# ----------------------------------------------------------------------------- accuracy detail
ui.section("Where the forecast is more and less accurate")
t1, t2, t3, t4 = st.tabs(["By family", "By region", "By months ahead", "Errors shrink when you add up"])


def table(dim):
    rows = []
    for k, d in bt.groupby(dim):
        for m, lbl in MODELS.items():
            rows.append({dim: k, "model": lbl, "WAPE": D.wape(d.actual, d[m]), "Bias": D.bias(d.actual, d[m])})
    return pd.DataFrame(rows)


for tab, dim, lbl in [(t1, "Product_Family", "familie"), (t2, "Region", "region")]:
    with tab:
        t = table(dim)
        fig = px.bar(t, x="WAPE", y=dim, color="model", barmode="group", orientation="h", color_discrete_map=cm,
                     hover_data={"Bias": ":+.1%", "WAPE": ":.3f"})
        fig.update_layout(height=440, yaxis_title=None, legend_title=None, xaxis_tickformat=".0%", xaxis_title="Error (WAPE)")
        st.plotly_chart(fig, width="stretch")
        pv = t.pivot(index=dim, columns="model", values="WAPE")
        ours = t[t.model == MODELS["lgbm"]].set_index(dim)
        wins = int((pv[MODELS["lgbm"]] < pv.drop(columns=MODELS["lgbm"]).min(axis=1)).sum())
        ui.explain("shorter bar = smaller error. Violet is our model; pink and grey are the benchmarks.",
                   f"our model has the lowest error in **{wins} of {len(pv)}** {lbl}s. Its bias by {lbl} ranges from "
                   f"{ours.Bias.min():+.0%} to {ours.Bias.max():+.0%}.")
with t3:
    t = table("h")
    c1, c2 = st.columns(2)
    fig = px.line(t, x="h", y="WAPE", color="model", markers=True, color_discrete_map=cm)
    fig.update_layout(height=360, title="Error by months ahead", xaxis=dict(dtick=1, title="Months ahead"),
                      yaxis_tickformat=".0%", legend_title=None)
    c1.plotly_chart(fig, width="stretch")
    fig = px.line(t, x="h", y="Bias", color="model", markers=True, color_discrete_map=cm)
    fig.add_hline(y=0, line=dict(color=ui.MUTED, dash="dot"))
    fig.update_layout(height=360, title="Bias by months ahead", xaxis=dict(dtick=1, title="Months ahead"),
                      yaxis_tickformat="+.0%", legend_title=None)
    c2.plotly_chart(fig, width="stretch")
    ours_h = t[t.model == MODELS["lgbm"]].set_index("h")
    e1, e2 = ours_h.WAPE.loc[1:3].mean(), ours_h.WAPE.loc[16:19].mean()
    grow = e2 / e1 - 1 if e1 else np.nan
    ui.explain("left: error for forecasts made 1, 2, … 19 months ahead. Right: bias (0 = neither too high nor too low).",
               f"error goes from **{e1:.0%}** (1–3 months ahead) to **{e2:.0%}** (16–19 months ahead), "
               + ("almost flat: level and seasonality carry far ahead. " if abs(grow) < 0.15 else f"{grow:+.0%} worse further out. ")
               + f"Bias stays between {ours_h.Bias.min():+.0%} and {ours_h.Bias.max():+.0%}.")
with t4:
    fig = go.Figure(go.Bar(x=lv.level, y=lv.WAPE, marker_color=[ui.PINK, ui.AMBER, ui.VIOLET, ui.BLUE, ui.GREEN],
                           text=[f"{v:.0%}" for v in lv.WAPE], textposition="outside"))
    fig.update_layout(height=380, yaxis_tickformat=".0%", yaxis_title="Error (WAPE)", xaxis_title="Planning level")
    st.plotly_chart(fig, width="stretch")
    ui.explain("the same backtest, with forecasts and actuals first added up to the level shown.",
               "a single SKU in one region in one month is noisy (orders come in lumps), but over- and under-forecasts "
               "cancel when you add up. Use the detailed numbers for allocation, and the totals for capacity and budget.")

ui.section("Forecast per SKU and region")
tab = fc.groupby(["SKU_ID", "Region", "Product_Family", "Intermittency", "Source"]).agg(
    Low_P10=("P10", "sum"), Forecast_P50=("P50", "sum"), High_P90=("P90", "sum"), Revenue=("Rev_P50", "sum")).reset_index()
prev = D.window(h, D.shift_month(D.HIST_END, -18), D.HIST_END).groupby(["SKU_ID", "Region"]).Units_Unconstrained.sum()
tab["Previous 19m"] = [prev.get((s, r), np.nan) for s, r in zip(tab.SKU_ID, tab.Region)]
tab["Change"] = tab.Forecast_P50 / tab["Previous 19m"] - 1
tab["Source"] = tab.Source.map(lambda s: D.SOURCE_TEXT.get(s, s))
st.dataframe(tab.sort_values("Forecast_P50", ascending=False), hide_index=True, width="stretch", height=380,
             column_config={**{c: st.column_config.NumberColumn(c.replace("_", " "), format="%,.0f")
                               for c in ["Low_P10", "Forecast_P50", "High_P90", "Previous 19m"]},
                            "Revenue": st.column_config.NumberColumn(format="$%,.0f"),
                            "Change": st.column_config.NumberColumn(format="%+.0%")})
ui.explain("19-month totals per series: low case (P10), central forecast (P50), high case (P90), and the change vs the previous 19 months.")

ui.tech(f"""
- **Model:** one global LightGBM model for all 3,068 series, trained to predict 1 to 19 months ahead directly. Targets are
  scaled by each series' recent level so that big and small SKUs can share one model. Loss = L1 (median), which is what
  WAPE rewards. P10 and P90 come from two extra quantile models.
- **Inputs:** last 12 months, rolling averages and volatility, same month last year, calendar month, product age and
  time to end-of-life, events from the calendar (including the Orion shutdown in 2027 and the January price rises),
  macro indicators 3 months back, and growth momentum of the series, its family and its vehicle type.
- **Backtest:** 3 origins × 19 months, trained only on data before each origin (no look-ahead).
- **Range on aggregated charts:** {method}.
""")
