import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data as D
import ui

B = D.load()
f = D.current_filters()
booster, cfg, X, base = D.whatif_assets()
LAG, LAST = cfg["macro_lag"], cfg["last_hist"]

ui.hero("What-if scenarios", "Shock the macro indicators over the forecast window and re-score the trained P50 model "
        "live. No numbers are hard-coded: the model file and its feature rows come from the pipeline.",
        [f"Scope: <b>{D.filter_label(f)}</b>", f"Model reads indicators with a <b>{LAG}-month lag</b>",
         "Source: <b>models/lgbm_p50.txt</b>"])

PRESETS = {
    "Custom": {},
    "Manufacturing slowdown (PMI −3)": {"ISM_Manufacturing_PMI": -3.0},
    "Auto downturn (PMI −5, auto production −8 pts, orders −10)": {
        "ISM_Manufacturing_PMI": -5.0, "Auto_Production_YoY_Pct": -8.0, "New_Vehicle_Orders_Index": -10.0},
    "Boom (PMI +3, orders +6)": {"ISM_Manufacturing_PMI": 3.0, "New_Vehicle_Orders_Index": 6.0},
    "Faster EV adoption (EV index +10)": {"EV_Adoption_Index": 10.0},
    "Commodity spike (raw materials +20, fuel +25)": {"Raw_Material_Cost_Index": 20.0, "Fuel_Price_Index": 25.0},
}
SLIDERS = [("ISM_Manufacturing_PMI", "ISM PMI (points)", 10.0), ("Auto_Production_YoY_Pct", "Auto production YoY (pts)", 20.0),
           ("New_Vehicle_Orders_Index", "New vehicle orders index", 20.0), ("Vehicle_Inventory_Days", "Vehicle inventory days", 20.0),
           ("Raw_Material_Cost_Index", "Raw material cost index", 40.0), ("Fuel_Price_Index", "Fuel price index", 40.0),
           ("Industrial_Util_Rate_Pct", "Industrial utilisation (pts)", 8.0), ("EV_Adoption_Index", "EV adoption index", 20.0)]


def _apply_preset():
    p = PRESETS[st.session_state["wi_preset"]]
    for k, _, _ in SLIDERS:
        st.session_state[f"wi_{k}"] = float(p.get(k, 0.0))


ui.intro("What happens to demand if the economy turns? Choose a scenario or move the sliders: the trained forecasting "
         "model is re-run instantly with the changed indicators, and the result is compared with the baseline forecast.",
         "Changes are added to the indicators' expected path from the shock month onwards, for the whole forecast window.")
c1, c2 = st.columns([2, 3])
c1.selectbox("Scenario preset", list(PRESETS), index=1, key="wi_preset", on_change=_apply_preset)
if "wi_ISM_Manufacturing_PMI" not in st.session_state:
    _apply_preset()
start = c2.select_slider("Shock starts in", options=sorted(X.Date.unique()), value=D.FC_START, key="wi_start")
with st.expander("Adjust each indicator (change vs the baseline path)", expanded=True):
    cols = st.columns(4)
    shocks = {k: cols[i % 4].slider(lbl, -rng, rng, step=0.5, key=f"wi_{k}") for i, (k, lbl, rng) in enumerate(SLIDERS)}


@st.cache_data(show_spinner="Re-scoring the model ...")
def score(shocks_t, start):
    Z = X[cfg["features"]].copy()
    # the model sees indicator values from month t - LAG; only months after the last actual (and after the shock
    # start) can be shocked, earlier ones are already observed
    src = (pd.PeriodIndex(X.Date, freq="M") - LAG).astype(str)
    live = (src > LAST) & (src >= start)
    for k, v in shocks_t:
        if v:
            Z.loc[live, f"m_{k}"] += v
            Z.loc[live, f"md_{k}"] += v
    return np.clip(booster.predict(Z), 0, None) * X.scale.values


scen = score(tuple(sorted(shocks.items())), start)
ratio = np.where(base > 0, scen / np.maximum(base, 1e-9), 1.0)
r = X[["Date", "SKU_ID", "Region_name"]].assign(ratio=ratio).rename(columns={"Region_name": "Region"})
fc = B["fc"].merge(r, on=["Date", "SKU_ID", "Region"], how="left")
fc["ratio"] = fc.ratio.where(fc.Source == "model", 1.0).fillna(1.0)   # EOL zeros and launches follow their rule
fc["Scenario"] = fc.P50 * fc.ratio
fc["Rev_Scenario"] = fc.Scenario * fc.Price
fc = D.apply(fc, f)

d_u, d_r = fc.Scenario.sum() - fc.P50.sum(), fc.Rev_Scenario.sum() - fc.Rev_P50.sum()
ui.kpis([
    ("Baseline 19-month units", ui.fmt(fc.P50.sum()), "P50 from the pipeline", None),
    ("Scenario 19-month units", ui.fmt(fc.Scenario.sum()), f"{ui.pct(d_u / fc.P50.sum())} vs baseline", ui.direction(d_u)),
    ("Δ units", f"{d_u:+,.0f}", "scenario − baseline", ui.direction(d_u)),
    ("Δ revenue", f"{'+' if d_r >= 0 else '−'}{ui.fmt(abs(d_r), True)}", "at forecast prices", ui.direction(d_r)),
])

famd = fc.groupby("Product_Family")[["P50", "Scenario"]].sum()
famd["d"] = famd.Scenario / famd.P50 - 1
active = [f"{k.replace('_', ' ')} {v:+g}" for k, v in shocks.items() if v]
first = D.shift_month(max(start, D.shift_month(LAST, 1)), LAG)
ui.takeaways([
    (f"Scenario **{', '.join(active)}** changes 19-month demand by **{d_u:+,.0f} units ({ui.pct(d_u / fc.P50.sum())})** "
     f"and revenue by **{'+' if d_r >= 0 else '−'}{ui.fmt(abs(d_r), True)}**.") if active else
    "No shock selected: the scenario equals the baseline. Pick a preset or move a slider.",
    f"Most affected family: **{famd.d.abs().idxmax()}** ({ui.pct(famd.d[famd.d.abs().idxmax()])}); least: "
    f"**{famd.d.abs().idxmin()}** ({ui.pct(famd.d[famd.d.abs().idxmin()])})." if active and len(famd) > 1 else None,
    f"The model reads indicators **{LAG} months back**, so the first month that reacts is **{ui.month_name(first)}**." if active else None,
    "Effects are small by design: the backtest showed the indicators carry only weak signal (see Macro lead / lag), "
    "so the model does not over-react to them.",
])
ui.section("Baseline vs scenario")
hm = D.monthly_history(D.window(D.apply(B["hist"], f), "2024-01", D.HIST_END))
m = fc.groupby("ds")[["P50", "Scenario"]].sum().reset_index()
fig = go.Figure()
fig.add_trace(go.Scatter(x=hm.ds, y=hm.Unconstrained, name="History", line=dict(color=ui.CYAN, width=2.2)))
fig.add_trace(go.Scatter(x=m.ds, y=m.P50, name="Baseline P50", line=dict(color=ui.VIOLET, width=2.6)))
fig.add_trace(go.Scatter(x=m.ds, y=m.Scenario, name="Scenario", line=dict(color=ui.AMBER, width=2.6, dash="dash"),
                         fill="tonexty", fillcolor="rgba(251,191,36,.12)"))
ui.mark_forecast(fig)
fig.update_layout(height=420, hovermode="x unified", yaxis_title="Units")
st.plotly_chart(fig, width="stretch")
ui.explain("**cyan** = history, **violet** = baseline forecast, **amber dashes** = the scenario. The shaded gap between "
           "violet and amber is the effect of the shock.")

c1, c2 = st.columns(2)
fam = fc.groupby("Product_Family")[["P50", "Scenario"]].sum()
fam["delta"] = fam.Scenario / fam.P50 - 1
fam = fam.sort_values("delta")
fig = go.Figure(go.Bar(x=fam.delta, y=fam.index, orientation="h",
                       marker_color=[ui.GREEN if v >= 0 else ui.RED for v in fam.delta],
                       text=[f"{v:+.1%}" for v in fam.delta], textposition="auto"))
fig.update_layout(height=360, title="Impact by family", xaxis_tickformat="+.1%")
c1.plotly_chart(fig, width="stretch")
pt = fc.groupby("Powertrain_Application")[["P50", "Scenario"]].sum()
pt["delta"] = pt.Scenario / pt.P50 - 1
fig = go.Figure(go.Bar(x=pt.index, y=pt.delta, marker_color=[ui.GREEN, ui.RED, ui.BLUE][:len(pt)],
                       text=[f"{v:+.1%}" for v in pt.delta], textposition="auto"))
fig.update_layout(height=360, title="Impact by powertrain", yaxis_tickformat="+.1%")
c2.plotly_chart(fig, width="stretch")

ui.note(f"Honest read: macro effects in this model are small (the indicators carry weak, unstable signal; see Macro lead / lag). "
        f"Because the model reads indicators {LAG} months back, a shock starting in {start} first moves demand "
        f"{LAG} months later. Rows after EOL and new launches keep their rule-based values.")
