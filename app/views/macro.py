import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import data as D
import ui

B = D.load()
f = D.current_filters()
h = D.apply(B["hist"], f)
mac = B["macro"].set_index("Date")
INDS = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days", "Raw_Material_Cost_Index",
        "New_Vehicle_Orders_Index", "Industrial_Util_Rate_Pct", "Fuel_Price_Index", "EV_Adoption_Index"]
NICE = {"ISM_Manufacturing_PMI": "Manufacturing PMI", "Auto_Production_YoY_Pct": "Auto production growth",
        "Vehicle_Inventory_Days": "Dealer inventory days", "Raw_Material_Cost_Index": "Raw material cost",
        "New_Vehicle_Orders_Index": "New vehicle orders", "Industrial_Util_Rate_Pct": "Industrial utilisation",
        "Fuel_Price_Index": "Fuel price", "EV_Adoption_Index": "EV adoption"}
LAGS = list(range(0, 10))

ui.hero("Macro lead / lag", "Do economic indicators warn us about demand changes, and how far ahead?",
        [f"Scope: <b>{D.filter_label(f)}</b>", "COVID-affected months left out"])
ui.intro("If manufacturing activity (PMI) picks up today, do Celeris orders pick up 2, 3 or 6 months later? For each "
         "indicator we compare its yearly change with the yearly change in demand, shifted by 0 to 9 months. The result is "
         "a **correlation** between −1 and +1: near 0 means no link, +0.5 means demand tends to rise some months after "
         "the indicator rises, −0.5 means it tends to fall.",
         "The filters change which demand is compared. Try one product family at a time.")


def yoy_demand(df):
    s = df.groupby("Date").Units_Unconstrained.sum().reindex(sorted(mac.index[mac.index <= D.HIST_END]))
    y = np.log(s.where(s > 0)).diff(12)
    return y[~((y.index >= "2020-02") & (y.index <= "2021-09"))]


def yoy_ind(c):
    return mac[c] if c == "Auto_Production_YoY_Pct" else mac[c].diff(12)


@st.cache_data(show_spinner=False)
def corr_grid(df):
    d = yoy_demand(df)
    return pd.DataFrame({c: [d.corr(yoy_ind(c).shift(l).reindex(d.index)) for l in LAGS] for c in INDS}, index=LAGS).T


g = corr_grid(h[["Date", "Units_Unconstrained"]])
best = g.abs().idxmax(axis=1)
bc = pd.Series({c: g.loc[c, best[c]] for c in INDS})
top = bc.abs().sort_values(ascending=False)
d = yoy_demand(h)
stab = []
for c in INDS:
    r = {}
    for name, (a, b) in {"2019–2022": ("2019-01", "2022-12"), "2023–2026": ("2023-01", "2026-10")}.items():
        dd = d[(d.index >= a) & (d.index <= b)]
        cs = [dd.corr(yoy_ind(c).shift(l).reindex(dd.index)) for l in LAGS]
        k = int(np.nanargmax(np.abs(cs)))
        r[f"{name} lead"], r[f"{name} corr"] = k, cs[k]
    stab.append({"Indicator": NICE[c], **r})
stab = pd.DataFrame(stab)
stable = ((stab["2019–2022 lead"] - stab["2023–2026 lead"]).abs() <= 1).sum()

i1, i2 = top.index[0], top.index[1]
ui.takeaways([
    f"Demand moves most with **{NICE[i1]}**, about **{best[i1]} months later** (correlation {bc[i1]:+.2f}, "
    f"{ui.strength(bc[i1])}). Next: **{NICE[i2]}**, {best[i2]} months later ({bc[i2]:+.2f}, {ui.strength(bc[i2])}).",
    f"But only **{stable} of {len(INDS)}** indicators keep the same lead time (±1 month) in 2019–22 and 2023–26. "
    "Year-on-year series move slowly, so a high correlation over one period can be partly coincidence; a link that "
    "changes from one period to the next is not one to plan on.",
    "**Conclusion:** the indicators give useful context but are not a reliable forecasting rule. The model uses them "
    "as weak inputs, read 3 months back; removing them makes the backtest only slightly worse.",
])

ui.section("Which indicator leads demand, and by how many months")
fig = px.imshow(g.rename(index=NICE).round(2), text_auto=True, aspect="auto", color_continuous_scale="RdBu_r",
                zmin=-1, zmax=1, labels=dict(x="Months the indicator moves before demand", color="Correlation"))
fig.add_trace(go.Scatter(x=best.values, y=[NICE[i] for i in best.index], mode="markers", showlegend=False, hoverinfo="skip",
                         marker=dict(size=34, color="rgba(0,0,0,0)", line=dict(color="white", width=2))))
fig.update_layout(height=430, yaxis_title=None)
st.plotly_chart(fig, width="stretch")
ui.explain("each row is an indicator, each column a lead time in months. **Red** = demand rises after the indicator rises, "
           "**blue** = demand falls after it rises, **pale** = no link. The white ring marks each indicator's strongest lead time.",
           f"the strongest signal is **{NICE[i1]}** at **{best[i1]} months** ({bc[i1]:+.2f}). Most cells are pale: the "
           "economy explains only part of Celeris' demand.")

t1, t2, t3 = st.tabs(["By product family", "Is it stable over time?", "Compare an indicator with demand"])
with t1:
    @st.cache_data(show_spinner=False)
    def family_grid(df):
        rows = []
        for fam, dd in df.groupby("Product_Family"):
            gg = corr_grid(dd[["Date", "Units_Unconstrained"]])
            for c in INDS:
                l = int(gg.loc[c].abs().idxmax())
                rows.append((fam, NICE[c], l, gg.loc[c, l]))
        return pd.DataFrame(rows, columns=["family", "indicator", "lag", "corr"])

    fg = family_grid(B["hist"][["Date", "Product_Family", "Units_Unconstrained"]])
    pc = fg.pivot(index="indicator", columns="family", values="corr")
    pl = fg.pivot(index="indicator", columns="family", values="lag")
    fig = go.Figure(go.Heatmap(z=pc.values, x=pc.columns, y=pc.index, zmin=-1, zmax=1, colorscale="RdBu_r",
                               text=[[f"{int(l)} mo<br>{c:+.2f}" for l, c in zip(rl, rc)] for rl, rc in zip(pl.values, pc.values)],
                               texttemplate="%{text}", hovertemplate="%{y} → %{x}<br>%{text}<extra></extra>"))
    fig.update_layout(height=430)
    st.plotly_chart(fig, width="stretch")
    ui.explain("each cell shows the best lead time (months) and the correlation at that lead, for one family and one indicator.",
               "families react differently: the same indicator can lead one family and lag or oppose another.")
with t2:
    st.dataframe(stab, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%+.2f") for c in stab.columns if "corr" in c})
    ui.explain("the best lead time measured on the first half of the history and on the second half.",
               f"{stable} of {len(INDS)} indicators keep roughly the same lead time; the others shift, so a fixed rule "
               "like “PMI leads by 3 months” would not hold.")
with t3:
    c1, c2 = st.columns([1, 3])
    ind = c1.selectbox("Indicator", INDS, index=INDS.index(i1), format_func=NICE.get)
    lag = c1.slider("Shift the indicator by (months)", 0, 9, int(best[ind]))
    c1.metric("Correlation", f"{d.corr(yoy_ind(ind).shift(lag).reindex(d.index)):+.2f}")
    x = pd.to_datetime(d.index)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=x, y=d.values, name="Demand, change vs a year ago", line=dict(color=ui.CYAN, width=2.4)), secondary_y=False)
    fig.add_trace(go.Scatter(x=x, y=yoy_ind(ind).shift(lag).reindex(d.index).values,
                             name=f"{NICE[ind]}, change vs a year ago, shifted {lag} months", line=dict(color=ui.AMBER, width=2)),
                  secondary_y=True)
    fig.update_layout(height=380, hovermode="x unified")
    c2.plotly_chart(fig, width="stretch")
    ui.explain("move the slider until the two lines move together; the correlation shows how closely they match.")

ui.tech("Demand = log change vs the same month a year earlier. Indicators = change vs a year earlier (auto production "
        "is already a yearly % change). Months 2020-02 to 2021-09 are excluded because their year-on-year comparisons "
        "include the COVID collapse and rebound, which would dominate every correlation.")
