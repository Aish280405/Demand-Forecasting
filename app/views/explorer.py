import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data as D
import ui

B = D.load()
f = D.current_filters()
h = D.apply(B["hist"], f)
prof = D.apply(B["prof"], f, skip=("Sales_Channel", "Customer_Name"))

ui.hero("Demand explorer", "Who buys what, where, and when, from Jan 2019 to Oct 2026.",
        [f"Scope: <b>{D.filter_label(f)}</b>", "Measure: <b>unconstrained demand</b> (stockouts added back)"])
ui.intro("Explore the cleaned history. Start with all product families, **click a bar** to open that family's SKUs, "
         "then click again for regions and then customers. Below the chart you can see the trend, the seasonal pattern, "
         "how often nothing is ordered, and how the product range is changing.",
         "Clicking a bar sets the sidebar filter, so every other page follows your selection. Use “Up one level” to go back.")
if h.empty:
    st.warning("No history matches the current filters.")
    st.stop()

LEVELS = [("Product_Family", "family"), ("SKU_ID", "SKU"), ("Region", "region"), ("Customer_Name", "customer")]
deep = max([i for i, (c, _) in enumerate(LEVELS) if f[c]], default=-1)
level = next(((c, l) for c, l in LEVELS[deep + 1:] if not f[c]), None)   # next level below the deepest selection
l12 = D.window(h, D.shift_month(D.HIST_END, -11), D.HIST_END)
p12 = D.window(h, D.shift_month(D.HIST_END, -23), D.shift_month(D.HIST_END, -12))

# seasonal index for the scope (COVID months excluded)
hs = h[~h.Date.between("2020-02", "2020-09")].groupby(["Year", "Month"]).Units_Unconstrained.sum().reset_index()
hs["idx"] = hs.Units_Unconstrained / hs.groupby("Year").Units_Unconstrained.transform("mean")
si = hs.groupby("Month").idx.mean()
zero12 = (l12.Units_Clean == 0).mean()

items = []
if level:
    g = l12.groupby(level[0]).Units_Unconstrained.sum().sort_values(ascending=False)
    if len(g):
        items.append(f"Largest {level[1]} in the last 12 months: **{g.index[0]}** with **{g.iloc[0] / g.sum():.0%}** of demand"
                     + (f"; the top 3 make up {g.head(3).sum() / g.sum():.0%}." if len(g) > 3 else "."))
tr = l12.Units_Unconstrained.sum() / p12.Units_Unconstrained.sum() - 1 if p12.Units_Unconstrained.sum() else np.nan
items.append(f"Demand in the last 12 months was **{ui.fmt(l12.Units_Unconstrained.sum())} units**, "
             f"**{ui.pct(tr)}** compared with the 12 months before.")
if len(si) == 12:
    items.append(f"Busiest month on average: **{ui.MONTH_NAMES[si.idxmax() - 1]}** ({si.max() - 1:+.0%} vs an average month); "
                 f"quietest: **{ui.MONTH_NAMES[si.idxmin() - 1]}** ({si.min() - 1:+.0%}).")
if zero12 > 0:
    items.append(f"**{zero12:.0%}** of SKU-region-months in the last year had **no order at all**: customers order on their own "
                 "cycles (monthly, every second month, quarterly), so zeros are normal, not missing data.")
else:
    items.append("Every month in the last year had an order: this scope orders regularly.")
pt = h.groupby([h.Year, "Powertrain_Application"]).Units_Unconstrained.sum().unstack(fill_value=0)
if "EV" in pt and pt.sum(axis=1).iloc[0] > 0:
    s0, s1 = pt.EV.iloc[0] / pt.sum(axis=1).iloc[0], pt.EV.iloc[-1] / pt.sum(axis=1).iloc[-1]
    items.append(f"Electric-vehicle parts grew from **{s0:.0%}** of demand in {pt.index[0]} to **{s1:.0%}** in {pt.index[-1]}.")
ui.takeaways(items)

# ----------------------------------------------------------------------------- drill-down
crumb = " ".join(f"<span>{l.title()}: {', '.join(f[c][:2])}{'…' if len(f[c]) > 2 else ''}</span>" for c, l in LEVELS if f[c])
st.markdown(f'<div class="crumb">{crumb or "<span>All products</span>"} → '
            f'{"showing each " + level[1] if level else "single customer selected"}</div>', unsafe_allow_html=True)


def _up():
    for c, _ in reversed(LEVELS):
        if st.session_state.get(f"f_{c}"):
            st.session_state[f"f_{c}"] = []
            return


def _on_click():
    sel = st.session_state.get(f"drill_{level[0]}") if level else None
    pts = sel["selection"]["points"] if sel else []
    if pts and level:
        st.session_state[f"f_{level[0]}"] = [pts[0]["y"]]   # widget state may be changed inside a callback


c1, c2, _ = st.columns([1, 1, 4])
c1.button("⬆ Up one level", on_click=_up, width="stretch", disabled=not any(f[c] for c, _ in LEVELS))
period = c2.selectbox("Period", ["Last 12 months", "All history"], label_visibility="collapsed")
hp = l12 if period == "Last 12 months" else h

if level:
    col = level[0]
    g = hp.groupby(col).agg(units=("Units_Unconstrained", "sum"), shipped=("Units_Clean", "sum")).sort_values("units")
    if col == "SKU_ID":
        g = g.tail(30)
        names = B["sku"].set_index("SKU_ID").SKU_Description
        hover = [names.get(i, "") for i in g.index]
    else:
        hover = [""] * len(g)
    colors = [ui.FAMILY_COLORS.get(i, ui.VIOLET) for i in g.index] if col == "Product_Family" else None
    fig = go.Figure(go.Bar(y=g.index.astype(str), x=g.units, orientation="h", customdata=np.c_[g.shipped, hover],
                           marker=dict(color=colors or g.units, colorscale=[[0, "#4C1D95"], [1, ui.CYAN]]),
                           hovertemplate="%{y} %{customdata[1]}<br>Asked for: %{x:,.0f}<br>"
                                         "Shipped: %{customdata[0]:,.0f}<extra>click to open</extra>"))
    fig.update_layout(height=max(300, 24 * len(g) + 60), title=f"{period}: demand by {level[1]}"
                      + (" (top 30)" if col == "SKU_ID" else ""), xaxis_title="Units", yaxis_title=None)
    st.plotly_chart(fig, width="stretch", on_select=_on_click, selection_mode="points", key=f"drill_{col}")
    ui.explain(f"each bar is one {level[1]}; length = units customers asked for. **Click a bar to open it.**")

# ----------------------------------------------------------------------------- trend
ui.section("Demand over time")
m = D.monthly_history(h)
fig = go.Figure()
fig.add_trace(go.Scatter(x=m.ds, y=m.Unconstrained, name="Asked for (unconstrained)", line=dict(color=ui.CYAN, width=2.4),
                         fill="tozeroy", fillcolor="rgba(34,211,238,0.08)"))
fig.add_trace(go.Scatter(x=m.ds, y=m.Shipped, name="Shipped", line=dict(color=ui.MUTED, width=1.2, dash="dot")))
if len(f["SKU_ID"]) == 1:
    s = B["sku"].set_index("SKU_ID").loc[f["SKU_ID"][0]]
    for lbl, d, c in [("Launch", s.Launch_Date, ui.GREEN), ("End of life", s.EOL_Date, ui.RED)]:
        if isinstance(d, str) and "2019-01" <= d <= "2028-05":
            fig.add_vline(x=pd.Timestamp(d), line=dict(color=c, dash="dash"))
            fig.add_annotation(x=pd.Timestamp(d), y=0.99, yref="paper", yanchor="top", text=lbl, showarrow=False, font=dict(color=c))
fig.add_vrect(x0="2020-03-01", x1="2020-06-30", fillcolor="rgba(248,113,113,.07)", line_width=0)
fig.add_annotation(x="2020-03-01", y=0.99, yref="paper", yanchor="top", text="COVID", showarrow=False, xanchor="left", font=dict(color=ui.RED, size=11))
fig.update_layout(height=360, hovermode="x unified", yaxis_title="Units")
st.plotly_chart(fig, width="stretch")
gap = (m.Unconstrained - m.Shipped)
ui.explain("**cyan** = what customers asked for; **grey dots** = what was shipped. Where they separate, Celeris could not "
           "ship everything (a stockout).",
           f"the biggest gap was in **{m.ds[gap.idxmax()]:%b %Y}** ({ui.fmt(gap.max())} units short)." if gap.max() > 0
           else "there were no shortfalls in this scope.")

# ----------------------------------------------------------------------------- detail tabs
t1, t2, t3 = st.tabs(["Seasonality", "Months with no orders", "Lifecycle and the shift to EV"])
with t1:
    c1, c2 = st.columns([3, 2])
    pv = h.pivot_table(index="Year", columns="Month", values="Units_Unconstrained", aggfunc="sum")
    pv.columns = [ui.MONTH_NAMES[i - 1] for i in pv.columns]
    hm = px.imshow(pv, aspect="auto", text_auto=".2s", color_continuous_scale=["#121A2E", "#4C1D95", "#8B5CF6", "#22D3EE"])
    hm.update_layout(height=360, coloraxis_showscale=False, xaxis_title=None, yaxis_title=None, title="Units by year and month")
    hm.update_yaxes(type="category")
    c1.plotly_chart(hm, width="stretch")
    fig = go.Figure(go.Bar(x=[ui.MONTH_NAMES[i - 1] for i in si.index], y=si.values - 1,
                           marker_color=[ui.GREEN if v >= 1 else ui.RED for v in si.values],
                           text=[f"{v - 1:+.0%}" for v in si.values], textposition="outside"))
    fig.update_layout(height=360, title="Seasonal pattern: each month vs an average month", yaxis_tickformat="+.0%")
    c2.plotly_chart(fig, width="stretch")
    ui.explain("left: each row is a year, each column a month, brighter = more units. Right: how much busier (green) or "
               "quieter (red) each month is than an average month of the same year.",
               "the pattern repeats every year, which is why the forecast follows it. COVID months (2020) are left out "
               "of the seasonal pattern.")
with t2:
    c1, c2 = st.columns([2, 3])
    ic = prof.Intermittency.value_counts()
    names = {"smooth": "Regular", "intermittent": "Intermittent (many zero months)", "lumpy": "Lumpy (zeros + uneven sizes)",
             "erratic": "Erratic (uneven sizes)", "no_demand": "No recent demand"}
    fig = ui.donut([f"{names.get(i, i)}: {n:,} series" for i, n in ic.items()], ic.values, "How regularly each series orders",
                   colors=[{"smooth": ui.GREEN, "intermittent": ui.AMBER, "lumpy": ui.PINK, "erratic": ui.RED}.get(i, ui.MUTED)
                           for i in ic.index], height=400,
                   center=f"{int(ic.sum()):,}<br>series")
    c1.plotly_chart(fig, width="stretch")
    top = h.groupby(["SKU_ID", "Region"]).Units_Unconstrained.sum().nlargest(30).index
    g = h.set_index(["SKU_ID", "Region"]).loc[top].reset_index()
    g = g[g.Date >= "2024-01"]
    g["series"] = g.SKU_ID + " · " + g.Region
    grid = g.pivot_table(index="series", columns="Date", values="Units_Clean", aggfunc="sum")
    order = g.groupby("series").Units_Unconstrained.sum().sort_values(ascending=False).index
    grid = grid.reindex(order)
    state = grid.gt(0).astype(int) + 1                       # 2 = order, 1 = zero order
    state = state.where(grid.notna(), 0)                     # 0 = no record
    fig = go.Figure(go.Heatmap(
        z=state.values, x=state.columns, y=state.index, zmin=0, zmax=2, xgap=1, ygap=1, showscale=False,
        colorscale=[[0, "#2A3350"], [0.3333, "#2A3350"], [0.3334, ui.RED], [0.6666, ui.RED],
                    [0.6667, ui.CYAN], [1, ui.CYAN]],
        customdata=grid.fillna(-1).values,
        hovertemplate="%{y}<br>%{x}<br>%{customdata:,.0f} units (-1 = no record)<extra></extra>"))
    fig.update_layout(height=60 + 20 * len(state), title="Order months of the 30 largest series since 2024",
                      xaxis=dict(title=None, tickmode="array", tickvals=list(state.columns[::6]),
                                 ticktext=[ui.month_name(c) for c in state.columns[::6]]),
                      yaxis=dict(title=None, autorange="reversed", dtick=1, tickfont=dict(size=10)))
    c2.plotly_chart(fig, width="stretch")
    ui.explain("left: share of series by ordering pattern. Right: one row per series, one cell per month: "
               "**cyan = an order**, **red = a month with no order**, **dark grey = no record** (a missing row is not a zero).",
               f"**{ic.get('smooth', 0) / max(ic.sum(), 1):.0%}** of series order regularly. The rest have gaps, which is "
               "why single-month forecasts for them are uncertain while their yearly totals are reliable.")
with t3:
    c1, c2 = st.columns([3, 2])
    ptm = h.groupby(["ds", "Powertrain_Application"]).Units_Unconstrained.sum().reset_index()
    fig = px.area(ptm, x="ds", y="Units_Unconstrained", color="Powertrain_Application", groupnorm="percent",
                  color_discrete_map={"EV": ui.GREEN, "ICE": ui.RED, "Universal": ui.BLUE})
    fig.update_layout(height=340, yaxis_title="Share of units (%)", xaxis_title=None, legend_title=None,
                      title="Demand by vehicle type")
    c1.plotly_chart(fig, width="stretch")
    skus = B["sku"][B["sku"].SKU_ID.isin(set(h.SKU_ID) | set(D.apply(B["fc"], f).SKU_ID))]
    ls = skus.Lifecycle_Status.value_counts()
    fig = go.Figure(go.Bar(x=ls.values, y=ls.index, orientation="h",
                           marker_color=[{"Active": ui.GREEN, "EOL Announced": ui.AMBER, "Discontinued": ui.RED,
                                          "Planned Launch": ui.VIOLET}.get(i, ui.MUTED) for i in ls.index]))
    fig.update_layout(height=340, title="SKUs by lifecycle status", xaxis_title="SKUs", yaxis_title=None)
    c2.plotly_chart(fig, width="stretch")
    ui.explain("left: share of demand for combustion-only (ICE), electric-only (EV) and universal parts. Right: how many "
               "SKUs are active, ending (EOL announced), discontinued or about to launch.",
               (" ".join(f"{k} parts went from **{pt[k].iloc[0] / pt.sum(axis=1).iloc[0]:.0%}** to "
                         f"**{pt[k].iloc[-1] / pt.sum(axis=1).iloc[-1]:.0%}** of demand ({pt.index[0]} → {pt.index[-1]})."
                         for k in pt.columns if pt.sum(axis=1).iloc[0] > 0)
                + " See the Lifecycle page for the products that end or start."))
