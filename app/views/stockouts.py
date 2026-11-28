import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data as D
import ui

B = D.load()
f = D.current_filters()
so = D.apply(B["stock"], f)
h = D.apply(B["hist"], f)
est = h[h.Anomaly_Type.isin(["possible_stockout", "erp_migration_loss"])]

ui.hero("Stockouts & lost sales", "Months where customers asked for more than Celeris could ship.",
        [f"Scope: <b>{D.filter_label(f)}</b>", "Source: <b>inventory_stockouts.csv</b> + estimates"])
ui.intro("When Celeris runs out of stock, sales are lower than demand. Some of the shortfall is shipped the next month "
         "(**backordered**), the rest is **lost** for good. If we forecast from sales alone, we would repeat the shortage. "
         "So we rebuild what customers really asked for, and the forecast plans for that.",
         "The stockout file is known to be incomplete, so the pipeline also estimates unlisted shortage months (last KPI).")
if so.empty:
    st.info("No listed stockouts in the current scope.")
    st.stop()

req = so.Requested_Units.sum() + so.Carried_In_Units.sum()
fill = so.Shipped_Units.sum() / req
unl = (est.Units_Unconstrained - est.Units_Clean).clip(lower=0).sum()
ui.kpis([
    ("Stockout months (listed)", f"{len(so):,}", f"{so[['SKU_ID', 'Region']].drop_duplicates().shape[0]:,} SKU-regions", None),
    ("Units lost for good", ui.fmt(so.Lost_Units.sum()), "never shipped", "down"),
    ("Revenue lost", ui.fmt(so.Lost_Revenue.sum(), True), "lost units × list price", "down"),
    ("Fill rate in those months", ui.pct(fill, False), "share of orders shipped on time", None),
    ("Estimated, not in the file", ui.fmt(unl) + " units", f"{len(est):,} months uplifted", None),
])
m = so.groupby("ds")[["Requested_Units", "Shipped_Units", "Backordered_Units", "Lost_Units"]].sum().reset_index()
r = so.groupby("Reason").Lost_Units.sum().sort_values(ascending=False)
fam = so.groupby("Product_Family").Lost_Units.sum().sort_values(ascending=False)
pk = m.loc[m.Lost_Units.idxmax()]
chip = so[so.Date.between("2021-03", "2022-09")].Lost_Units.sum() / max(so.Lost_Units.sum(), 1)
ui.takeaways([
    f"In the listed stockout months Celeris shipped only **{fill:.0%}** of what was asked for, losing "
    f"**{ui.fmt(so.Lost_Units.sum())} units** (about **{ui.fmt(so.Lost_Revenue.sum(), True)}**).",
    f"**{r.index[0]}** caused **{r.iloc[0] / r.sum():.0%}** of the lost units. **{chip:.0%}** of all losses fall in the "
    "2021–22 semiconductor shortage." if len(r) else None,
    f"The worst month was **{pk.ds:%b %Y}** ({ui.fmt(pk.Lost_Units)} units lost). The most affected family is "
    f"**{fam.index[0]}** ({fam.iloc[0] / fam.sum():.0%} of losses)." if len(fam) else None,
    "The forecast window has **no supply limits**, so these shortfalls are added back before training: the forecast "
    "shows full demand.",
])

ui.section("Requested vs shipped, month by month")
fig = go.Figure()
fig.add_trace(go.Bar(x=m.ds, y=m.Lost_Units, name="Lost for good", marker_color=ui.RED))
fig.add_trace(go.Bar(x=m.ds, y=m.Backordered_Units, name="Shipped late (backordered)", marker_color=ui.AMBER))
fig.add_trace(go.Scatter(x=m.ds, y=m.Requested_Units, name="Requested", line=dict(color=ui.CYAN, width=2.4)))
fig.add_trace(go.Scatter(x=m.ds, y=m.Shipped_Units, name="Shipped", line=dict(color=ui.MUTED, dash="dot")))
fig.add_vrect(x0="2021-03-01", x1="2022-09-30", fillcolor="rgba(251,191,36,.06)", line_width=0)
fig.add_annotation(x="2021-03-01", y=1, yref="paper", text="Semiconductor shortage", showarrow=False,
                   xanchor="left", font=dict(color=ui.AMBER, size=11))
fig.update_layout(barmode="stack", height=400, hovermode="x unified", yaxis_title="Units")
st.plotly_chart(fig, width="stretch")
ui.explain("only months listed in the stockout file. **Cyan** = requested, **grey dots** = shipped. Bars show the gap: "
           "**amber** was shipped a month late, **red** was never shipped.",
           f"**{chip:.0%}** of the lost units fall in the shaded chip-shortage period.")

t1, t2, t3 = st.tabs(["Why, which family, which region", "Worst-hit products", "History after correction"])
with t1:
    c1, c2, c3 = st.columns([2, 3, 3])
    pie = go.Figure(go.Pie(labels=r.index, values=r.values, hole=.6, marker=dict(colors=ui.PALETTE)))
    pie.update_layout(height=340, title="Lost units by reason", legend=dict(orientation="v", y=0.5))
    c1.plotly_chart(pie, width="stretch")
    fd = fam.sort_values().reset_index()
    fig = px.bar(fd, x="Lost_Units", y="Product_Family", orientation="h", color="Product_Family",
                 color_discrete_map=ui.FAMILY_COLORS)
    fig.update_layout(height=340, title="Lost units by family", showlegend=False, yaxis_title=None, xaxis_title="Units")
    c2.plotly_chart(fig, width="stretch")
    fr = so.groupby("Region").apply(lambda d: d.Shipped_Units.sum() / (d.Requested_Units + d.Carried_In_Units).sum(),
                                    include_groups=False).sort_values()
    fig = go.Figure(go.Bar(x=fr.values, y=fr.index, orientation="h", marker_color=ui.VIOLET,
                           text=[f"{v:.0%}" for v in fr.values], textposition="auto"))
    fig.update_layout(height=340, title="Fill rate by region (higher is better)", xaxis_tickformat=".0%", xaxis_range=[0, 1])
    c3.plotly_chart(fig, width="stretch")
with t2:
    top = (so.groupby(["SKU_ID", "Region", "Product_Family"])
           .agg(months=("Date", "size"), lost=("Lost_Units", "sum"), lost_rev=("Lost_Revenue", "sum"),
                fill=("Fill_Rate_Pct", "mean"), main_reason=("Reason", lambda s: s.mode()[0]))
           .sort_values("lost", ascending=False).head(25).reset_index())
    st.dataframe(top, hide_index=True, width="stretch",
                 column_config={"months": "Stockout months", "lost": st.column_config.NumberColumn("Lost units", format="%,.0f"),
                                "lost_rev": st.column_config.NumberColumn("Lost revenue", format="$%,.0f"),
                                "fill": st.column_config.ProgressColumn("Avg fill rate", min_value=0, max_value=100, format="%.0f%%"),
                                "main_reason": "Main reason"})
with t3:
    hm = D.monthly_history(h)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hm.ds, y=hm.Unconstrained, name="Demand (used for forecasting)", line=dict(color=ui.CYAN, width=2.2)))
    fig.add_trace(go.Scatter(x=hm.ds, y=hm.Shipped, name="Shipped", line=dict(color=ui.MUTED), fill="tonexty",
                             fillcolor="rgba(248,113,113,.25)"))
    fig.update_layout(height=320, hovermode="x unified", yaxis_title="Units")
    st.plotly_chart(fig, width="stretch")
    ui.explain("the red area between the lines is demand that sales did not show, listed and estimated stockouts together.")
