import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as D
import ui

B = D.load()
f = D.current_filters()
fc = D.apply(B["fc"], f)

ui.hero("Procurement plan from P90", "Plan supply at the P90 forecast so each SKU-region is covered in 9 of 10 "
        "months; the gap to P50 is the safety buffer. Purchase orders are placed one supplier lead time ahead.",
        [f"Scope: <b>{D.filter_label(f)}</b>", "Plan quantity = <b>Σ P90 per SKU-region</b> (stock not pooled across regions)"])
if fc.empty:
    st.warning("No forecast rows match the current filters.")
    st.stop()

ui.intro("How much should we buy, and when? The central forecast (P50) is the most likely demand, but ordering exactly that "
         "runs short about half the time. Planning to **P90**, the high case, covers demand in about 9 months out of 10. The "
         "difference is a **safety buffer**. Because suppliers need time, each order must be placed one lead time before "
         "the month it is needed.",
         "Set the supplier lead time and the planning horizon; download the order schedule at the bottom.")
c1, c2, c3 = st.columns(3)
lead = c1.slider("Supplier lead time (months)", 1, 6, 3, key="pp_lead")
level = c2.select_slider("Service level", ["P50", "P90"], value="P90", key="pp_level",
                         help="P50 = plan to the median forecast; P90 = cover 90% of outcomes per series.")
horizon = c3.select_slider("Planning horizon", options=sorted(fc.Date.unique()), value=(D.FC_START, D.shift_month(D.FC_START, 11)),
                           key="pp_h")
w = fc[(fc.Date >= horizon[0]) & (fc.Date <= horizon[1])].copy()
w["Plan"] = w[level]
w["Buffer"] = w.Plan - w.P50
w["Order_By"] = w.Date.map(lambda m: D.shift_month(m, -lead))
w["Plan_Value"] = w.Plan * w.Price

ui.kpis([
    ("Planned units", ui.fmt(w.Plan.sum()), f"{level} over {w.Date.nunique()} months", None),
    ("Of which safety buffer", ui.fmt(w.Buffer.sum()), f"{w.Buffer.sum() / max(w.P50.sum(), 1):.0%} on top of P50", None),
    ("Plan value", ui.fmt(w.Plan_Value.sum(), True), "at forecast selling price", None),
    ("POs due in the first month", ui.fmt(w[w.Order_By == w.Order_By.min()].Plan.sum()), f"order by {w.Order_By.min()}", None),
])

bysku = w.groupby("SKU_ID").Plan_Value.sum().sort_values(ascending=False)
wide = w.groupby("Product_Family").apply(lambda d: d.Buffer.sum() / max(d.P50.sum(), 1), include_groups=False).sort_values()
first_po = w.Order_By.min()
ui.takeaways([
    f"Plan **{ui.fmt(w.Plan.sum())} units** for {ui.month_name(horizon[0])} – {ui.month_name(horizon[1])} at {level}, "
    f"worth about **{ui.fmt(w.Plan_Value.sum(), True)}** at selling price.",
    f"The safety buffer adds **{ui.fmt(w.Buffer.sum())} units ({w.Buffer.sum() / max(w.P50.sum(), 1):.0%})** on top of the "
    f"central forecast. It is largest for **{wide.index[-1]}** ({wide.iloc[-1]:.0%}) where demand is least predictable, and "
    f"smallest for **{wide.index[0]}** ({wide.iloc[0]:.0%})." if level == "P90" and len(wide) > 1 else None,
    f"With a {lead}-month lead time the first purchase orders are due in **{ui.month_name(first_po)}** "
    f"({ui.fmt(w[w.Order_By == first_po].Plan.sum())} units)."
    + (" That month is already in the past: those orders are overdue." if first_po <= D.HIST_END else ""),
    f"Biggest single SKU by value: **{bysku.index[0]}** ({ui.fmt(bysku.iloc[0], True)}, {bysku.iloc[0] / bysku.sum():.0%} of the plan)."
    if len(bysku) else None,
])
ui.section("Monthly plan")
m = w.groupby("ds")[["P50", "Buffer"]].sum().reset_index()
o = w.groupby("Order_By").Plan.sum().reset_index()
o["ds"] = pd.to_datetime(o.Order_By)
fig = go.Figure()
fig.add_trace(go.Bar(x=m.ds, y=m.P50, name="P50 demand", marker_color=ui.VIOLET))
fig.add_trace(go.Bar(x=m.ds, y=m.Buffer, name="Safety buffer (to P90)", marker_color=ui.LILAC))
fig.add_trace(go.Scatter(x=o.ds, y=o.Plan, name=f"Order quantity (lead {lead}m)", mode="lines+markers",
                         line=dict(color=ui.AMBER, width=2.4)))
fig.update_layout(barmode="stack", height=420, hovermode="x unified", yaxis_title="Units")
st.plotly_chart(fig, width="stretch")
ui.explain("bars = what is needed in each delivery month: **violet** central forecast + **lilac** safety buffer. "
           f"**Amber line** = what must be ordered in each month, i.e. the bars shifted {lead} months earlier.")

ui.section("Plan by SKU", "Sorted by plan value. Download the full SKU × month plan below.")
by = (w.groupby(["SKU_ID", "Product_Family"])
      .agg(P50=("P50", "sum"), Plan=("Plan", "sum"), Buffer=("Buffer", "sum"), Value=("Plan_Value", "sum"),
           Regions=("Region", "nunique"), First_PO=("Order_By", "min"))
      .reset_index().sort_values("Value", ascending=False))
by["Buffer %"] = by.Buffer / by.P50.where(by.P50 > 0)
st.dataframe(by, hide_index=True, width="stretch", height=420,
             column_config={**{c: st.column_config.NumberColumn(format="%,.0f") for c in ["P50", "Plan", "Buffer"]},
                            "Value": st.column_config.NumberColumn(format="$%,.0f"),
                            "Buffer %": st.column_config.ProgressColumn(min_value=0, max_value=1.5, format="%.0f%%")})
pivot = w.pivot_table(index=["SKU_ID", "Region"], columns="Order_By", values="Plan", aggfunc="sum").round(0)
st.download_button("⬇ Download PO schedule (SKU-region × order month)", pivot.to_csv().encode(),
                   f"po_schedule_{level}_lead{lead}m.csv", "text/csv", width="stretch")
ui.note("P90 per series is the right planning quantity when each region holds its own stock. If stock is pooled, "
        "the pooled P90 is lower than this sum (errors partly cancel), so this plan is conservative.")
