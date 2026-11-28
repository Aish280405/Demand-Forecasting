import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import data as D
import ui

TYPE_TEXT = {
    "units_error": ("Error (fixed)", "A typing or unit slip, e.g. 10× too many units.", "Corrected"),
    "erp_migration_loss": ("Error (fixed)", "Orders lost when Latin America moved to a new ERP system (Mar–May 2023).", "Restored to the normal level"),
    "missing_units": ("Data gap", "The source has no unit value and it cannot be recovered.", "Left blank, never treated as zero"),
    "stockout": ("Supply constraint", "Month listed in the stockout file: Celeris could not ship everything ordered.", "Replaced by what customers requested"),
    "possible_stockout": ("Supply constraint", "Chip-shortage month that the (incomplete) stockout file missed.", "Estimated at the pre-shortage level"),
    "disruption": ("Real event (kept)", "COVID lockdown drop in that region.", "Kept; the model is told about it"),
    "pre_buy": ("Real event (kept)", "Customers ordered early before an announced price rise.", "Kept; the model is told about it"),
    "one_off_order": ("Real event (kept)", "An unusually large single order (more than 3.5× normal).", "Kept in history, capped for training so it is not repeated"),
    "customer_event": ("Real event (kept)", "A customer-specific event, e.g. a strike at Nexon's European plants.", "Kept; the model is told about it"),
    "logistics_disruption": ("Real event (kept)", "Export shipments delayed by the Red Sea disruption.", "Kept; the model is told about it"),
    "structural_break": ("Real event (kept)", "A permanent step change, e.g. Helios opening a second Indian line.", "Kept as a new level"),
}

B = D.load()
f = D.current_filters()
h = D.apply(B["hist"], f)
a = h[h.Anomaly_Type != ""]

ui.hero("Anomaly monitor", "Unusual points in the history, and what was done about each one.",
        [f"Scope: <b>{D.filter_label(f)}</b>", "Source: <b>src/anomalies.py</b> → reports/anomaly_register.csv"])
ui.intro("Not every odd number is a mistake. Some are **data errors** (a typo, a lost upload), which we fix. Others are "
         "**real events** (COVID, a strike, customers buying early before a price rise), which we keep, because they "
         "really happened, and tell the model about them. **Supply constraints** are months where sales were lower than "
         "demand because Celeris ran out of stock; there we restore what customers asked for.",
         "Pick a series to see its flagged points on the chart, hover a marker for the reason and the action.")
if a.empty:
    st.info("No flagged points in the current scope.")
    st.stop()

types = sorted(a.Anomaly_Type.unique())
sel = st.multiselect("Show anomaly types", types, default=types, key="an_types")
a = a[a.Anomaly_Type.isin(sel)]
cls = a.Anomaly_Class.value_counts()
restored = (a.Units_Unconstrained - a.Units_Clean).clip(lower=0).sum()
ui.kpis([
    ("Flagged points", f"{len(a):,}", f"{len(a) / max(len(h), 1):.1%} of rows in scope", None),
    ("Data errors fixed", f"{cls.get('Error (fixed)', 0):,}", "unit slips, lost ERP orders", None),
    ("Real events kept", f"{cls.get('Real event (kept)', 0):,}", "COVID, pre-buying, one-offs, customer events", None),
    ("Stockout months", f"{cls.get('Supply constraint', 0):,}", "listed + estimated", None),
    ("Units added back", ui.fmt(restored), "demand that sales did not show", "up"),
])
tc = a.Anomaly_Type.value_counts()
ui.takeaways([
    f"**{len(a):,} points** ({len(a) / max(len(h), 1):.1%} of the history in scope) were flagged. Most common: "
    f"**{tc.index[0]}** ({tc.iloc[0]:,}): {TYPE_TEXT.get(tc.index[0], ('', '', ''))[1]}",
    f"**{cls.get('Real event (kept)', 0):,} real events** were kept, and **{cls.get('Error (fixed)', 0):,} errors** were fixed. "
    "Treating a real event as an error, or the other way round, would distort the forecast.",
    f"Stockout corrections add **{ui.fmt(restored)} units** to the history, so the model learns what customers wanted, "
    "not what the warehouse had.",
])

# ----------------------------------------------------------------------------- one series
ui.section("Flagged points on one series")
rank = a.groupby(["SKU_ID", "Region"]).size().sort_values(ascending=False)
opts = [f"{s} · {r}  ({n} flags)" for (s, r), n in rank.items()]
ss = D.single_series(f)
idx = next((i for i, (k, _) in enumerate(rank.items()) if k == ss), 0)
pick = st.selectbox("Series (most flags first)", opts, index=idx, key="an_series")
sku, reg = pick.split("  (")[0].split(" · ")
s = h[(h.SKU_ID == sku) & (h.Region == reg)].sort_values("ds")
fs = s[s.Anomaly_Type.isin(sel)]
fig = go.Figure()
fig.add_trace(go.Scatter(x=s.ds, y=s.Units_Sold, name="As recorded", line=dict(color=ui.MUTED, width=1, dash="dot")))
one_off = s.Anomaly_Type == "one_off_order"
train = s.Units_Unconstrained.where(~one_off, s.Units_Clean.clip(upper=3 * s.Level))   # same cap as src/features.load_panel
fig.add_trace(go.Scatter(x=s.ds, y=train, name="Demand the model trains on", line=dict(color=ui.CYAN, width=2.4)))
fig.add_trace(go.Scatter(x=s.ds, y=s.Level, name="Typical order size (median of order months)",
                         line=dict(color=ui.LILAC, width=1, dash="dash")))
for c, g in fs.groupby("Anomaly_Class"):
    fig.add_trace(go.Scatter(
        x=g.ds, y=g.Units_Unconstrained.fillna(g.Level), mode="markers", name=c, legendgroup=c,
        marker=dict(size=12, color=ui.CLASS_COLORS.get(c, ui.PINK), line=dict(color="white", width=1.2), symbol="diamond"),
        customdata=g[["Anomaly_Type", "Anomaly_Reason", "Anomaly_Action", "Units_Sold"]].values,
        hovertemplate="<b>%{customdata[0]}</b> · %{x|%b %Y}<br>Why: %{customdata[1]}<br>Action: %{customdata[2]}"
                      "<br>Recorded %{customdata[3]:,.0f} → used %{y:,.0f}<extra></extra>"))
fig.update_layout(height=420, hovermode="closest", yaxis_title="Units",
                  title=f"{sku} · {reg} · {s.SKU_Description.iloc[0] if len(s) else ''}")
st.plotly_chart(fig, width="stretch")
fc_ = fs.Anomaly_Type.value_counts()
ui.explain("**grey dots** = the number as recorded, **cyan** = what the model trains on (stockouts added back, one-off "
           "orders capped at 3× the typical order so they are not repeated), **dashed** = the typical order size in the "
           "months around it (zero months are left out, so for a customer who orders every few months the line sits above "
           "the monthly average). **Diamonds** sit at the corrected value: red = error fixed, amber = stockout, "
           "cyan = real event kept, grey = missing value.",
           f"this series has **{len(fs)} flagged months**: " + ", ".join(f"{n}× {t}" for t, n in fc_.items()) + ".")

# ----------------------------------------------------------------------------- tabs
t1, t2, t3 = st.tabs(["What each type means", "When and where", "Full register"])
with t1:
    tt = pd.DataFrame([{"Type": k, "Class": v[0], "What it is": v[1], "What we did": v[2], "Rows in scope": int(tc.get(k, 0))}
                       for k, v in TYPE_TEXT.items()]).sort_values(["Class", "Rows in scope"], ascending=[True, False])
    st.dataframe(tt, hide_index=True, width="stretch")
with t2:
    m = a.groupby([a.ds, "Anomaly_Class"]).size().reset_index(name="n")
    tot = D.monthly_history(h)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.45, 0.55], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(x=tot.ds, y=tot.Unconstrained, name="Demand", line=dict(color=ui.CYAN)), 1, 1)
    for c, g in m.groupby("Anomaly_Class"):
        fig.add_trace(go.Bar(x=g.ds, y=g.n, name=c, marker_color=ui.CLASS_COLORS.get(c, ui.PINK)), 2, 1)
    fig.update_layout(barmode="stack", height=480, hovermode="x unified")
    fig.update_yaxes(title_text="Units", row=1, col=1)
    fig.update_yaxes(title_text="Flagged rows", row=2, col=1)
    st.plotly_chart(fig, width="stretch")
    pk = a.groupby(a.ds).size()
    covid = a.Date.between("2020-02", "2020-08").mean()
    chip = a.Date.between("2021-03", "2022-09").mean()
    ui.explain("top: total demand. Bottom: number of flagged rows each month, by class.",
               f"the busiest month for flags is **{pk.idxmax():%b %Y}** ({pk.max():,} rows). **{covid:.0%}** of flags fall in "
               f"the COVID months (Feb–Aug 2020) and **{chip:.0%}** in the chip shortage (Mar 2021–Sep 2022).")
with t3:
    q = st.text_input("Search (SKU, customer, reason …)", key="an_q")
    reg_ = a[["Date", "SKU_ID", "Region", "Customer_Name", "Anomaly_Class", "Anomaly_Type", "Anomaly_Reason",
              "Anomaly_Action", "Units_Sold", "Units_Clean", "Units_Unconstrained"]]
    if q:
        reg_ = reg_[reg_.astype(str).apply(lambda r: r.str.contains(q, case=False)).any(axis=1)]
    st.dataframe(reg_.sort_values(["Date", "SKU_ID"]), hide_index=True, width="stretch", height=420,
                 column_config={"Units_Sold": st.column_config.NumberColumn("Recorded", format="%d"),
                                "Units_Clean": st.column_config.NumberColumn("Shipped (fixed)", format="%d"),
                                "Units_Unconstrained": st.column_config.NumberColumn("Used for forecast", format="%d")})

ui.tech("Detection: each month is compared with the median of the 6 months before and after it (the *normal level*). "
        "Values about 10× or 100× the level are unit slips; values above 3.5× that are not slips are one-off orders. "
        "Drops inside event windows from the events calendar (COVID, strike, Red Sea, ERP migration) are labelled with "
        "that event. Electrical Assemblies months during the chip shortage that fall below 60% of the pre-shortage level "
        "and are missing from the stockout file are treated as unlisted stockouts.")
