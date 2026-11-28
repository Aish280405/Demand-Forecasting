import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data as D
import ui

B = D.load()
dq = B["dq"]
iss = pd.DataFrame(dq["issues"])
iss = iss[~iss.issue.str.startswith("missing ") | iss.issue.str.contains(r"\(raw\)")]
ba = pd.DataFrame(dq["before_after"])
stg = dq["stages"]


def rows(sub):
    m = iss[iss.issue.str.contains(sub, regex=False)]
    return int(m.rows_affected.sum()) if len(m) else 0


def ba_get(metric, col):
    m = ba[ba.metric == metric]
    return int(m[col].iloc[0]) if len(m) else 0


ui.hero("Data health", "What was wrong with the raw data, what we did about it, and the result.",
        ["Source: <b>reports/data_quality_report.json</b>", "Built by <b>python -m src.clean</b>"])
ui.intro("The sales history arrived as a raw ERP export with duplicates, misspellings, broken dates, wrong units and "
         "prices, and gaps. A forecast is only as good as its data, so every problem was found, counted and either fixed "
         "or removed. This page is the audit trail.",
         "These are checks on whole files, so the sidebar filters do not change this page.")

found = iss[(iss.rows_affected > 0) & ~iss.issue.str.contains("not an error")]
real = found[~found.issue.str.contains(r"\(raw\)")]
top = real.sort_values("rows_affected").iloc[-1]
removed = stg["train_rows_raw"] - stg["train_rows_clean"]
ui.kpis([
    ("Rows received", f"{stg['train_rows_raw']:,}", "train.csv as delivered", None),
    ("Clean rows", f"{stg['train_rows_clean']:,}", "exactly one per month × SKU × region", None),
    ("Rows removed", f"{removed:,}", f"{removed / stg['train_rows_raw']:.1%} of the file", None),
    ("Kinds of problem found", f"{len(real)}", f"in {real.file.nunique()} files", None),
])
ui.takeaways([
    f"We found **{len(real)} kinds of problem** across {real.file.nunique()} files. The most common was "
    f"**{top.issue}** ({top.rows_affected:,} rows), fixed by: {top.action}.",
    f"Only **{removed:,} rows ({removed / stg['train_rows_raw']:.1%})** were removed: "
    f"{stg['train_rows_raw'] - stg.get('after_dedup', stg['train_rows_raw']):,} rows loaded twice, "
    f"{stg.get('after_dates_and_sku', 0) - stg.get('after_region', 0):,} rows whose region could not be recovered, and "
    f"{stg.get('after_region', 0) - stg.get('after_lifecycle', 0):,} sales dated outside the product's life.",
    f"Spelling variants were merged: **{ba_get('Distinct Region labels', 'before')} region labels → "
    f"{ba_get('Distinct Region labels', 'after')}**, {ba_get('Distinct Sales_Channel labels', 'before')} channels → "
    f"{ba_get('Distinct Sales_Channel labels', 'after')}, {ba_get('Distinct Customer_Name labels', 'before')} customer names → "
    f"{ba_get('Distinct Customer_Name labels', 'after')}, {ba_get('Distinct SKU_ID labels', 'before'):,} SKU codes → "
    f"{ba_get('Distinct SKU_ID labels', 'after')}. Dates came in **{ba_get('Date formats', 'before')} formats**, now one.",
    f"Wrong but recoverable values were **fixed, not dropped**: {rows('currency error'):,} Europe prices booked in euros, "
    f"{rows('price unit/scale'):,} prices 10× or 100× off, {rows('units 10x'):,} unit slips, "
    f"{rows('negative Units_Sold'):,} sign errors, and revenue recomputed where it did not equal units × price.",
    f"**{ba_get('Missing / non-numeric Units_Sold', 'after'):,} rows** still have no unit value. They were blank in the "
    "source and cannot be recovered, so they stay blank: a missing value is not a zero order.",
])

# ----------------------------------------------------------------------------- main chart
ui.section("Every problem found, and how many rows it affected")
t = real.sort_values("rows_affected")
fig = px.bar(t, x="rows_affected", y="issue", color="file", orientation="h", log_x=True,
             hover_data={"action": True, "rows_affected": ":,"},
             color_discrete_sequence=[ui.VIOLET, ui.CYAN, ui.AMBER, ui.PINK])
fig.update_layout(height=max(380, 26 * len(t)), yaxis_title=None, xaxis_title="Rows affected (log scale)", legend_title="File")
st.plotly_chart(fig, width="stretch")
ui.explain("one bar per type of problem; longer = more rows. The scale is logarithmic so that small problems stay "
           "visible next to big ones. Colour = file. **Hover a bar to see the fix.**")

t1, t2, t3 = st.tabs(["Before vs after cleaning", "Where the removed rows went", "Full issue log"])
with t1:
    v = ba.copy()
    v["Result"] = ["✅ fixed" if b > a else ("✅ already clean" if a == b == 0 else "—") for b, a in zip(v.before, v.after)]
    st.dataframe(v.rename(columns={"metric": "Check", "before": "Raw data", "after": "After cleaning"}),
                 hide_index=True, width="stretch", height=560)
    ui.explain("the same checks were run on the raw file and on the cleaned output.",
               "duplicates, label variants, sign errors and revenue mismatches all go to zero. Fewer rows after cleaning "
               "comes from removing duplicate loads, not from deleting real sales.")
with t2:
    steps = [("Raw extract", stg["train_rows_raw"]), ("After removing duplicate loads", stg.get("after_dedup")),
             ("After resolving missing regions", stg.get("after_region")),
             ("After lifecycle rules", stg.get("after_lifecycle")), ("Clean history", stg["train_rows_clean"])]
    steps = [s for s in steps if s[1] is not None]
    fu = go.Figure(go.Funnel(y=[s[0] for s in steps], x=[s[1] for s in steps], textinfo="value",
                             marker=dict(color=[ui.VIOLET, ui.BLUE, ui.CYAN, ui.GREEN, ui.GREEN][:len(steps)])))
    fu.update_layout(height=380)
    st.plotly_chart(fu, width="stretch")
    ui.explain("each step shows how many rows were left after that cleaning stage.")
with t3:
    st.dataframe(iss.rename(columns={"rows_affected": "rows affected"}), hide_index=True, width="stretch")

ui.tech("""
**Judgement calls (with the evidence):**
- `'-'` in Units_Sold → **0**: all 215 such rows have price 0 and revenue 0, exactly like genuine zero-order rows.
- Negative units → **sign error**, not returns: the whole line is negated (revenue too) and the size matches normal orders.
- Europe 2022-Q1 prices at 0.89× other regions → **EUR booked as USD**: same ratio on every SKU (1/0.89 ≈ EUR/USD 1.12), revenue
  in the same currency, and demand did not react as it would to a real 11% price cut. Rule 4 says prices are the same in every region.
- Units 10× / 100× off are detected because revenue ÷ price gives a value in line with the series; when it is ambiguous, the
  value closer to the series median wins.
""")
