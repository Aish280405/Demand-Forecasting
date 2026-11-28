import plotly.express as px
import streamlit as st

import data as D
import ui

B = D.load()
bt = B["bt"]
ui.hero("How it works", "From a messy ERP extract to an unconstrained 19-month forecast: one command, five steps.",
        ["Run: <b>python -m src.pipeline</b>", "Dashboard: <b>streamlit run app/app.py</b>"])

ui.intro("The whole system in plain words: (1) clean the raw files, (2) separate data errors from real events and add "
         "back demand hidden by stockouts, (3) turn each product's history into signals such as recent level, seasonality "
         "and trend, (4) train one model that learns from all 3,000 product-region series at once and test it on the past, "
         "(5) apply business rules for discontinued and new products, and write the forecast that feeds this dashboard.",
         "The diagram below is the same five steps; each box is one Python module in src/.")
st.graphviz_chart("""
digraph {
  rankdir=LR; bgcolor="transparent"; node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=11
  color="#1F2A44" fillcolor="#121A2E" fontcolor="#E6E9F2"]; edge [color="#8B5CF6"];
  raw [label="Raw files\\ntrain · test · sku_master\\nmacro · events · stockouts" fillcolor="#1E1B4B"];
  clean [label="1 · clean.py\\ndedupe · dates · labels\\nunits / price / revenue / FX\\nlifecycle rules"];
  anom [label="2 · anomalies.py\\nerrors vs real events\\nunconstrained demand"];
  feat [label="3 · features.py\\nlags · rolling · calendar\\nevents · macro (3m lag)\\nmomentum · lifecycle"];
  fc [label="4 · forecast.py\\nglobal LightGBM (L1)\\nP10 / P50 / P90\\nrolling-origin backtest"];
  sub [label="5 · make_submission.py\\nEOL → 0 · launches via\\nReplaces_SKU · submission.csv"];
  app [label="Dashboard\\nthis app" fillcolor="#164E63"];
  raw -> clean -> anom -> feat -> fc -> sub -> app; clean -> app; anom -> app; fc -> app;
}""", width="stretch")

ui.kpis([
    ("Model", "LightGBM", "one global model, direct 1–19 month horizons", None),
    ("Loss", "L1 (median)", "matches WAPE", None),
    ("Backtest WAPE", f"{D.wape(bt.actual, bt.lgbm):.3f}", f"naive {D.wape(bt.actual, bt.seasonal_naive):.3f} · "
     f"MA {D.wape(bt.actual, bt.moving_average):.3f}", "up"),
    ("Backtest bias", ui.pct(D.bias(bt.actual, bt.lgbm)), "3 origins × 19 months", None),
])

c1, c2 = st.columns([3, 2])
with c1:
    ui.section("Model experiments", "Each variant trained on the same three backtest origins (src/experiments.py).")
    e = B["exps"].sort_values("WAPE")
    fig = px.bar(e, x="WAPE", y="model", orientation="h", color="WAPE", text="WAPE",
                 color_continuous_scale=[ui.CYAN, ui.VIOLET, ui.PINK], hover_data={"Bias": ":+.1%"})
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(height=430, yaxis=dict(autorange="reversed", title=None), coloraxis_showscale=False,
                      xaxis_range=[0.25, e.WAPE.max() * 1.08])
    st.plotly_chart(fig, width="stretch")
with c2:
    ui.section("What drives the model", "Top features by split count.")
    imp = B["imp"].head(15).sort_values("importance")
    fig = px.bar(imp, x="importance", y="feature", orientation="h", color_discrete_sequence=[ui.VIOLET])
    fig.update_layout(height=430, yaxis_title=None)
    st.plotly_chart(fig, width="stretch")

ex = B["exps"].set_index("model")
l1, l2 = ex.loc["L1 loss"], ex.loc["base (L2, all features)"]
ev = bt.merge(B["sku"][["SKU_ID", "Powertrain_Application"]], on="SKU_ID")
ev_bias = {o: D.bias(d.actual, d.lgbm) for o, d in ev[ev.Powertrain_Application == "EV"].groupby("Origin")}
ui.section("Glossary")
for k, v in ui.GLOSSARY.items():
    st.markdown(f"**{k}**: {v}")
ui.section("Key decisions")
st.markdown(f"""
| Decision | Why |
|---|---|
| Forecast **unconstrained** demand | Rule 7: no supply limits in the forecast window. Listed stockouts use `Requested_Units`; unlisted shortage months are uplifted to the pre-shortage level. |
| **Errors fixed, events kept** | Unit/scale slips, EUR booked as USD, sign errors and ERP migration loss are corrected. COVID, pre-buying, one-off orders and customer events are real and enter the model as features. |
| **L1 loss** instead of squared error | WAPE rewards the median: WAPE {l2.WAPE:.3f} → {l1.WAPE:.3f}, bias {l2.Bias:+.1%} → {l1.Bias:+.1%}. |
| **Momentum features** | EV demand stopped growing in 2025; segment and series growth features tell the model the ramp-up has ended. |
| `ev_system` **dropped** | System events (ERP, CRM) are data events, not demand. As a feature they caused a large Feb-2025 over-forecast. |
| **Bottom-up** totals | Every aggregate is a sum of SKU-region P50s, so forecasts add up across the hierarchy. |
""")
ui.note("Known limits: EV is still over-forecast at later backtest origins ("
        + ", ".join(f"{o}: {b:+.0%}" for o, b in ev_bias.items())
        + "); macro signal is weak and unstable; P10/P90 come from separate quantile models and are not reconciled across levels.")
