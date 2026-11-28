"""Data layer for the dashboard. Everything here is read from the pipeline outputs
(data/processed, reports, models). Nothing is typed in by hand."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clean import RAW  # noqa: E402

PROC, REP, MODELS = ROOT / "data" / "processed", ROOT / "reports", ROOT / "models"
HIST_START, HIST_END, FC_START, FC_END = "2019-01", "2026-10", "2026-11", "2028-05"

# shared filters: (column, label)
FILTERS = [("Product_Family", "Product family"), ("SKU_ID", "SKU"), ("Region", "Region"),
           ("Sales_Channel", "Channel"), ("Customer_Name", "Customer")]

# anomaly types -> class shown in the monitor
ANOMALY_CLASS = {
    "units_error": "Error (fixed)", "erp_migration_loss": "Error (fixed)", "missing_units": "Data gap",
    "stockout": "Supply constraint", "possible_stockout": "Supply constraint",
    "disruption": "Real event (kept)", "pre_buy": "Real event (kept)", "one_off_order": "Real event (kept)",
    "customer_event": "Real event (kept)", "logistics_disruption": "Real event (kept)",
    "structural_break": "Real event (kept)",
}


def _ds(s):
    return pd.to_datetime(s, format="%Y-%m")


# ----------------------------------------------------------------------------- loaders
@st.cache_data(show_spinner="Loading pipeline outputs ...")
def load():
    sku = pd.read_parquet(PROC / "sku_master.parquet")
    attrs = sku[["SKU_ID", "Powertrain_Application", "Lifecycle_Status", "Launch_Date", "EOL_Date",
                 "Replaces_SKU", "Size_Class"]]

    h = pd.read_parquet(PROC / "history_final.parquet").merge(attrs, on="SKU_ID", how="left")
    h["ds"] = _ds(h.Date)
    h["Rev_Shipped"] = h.Revenue_USD
    h["Rev_Unconstrained"] = h.Units_Unconstrained * h.Unit_Price_USD
    h["Anomaly_Class"] = h.Anomaly_Type.map(ANOMALY_CLASS)

    fc = pd.read_parquet(PROC / "forecast_final.parquet").merge(attrs, on="SKU_ID", how="left")
    fc["ds"] = _ds(fc.Date)
    fc["Price"] = forecast_price(h, sku, fc)
    for q in ("P10", "P50", "P90"):
        fc[f"Rev_{q}"] = fc[q] * fc.Price

    bt = pd.read_parquet(PROC / "backtest.parquet")
    months = sorted(set(h.Date))
    first = pd.Period(HIST_START, "M")
    bt["Origin"] = bt.origin.map(lambda i: str(first + int(i)))
    bt["ds"] = _ds(bt.Month)

    st_ = pd.read_parquet(PROC / "stockouts_clean.parquet")
    st_ = st_.merge(h[["Date", "SKU_ID", "Region", "Product_Family", "Sales_Channel", "Customer_Name",
                       "Unit_Price_USD"]], on=["Date", "SKU_ID", "Region"], how="left")
    st_["Product_Family"] = st_.Product_Family.fillna(st_.SKU_ID.map(sku.set_index("SKU_ID").Product_Family))
    st_["ds"] = _ds(st_.Date)
    st_["Lost_Revenue"] = st_.Lost_Units * st_.Unit_Price_USD

    prof = pd.read_parquet(PROC / "series_profile.parquet")
    macro = pd.read_parquet(PROC / "macro_clean.parquet")
    macro["ds"] = _ds(macro.Date)
    events = pd.read_csv(RAW / "events_calendar.csv")
    dq = json.load(open(REP / "data_quality_report.json"))
    exps = pd.read_csv(REP / "model_experiments.csv")
    imp = pd.read_csv(REP / "feature_importance.csv")
    imp.columns = ["feature", "importance"]
    return dict(hist=h, fc=fc, bt=bt, stock=st_, prof=prof, macro=macro, events=events, sku=sku,
                dq=dq, exps=exps, imp=imp, months=months)


def price_hikes(events):
    """Annual list-price increases from the events calendar: {year: pct}."""
    out = {}
    pc = events[(events.Event_Type == "Price Change") & ~events.Description.str.contains("emporary")]
    for _, e in pc.iterrows():
        m = re.search(r"(\d+(?:\.\d+)?)%", e.Description)
        if m:
            out[int(e.Start_Date[:4])] = float(m[1]) / 100
    return out


def forecast_price(h, sku, fc):
    """Forecast price per row: 2026 list price x the announced January increases for 2027 / 2028.
    New launches take their predecessor's price, then the family median."""
    p26 = h[h.Date >= "2026-01"].groupby("SKU_ID").Unit_Price_USD.median()
    pred = sku.set_index("SKU_ID").Replaces_SKU
    fam = h[h.Date >= "2026-01"].groupby("Product_Family").Unit_Price_USD.median()
    base = fc.SKU_ID.map(p26)
    base = base.fillna(fc.SKU_ID.map(pred).map(p26)).fillna(fc.Product_Family.map(fam))
    hikes = price_hikes(pd.read_csv(RAW / "events_calendar.csv"))
    yr = fc.Date.str[:4].astype(int)
    factor = pd.Series(1.0, index=fc.index)
    for y in (2027, 2028):
        factor = factor.where(yr < y, factor * (1 + hikes.get(y, 0.0)))
    return base * factor


@st.cache_resource(show_spinner=False)
def whatif_assets():
    import lightgbm as lgb
    cfg = json.load(open(MODELS / "features.json"))
    booster = lgb.Booster(model_file=str(MODELS / "lgbm_p50.txt"))
    X = pd.read_parquet(PROC / "forecast_features.parquet")
    base = np.clip(booster.predict(X[cfg["features"]]), 0, None) * X.scale.values
    return booster, cfg, X, base


# ----------------------------------------------------------------------------- filters
def current_filters():
    return {c: list(st.session_state.get(f"f_{c}", [])) for c, _ in FILTERS}


def apply(df, f=None, skip=()):
    f = current_filters() if f is None else f
    m = np.ones(len(df), dtype=bool)
    for c, vals in f.items():
        if vals and c in df.columns and c not in skip:
            m &= df[c].isin(vals).to_numpy()
    return df[m]


def filter_label(f=None):
    f = current_filters() if f is None else f
    parts = [f"{lbl}: {', '.join(map(str, f[c][:3]))}{' …' if len(f[c]) > 3 else ''}"
             for c, lbl in FILTERS if f[c]]
    return " · ".join(parts) if parts else "All families, SKUs, regions, channels and customers"


def single_series(f=None):
    """(SKU, Region) if the filters resolve to exactly one series, else None."""
    f = current_filters() if f is None else f
    if len(f["SKU_ID"]) == 1 and len(f["Region"]) == 1:
        return f["SKU_ID"][0], f["Region"][0]
    return None


# ----------------------------------------------------------------------------- aggregates
def monthly_history(h):
    g = h.groupby("ds").agg(Shipped=("Units_Clean", "sum"), Unconstrained=("Units_Unconstrained", "sum"),
                            Rev_Shipped=("Rev_Shipped", "sum"), Rev_Unconstrained=("Rev_Unconstrained", "sum"))
    return g.reset_index()


def monthly_forecast(fc, bt, single):
    """Monthly P50 with a P10-P90 band. One series: the model's own quantiles. Several series: per-row
    quantiles cannot be summed (that overstates the band), so the band is calibrated on the backtest at the
    same aggregation level: P50 x the 10th / 90th percentile of actual / forecast over all backtest months."""
    g = fc.groupby("ds").agg(P50=("P50", "sum"), P10=("P10", "sum"), P90=("P90", "sum"),
                             Rev_P50=("Rev_P50", "sum"), Rev_P10=("Rev_P10", "sum"),
                             Rev_P90=("Rev_P90", "sum")).reset_index()
    method = "model quantiles (single series)"
    if not single:
        b = bt.groupby(["origin", "ds"])[["actual", "lgbm"]].sum()
        b = b[b.lgbm > 0]
        if len(b) >= 20:
            r = (b.actual / b.lgbm).clip(0, 5)
            lo, hi = float(r.quantile(0.1)), float(r.quantile(0.9))
            for p in ("", "Rev_"):
                g[f"{p}P10"] = g[f"{p}P50"] * min(lo, 1.0)
                g[f"{p}P90"] = g[f"{p}P50"] * max(hi, 1.0)
            method = f"calibrated on backtest at this level (x{lo:.2f} to x{hi:.2f})"
        else:
            method = "sum of row quantiles (too little backtest data at this level; band is wide)"
    return g, method


def wape(a, f):
    s = np.sum(a)
    return float(np.abs(np.asarray(a) - np.asarray(f)).sum() / s) if s else np.nan


def bias(a, f):
    s = np.sum(a)
    return float((np.sum(f) - s) / s) if s else np.nan


LEVELS = [("SKU × region × month", ["SKU_ID", "Region"]), ("SKU × month", ["SKU_ID"]),
          ("Family × region × month", ["Product_Family", "Region"]), ("Family × month", ["Product_Family"]),
          ("Total × month", [])]


def wape_by_level(bt, model="lgbm"):
    """Backtest WAPE after adding forecasts and actuals up to each planning level."""
    out = []
    for name, keys in LEVELS:
        g = bt.groupby(keys + ["origin", "ds"])[["actual", model]].sum()
        out.append({"level": name, "WAPE": wape(g.actual, g[model])})
    return pd.DataFrame(out)


SOURCE_TEXT = {"model": "Machine-learning forecast", "zero: after EOL": "Zero: product past its end-of-life date",
               "launch: predecessor same region": "New product: follows the product it replaces",
               "launch: predecessor all-region mean": "New product: follows the product it replaces (all regions)",
               "launch: family-region mean": "New product: family average"}


def window(df, start, end, col="Date"):
    return df[(df[col] >= start) & (df[col] <= end)]


def shift_month(m, k):
    return str(pd.Period(m, "M") + k)
