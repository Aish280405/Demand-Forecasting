"""Cleaning pipeline.  Run:  python -m src.clean

Reads raw CSVs, writes cleaned data to data/processed/ and a machine-readable
data-quality report to reports/data_quality_report.json.
"""
import difflib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(os.environ.get("RAW_DATA_DIR", "/Users/ujjwalkumar/Desktop/student_data"))
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"
REPORT = ROOT / "reports"

CHANNELS = {
    "directoem": "Direct OEM", "oemdirect": "Direct OEM",
    "tier1distributor": "Tier-1 Distributor", "t1distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket", "export": "Export",
}
REGIONS = {
    "northamerica": "North America", "namerica": "North America",
    "europe": "Europe", "eu": "Europe",
    "asiapacific": "Asia Pacific", "apac": "Asia Pacific",
    "india": "India",
    "latinamerica": "Latin America", "latam": "Latin America",
    "middleeastafrica": "Middle East & Africa", "middleeastandafrica": "Middle East & Africa",
    "mea": "Middle East & Africa", "mea2": "Middle East & Africa",
}
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


class Report:
    """Collects issue counts so the same numbers feed the dashboard."""

    def __init__(self):
        self.issues = []
        self.stages = {}
        self.before, self.after = {}, {}

    def add(self, file, issue, rows, action):
        self.issues.append({"file": file, "issue": issue, "rows_affected": int(rows), "action": action})

    def save(self):
        REPORT.mkdir(exist_ok=True, parents=True)
        with open(REPORT / "data_quality_report.json", "w") as f:
            json.dump({"issues": self.issues, "stages": self.stages,
                       "before_after": [{"metric": k, "before": self.before[k], "after": self.after.get(k)}
                                        for k in self.before]}, f, indent=2)


def _key(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def parse_month(s):
    """Return 'YYYY-MM' for any of the 7 date formats seen in the ERP extract, else NaN."""
    s = str(s).strip()
    m = re.match(r"^(\d{4})[-/](\d{2})(?:-\d{2})?$", s)
    if m:
        y, mo = int(m[1]), int(m[2])
    else:
        m = re.match(r"^(\d{2})[-/](\d{4})$", s)
        if m:
            mo, y = int(m[1]), int(m[2])
        else:
            m = re.match(r"^([A-Za-z]{3})[ -](\d{4})$", s)
            if not m or m[1].lower() not in MONTHS:
                return np.nan
            mo, y = MONTHS[m[1].lower()], int(m[2])
    return f"{y:04d}-{mo:02d}" if 1 <= mo <= 12 else np.nan


def norm_sku(s):
    s = re.sub(r"[^A-Za-z0-9]", "", str(s)).upper()
    m = re.match(r"^([A-Z]{3})(\d+)$", s)
    return f"{m[1]}-{int(m[2]):03d}" if m else s


def profile_train(d):
    """Same metrics on the raw extract and on the clean history, for the before/after view."""
    u = pd.to_numeric(d.Units_Sold.astype(str).str.replace(",", "", regex=False), errors="coerce")
    p = pd.to_numeric(d.Unit_Price_USD, errors="coerce")
    r = pd.to_numeric(d.Revenue_USD, errors="coerce")
    date = d.Date.astype(str)
    yr = pd.to_numeric(d.Year, errors="coerce")
    mo = pd.to_numeric(d.Month, errors="coerce")
    std = date.str.match(r"^\d{4}-\d{2}$")
    return {
        "Rows": len(d),
        "Duplicate Record_IDs": int(d.Record_ID.duplicated().sum()),
        "Rows per Date-SKU-Region > 1": int(d.duplicated(["Date", "SKU_ID", "Region"]).sum()),
        "Date formats": int(date.str.replace(r"[A-Za-z]", "a", regex=True).str.replace(r"\d", "9", regex=True).nunique()),
        "Year/Month disagree with Date": int((std & ((yr != pd.to_numeric(date.str[:4], errors="coerce")) |
                                                    (mo != pd.to_numeric(date.str[5:7], errors="coerce")))).sum()),
        "Distinct SKU_ID labels": int(d.SKU_ID.nunique()),
        "Distinct Region labels": int(d.Region.nunique()),
        "Distinct Sales_Channel labels": int(d.Sales_Channel.nunique()),
        "Distinct Customer_Name labels": int(d.Customer_Name.nunique()),
        "Missing Region": int(d.Region.isna().sum()),
        "Missing Product_Family": int(d.Product_Family.isna().sum()),
        "Missing / non-numeric Units_Sold": int(u.isna().sum()),
        "Negative Units_Sold": int((u < 0).sum()),
        "Units x price != revenue": int(((u * p - r).abs() > 1 + 0.001 * (u * p).abs()).sum()),
        "Zero or missing price with units > 0": int(((p.fillna(0) <= 0) & (u > 0)).sum()),
    }


def clean_train(rep: Report, sku: pd.DataFrame, test_customers):
    d = pd.read_csv(RAW / "train.csv", dtype=str)
    n0 = len(d)
    rep.stages["train_rows_raw"] = n0
    rep.before = profile_train(d)

    # -- missing values (profile of the raw file, before de-duplication)
    how = {
        "Product_Family": "filled from sku_master (master data wins)",
        "SKU_Description": "filled from sku_master (master data wins)",
        "Region": "inferred from SKU + customer where unique, else row dropped (see below)",
        "Units_Sold": "recovered from revenue / price where possible, else kept missing (see below)",
        "Revenue_USD": "recomputed as units x price",
    }
    for c in d.columns:
        k = d[c].isna().sum()
        if k:
            rep.add("train.csv", f"missing {c} (raw)", k, how.get(c, "kept"))

    # -- rule 2: duplicate Record_ID, keep latest Load_Timestamp
    d["Load_Timestamp"] = pd.to_datetime(d["Load_Timestamp"], errors="coerce")
    dup = d.Record_ID.duplicated().sum()
    d = d.sort_values("Load_Timestamp").drop_duplicates("Record_ID", keep="last")
    rep.add("train.csv", "duplicate Record_ID (loaded twice)", dup, "kept latest Load_Timestamp")
    rep.stages["after_dedup"] = len(d)

    # -- rule 1: Date is authoritative, normalise formats
    raw_fmt_bad = ~d.Date.str.match(r"^\d{4}-\d{2}$")
    d["Date"] = d.Date.map(parse_month)
    rep.add("train.csv", "non-standard Date format", raw_fmt_bad.sum(), "parsed to YYYY-MM")
    # Date outside the extract window is a typo: fall back to Year/Month if those are in range
    oor = d.Date.notna() & ((d.Date < "2019-01") | (d.Date > "2026-10"))
    alt = pd.to_numeric(d.Year, errors="coerce").fillna(0).astype(int).astype(str) + "-" + \
        pd.to_numeric(d.Month, errors="coerce").fillna(0).astype(int).astype(str).str.zfill(2)
    alt_ok = alt.between("2019-01", "2026-10")
    d.loc[oor & alt_ok, "Date"] = alt[oor & alt_ok]
    d.loc[oor & ~alt_ok, "Date"] = np.nan
    rep.add("train.csv", "Date outside 2019-01..2026-10", oor.sum(), "replaced by Year/Month where valid, else dropped")
    unparsed = d.Date.isna().sum()
    rep.add("train.csv", "unparseable Date", unparsed, "dropped")
    d = d.dropna(subset=["Date"])
    ym = d.Date.str.split("-", expand=True).astype(int)
    mism = ((ym[0] != pd.to_numeric(d.Year, errors="coerce")) | (ym[1] != pd.to_numeric(d.Month, errors="coerce"))).sum()
    rep.add("train.csv", "Year/Month disagree with Date (after parsing)", mism, "Year/Month rebuilt from Date")
    d["Year"], d["Month"] = ym[0], ym[1]

    # -- labels
    bad_sku = (d.SKU_ID != d.SKU_ID.map(norm_sku)).sum()
    d["SKU_ID"] = d.SKU_ID.map(norm_sku)
    rep.add("train.csv", "malformed SKU_ID", bad_sku, "normalised to AAA-NNN")
    nomaster = ~d.SKU_ID.isin(sku.SKU_ID)
    rep.add("train.csv", "SKU_ID not in sku_master after normalising", nomaster.sum(), "dropped")
    d = d[~nomaster]

    ch = d.Sales_Channel.map(lambda s: CHANNELS.get(_key(s)))
    rep.add("train.csv", "inconsistent Sales_Channel labels", (ch != d.Sales_Channel).sum(), "mapped to 4 canonical values")
    d["Sales_Channel"] = ch
    reg = d.Region.map(lambda s: REGIONS.get(_key(s)) if pd.notna(s) else np.nan)
    rep.add("train.csv", "inconsistent Region labels", ((reg != d.Region) & d.Region.notna()).sum(), "mapped to 6 canonical values")
    d["Region"] = reg

    canon = list(test_customers)

    def fix_customer(s):
        k = re.sub(r"\binc\.?$", "", s.strip(), flags=re.I)
        k = re.sub(r"\s+", " ", k).strip().lower()
        low = {c.lower(): c for c in canon}
        if k in low:
            return low[k]
        m = difflib.get_close_matches(k, list(low), n=1, cutoff=0.8)
        return low[m[0]] if m else s

    cu = d.Customer_Name.map(fix_customer)
    rep.add("train.csv", "customer name typos/variants", (cu != d.Customer_Name).sum(), "fuzzy-matched to 12 canonical customers")
    rep.add("train.csv", "customer unresolved", (~cu.isin(canon)).sum(), "kept as is")
    d["Customer_Name"] = cu

    # -- master data wins for family / BU / description
    d = d.drop(columns=["Product_Family", "Business_Unit", "SKU_Description"]).merge(
        sku[["SKU_ID", "Product_Family", "Business_Unit", "SKU_Description"]], on="SKU_ID", how="left")

    # -- region missing: infer from (SKU, Customer) when that pair sells in a single region
    miss = d.Region.isna()
    pair = d.dropna(subset=["Region"]).groupby(["SKU_ID", "Customer_Name"]).Region.agg(lambda x: x.iloc[0] if x.nunique() == 1 else np.nan)
    fill = d[miss].join(pair.rename("r"), on=["SKU_ID", "Customer_Name"]).r
    d.loc[miss, "Region"] = fill
    rep.add("train.csv", "missing Region (after de-duplication)", miss.sum(), f"inferred from SKU+customer for {int(fill.notna().sum())}, rest dropped")
    rep.stages["after_dates_and_sku"] = len(d)
    d = d.dropna(subset=["Region"])
    rep.stages["after_region"] = len(d)

    # -- numeric columns
    d["Revenue_USD"] = pd.to_numeric(d.Revenue_USD, errors="coerce")
    dash = d.Units_Sold.str.strip().eq("-") & d.Revenue_USD.fillna(0).eq(0)
    rep.add("train.csv", "Units_Sold is '-' with zero revenue (accounting zero)", dash.sum(), "set to 0 (an explicit no-order month)")
    d["Units_Sold"] = pd.to_numeric(d.Units_Sold.str.replace(",", "", regex=False), errors="coerce")
    d.loc[dash, "Units_Sold"] = 0
    d["Unit_Price_USD"] = pd.to_numeric(d.Unit_Price_USD, errors="coerce")

    neg = d.Units_Sold < 0
    rep.add("train.csv", "negative Units_Sold (and Revenue)", neg.sum(), "sign error, abs() applied")
    d.loc[neg, ["Units_Sold", "Revenue_USD"]] = d.loc[neg, ["Units_Sold", "Revenue_USD"]].abs()

    # -- prices. Rule 4: one USD price per SKU in every region. Reference = median positive price of the
    #    SKU in that month across regions (this keeps the 2022-H2 surcharge); fallback SKU-year median.
    pos = d.Unit_Price_USD.where(d.Unit_Price_USD > 0)
    g_m = pos.groupby([d.SKU_ID, d.Date])
    ref_m = g_m.transform("median").where(g_m.transform("count") >= 3)
    ref = ref_m.fillna(pos.groupby([d.SKU_ID, d.Year]).transform("median"))
    ratio = d.Unit_Price_USD / ref
    scale_bad = (ratio > 5) | ((ratio < 0.2) & (d.Unit_Price_USD > 0))
    rep.add("train.csv", "price unit/scale error (x10 / x100 vs reference price)", scale_bad.sum(), "replaced by reference price")
    # Europe 2022-Q1: prices ~0.89 x the other regions = EUR booked as USD (EUR/USD ~1.12 at the time)
    fx = (d.Region == "Europe") & ratio.sub(0.893).abs().lt(0.01) & ~scale_bad
    rep.add("train.csv", "currency error: Europe price in EUR not USD (x0.89 of other regions)", fx.sum(),
            "converted to USD (reference price); revenue recomputed")
    other = ref_m.notna() & ratio.sub(1).abs().gt(0.01) & ~scale_bad & ~fx & (d.Unit_Price_USD > 0)
    rep.add("train.csv", "price differs >1% from other regions in the same month (rule 4)", other.sum(),
            "replaced by reference price")
    zero_bad = d.Unit_Price_USD.fillna(0) <= 0
    conv = zero_bad & (d.Units_Sold == 0)           # price 0 on a zero-order row is the ERP convention
    rep.add("train.csv", "price 0 on zero-order rows (ERP convention, not an error)", conv.sum(),
            "filled with reference price so the price column has no gaps (revenue stays 0)")
    rep.add("train.csv", "zero/missing Unit_Price_USD with units sold or units unknown", (zero_bad & ~conv).sum(),
            "replaced by reference price")
    fix = scale_bad | fx | other | zero_bad
    d.loc[fix, "Unit_Price_USD"] = ref[fix]

    # -- units vs revenue. q = revenue / (units x price) with the repaired price.
    #    q ~ 0.1 / 0.01: units are 10x / 100x too high (checked: those units are ~11x / ~118x the series median)
    #    q ~ 10: either units are 10x too low or revenue is 10x too high; decided per row by which units value
    #            is closer to the series median
    #    anything else: revenue is wrong, recomputed from units x price
    med_u = d.Units_Sold.where(d.Units_Sold > 0).groupby([d.SKU_ID, d.Region]).transform("median")
    q = d.Revenue_USD / (d.Units_Sold * d.Unit_Price_USD)
    alt = d.Revenue_USD / d.Unit_Price_USD
    units_hi = d.Units_Sold.gt(0) & (q.sub(0.1).abs().lt(0.005) | q.sub(0.01).abs().lt(0.0005))
    q10 = d.Units_Sold.gt(0) & q.sub(10).abs().lt(0.5)
    units_lo = q10 & (np.log(alt / med_u).abs() < np.log(d.Units_Sold / med_u).abs())
    rep.add("train.csv", "units 10x/100x too high (revenue/price consistent)", units_hi.sum(), "units = revenue / price")
    rep.add("train.csv", "units 10x too low (revenue/price consistent, closer to series median)", units_lo.sum(), "units = revenue / price")
    d.loc[units_hi | units_lo, "Units_Sold"] = alt[units_hi | units_lo].round()

    # missing units: back out from revenue / price where possible, else leave missing (not zero)
    mu = d.Units_Sold.isna()
    rec = mu & d.Revenue_USD.notna() & (d.Revenue_USD > 0) & (d.Unit_Price_USD > 0)
    d.loc[rec, "Units_Sold"] = alt[rec].round()
    rep.add("train.csv", "missing/non-numeric Units_Sold", mu.sum(), f"recovered {int(rec.sum())} from revenue/price, rest kept as missing (not zero)")

    implied = d.Units_Sold * d.Unit_Price_USD
    bad_rev = d.Units_Sold.notna() & ((d.Revenue_USD.isna()) | ((implied - d.Revenue_USD).abs() > 1.0 + 0.001 * implied))
    rep.add("train.csv", "revenue != units x price after the fixes above (incl. missing revenue)", bad_rev.sum(),
            "revenue recomputed = units x price")
    d["Revenue_USD"] = np.where(d.Units_Sold.notna(), implied.round(2), d.Revenue_USD)

    # lifecycle rules
    d = d.merge(sku[["SKU_ID", "Launch_Date", "EOL_Date"]], on="SKU_ID", how="left")
    pre = d.Date < d.Launch_Date
    post = d.EOL_Date.notna() & (d.Date > d.EOL_Date)
    rep.add("train.csv", "sales before launch / after EOL (rule 5)", (pre | post).sum(), "dropped")
    d = d[~(pre | post)].drop(columns=["Launch_Date", "EOL_Date"])
    rep.stages["after_lifecycle"] = len(d)

    # one row per Date-SKU-Region
    key = ["Date", "SKU_ID", "Region"]
    kd = d.duplicated(key, keep=False)
    rep.add("train.csv", "multiple rows for same Date-SKU-Region", kd.sum(), "latest Load_Timestamp kept")
    d = d.sort_values("Load_Timestamp").drop_duplicates(key, keep="last")
    d = d.sort_values(key).reset_index(drop=True)
    rep.stages["train_rows_clean"] = len(d)
    return d


def clean_macro(rep: Report):
    m = pd.read_csv(RAW / "macro_indicators.csv")
    n0 = len(m)
    m = m.drop(columns=["Year", "Month"])
    cols = [c for c in m.columns if c != "Date"]
    dup = m.Date.duplicated().sum()
    m = m.groupby("Date", as_index=False)[cols].mean()
    rep.add("macro_indicators.csv", "duplicate month", dup, "averaged")
    # Auto_Production_YoY_Pct: early rows are stored as fractions (-0.015) rather than percent
    a = m.Auto_Production_YoY_Pct
    frac = (a.abs() < 0.2) & (m.Date < "2020-02")
    rep.add("macro_indicators.csv", "Auto_Production_YoY_Pct stored as fraction not percent", frac.sum(), "x100")
    m.loc[frac, "Auto_Production_YoY_Pct"] *= 100
    # decimal-place slips: |z| vs rolling median
    for c in cols:
        med = m[c].rolling(7, center=True, min_periods=3).median()
        slip = (m[c] / med).round(2).isin([0.1, 10.0])
        if slip.any():
            rep.add("macro_indicators.csv", f"{c} decimal slip", slip.sum(), "x10 / /10 to match neighbours")
            m.loc[slip, c] = m.loc[slip, c] * np.where(m.loc[slip, c] < med[slip], 10, 0.1)
    nulls = m[cols].isna().sum().sum()
    m[cols] = m[cols].interpolate(limit_direction="both")
    rep.add("macro_indicators.csv", "missing indicator values", nulls, "linear interpolation")
    m.insert(1, "Year", m.Date.str[:4].astype(int))
    m.insert(2, "Month", m.Date.str[5:].astype(int))
    return m


def clean_stock(rep: Report, sku):
    s = pd.read_csv(RAW / "inventory_stockouts.csv")
    n = len(s)
    s["Date"] = s.Date.map(parse_month)
    s["SKU_ID"] = s.SKU_ID.map(norm_sku)
    s["Region"] = s.Region.map(lambda x: REGIONS.get(_key(x), x))
    s = s.drop_duplicates(["Date", "SKU_ID", "Region"], keep="last")
    chk = s.Requested_Units + s.Carried_In_Units - s.Shipped_Units - s.Backordered_Units - s.Lost_Units
    rep.add("inventory_stockouts.csv", "Lost_Units identity violated", (chk != 0).sum(), "Lost_Units recomputed")
    s["Lost_Units"] = (s.Requested_Units + s.Carried_In_Units - s.Shipped_Units - s.Backordered_Units).clip(lower=0)
    rep.add("inventory_stockouts.csv", "duplicate keys", n - len(s), "dropped")
    return s


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = Report()
    sku = pd.read_csv(RAW / "sku_master.csv", dtype=str)
    test = pd.read_csv(RAW / "test.csv", dtype=str)
    sku["SKU_ID"] = sku.SKU_ID.map(norm_sku)
    hist = clean_train(rep, sku, sorted(test.Customer_Name.unique()))
    rep.after = profile_train(hist)
    raw_macro = pd.read_csv(RAW / "macro_indicators.csv")
    macro = clean_macro(rep)
    for k, b, a in [("Macro: months", len(raw_macro), len(macro)),
                    ("Macro: duplicate months", int(raw_macro.Date.duplicated().sum()), int(macro.Date.duplicated().sum())),
                    ("Macro: missing values", int(raw_macro.isna().sum().sum()), int(macro.isna().sum().sum()))]:
        rep.before[k], rep.after[k] = b, a
    stock = clean_stock(rep, sku)
    hist.to_parquet(OUT / "history_clean.parquet", index=False)
    macro.to_parquet(OUT / "macro_clean.parquet", index=False)
    stock.to_parquet(OUT / "stockouts_clean.parquet", index=False)
    sku.to_parquet(OUT / "sku_master.parquet", index=False)
    pd.read_csv(RAW / "events_calendar.csv").to_parquet(OUT / "events_calendar.parquet", index=False)  # for the dashboard
    rep.save()
    print(pd.DataFrame(rep.issues).to_string())
    print(rep.stages)


if __name__ == "__main__":
    main()
