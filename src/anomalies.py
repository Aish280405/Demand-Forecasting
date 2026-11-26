"""Anomaly detection + unconstrained demand.  Run:  python -m src.anomalies

Input : data/processed/history_clean.parquet, stockouts_clean.parquet
Output: data/processed/history_final.parquet  (adds Units_Clean, Units_Unconstrained, Anomaly_Type)
        reports/anomaly_register.csv
Every flagged row gets a type, a reason and an action. Errors are fixed; real events are kept
(and modelled via features) or, for one-off orders, capped for training.
"""
import numpy as np
import pandas as pd

from src.clean import OUT, RAW, REPORT

WINDOW = 6  # months each side for the local level


def local_level(u):
    """Median of non-zero months within +-WINDOW, excluding the month itself."""
    n = len(u)
    out = np.full(n, np.nan)
    for i in range(n):
        w = np.concatenate([u[max(0, i - WINDOW):i], u[i + 1:i + 1 + WINDOW]])
        w = w[(w > 0) & ~np.isnan(w)]
        if len(w) >= 3:
            out[i] = np.median(w)
    return out


def main():
    h = pd.read_parquet(OUT / "history_clean.parquet")
    st = pd.read_parquet(OUT / "stockouts_clean.parquet")
    h["Units_Clean"] = h.Units_Sold
    h["Anomaly_Type"] = ""
    h["Anomaly_Reason"] = ""
    h["Anomaly_Action"] = ""
    reg = []

    def flag(mask, typ, reason, action):
        idx = h.index[mask & (h.Anomaly_Type == "")]
        h.loc[idx, ["Anomaly_Type", "Anomaly_Reason", "Anomaly_Action"]] = [typ, reason, action]

    # ---- 1. stockout-file reconciliation (reference data vs transactions)
    h = h.merge(st[["Date", "SKU_ID", "Region", "Requested_Units", "Shipped_Units", "Lost_Units", "Reason"]],
                on=["Date", "SKU_ID", "Region"], how="left")
    in_st = h.Requested_Units.notna()
    mism = in_st & (h.Units_Sold.fillna(-1) != h.Shipped_Units)
    h.loc[mism, "Units_Clean"] = h.loc[mism, "Shipped_Units"]
    flag(mism, "units_error", "Units_Sold disagrees with Shipped_Units in stockout file (unit/scale error or missing)",
         "corrected to Shipped_Units")

    # ---- 2. local level per series, scale errors, spikes, drops
    h = h.sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)
    h["_p"] = pd.PeriodIndex(h.Date, freq="M").astype("int64")
    level = np.full(len(h), np.nan)
    for _, g in h.groupby(["SKU_ID", "Region"], sort=False):
        full = np.full(g._p.max() - g._p.min() + 1, np.nan)
        pos = (g._p - g._p.min()).values
        full[pos] = g.Units_Clean.values
        level[g.index.values] = local_level(full)[pos]
    h["Level"] = level
    r = h.Units_Clean / h.Level
    lr = np.log10(r.where(r > 0))
    near_pow = (lr - lr.round()).abs() < 0.06
    scale = (r >= 8) & near_pow & lr.round().isin([1, 2]) & ~in_st
    flag(scale, "units_error", "Units are ~10x/100x the series level (decimal/unit slip)", "divided by 10 or 100")
    h.loc[scale, "Units_Clean"] = (h.Units_Clean / 10 ** lr.round()).where(scale, h.Units_Clean).round()[scale]

    r = h.Units_Clean / h.Level
    spike = (r > 3.5) & (h.Units_Clean - h.Level > 30) & h.Level.notna()
    flag(spike, "one_off_order", "Order > 3.5x local level, not a scale slip (likely a real one-off order)",
         "kept in history, capped at 3x level in the model target (src.features.load_panel)")

    in_st = h.Requested_Units.notna()          # recompute: h was re-sorted above
    ym = h.Date
    low = (r < 0.6) & h.Level.notna()
    h["_uplift"] = False
    h["_base"] = np.nan

    # ---- 3. events from events_calendar.csv
    # 3a. COVID lockdowns: per-region window from the calendar (+2 months recovery). Real: keep + model.
    ev = pd.read_csv(RAW / "events_calendar.csv")
    for _, e in ev[(ev.Event_Type == "Disruption") & (ev.Scope_Type == "Region")].iterrows():
        end = (pd.Period(e.End_Date[:7], "M") + 2).strftime("%Y-%m")
        flag(low & (h.Region == e.Scope_Value) & ym.between(e.Start_Date[:7], end), "disruption",
             f"{e.Event_ID}: {e.Description} ({e.Scope_Value}, window +2m recovery)",
             "real event: kept, modelled as event feature")
    # 3b. ERP migration LatAm 2023-03..05: transactions lost in migration = DATA ERROR, not demand
    erp = low & (h.Region == "Latin America") & ym.between("2023-03", "2023-05")
    flag(erp, "erp_migration_loss", "EV-033: ERP migration in Latin America, some transactions not migrated (not real demand)",
         "error: uplifted to local level")
    h.loc[erp & (h.Anomaly_Type == "erp_migration_loss"), "_uplift"] = True
    # 3c. Customer / channel events: real, keep and model
    flag(low & (h.Customer_Name == "Nexon Motor Group") & (h.Region == "Europe") & ym.between("2023-10", "2023-11"),
         "customer_event", "Labour strike at Nexon European plants", "real event: kept, modelled")
    flag(low & (h.Sales_Channel == "Export") & h.Region.isin(["Europe", "Middle East & Africa"]) & ym.between("2024-01", "2024-03"),
         "logistics_disruption", "Red Sea shipping disruption delays export shipments", "real event: kept, modelled")
    flag((h.Customer_Name == "Helios Auto Parts") & (h.Region == "India") & (ym == "2025-09"),
         "structural_break", "Helios commissions second Indian assembly line (permanent capacity increase)",
         "real level shift: kept, level feature from 2025-09")
    # 3d. Chip shortage hits Electrical Assemblies 2021-03..2022-09. Baseline = series level before the shortage.
    pre = h[ym.between("2020-09", "2021-02")].groupby(["SKU_ID", "Region"]).Units_Clean.apply(lambda x: x[x > 0].median())
    h["_base"] = pd.MultiIndex.from_frame(h[["SKU_ID", "Region"]]).map(pre)
    chip = (h.Product_Family == "Electrical Assemblies") & ym.between("2021-03", "2022-09") & ~in_st & \
        (h.Units_Clean < 0.6 * h._base) & h._base.notna()
    flag(chip, "possible_stockout", "Electrical Assemblies chip shortage (EV-019), month not in stockout file (file is incomplete)",
         "demand uplifted to pre-shortage level")
    h.loc[chip & (h.Anomaly_Type == "possible_stockout"), "_uplift"] = True
    h.loc[chip, "Level"] = h.loc[chip, "_base"]

    # ---- 4. missing values
    miss = h.Units_Clean.isna()
    flag(miss, "missing_units", "Units_Sold missing and not recoverable from revenue/price",
         "left missing (not zero); skipped as a training target and by NaN-aware lag/rolling features")

    # ---- 5. early buying: price rise of ~9% announced 2022-11-15 for 1 Jan 2023 (EV-029)
    flag(ym.isin(["2022-11", "2022-12"]) & (r > 1.3) & h.Level.notna(), "pre_buy",
         "Demand pulled forward ahead of announced 9% price increase (EV-029)",
         "real event: kept; December pre-buy modelled by price_hike_next feature, November announcement month is not")

    # ---- unconstrained demand
    d = h.Units_Clean.copy()
    d[in_st] = h.loc[in_st, "Requested_Units"]                       # known stockouts: true requested demand
    up = h._uplift & ~in_st
    d[up] = np.where(h.Anomaly_Type[up] == "possible_stockout", h._base[up], h.Level[up]).round()  # estimates
    h["Units_Unconstrained"] = d
    h["Is_Stockout"] = in_st

    keep = h.Anomaly_Type != ""
    register = h.loc[keep, ["Date", "SKU_ID", "Region", "Customer_Name", "Product_Family", "Units_Sold", "Units_Clean",
                            "Units_Unconstrained", "Level", "Anomaly_Type", "Anomaly_Reason", "Anomaly_Action"]].copy()
    stock_rows = h.loc[in_st & ~keep, ["Date", "SKU_ID", "Region", "Customer_Name", "Product_Family", "Units_Sold",
                                       "Units_Clean", "Units_Unconstrained", "Level", "Reason"]].copy()
    stock_rows["Anomaly_Type"] = "stockout"
    stock_rows["Anomaly_Reason"] = "Listed in inventory_stockouts: " + stock_rows.Reason.astype(str)
    stock_rows["Anomaly_Action"] = "replaced by Requested_Units (unconstrained demand)"
    register = pd.concat([register, stock_rows.drop(columns="Reason")]).sort_values(["Date", "SKU_ID", "Region"])
    REPORT.mkdir(exist_ok=True, parents=True)
    register.to_csv(REPORT / "anomaly_register.csv", index=False)

    h = h.drop(columns=["_p", "_uplift", "_base", "Shipped_Units", "Requested_Units", "Lost_Units", "Reason"])
    h.to_parquet(OUT / "history_final.parquet", index=False)
    print(register.Anomaly_Type.value_counts())
    print("units clean total", h.Units_Clean.sum(), "| unconstrained total", h.Units_Unconstrained.sum())


if __name__ == "__main__":
    main()
