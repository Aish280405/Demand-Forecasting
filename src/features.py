"""Panel + feature construction for the direct multi-horizon model.

Panel: one row per (SKU, Region) series that appears in test.csv, monthly grid 2019-01..2028-05.
Samples: (series, origin month o, horizon h) -> predict demand in month o+h.
All lag features use information up to and including the origin only (no leakage).
"""
import re
import warnings

import numpy as np
import pandas as pd

from src.clean import OUT, RAW, norm_sku

warnings.filterwarnings("ignore", message="Mean of empty slice")       # all-NaN windows are expected
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")

MONTHS = pd.period_range("2019-01", "2028-05", freq="M")
M = [str(p) for p in MONTHS]
IDX = {m: i for i, m in enumerate(M)}
LAST_HIST = IDX["2026-10"]          # 93
H = 19
STATIC = ["Product_Family", "Region", "Sales_Channel", "Customer_Name", "Powertrain_Application", "Size_Class"]
MACRO = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days", "Raw_Material_Cost_Index",
         "New_Vehicle_Orders_Index", "Industrial_Util_Rate_Pct", "Fuel_Price_Index", "EV_Adoption_Index"]
MACRO_LAG = 3
# Momentum features (log growth ratios at the origin). Added for the EV over-forecast: EV demand grew
# until 2024-H2 and then went flat, and without a "segment has stopped growing" signal the model kept
# extrapolating the age ramp-up. pt_* = powertrain segment, fam_* = product family, yoy12 = the series itself.
MOMENTUM = ["pt_g6", "pt_yoy", "fam_yoy", "yoy12"]


def load_panel():
    """Return meta (one row per series), U (observed demand, NaN = no row), calendar event matrices."""
    h = pd.read_parquet(OUT / "history_final.parquet")
    sku = pd.read_parquet(OUT / "sku_master.parquet")
    test = pd.read_csv(RAW / "test.csv", dtype=str)
    test["SKU_ID"] = test.SKU_ID.map(norm_sku)
    meta = (test.groupby(["SKU_ID", "Region"])
            .agg(Product_Family=("Product_Family", "first"), Sales_Channel=("Sales_Channel", lambda x: x.mode()[0]),
                 Customer_Name=("Customer_Name", lambda x: x.mode()[0]), n_test=("Date", "size"))
            .reset_index().merge(sku[["SKU_ID", "Powertrain_Application", "Size_Class", "Launch_Date", "EOL_Date", "Replaces_SKU",
                                      "Lifecycle_Status"]], on="SKU_ID", how="left"))
    sid = {k: i for i, k in enumerate(zip(meta.SKU_ID, meta.Region))}
    # target: unconstrained demand, spikes capped (one-off orders are not repeatable)
    y = h.Units_Unconstrained.copy()
    spike = h.Anomaly_Type == "one_off_order"
    y[spike] = np.minimum(h.Units_Clean[spike], 3 * h.Level[spike])
    U = np.full((len(meta), len(M)), np.nan)
    key = pd.Series(list(zip(h.SKU_ID, h.Region))).map(sid)
    ok = key.notna().values
    U[key[ok].astype(int).values, h.Date.map(IDX).values[ok]] = y.values[ok]
    return meta, U, h


def macro_matrix():
    m = pd.read_parquet(OUT / "macro_clean.parquet").set_index("Date").loc[M, MACRO]
    return m.values.astype(float)


def event_matrices(meta):
    """Boolean/real matrices [S, T] built from events_calendar.csv (includes events in the forecast window)."""
    ev = pd.read_csv(RAW / "events_calendar.csv")
    S, T = len(meta), len(M)
    E = {k: np.zeros((S, T), dtype=np.float32) for k in
         ["ev_disrupt", "ev_supply", "ev_system", "ev_cust_down", "ev_cust_up", "ev_logistics", "ev_holiday",
          "price_hike", "price_hike_next", "surcharge"]}

    def span(e):
        a = IDX.get(e.Start_Date[:7])
        b = IDX.get(str(e.End_Date)[:7]) if pd.notna(e.End_Date) else T - 1
        return a, b

    for _, e in ev.iterrows():
        a, b = span(e)
        if a is None:
            continue
        b = T - 1 if b is None else b
        t = e.Event_Type
        if e.Scope_Type == "Region":
            rows = (meta.Region == e.Scope_Value).values
        elif e.Scope_Type == "Product_Family":
            rows = (meta.Product_Family == e.Scope_Value).values
        elif e.Scope_Type == "Channel":
            rows = (meta.Sales_Channel == e.Scope_Value).values
        elif e.Scope_Type == "Customer":
            c, r = [x.strip() for x in e.Scope_Value.split("|")]
            rows = ((meta.Customer_Name == c) & (meta.Region == r)).values
        else:
            rows = np.ones(S, bool)
        if t == "Disruption":
            E["ev_disrupt"][rows, a:min(b + 3, T)] = 1          # window + 2 months recovery
        elif t == "Supply Constraint":
            E["ev_supply"][rows, a:b + 1] = 1
        elif t == "System":
            E["ev_system"][rows, a:b + 1] = 1
        elif t == "Customer Event":
            d = e.Description.lower()
            key = "ev_cust_up" if "increase" in d else "ev_cust_down"
            E[key][rows, a:b + 1] = 1
        elif t == "Logistics":
            E["ev_logistics"][rows, a:b + 1] = 1
        elif t == "Holiday":
            E["ev_holiday"][rows, a:b + 1] = 1
        elif t == "Price Change":
            pct = re.search(r"(\d+(?:\.\d+)?)%", e.Description)
            pct = float(pct[1]) if pct else 0.0
            if "temporary" in e.Description.lower():
                E["surcharge"][rows, a:b + 1] = pct
            else:
                E["price_hike"][rows, a] = pct
                if a > 0:
                    E["price_hike_next"][rows, a - 1] = pct      # month before the hike (pre-buy window)
    return E


def intermittency_profile(U, last=36):
    """Syntetos-Boylan classes from the last `last` observed months of the history."""
    rows = []
    for i in range(U.shape[0]):
        x = U[i, LAST_HIST - last + 1:LAST_HIST + 1]
        x = x[~np.isnan(x)]
        nz = x[x > 0]
        if len(nz) == 0:
            rows.append((np.inf, np.nan, "no_demand"))
            continue
        adi = len(x) / len(nz)
        cv2 = (nz.std() / nz.mean()) ** 2
        cls = ("smooth" if cv2 < 0.49 else "erratic") if adi < 1.32 else ("intermittent" if cv2 < 0.49 else "lumpy")
        rows.append((adi, cv2, cls))
    return pd.DataFrame(rows, columns=["ADI", "CV2", "Intermittency"])


def _group_growth(U, groups, a, b):
    """log(sum over window a / sum over window b) per group, using series observed in both windows."""
    A = np.nansum(U[:, a[0]:a[1]], axis=1)
    B = np.nansum(U[:, b[0]:b[1]], axis=1)
    both = (~np.isnan(U[:, a[0]:a[1]])).any(axis=1) & (~np.isnan(U[:, b[0]:b[1]])).any(axis=1)
    out = np.full(U.shape[0], np.nan)
    for g in pd.unique(groups):
        m = groups == g
        if B[m & both].sum() > 0 and A[m & both].sum() > 0:
            out[m] = np.log(A[m & both].sum() / B[m & both].sum())
    return out


def build_samples(meta, U, MAC, E, origins, with_target=True):
    """Stack samples for every (origin, horizon). Returns DataFrame; columns 'scale','y','origin','h','row' included."""
    S = len(meta)
    cats = {c: meta[c].astype("category").cat.codes.values for c in STATIC}
    launch = meta.Launch_Date.map(IDX).fillna(-999).values
    eol = meta.EOL_Date.map(IDX).values.astype(float)
    frames = []
    for o in origins:
        win = U[:, max(0, o - 23):o + 1]
        w12 = U[:, max(0, o - 11):o + 1]
        with np.errstate(all="ignore"):
            scale = np.nanmean(w12, axis=1)
            scale = np.where(np.isnan(scale), np.nanmean(win, axis=1), scale)
        valid = ~np.isnan(scale)
        scale = np.maximum(scale, 1.0)
        lag = [U[:, o - k] / scale if o - k >= 0 else np.full(S, np.nan) for k in range(12)]
        with np.errstate(all="ignore"):
            mean3 = np.nanmean(U[:, o - 2:o + 1], axis=1) / scale
            mean6 = np.nanmean(U[:, o - 5:o + 1], axis=1) / scale
            std12 = np.nanstd(w12, axis=1) / scale
            mean24 = np.nanmean(win, axis=1) / scale
            nz12 = np.nanmean((w12 > 0).astype(float) + 0 * w12, axis=1)
            fill12 = np.mean(~np.isnan(w12), axis=1)
        pt, fam = meta.Powertrain_Application.values, meta.Product_Family.values
        last6, prev6 = (o - 5, o + 1), (o - 11, o - 5)
        last12, prev12 = (o - 11, o + 1), (max(0, o - 23), o - 11)
        momentum = {
            "pt_g6": _group_growth(U, pt, last6, prev6),
            "pt_yoy": _group_growth(U, pt, last12, prev12),
            "fam_yoy": _group_growth(U, fam, last12, prev12),
        }
        with np.errstate(all="ignore"):
            a12, p12 = np.nanmean(U[:, last12[0]:last12[1]], axis=1), np.nanmean(U[:, prev12[0]:prev12[1]], axis=1)
            momentum["yoy12"] = np.clip(np.log((a12 + 1) / (p12 + 1)), -3, 3)
        pos = np.where(np.nan_to_num(w12) > 0, np.arange(w12.shape[1]), -1)
        since_nz = w12.shape[1] - 1 - pos.max(axis=1)
        for h in range(1, H + 1):
            t = o + h
            if t >= len(M):
                break
            seas_idx = t - 12 * int(np.ceil(h / 12))
            seas = U[:, seas_idx] / scale if seas_idx >= 0 else np.full(S, np.nan)
            seas2 = U[:, seas_idx - 12] / scale if seas_idx - 12 >= 0 else np.full(S, np.nan)
            d = {
                "row": np.arange(S), "origin": o, "h": h, "t": t, "scale": scale, "valid": valid,
                "log_scale": np.log1p(scale), "month": (t % 12) + 1, "origin_month": (o % 12) + 1,
                "seas_lag": seas, "seas_lag2": seas2,
                "mean3": mean3, "mean6": mean6, "mean24": mean24, "std12": std12, "nz12": nz12, "fill12": fill12,
                "since_nz": since_nz, "trend": mean3 / np.where(mean24 > 0, mean24, np.nan),
                "age": t - launch, "to_eol": eol - t,
            }
            for k in range(12):
                d[f"lag{k}"] = lag[k]
            d.update(momentum)
            for c in STATIC:
                d[c] = cats[c]
            for j, name in enumerate(MACRO):
                d["m_" + name] = np.full(S, MAC[t - MACRO_LAG, j])
                d["md_" + name] = np.full(S, MAC[t - MACRO_LAG, j] - MAC[o, j])
            for k, v in E.items():
                d[k] = v[:, t]
            if with_target and t <= LAST_HIST:
                d["y"] = U[:, t] / scale
            else:
                d["y"] = np.full(S, np.nan)
            frames.append(pd.DataFrame(d))
    X = pd.concat(frames, ignore_index=True)
    return X[X.valid].drop(columns="valid").reset_index(drop=True)


FEATURES = None


def feature_names(X):
    # ev_system: system events (ERP migration, CRM upgrade) are data events, not demand events. The ERP loss
    # is already corrected in the target, so as a feature it only taught the model a spurious effect that
    # fired for every series in 2025-02 (CRM upgrade) and caused a +26% over-forecast that month.
    drop = {"row", "origin", "t", "scale", "y", "ev_system"}
    return [c for c in X.columns if c not in drop]
