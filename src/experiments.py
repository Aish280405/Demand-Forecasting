"""Model variants on the same rolling-origin backtest.  Run:  python -m src.experiments

Each variant is trained per origin exactly like src.forecast (no leakage). Results go to
reports/model_experiments.csv. Scores are given twice: on all rows, and on rows whose actual is
observed data (excluding months where unconstrained demand is my own estimate).
"""
import numpy as np
import pandas as pd

from src import features as F
from src.clean import OUT, REPORT
from src.forecast import BT_ORIGINS, fit

ESTIMATED = {"possible_stockout", "erp_migration_loss", "one_off_order"}


def variants(feats):
    macro = [c for c in feats if c.startswith(("m_", "md_"))]
    nomacro = [c for c in feats if c not in macro]
    return {
        "base (L2, all features)": (feats, "regression"),
        "L1 loss": (feats, "regression_l1"),
        "no macro": (nomacro, "regression"),
        "no macro, L1": (nomacro, "regression_l1"),
        "no macro, no age, L1": ([c for c in nomacro if c != "age"], "regression_l1"),
    }


def score(d, col):
    a = d.actual
    return np.abs(a - d[col]).sum() / a.sum(), (d[col] - a).sum() / a.sum()


def main():
    meta, U, _ = F.load_panel()
    MAC, E = F.macro_matrix(), F.event_matrices(meta)
    train_origins = list(range(23, F.LAST_HIST, 3))
    X = F.build_samples(meta, U, MAC, E, sorted(set(train_origins + BT_ORIGINS)))
    feats = F.feature_names(X)

    h = pd.read_parquet(OUT / "history_final.parquet")
    est = set(zip(h.Date[h.Anomaly_Type.isin(ESTIMATED)], h.SKU_ID[h.Anomaly_Type.isin(ESTIMATED)],
                  h.Region[h.Anomaly_Type.isin(ESTIMATED)]))
    keys = meta[["SKU_ID", "Region"]].rename(columns={"Region": "Region_name"})  # X already has a coded Region

    preds = []
    for o in BT_ORIGINS:
        te = X[(X.origin == o) & X.y.notna()].copy()
        tr = X[(X.t <= o) & X.y.notna() & (X.origin < o)]
        te["actual"] = te.y * te.scale
        te["seasonal_naive"] = np.where(te.seas_lag.notna(), te.seas_lag, 1.0) * te.scale
        for name, (fs, obj) in variants(feats).items():
            te[name] = np.clip(fit(tr, fs, obj).predict(te[fs]), 0, None) * te.scale
            print(F.M[o], name, "done", flush=True)
        preds.append(te)
    bt = pd.concat(preds, ignore_index=True)
    bt = bt.join(keys, on="row")
    bt["Month"] = bt.t.map(lambda i: F.M[i])
    bt["estimated"] = [k in est for k in zip(bt.Month, bt.SKU_ID, bt.Region_name)]
    names = list(variants(feats))
    for n in names:                                   # equal blend with the seasonal naive
        bt[f"{n} + seasonal naive"] = 0.5 * bt[n] + 0.5 * bt.seasonal_naive

    rows = []
    for col in ["seasonal_naive"] + names + [f"{n} + seasonal naive" for n in names]:
        w, b = score(bt, col)
        wo, bo = score(bt[~bt.estimated], col)
        per = [score(bt[bt.origin == o], col)[1] for o in BT_ORIGINS]
        rows.append({"model": col, "WAPE": w, "Bias": b, "WAPE_observed_only": wo, "Bias_observed_only": bo,
                     **{f"Bias_origin_{F.M[o]}": p for o, p in zip(BT_ORIGINS, per)}})
    res = pd.DataFrame(rows).sort_values("WAPE")
    res.to_csv(REPORT / "model_experiments.csv", index=False)
    print("rows with estimated actuals:", int(bt.estimated.sum()), "of", len(bt))
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
