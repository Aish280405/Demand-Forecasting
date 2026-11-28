"""Backtest + final forecast.  Run:  python -m src.forecast

Models
  seasonal_naive : same month last year (falls back to trailing 12-month mean)
  moving_average : trailing 12-month mean, flat
  lgbm           : global LightGBM, direct multi-horizon, targets scaled by series level
  lgbm_p10/p90   : quantile LightGBM for the uncertainty band
Backtest: rolling origins 2024-03, 2024-09, 2025-03, each a full 19-month horizon, trained only on
samples whose target month <= origin (no leakage).
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import features as F
from src.clean import OUT, REPORT, ROOT

MODELS = ROOT / "models"

BT_ORIGINS = [F.IDX["2024-03"], F.IDX["2024-09"], F.IDX["2025-03"]]
PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=100, subsample=0.7,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=-1)
CATS = F.STATIC
# L1 targets the median, which is what WAPE rewards. In src.experiments it gives WAPE 0.289 / bias
# +0.3% versus 0.306 / +6.8% for squared error.
POINT_OBJECTIVE = "regression_l1"


def fit(X, feats, objective="regression", alpha=None):
    p = dict(PARAMS, objective=objective)
    if alpha is not None:
        p["alpha"] = alpha
    m = lgb.LGBMRegressor(**p)
    m.fit(X[feats], X.y, sample_weight=X.scale.clip(upper=X.scale.quantile(0.99)), categorical_feature=CATS)
    return m


def baselines(X):
    return {
        "seasonal_naive": np.where(X.seas_lag.notna(), X.seas_lag, 1.0) * X.scale,
        "moving_average": X.scale.values,
    }


def wape_bias(a, f):
    s = a.sum()
    return pd.Series({"WAPE": np.abs(a - f).sum() / s, "Bias": (f - a).sum() / s, "Actual": s})


def main():
    meta, U, _ = F.load_panel()
    MAC, E = F.macro_matrix(), F.event_matrices(meta)
    prof = F.intermittency_profile(U)
    meta = pd.concat([meta, prof], axis=1)
    meta.to_parquet(OUT / "series_profile.parquet", index=False)

    train_origins = list(range(23, F.LAST_HIST, 3))
    Xall = F.build_samples(meta, U, MAC, E, sorted(set(train_origins + BT_ORIGINS)))
    feats = F.feature_names(Xall)
    print("samples", Xall.shape, "features", len(feats))

    # ---------------- rolling-origin backtest
    res = []
    for o in BT_ORIGINS:
        te = Xall[(Xall.origin == o) & Xall.y.notna()].copy()
        tr = Xall[(Xall.t <= o) & Xall.y.notna() & (Xall.origin < o)]
        mdl = fit(tr, feats, POINT_OBJECTIVE)
        te["lgbm"] = np.clip(mdl.predict(te[feats]), 0, None) * te.scale
        for k, v in baselines(te).items():
            te[k] = v
        te["actual"] = te.y * te.scale
        res.append(te[["row", "origin", "h", "t", "actual", "lgbm", "seasonal_naive", "moving_average"]])
        print("backtest origin", F.M[o], "train", len(tr), "test", len(te))
    bt = pd.concat(res, ignore_index=True)
    bt = bt.join(meta[["SKU_ID", "Region", "Product_Family", "Sales_Channel", "Customer_Name", "Intermittency"]], on="row")
    bt["Month"] = bt.t.map(lambda i: F.M[i])
    bt.drop(columns=["row"]).to_parquet(OUT / "backtest.parquet", index=False)

    rows = []
    models = ["seasonal_naive", "moving_average", "lgbm"]
    for m in models:
        for dim in [None, "Product_Family", "Region", "h", "origin", "Intermittency"]:
            g = [(None, bt)] if dim is None else bt.groupby(dim)
            for k, d in g:
                r = wape_bias(d.actual, d[m])
                rows.append({"model": m, "dimension": dim or "overall", "value": k if dim else "all", **r})
    metrics = pd.DataFrame(rows)
    REPORT.mkdir(exist_ok=True, parents=True)
    metrics.to_csv(REPORT / "backtest_metrics.csv", index=False)
    print(metrics[metrics.dimension == "overall"].round(3).to_string())
    print(metrics[(metrics.dimension == "Product_Family") & (metrics.model == "lgbm")].round(3).to_string())

    # ---------------- final fit and forecast from origin 2026-10
    o = F.LAST_HIST
    tr = Xall[Xall.y.notna()]
    fc = F.build_samples(meta, U, MAC, E, [o], with_target=False)
    point = fit(tr, feats, POINT_OBJECTIVE)
    p10 = fit(tr, feats, "quantile", 0.1)
    p90 = fit(tr, feats, "quantile", 0.9)
    q = np.column_stack([np.clip(m.predict(fc[feats]), 0, None) for m in (p10, point, p90)])
    q.sort(axis=1)
    q = q * fc.scale.values[:, None]
    out = fc[["row", "h", "t"]].copy()
    out["P10"], out["P50"], out["P90"] = q[:, 0], q[:, 1], q[:, 2]
    out = out.join(meta[["SKU_ID", "Region", "Product_Family", "Sales_Channel", "Customer_Name", "Intermittency"]], on="row")
    out["Date"] = out.t.map(lambda i: F.M[i])
    out.drop(columns=["row", "t"]).to_parquet(OUT / "forecast_raw.parquet", index=False)

    # artefacts for the dashboard what-if view: the P50 model and the exact feature rows it predicted on
    MODELS.mkdir(exist_ok=True)
    point.booster_.save_model(str(MODELS / "lgbm_p50.txt"))
    wf = fc[["t", "scale"] + feats].copy()          # 'h' is already one of the features
    wf["SKU_ID"] = meta.SKU_ID.values[fc.row.values]
    wf["Region_name"] = meta.Region.values[fc.row.values]
    wf["Date"] = wf.t.map(lambda i: F.M[i])
    wf.to_parquet(OUT / "forecast_features.parquet", index=False)
    with open(MODELS / "features.json", "w") as f:
        json.dump({"features": feats, "macro_lag": F.MACRO_LAG, "last_hist": F.M[F.LAST_HIST]}, f)

    imp = pd.Series(point.feature_importances_, feats).sort_values(ascending=False)
    imp.head(25).to_csv(REPORT / "feature_importance.csv")
    print(imp.head(12))


if __name__ == "__main__":
    main()
