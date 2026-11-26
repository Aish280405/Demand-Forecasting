"""Turn raw model output into the final forecast + submission.  Run:  python -m src.make_submission

Rules applied on top of the model
  * EOL: no demand after an SKU's EOL_Date (business rule 5).
  * Planned launches with no history: inherit the forecast of Replaces_SKU in the same region and ramp up
    over 4 months (40/60/80/100%); fall back to the predecessor's mean over regions, then to the
    family-region mean. Bands are widened (P10 x0.7, P90 x1.3) because there is no history.
  * Point forecast = P50, rounded to a non-negative integer.
"""
import numpy as np
import pandas as pd

from src.clean import OUT, RAW, REPORT, norm_sku

RAMP = [0.4, 0.6, 0.8]


def main():
    f = pd.read_parquet(OUT / "forecast_raw.parquet")
    sku = pd.read_parquet(OUT / "sku_master.parquet")
    test = pd.read_csv(RAW / "test.csv", dtype=str)
    test["SKU_ID"] = test.SKU_ID.map(norm_sku)
    k = test.merge(f[["Date", "SKU_ID", "Region", "P10", "P50", "P90", "Intermittency"]],
                   on=["Date", "SKU_ID", "Region"], how="left")
    k["Source"] = np.where(k.P50.notna(), "model", "")
    k = k.merge(sku[["SKU_ID", "Launch_Date", "EOL_Date", "Replaces_SKU"]], on="SKU_ID", how="left")

    # ---- planned launches / SKUs without history
    miss = k.P50.isna()
    by_key = f.set_index(["Date", "SKU_ID", "Region"])[["P10", "P50", "P90"]]
    by_sku = f.groupby(["Date", "SKU_ID"])[["P10", "P50", "P90"]].mean()
    by_fam = f.merge(sku[["SKU_ID"]], on="SKU_ID").groupby(["Date", "Region", "Product_Family"])[["P10", "P50", "P90"]].mean()
    for i in k.index[miss]:
        r = k.loc[i]
        age = (pd.Period(r.Date, "M") - pd.Period(r.Launch_Date, "M")).n
        ramp = RAMP[age] if 0 <= age < len(RAMP) else 1.0
        base, src = None, ""
        if pd.notna(r.Replaces_SKU):
            if (r.Date, r.Replaces_SKU, r.Region) in by_key.index:
                base, src = by_key.loc[(r.Date, r.Replaces_SKU, r.Region)], "launch: predecessor same region"
            elif (r.Date, r.Replaces_SKU) in by_sku.index:
                base, src = by_sku.loc[(r.Date, r.Replaces_SKU)], "launch: predecessor all-region mean"
        if base is None and (r.Date, r.Region, r.Product_Family) in by_fam.index:
            base, src = by_fam.loc[(r.Date, r.Region, r.Product_Family)], "launch: family-region mean"
        if base is None:
            base, src = pd.Series({"P10": 0.0, "P50": 0.0, "P90": 0.0}), "no basis: zero"
        k.loc[i, ["P10", "P50", "P90"]] = [base.P10 * ramp * 0.7, base.P50 * ramp, base.P90 * ramp * 1.3]
        k.loc[i, "Source"] = src
        k.loc[i, "Intermittency"] = "new_launch"

    # ---- EOL rule
    after_eol = k.EOL_Date.notna() & (k.Date > k.EOL_Date)
    k.loc[after_eol, ["P10", "P50", "P90"]] = 0.0
    k.loc[after_eol, "Source"] = "zero: after EOL"

    k[["P10", "P50", "P90"]] = k[["P10", "P50", "P90"]].clip(lower=0)
    k["P10"], k["P90"] = np.minimum(k.P10, k.P50), np.maximum(k.P90, k.P50)
    final = k[["Date", "SKU_ID", "Region", "Product_Family", "Business_Unit", "Sales_Channel", "Customer_Name",
               "Intermittency", "Source", "P10", "P50", "P90"]].copy()
    final[["P10", "P50", "P90"]] = final[["P10", "P50", "P90"]].round(1)
    final.to_parquet(OUT / "forecast_final.parquet", index=False)

    sub = pd.DataFrame({"Date": k.Date, "SKU_ID": k.SKU_ID, "Region": k.Region,
                        "Units_Sold_Forecast": np.rint(k.P50).astype(int)})
    sub.to_csv(REPORT / "submission.csv", index=False)
    print(len(sub), "rows | NaN:", int(sub.Units_Sold_Forecast.isna().sum()), "| negative:", int((sub.Units_Sold_Forecast < 0).sum()))
    print(final.Source.value_counts())


if __name__ == "__main__":
    main()
