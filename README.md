# Celeris Automobili · Demand Forecasting & Planning Control Tower

Clean a messy ERP sales extract, separate data errors from real demand events, forecast unconstrained monthly
demand for every SKU × region for 2026-11 → 2028-05 (P10 / P50 / P90), and explore it all in one dashboard.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The raw files (`train.csv`, `test.csv`, `sku_master.csv`, `macro_indicators.csv`, `events_calendar.csv`,
`inventory_stockouts.csv`) are read from `~/Desktop/student_data` by default. Point elsewhere with
`export RAW_DATA_DIR=/path/to/student_data`.

## Run

```bash
python -m src.pipeline          # clean → anomalies → features + model + backtest → submission (~6 min)
python -m src.pipeline --all    # also re-runs the model experiments
streamlit run app/app.py        # dashboard on http://localhost:8501 (run from the repo root)
python tests/test_dashboard.py  # smoke test: every page, unfiltered / one family / one series
```

The dashboard reads only pipeline outputs (`data/processed`, `reports`, `models`). Run the pipeline first.

## Outputs

| File | What |
|---|---|
| `reports/submission.csv` | 58,219 rows, `Units_Sold_Forecast` = rounded P50 |
| `reports/data_quality_report.json` | every issue, rows affected, action, row flow, before/after metrics |
| `reports/anomaly_register.csv` | every flagged point with type, reason and action |
| `reports/backtest_metrics.csv`, `reports/model_experiments.csv` | rolling-origin backtest and model variants |
| `data/processed/forecast_final.parquet` | P10 / P50 / P90 per Date-SKU-Region with the rule that produced it |
| `notebooks/analysis.ipynb` | the evidence behind every cleaning, anomaly and modelling decision |

## Method in one paragraph

`src/clean.py` de-duplicates (latest load wins), parses 7 date formats, normalises SKU / region / channel / customer
labels, repairs units, prices (×10/×100 slips, EUR booked as USD) and revenue, and applies the lifecycle rules.
`src/anomalies.py` restores stockout months to requested demand, estimates unlisted shortage months, fixes data
errors and keeps real events (COVID, pre-buying, one-off orders, customer events) as model features.
`src/forecast.py` trains one global LightGBM model (L1 loss, direct 1–19 month horizons) on lags, rolling stats,
calendar, lifecycle, events, macro indicators and segment momentum, with quantile models for P10 / P90, and scores it
on a rolling-origin backtest (origins 2024-03, 2024-09, 2025-03, 19 months each). Backtest WAPE 0.285 vs 0.360 for a
seasonal naive. `src/make_submission.py` zeroes rows after EOL and gives planned launches their predecessor's
forecast with a 4-month ramp.

## Dashboard

| Part | Views |
|---|---|
| Both | **Executive overview** |
| Training data | **Data health**, **Demand explorer** (click-to-drill), **Anomaly monitor**, Stockouts & lost sales, Macro lead / lag heatmap |
| Prediction | **Forecast & accuracy**, What-if scenarios (live model re-scoring), Procurement plan from P90, Lifecycle (EOL & launches), Planner exceptions |
| Resources | Data download, How it works |

Bold = required views. Every page shares the sidebar filters (family, SKU, region, channel, customer), and history
and forecast are drawn on one timeline with the forecast window shaded.
