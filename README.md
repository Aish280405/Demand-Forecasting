# Celeris Automobili · Demand Forecasting & Planning Control Tower

**Live dashboard:** https://aish280405-demand-forecasting-appapp-9zkpbp.streamlit.app/

This project cleans a messy ERP sales extract and separates data errors from real demand events. It then forecasts
unconstrained monthly demand (P10 / P50 / P90) for every SKU × region for 2026-11 → 2028-05, and shows the results
in one dashboard.

## Results

| | |
|---|---|
| Forecast rows | 58,219 (every row of `test.csv`), in `reports/submission.csv` |
| Backtest WAPE (P50) | **0.285**, vs 0.360 for a seasonal naive and 0.494 for a 12-month moving average |
| Backtest bias | ≈ 0% |
| Backtest design | rolling origins 2024-03, 2024-09 and 2025-03, each with a full 19-month horizon |

## Project structure

```
src/            pipeline: clean → anomalies → features → forecast → submission
app/            Streamlit dashboard (app.py, data.py, ui.py, views/)
notebooks/      analysis.ipynb: the evidence behind each cleaning, anomaly and modelling decision
reports/        submission, data-quality report, anomaly register, backtest metrics, experiments
data/processed/ pipeline outputs read by the dashboard
models/         trained P50 model used by the What-if page
tests/          dashboard smoke test
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The pipeline reads the raw files (`train.csv`, `test.csv`, `sku_master.csv`, `macro_indicators.csv`,
`events_calendar.csv`, `inventory_stockouts.csv`) from `~/Desktop/student_data` by default. To use a different
folder, set `export RAW_DATA_DIR=/path/to/student_data`.

## Run

```bash
python -m src.pipeline          # clean → anomalies → features + model + backtest → submission (~6 min)
python -m src.pipeline --all    # same, plus the model experiments
streamlit run app/app.py        # dashboard on http://localhost:8501 (run from the repo root)
python tests/test_dashboard.py  # smoke test: every page, unfiltered / one family / one series
```

The dashboard reads only the pipeline outputs in `data/processed`, `reports` and `models`, never the raw files.
Those outputs are committed, so the dashboard runs without rerunning the pipeline.

## Deployment (Streamlit Community Cloud)

- The main file is `app/app.py`. `requirements.txt` lists the Python packages and `packages.txt` adds `libgomp1`,
  which LightGBM needs on Linux.
- The cloud app uses the committed files in `data/processed` and `models`. After rerunning the pipeline, commit
  those files again, or the live dashboard will show the old numbers.
- If a deploy does not pick up a change, choose **Manage app → Reboot app**.

## Outputs

| File | Contents |
|---|---|
| `reports/submission.csv` | 58,219 rows, `Units_Sold_Forecast` = rounded P50 |
| `reports/data_quality_report.json` | every issue with rows affected and action, the row flow, before/after metrics |
| `reports/anomaly_register.csv` | every flagged point with type, reason and action |
| `reports/backtest_metrics.csv`, `reports/model_experiments.csv` | rolling-origin backtest and model variants |
| `data/processed/forecast_final.parquet` | P10 / P50 / P90 per Date-SKU-Region, with the rule that produced each row |

## Method

1. **Clean (`src/clean.py`).** Removes duplicates (the latest load wins) and parses 7 date formats. Normalises SKU,
   region, channel and customer labels. Repairs units, prices (×10/×100 slips, EUR booked as USD) and revenue, and
   applies the lifecycle rules.
2. **Anomalies (`src/anomalies.py`).** Sets stockout months to the units customers requested and estimates shortage
   months missing from the stockout file. Fixes data errors. Keeps real events (COVID, pre-buying, one-off orders,
   customer events) and passes them to the model as features.
3. **Features and model (`src/features.py`, `src/forecast.py`).** Trains one global LightGBM model with L1 loss that
   predicts 1–19 months ahead directly. Inputs are lags, rolling statistics, calendar, lifecycle, events, macro
   indicators (3-month lag) and segment momentum. Separate quantile models give P10 and P90.
4. **Submission (`src/make_submission.py`).** Sets rows after EOL to zero. Planned launches take their predecessor's
   forecast (`Replaces_SKU`), ramping up over 4 months.

## Dashboard

| Part | Views |
|---|---|
| Both | **Executive overview** |
| Training data | **Data health**, **Demand explorer** (click-to-drill), **Anomaly monitor**, Stockouts & lost sales, Macro lead / lag |
| Prediction | **Forecast & accuracy**, What-if scenarios (live model re-scoring), Procurement plan from P90, Lifecycle (EOL & launches), Planner exceptions |
| Resources | Data download, How it works |

Bold = required views. Every page uses the same sidebar filters (family, SKU, region, channel, customer). Where
history and forecast both appear, they share one timeline with the forecast window shaded.

## Known limitations

- EV SKUs are still over-forecast at the later backtest origins.
- Macro indicators carry weak signal, and their lead times change over time.
- P10 / P90 come from separate quantile models and are not reconciled across hierarchy levels.
