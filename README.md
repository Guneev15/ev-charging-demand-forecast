# Dynamic EV Charging Station Demand & Off-Peak Tariff Forecaster

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ev-charging-deman-ftzt8cr5hw4upbmenlhduv.streamlit.app/)
**Live Demo:** https://ev-charging-deman-ftzt8cr5hw4upbmenlhduv.streamlit.app/

A chronological time-series forecasting and dynamic Time-of-Use (TOU) tariff simulation system for multi-cluster EV charging networks.

---

## Business Problem

EV charging operators face sharp temporal mismatch across station archetypes (`Highway_Fast`, `Office_Park`, `Residential_Hub`, `Shopping_Mall`): rapid adoption pushes evening peak demand above port capacity (**607** overload hours over 90 days), creating driver wait queues and transformer stress.

This project forecasts hourly charging demand using strictly chronological lag/cyclical/weather features and simulates how off-peak price discounts shave peak grid load.

---

## Key Results (Strict Chronological Test Set: Days 71–90, `n = 1,920`)

| Model | MAE (sessions/hr) | RMSE (sessions/hr) | MAPE (%) | R² |
|---|---:|---:|---:|---:|
| **Seasonal Naive (`t - 168h`)** | 1.5281 | 1.9170 | 22.20% | 0.9298 |
| **XGBoost Regressor** | **1.0237** | **1.2758** | **13.85%** | **0.9689** |

- **Error Reduction**: **-33.0% MAE** and **-33.4% RMSE** vs. Seasonal Naive (`t - 168h`), capturing the **+24%** 90-day EV fleet growth trend, weather effects, and autoregressive short-horizon momentum.

### Per-Cluster XGBoost Performance (`Days 71–90`)

| Cluster | Naive MAE | XGB MAE | XGB RMSE | XGB MAPE (%) | XGB R² |
|---|---:|---:|---:|---:|---:|
| `Highway_Fast` | 1.5454 | **1.0407** | 1.2905 | 9.11% | **0.9704** |
| `Office_Park` | 1.5280 | **0.9699** | 1.2216 | 18.51% | **0.9589** |
| `Residential_Hub` | 1.5216 | **1.0346** | 1.2901 | 13.82% | **0.9572** |
| `Shopping_Mall` | 1.5173 | **1.0495** | 1.2991 | 13.96% | **0.9688** |

### Off-Peak Tariff Simulation Snapshot (`20% Discount`, `Elasticity = 0.65`, Days 71–90)

- **Peak Load Shaved (`17:00–21:00`)**: **13.00%** (`806.3` sessions shifted off-peak)
- **Overload Hours Avoided**: **27 hours** (`192` baseline → `165` simulated overload hours)
- **Revenue Impact**: `$160,738.45` baseline → `$136,916.16` simulated (`-14.82%`), quantifying the exact grid-reliability vs. tariff-margin trade-off.

---

## Project Architecture

```text
ev-charging-demand-forecast/
├── .streamlit/config.toml      # Dark slate mobility theme
├── artifacts/
│   ├── forecast_bundle.joblib  # Preprocessor, XGBRegressor, test predictions
│   └── metrics.json            # Overall & per-cluster metrics, feature importances, tariff snapshot
├── data/
│   └── ev_demand.csv           # 8,640 deterministic hourly rows (90 days x 24h x 4 clusters)
├── notebooks/
│   └── walkthrough.ipynb       # Reproducible EDA, chronological split & tariff simulation
├── src/
│   ├── __init__.py
│   ├── data_generator.py       # 4-cluster EV demand, weather & capacity simulator (seed=42)
│   └── model.py                # Chronological feature pipeline, XGBoost vs Naive, simulate_offpeak_tariff()
├── tests/
│   └── test_core.py            # Unit tests (determinism, zero-leakage split, model lift, simulator)
├── app.py                      # 4-tab Streamlit + Plotly Mobility Studio
├── INTERVIEW_GUIDE.md          # Senior DS interview talking points & deep-dive Q&A
└── requirements.txt
```

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Generate 90-day hourly dataset (8,640 rows)
python -m src.data_generator

# 2. Engineer zero-leakage features & train chronological forecaster
python -m src.model

# 3. Run unit tests
python -m unittest discover -s tests -v

# 4. Launch Mobility Studio dashboard
streamlit run app.py
```
