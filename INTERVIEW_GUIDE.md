# Interview & Portfolio Defense Guide — EV Charging Demand Forecast

Use this guide to explain the time-series engineering, zero-leakage discipline, and pricing simulation behind `ev-charging-demand-forecast`.

---

## 60-Second Executive Pitch

> "I built an hourly EV charging demand forecasting and dynamic tariff simulation platform across four distinct station archetypes (`Highway_Fast`, `Office_Park`, `Residential_Hub`, `Shopping_Mall`) covering **8,640** hourly observations over 90 days.
> To prevent future data leakage, I enforced a **strict chronological split** (Days 8–70 train, Days 71–90 test) and engineered cyclical `sin/cos` time encodings alongside strictly past-only lag (`t-1h`, `t-24h`, `t-168h`) and rolling 24h mean features.
> An `XGBRegressor` reduced forecast **MAE by 33.0%** compared to a `t - 168h` Seasonal Naive baseline (`1.0237` vs `1.5281` sessions/hr; **RMSE `1.2758`**, **R² `0.9689`**). I then connected those forecasts to an interactive **Off-Peak Tariff Simulator** showing that a **20% off-peak discount** (at `0.65` elasticity) shaves **13.0%** of `17:00–21:00` peak load and eliminates **27 overload hours** across the 20-day test horizon."

---

## High-Yield Interview Q&A

### 1. How did you prevent time-series data leakage?
- **Chronological split**: `chronological_split` enforces `train_df["day_index"] <= 70` and `test_df["day_index"] > 70`, verified by `test_strict_chronological_split_zero_leakage`.
- **Past-only rolling window**: `rolling_mean_24h` uses `s.shift(1).rolling(24).mean()` grouped by `cluster`, never including the current hour `t` or future hours `> t`.
- **Warmup trimming**: The first 168 hours (Days 1–7) are dropped after lag construction so no imputed/contaminated lags enter training.

### 2. Why compare against `Seasonal Naive (t - 168h)` instead of a flat mean?
- In hourly mobility and energy demand, weekly seasonality (`t - 168h`, same hour 7 days ago) is a strong baseline (`R² = 0.9298`).
- However, pure seasonal naive misses the **+24% EV fleet growth trend**, **short-horizon AR persistence (`lag_1h`, importance `0.1831`)**, and **weather/rain shifts**, which is why XGBoost cuts MAE from `1.5281` to `1.0237` (`-33.0%`).

### 3. Why use `sin`/`cos` encodings for `hour` and `day_of_week`?
- Raw integer hours treat `23:00` and `00:00` as maximally distant (`23` vs `0`), whereas `(sin(2πh/24), cos(2πh/24))` preserves cyclic continuity across midnight and Sunday-to-Monday transitions.

### 4. Why track both MAE and RMSE?
- **MAE (`1.0237`)** is intuitive for operations planning ("off by ~1 charging session per hour").
- **RMSE (`1.2758`)** disproportionately penalizes large peak-hour misses—critical because under-predicting a peak spike causes unmitigated charger queues (`wait_queue > 0`) and grid overloads.

### 5. How does the Off-Peak Tariff Simulator handle the grid vs. revenue trade-off?
- At `20%` off-peak discount and `0.65` elasticity, peak load drops **13.0%** (`806.3` sessions shifted), avoiding **27** overload hours, while gross tariff revenue shifts by **-14.82%** (`$160,738` → `$136,916`).
- In a follow-up iteration, operators can pair the off-peak discount with a modest peak surcharge (`+$0.06/kWh` during `17:00–21:00`) to make peak shaving **revenue-neutral** while still deferring expensive transformer upgrades.
