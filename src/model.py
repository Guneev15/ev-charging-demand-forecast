"""Chronological EV demand forecasting, evaluation, and off-peak tariff simulation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "ev_demand.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
BUNDLE_PATH = ARTIFACTS_DIR / "forecast_bundle.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

TRAIN_END_DAY = 70
TARGET_COL = "total_demand"

NUMERIC_FEATURES = [
    "day_index",
    "is_weekend",
    "temperature_c",
    "rain_mm",
    "is_rainy",
    "max_ports",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "lag_1h",
    "lag_24h",
    "lag_168h",
    "rolling_mean_24h",
]
CATEGORICAL_FEATURES = ["cluster"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_LABELS = {
    "lag_1h": "Lag 1h Demand",
    "lag_24h": "Lag 24h Demand (Yesterday)",
    "lag_168h": "Lag 168h Demand (Last Week)",
    "rolling_mean_24h": "Rolling 24h Mean Demand",
    "hour_sin": "Hour Sin (Cyclical)",
    "hour_cos": "Hour Cos (Cyclical)",
    "dow_sin": "Day-of-Week Sin",
    "dow_cos": "Day-of-Week Cos",
    "is_weekend": "Is Weekend",
    "day_index": "EV Adoption Trend (Day)",
    "temperature_c": "Temperature (°C)",
    "rain_mm": "Rainfall (mm)",
    "is_rainy": "Is Rainy",
    "max_ports": "Cluster Port Capacity",
    "cluster": "Station Cluster",
}


def load_dataset(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the generated EV demand CSV with parsed timestamps."""
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct zero-leakage cyclical, lag, and past-only rolling features."""
    feat_df = df.sort_values(["cluster", "timestamp"]).copy()

    # Cyclical time encodings
    feat_df["hour_sin"] = np.sin(2.0 * np.pi * feat_df["hour"] / 24.0)
    feat_df["hour_cos"] = np.cos(2.0 * np.pi * feat_df["hour"] / 24.0)
    feat_df["dow_sin"] = np.sin(2.0 * np.pi * feat_df["day_of_week"] / 7.0)
    feat_df["dow_cos"] = np.cos(2.0 * np.pi * feat_df["day_of_week"] / 7.0)

    # Strict past-only lags & rolling 24h mean grouped by station cluster
    grouped = feat_df.groupby("cluster", sort=False)[TARGET_COL]
    feat_df["lag_1h"] = grouped.shift(1)
    feat_df["lag_24h"] = grouped.shift(24)
    feat_df["lag_168h"] = grouped.shift(168)
    feat_df["rolling_mean_24h"] = grouped.transform(
        lambda s: s.shift(1).rolling(window=24, min_periods=24).mean()
    )

    feat_df = feat_df.dropna(subset=["lag_1h", "lag_24h", "lag_168h", "rolling_mean_24h"]).reset_index(drop=True)
    return feat_df


def chronological_split(
    feat_df: pd.DataFrame, train_end_day: int = TRAIN_END_DAY
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split strictly by day_index so test data is strictly in the future."""
    train_df = feat_df[feat_df["day_index"] <= train_end_day].copy().reset_index(drop=True)
    test_df = feat_df[feat_df["day_index"] > train_end_day].copy().reset_index(drop=True)
    return train_df, test_df


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and R²."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    safe_denom = np.maximum(np.abs(y_true), 1e-6)
    mape = float(np.mean(np.abs(y_true - y_pred) / safe_denom) * 100.0)
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 2),
        "r2": round(r2, 4),
    }


def simulate_offpeak_tariff(
    test_df: pd.DataFrame,
    discount_pct: float = 20.0,
    elasticity: float = 0.65,
    peak_start_hour: int = 17,
    peak_end_hour: int = 21,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Simulate peak-shaving & revenue impact of an off-peak EV charging discount.

    Flexible drivers shift a share of peak-window sessions (17:00-21:00) into
    off-peak hours (22:00-06:00 and 11:00-15:00) proportional to discount %
    and price elasticity, plus modest induced off-peak top-up volume.
    """
    sim = test_df.copy()
    demand_col = "predicted_demand" if "predicted_demand" in sim.columns else TARGET_COL
    sim["baseline_demand"] = np.maximum(0.0, sim[demand_col].to_numpy(dtype=float))

    is_peak = (sim["hour"] >= peak_start_hour) & (sim["hour"] <= peak_end_hour)
    is_offpeak_target = (sim["hour"] <= 6) | (sim["hour"] >= 22) | ((sim["hour"] >= 11) & (sim["hour"] <= 15))

    # Share of peak load willing to shift (capped at 45% for realism)
    shift_share = float(np.clip(elasticity * (discount_pct / 100.0), 0.0, 0.45))
    induced_boost = 0.15 * shift_share

    sim["simulated_demand"] = sim["baseline_demand"].copy()

    # Redistribute shaved peak sessions within each (cluster, day_index)
    for (_, _), grp_idx in sim.groupby(["cluster", "day_index"], sort=False).groups.items():
        idx_arr = np.asarray(list(grp_idx))
        peak_mask = is_peak.loc[idx_arr].to_numpy()
        offpeak_mask = is_offpeak_target.loc[idx_arr].to_numpy()

        peak_indices = idx_arr[peak_mask]
        offpeak_indices = idx_arr[offpeak_mask]
        if len(peak_indices) == 0 or len(offpeak_indices) == 0:
            continue

        shaved = sim.loc[peak_indices, "baseline_demand"] * shift_share
        sim.loc[peak_indices, "simulated_demand"] = sim.loc[peak_indices, "baseline_demand"] - shaved

        total_shifted = float(shaved.sum()) * (1.0 + induced_boost)
        sim.loc[offpeak_indices, "simulated_demand"] = (
            sim.loc[offpeak_indices, "baseline_demand"] + total_shifted / len(offpeak_indices)
        )

    sim["simulated_demand"] = np.round(sim["simulated_demand"], 2)
    sim["baseline_overload"] = (sim["baseline_demand"] > sim["max_ports"]).astype(int)
    sim["simulated_overload"] = (sim["simulated_demand"] > sim["max_ports"]).astype(int)

    # Revenue calculation ($/kWh * avg_kwh_per_session * sessions)
    base_tariff = sim["tariff_usd_per_kwh"].to_numpy(dtype=float)
    sim_tariff = np.where(is_peak, base_tariff, base_tariff * (1.0 - discount_pct / 100.0))

    kwh_per_session = sim["avg_kwh_per_session"].to_numpy(dtype=float)
    baseline_rev = float(np.sum(sim["baseline_demand"] * kwh_per_session * base_tariff))
    simulated_rev = float(np.sum(sim["simulated_demand"] * kwh_per_session * sim_tariff))

    peak_base_sum = float(sim.loc[is_peak, "baseline_demand"].sum())
    peak_sim_sum = float(sim.loc[is_peak, "simulated_demand"].sum())
    peak_shaved_pct = 100.0 * (peak_base_sum - peak_sim_sum) / max(1e-6, peak_base_sum)

    base_overload_hrs = int(sim["baseline_overload"].sum())
    sim_overload_hrs = int(sim["simulated_overload"].sum())

    summary: dict[str, float | int] = {
        "discount_pct": round(float(discount_pct), 1),
        "elasticity": round(float(elasticity), 2),
        "peak_load_shaved_pct": round(peak_shaved_pct, 2),
        "peak_sessions_shifted": round(peak_base_sum - peak_sim_sum, 1),
        "baseline_overload_hours": base_overload_hrs,
        "simulated_overload_hours": sim_overload_hrs,
        "overload_hours_avoided": base_overload_hrs - sim_overload_hrs,
        "baseline_revenue_usd": round(baseline_rev, 2),
        "simulated_revenue_usd": round(simulated_rev, 2),
        "revenue_change_pct": round(100.0 * (simulated_rev - baseline_rev) / max(1e-6, baseline_rev), 2),
    }
    return sim, summary


def _aggregate_feature_importance(
    preprocessor: ColumnTransformer, xgb_model: XGBRegressor
) -> list[dict[str, Any]]:
    """Aggregate XGBoost gain-based feature importances back to readable features."""
    importances = xgb_model.feature_importances_
    results: list[dict[str, Any]] = []
    idx = 0
    for feat in NUMERIC_FEATURES:
        results.append({
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "importance": round(float(importances[idx]), 5),
        })
        idx += 1

    ohe: OneHotEncoder = preprocessor.named_transformers_["cat"]
    n_cats = len(ohe.categories_[0])
    cat_imp = float(np.sum(importances[idx : idx + n_cats]))
    results.append({
        "feature": "cluster",
        "label": FEATURE_LABELS["cluster"],
        "importance": round(cat_imp, 5),
    })
    results.sort(key=lambda item: item["importance"], reverse=True)
    return results


def train_and_evaluate(
    csv_path: Path = DATA_PATH,
    bundle_path: Path = BUNDLE_PATH,
    metrics_path: Path = METRICS_PATH,
    random_state: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train Seasonal Naive vs XGBRegressor chronologically and save artifacts."""
    raw_df = load_dataset(csv_path)
    feat_df = engineer_features(raw_df)
    train_df, test_df = chronological_split(feat_df, train_end_day=TRAIN_END_DAY)

    X_train = train_df[ALL_FEATURES]
    y_train = train_df[TARGET_COL].to_numpy(dtype=float)
    X_test = test_df[ALL_FEATURES]
    y_test = test_df[TARGET_COL].to_numpy(dtype=float)

    # 1. Seasonal Naive Baseline (t - 168h)
    naive_pred = test_df["lag_168h"].to_numpy(dtype=float)
    naive_metrics = evaluate_regression(y_test, naive_pred)

    # 2. XGBoost Regressor
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)

    xgb_model = XGBRegressor(
        n_estimators=320,
        max_depth=5,
        learning_rate=0.045,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=4,
        reg_lambda=1.5,
        random_state=random_state,
        n_jobs=4,
    )
    xgb_model.fit(X_train_trans, y_train)
    xgb_pred = np.clip(xgb_model.predict(X_test_trans), 0.0, None)
    xgb_metrics = evaluate_regression(y_test, xgb_pred)

    test_df["naive_pred"] = np.round(naive_pred, 2)
    test_df["predicted_demand"] = np.round(xgb_pred, 2)
    test_df["residual"] = np.round(test_df[TARGET_COL] - test_df["predicted_demand"], 2)

    # Per-cluster metrics breakdown
    cluster_metrics = {}
    for cluster_name, grp in test_df.groupby("cluster"):
        cluster_metrics[cluster_name] = {
            "seasonal_naive": evaluate_regression(grp[TARGET_COL].to_numpy(), grp["naive_pred"].to_numpy()),
            "xgboost": evaluate_regression(grp[TARGET_COL].to_numpy(), grp["predicted_demand"].to_numpy()),
        }

    # Default off-peak tariff simulation snapshot (20% discount, 0.65 elasticity)
    _, default_sim_summary = simulate_offpeak_tariff(
        test_df, discount_pct=20.0, elasticity=0.65
    )

    feature_importance = _aggregate_feature_importance(preprocessor, xgb_model)

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_payload: dict[str, Any] = {
        "dataset": {
            "raw_rows": int(len(raw_df)),
            "model_rows_after_lags": int(len(feat_df)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_days": f"Days 8-{TRAIN_END_DAY}",
            "test_days": f"Days {TRAIN_END_DAY + 1}-90",
            "clusters": sorted(raw_df["cluster"].unique().tolist()),
        },
        "models": {
            "seasonal_naive_168h": naive_metrics,
            "xgboost": xgb_metrics,
        },
        "cluster_metrics": cluster_metrics,
        "feature_importance": feature_importance,
        "default_tariff_simulation": default_sim_summary,
    }

    bundle_payload: dict[str, Any] = {
        "preprocessor": preprocessor,
        "xgb_model": xgb_model,
        "all_features": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "test_predictions_df": test_df,
        "metrics": metrics_payload,
    }

    joblib.dump(bundle_payload, bundle_path, compress=3)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(
        f"Forecast training complete | Naive(168h) MAE={naive_metrics['mae']:.3f}, RMSE={naive_metrics['rmse']:.3f}, R2={naive_metrics['r2']:.4f} | "
        f"XGB MAE={xgb_metrics['mae']:.3f}, RMSE={xgb_metrics['rmse']:.3f}, R2={xgb_metrics['r2']:.4f}"
    )
    return bundle_payload, metrics_payload


def main() -> None:
    """CLI entrypoint for training and evaluating the EV demand forecaster."""
    train_and_evaluate()


if __name__ == "__main__":
    main()
