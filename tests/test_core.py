"""Unit tests for the EV Charging Demand Forecast & Off-Peak Tariff Simulator."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import joblib
import pandas as pd

from src.data_generator import CLUSTER_SPECS, generate_ev_demand
from src.model import (
    ALL_FEATURES,
    BUNDLE_PATH,
    DATA_PATH,
    METRICS_PATH,
    TRAIN_END_DAY,
    chronological_split,
    engineer_features,
    simulate_offpeak_tariff,
)


class TestEvForecastPipeline(unittest.TestCase):
    """Validate deterministic telemetry, chronological split, metrics, and simulator."""

    def test_generator_determinism_and_shape(self) -> None:
        df1 = generate_ev_demand(n_days=10, seed=42)
        df2 = generate_ev_demand(n_days=10, seed=42)
        pd.testing.assert_frame_equal(df1, df2)

        self.assertEqual(len(df1), 10 * 24 * len(CLUSTER_SPECS))
        self.assertFalse(df1.isna().any().any())
        self.assertTrue((df1["active_sessions"] <= df1["max_ports"]).all())
        self.assertTrue((df1["wait_queue"] >= 0.0).all())
        self.assertTrue(((df1["occupancy_pct"] >= 0.0) & (df1["occupancy_pct"] <= 100.0)).all())

    def test_strict_chronological_split_zero_leakage(self) -> None:
        df_small = generate_ev_demand(n_days=80, seed=42)
        feat_df = engineer_features(df_small)
        train_df, test_df = chronological_split(feat_df, train_end_day=TRAIN_END_DAY)

        self.assertGreater(len(train_df), 0)
        self.assertGreater(len(test_df), 0)
        self.assertLessEqual(train_df["day_index"].max(), TRAIN_END_DAY)
        self.assertGreater(test_df["day_index"].min(), TRAIN_END_DAY)
        self.assertLess(train_df["timestamp"].max(), test_df["timestamp"].min())

        # Verify lag_1h strictly equals previous hour within each cluster
        sample_cluster = feat_df[feat_df["cluster"] == "Highway_Fast"].reset_index(drop=True)
        self.assertAlmostEqual(
            sample_cluster.loc[5, "lag_1h"],
            sample_cluster.loc[4, "total_demand"],
            places=2,
        )

    def test_persisted_dataset_and_model_lift(self) -> None:
        self.assertTrue(Path(DATA_PATH).exists(), "data/ev_demand.csv must exist")
        self.assertTrue(Path(BUNDLE_PATH).exists(), "artifacts/forecast_bundle.joblib must exist")
        self.assertTrue(Path(METRICS_PATH).exists(), "artifacts/metrics.json must exist")

        raw_df = pd.read_csv(DATA_PATH)
        self.assertEqual(len(raw_df), 8640)

        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        naive_m = metrics["models"]["seasonal_naive_168h"]
        xgb_m = metrics["models"]["xgboost"]
        self.assertLess(xgb_m["mae"], naive_m["mae"], "XGBoost should beat Seasonal Naive on MAE")
        self.assertLess(xgb_m["rmse"], naive_m["rmse"], "XGBoost should beat Seasonal Naive on RMSE")
        self.assertGreater(xgb_m["r2"], naive_m["r2"], "XGBoost should beat Seasonal Naive on R2")

    def test_offpeak_tariff_simulator(self) -> None:
        bundle = joblib.load(BUNDLE_PATH)
        test_df = bundle["test_predictions_df"]
        sim_df, summary = simulate_offpeak_tariff(test_df, discount_pct=25.0, elasticity=0.70)

        self.assertEqual(len(sim_df), len(test_df))
        self.assertGreater(summary["peak_load_shaved_pct"], 0.0)
        self.assertGreaterEqual(summary["overload_hours_avoided"], 0)
        self.assertIn("simulated_demand", sim_df.columns)


if __name__ == "__main__":
    unittest.main()
