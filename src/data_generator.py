"""Deterministic synthetic generator for hourly EV charging station demand.

Generates 90 days x 24 hours x 4 station clusters = 8,640 hourly telemetry rows
(seed=42) with cluster-specific diurnal shapes, weekend shifts, metro weather
effects, steady EV adoption growth, and port capacity utilization metrics.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "ev_demand.csv"

CLUSTER_SPECS = {
    "Highway_Fast": {
        "max_ports": 24,
        "base_level": 4.2,
        "peak_amp": 16.5,
        "weekend_mult": 1.24,
        "avg_kwh": 32.0,
    },
    "Office_Park": {
        "max_ports": 20,
        "base_level": 2.4,
        "peak_amp": 15.8,
        "weekend_mult": 0.34,
        "avg_kwh": 19.0,
    },
    "Residential_Hub": {
        "max_ports": 18,
        "base_level": 3.5,
        "peak_amp": 14.2,
        "weekend_mult": 1.15,
        "avg_kwh": 21.0,
    },
    "Shopping_Mall": {
        "max_ports": 22,
        "base_level": 2.6,
        "peak_amp": 14.8,
        "weekend_mult": 1.36,
        "avg_kwh": 16.5,
    },
}


def _diurnal_profile(cluster: str, hour: np.ndarray, is_weekend: np.ndarray) -> np.ndarray:
    """Return smooth normalized [0, ~1.2] diurnal shape per cluster."""
    h = hour.astype(float)
    if cluster == "Highway_Fast":
        # Broad midday & afternoon travel corridor curve + evening tail
        p1 = np.exp(-0.5 * ((h - 12.5) / 3.4) ** 2)
        p2 = 0.78 * np.exp(-0.5 * ((h - 18.0) / 2.6) ** 2)
        return np.maximum(p1, p2)
    if cluster == "Office_Park":
        # Sharp morning commuter plug-in (08:30-11:30) + afternoon top-ups
        morning = np.exp(-0.5 * ((h - 9.5) / 2.1) ** 2)
        afternoon = 0.65 * np.exp(-0.5 * ((h - 14.0) / 2.4) ** 2)
        return np.maximum(morning, afternoon)
    if cluster == "Residential_Hub":
        # Strong evening home-charging peak (18:00-23:00) + weekend daytime lift
        evening = np.exp(-0.5 * ((h - 20.0) / 2.5) ** 2)
        late_night = 0.38 * np.exp(-0.5 * ((h - 1.0) / 2.3) ** 2)
        wknd_midday = 0.35 * is_weekend * np.exp(-0.5 * ((h - 13.5) / 3.0) ** 2)
        return np.maximum(evening, late_night) + wknd_midday
    # Shopping_Mall
    midday = 0.85 * np.exp(-0.5 * ((h - 13.5) / 2.8) ** 2)
    evening = np.exp(-0.5 * ((h - 18.0) / 2.6) ** 2)
    return np.maximum(midday, evening)


def generate_ev_demand(n_days: int = 90, seed: int = 42) -> pd.DataFrame:
    """Generate deterministic 90-day hourly EV demand across 4 station clusters.

    Args:
        n_days: Number of consecutive days (default 90 -> 8,640 rows).
        seed: Random seed for reproducibility.

    Returns:
        Hourly EV demand DataFrame sorted by cluster and timestamp.
    """
    rng = np.random.default_rng(seed)
    n_hours = n_days * 24
    timestamps = pd.date_range("2025-01-06 00:00:00", periods=n_hours, freq="h")

    day_index = (np.arange(n_hours) // 24) + 1
    hour = timestamps.hour.to_numpy()
    day_of_week = timestamps.dayofweek.to_numpy()
    is_weekend = (day_of_week >= 5).astype(int)

    # Shared metro weather series with realistic seasonal/diurnal temperature & rain spells
    seasonal_temp = 13.0 + 7.5 * np.sin(2 * np.pi * (day_index - 15) / 90.0)
    diurnal_temp = 4.2 * np.sin(2 * np.pi * (hour - 9) / 24.0)
    daily_temp_noise = np.repeat(rng.normal(0.0, 2.2, size=n_days), 24)
    temperature_c = np.round(seasonal_temp + diurnal_temp + daily_temp_noise + rng.normal(0.0, 0.5, size=n_hours), 1)

    # Multi-hour rain events (~16% of hours)
    rain_prob = 0.14 + 0.06 * np.sin(2 * np.pi * day_index / 30.0)
    is_rainy = rng.binomial(1, p=np.clip(rain_prob, 0.05, 0.30))
    rain_mm = np.where(is_rainy == 1, np.round(rng.gamma(shape=1.6, scale=2.4, size=n_hours), 1), 0.0)

    # Steady EV fleet adoption trend (+24% across 90 days)
    growth_factor = 1.0 + 0.24 * ((day_index - 1) / max(1, n_days - 1))

    # Time-of-Use baseline tariff ($0.42 peak 17-21, $0.28 off-peak)
    tariff_usd_per_kwh = np.where((hour >= 17) & (hour <= 21), 0.42, 0.28)

    frames = []
    for cluster_name, spec in CLUSTER_SPECS.items():
        diurnal = _diurnal_profile(cluster_name, hour, is_weekend)
        wknd_factor = np.where(is_weekend == 1, spec["weekend_mult"], 1.0)

        # Weather impact varies sensibly by cluster
        cold_hvac_boost = 0.08 * np.maximum(0.0, 10.0 - temperature_c) / 10.0
        if cluster_name == "Highway_Fast":
            weather_mult = 1.0 + cold_hvac_boost - 0.09 * is_rainy
        elif cluster_name == "Shopping_Mall":
            weather_mult = 1.0 + cold_hvac_boost + 0.10 * is_rainy
        else:
            weather_mult = 1.0 + cold_hvac_boost + 0.04 * is_rainy

        expected_demand = (
            (spec["base_level"] + spec["peak_amp"] * diurnal * wknd_factor)
            * growth_factor
            * weather_mult
        )

        # Correlated AR(1)-like noise so lag_1h carries genuine short-horizon signal
        ar_noise = np.zeros(n_hours)
        eps = rng.normal(0.0, 1.05, size=n_hours)
        for t in range(1, n_hours):
            ar_noise[t] = 0.62 * ar_noise[t - 1] + eps[t]

        total_demand = np.round(np.clip(expected_demand + ar_noise, 2.0, spec["max_ports"] + 12.0), 2)
        max_ports = spec["max_ports"]
        active_sessions = np.round(np.minimum(total_demand, max_ports), 2)
        wait_queue = np.round(np.maximum(0.0, total_demand - max_ports), 2)
        occupancy_pct = np.round(100.0 * active_sessions / max_ports, 1)

        frames.append(
            pd.DataFrame({
                "timestamp": timestamps,
                "day_index": day_index,
                "hour": hour,
                "day_of_week": day_of_week,
                "is_weekend": is_weekend,
                "cluster": cluster_name,
                "temperature_c": temperature_c,
                "rain_mm": rain_mm,
                "is_rainy": is_rainy,
                "max_ports": max_ports,
                "avg_kwh_per_session": spec["avg_kwh"],
                "tariff_usd_per_kwh": tariff_usd_per_kwh,
                "total_demand": total_demand,
                "active_sessions": active_sessions,
                "wait_queue": wait_queue,
                "occupancy_pct": occupancy_pct,
            })
        )

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["cluster", "timestamp"]).reset_index(drop=True)
    return df


def main(output_path: Path = DEFAULT_OUTPUT_PATH, n_days: int = 90, seed: int = 42) -> Path:
    """Generate and persist the EV charging demand dataset."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_ev_demand(n_days=n_days, seed=seed)
    df.to_csv(output_path, index=False)
    overload_hrs = int((df["total_demand"] > df["max_ports"]).sum())
    print(
        f"Saved {len(df):,} hourly rows to {output_path} "
        f"(clusters={df['cluster'].nunique()}, overload_hours={overload_hrs:,})"
    )
    return output_path


if __name__ == "__main__":
    main()
