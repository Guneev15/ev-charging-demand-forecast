"""Streamlit + Plotly Mobility Studio for EV Charging Demand & Tariff Simulation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_generator import main as generate_data_main
from src.model import (
    BUNDLE_PATH,
    DATA_PATH,
    METRICS_PATH,
    evaluate_regression,
    load_dataset,
    simulate_offpeak_tariff,
    train_and_evaluate,
)

st.set_page_config(
    page_title="EV Charging Demand & Tariff Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0B1120;
        color: #F8FAFC;
    }
    .hero-header {
        background: linear-gradient(135deg, #111827 0%, #0F172A 60%, #164E63 100%);
        border: 1px solid #1E293B;
        border-left: 4px solid #22D3EE;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        color: #CBD5E1;
        font-size: 0.95rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .kpi-card {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.82rem;
        color: #22D3EE;
        margin-top: 0.35rem;
    }
    .insight-box {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-left: 3px solid #22D3EE;
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.85rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#111827",
    font=dict(color="#F8FAFC", family="sans-serif"),
    margin=dict(l=24, r=24, t=42, b=24),
)

CLUSTER_COLORS = {
    "Highway_Fast": "#22D3EE",
    "Office_Park": "#34D399",
    "Residential_Hub": "#FBBF24",
    "Shopping_Mall": "#A78BFA",
}


@st.cache_resource
def load_bundle() -> dict[str, Any]:
    return joblib.load(BUNDLE_PATH)


@st.cache_data
def load_metrics() -> dict[str, Any]:
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_raw_data() -> pd.DataFrame:
    return load_dataset(DATA_PATH)


def render_kpi_card(label: str, value: str, delta: str) -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-delta">{delta}</div>'
        f"</div>"
    )


def main() -> None:
    if not Path(BUNDLE_PATH).exists() or not Path(METRICS_PATH).exists() or not Path(DATA_PATH).exists():
        with st.spinner("First-run setup: generating EV demand dataset and training forecast model..."):
            if not Path(DATA_PATH).exists():
                generate_data_main()
            train_and_evaluate()

    bundle = load_bundle()
    metrics = load_metrics()
    raw_df = load_raw_data()
    test_df: pd.DataFrame = bundle["test_predictions_df"].copy()

    # Sidebar controls
    st.sidebar.header("Mobility Studio Controls")
    cluster_options = ["All Clusters"] + metrics["dataset"]["clusters"]
    selected_cluster = st.sidebar.selectbox("Station Cluster", cluster_options, index=0)

    min_day = int(test_df["day_index"].min())
    max_day = int(test_df["day_index"].max())
    day_range = st.sidebar.slider(
        "Test Horizon (Days 71-90)",
        min_value=min_day,
        max_value=max_day,
        value=(min_day, max_day),
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"Training window: {metrics['dataset']['train_days']} "
        f"({metrics['dataset']['train_rows']:,} rows)\n\n"
        f"Evaluation window: {metrics['dataset']['test_days']} "
        f"({metrics['dataset']['test_rows']:,} rows)"
    )

    # Filtered views
    filtered_test = test_df[
        (test_df["day_index"] >= day_range[0]) & (test_df["day_index"] <= day_range[1])
    ].copy()
    if selected_cluster != "All Clusters":
        filtered_test = filtered_test[filtered_test["cluster"] == selected_cluster].copy()

    # Header
    st.markdown(
        """
        <div class="hero-header">
            <h1 class="hero-title">EV Charging Station Demand &amp; Dynamic Off-Peak Tariff Studio</h1>
            <p class="hero-sub">
                Chronological hourly demand forecasting (XGBoost vs. 168h Seasonal Naive) and utility peak-shaving simulation
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Compute KPI values for current filter
    xgb_slice = evaluate_regression(
        filtered_test["total_demand"].to_numpy(),
        filtered_test["predicted_demand"].to_numpy(),
    )
    naive_slice = evaluate_regression(
        filtered_test["total_demand"].to_numpy(),
        filtered_test["naive_pred"].to_numpy(),
    )
    mae_reduction_pct = 100.0 * (naive_slice["mae"] - xgb_slice["mae"]) / max(1e-6, naive_slice["mae"])
    overload_hrs = int((filtered_test["total_demand"] > filtered_test["max_ports"]).sum())
    avg_occ = float(filtered_test["occupancy_pct"].mean())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            render_kpi_card(
                "XGBoost Forecast MAE",
                f"{xgb_slice['mae']:.3f} sess/hr",
                f"-{mae_reduction_pct:.1f}% error vs Seasonal Naive ({naive_slice['mae']:.3f})",
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            render_kpi_card(
                "XGBoost RMSE / R²",
                f"{xgb_slice['rmse']:.3f} | R²={xgb_slice['r2']:.3f}",
                f"Naive RMSE={naive_slice['rmse']:.3f} | MAPE={xgb_slice['mape_pct']:.1f}%",
            ),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            render_kpi_card(
                "Mean Port Occupancy",
                f"{avg_occ:.1f}%",
                f"Scope: {selected_cluster} (Days {day_range[0]}-{day_range[1]})",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            render_kpi_card(
                "Grid Overload Hours",
                f"{overload_hrs:,} hrs",
                f"Hours exceeding port capacity in selected slice",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Forecast vs. Actual Explorer",
            "Cluster Diurnal & Weather Profiles",
            "Off-Peak Tariff Simulator",
            "Plain-English Time-Series Guide",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Forecast vs. Actual Explorer
    # ------------------------------------------------------------------
    with tab1:
        st.subheader(f"Hourly Demand Forecast — {selected_cluster} (Days {day_range[0]}–{day_range[1]})")

        if selected_cluster == "All Clusters":
            ts_df = (
                filtered_test.groupby("timestamp", as_index=False)[
                    ["total_demand", "predicted_demand", "naive_pred"]
                ]
                .sum()
                .sort_values("timestamp")
            )
            y_label = "Total Hourly Sessions (All 4 Clusters)"
        else:
            ts_df = filtered_test.sort_values("timestamp")
            y_label = f"Hourly Sessions ({selected_cluster})"

        fig_ts = go.Figure()
        fig_ts.add_trace(
            go.Scatter(
                x=ts_df["timestamp"],
                y=ts_df["total_demand"],
                mode="lines",
                name="Actual Demand",
                line=dict(color="#F8FAFC", width=2.2),
            )
        )
        fig_ts.add_trace(
            go.Scatter(
                x=ts_df["timestamp"],
                y=ts_df["predicted_demand"],
                mode="lines",
                name="XGBoost Forecast",
                line=dict(color="#22D3EE", width=2.0),
            )
        )
        fig_ts.add_trace(
            go.Scatter(
                x=ts_df["timestamp"],
                y=ts_df["naive_pred"],
                mode="lines",
                name="Seasonal Naive (t - 168h)",
                line=dict(color="#94A3B8", width=1.5, dash="dot"),
            )
        )
        if selected_cluster != "All Clusters":
            cap = int(filtered_test["max_ports"].iloc[0])
            fig_ts.add_hline(
                y=cap,
                line_dash="dash",
                line_color="#F87171",
                annotation_text=f"Port Capacity ({cap} ports)",
                annotation_font_color="#FCA5A5",
            )

        fig_ts.update_layout(
            **PLOTLY_LAYOUT,
            height=410,
            xaxis=dict(title="Timestamp", gridcolor="#1E293B"),
            yaxis=dict(title=y_label, gridcolor="#1E293B"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_ts, use_container_width=True)

        col_err, col_tbl = st.columns([1.05, 1.15], gap="large")
        with col_err:
            fig_hist = go.Figure(
                go.Histogram(
                    x=filtered_test["residual"],
                    nbinsx=35,
                    marker_color="#22D3EE",
                    opacity=0.85,
                    name="Residual (Actual - Predicted)",
                )
            )
            fig_hist.add_vline(x=0.0, line_dash="dash", line_color="#F8FAFC")
            fig_hist.update_layout(
                **PLOTLY_LAYOUT,
                title="Forecast Residual Distribution (Actual - XGBoost)",
                height=310,
                xaxis=dict(title="Residual Error (Sessions / Hour)", gridcolor="#1E293B"),
                yaxis=dict(title="Hour Count", gridcolor="#1E293B"),
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_tbl:
            st.markdown("#### Full Test Horizon Accuracy by Cluster (Days 71–90)")
            rows = []
            for cl_name, m_pair in metrics["cluster_metrics"].items():
                rows.append({
                    "Cluster": cl_name,
                    "Naive MAE": m_pair["seasonal_naive"]["mae"],
                    "XGB MAE": m_pair["xgboost"]["mae"],
                    "Naive RMSE": m_pair["seasonal_naive"]["rmse"],
                    "XGB RMSE": m_pair["xgboost"]["rmse"],
                    "XGB MAPE (%)": m_pair["xgboost"]["mape_pct"],
                    "XGB R²": m_pair["xgboost"]["r2"],
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 2: Cluster Diurnal & Weather Profiles
    # ------------------------------------------------------------------
    with tab2:
        col_d1, col_d2 = st.columns(2, gap="large")

        with col_d1:
            diurnal_all = (
                raw_df.groupby(["cluster", "hour"], as_index=False)["total_demand"]
                .mean()
            )
            fig_diurnal = go.Figure()
            for cl_name in metrics["dataset"]["clusters"]:
                sub = diurnal_all[diurnal_all["cluster"] == cl_name]
                fig_diurnal.add_trace(
                    go.Scatter(
                        x=sub["hour"],
                        y=sub["total_demand"],
                        mode="lines+markers",
                        name=cl_name,
                        line=dict(color=CLUSTER_COLORS.get(cl_name, "#22D3EE"), width=2.6),
                        marker=dict(size=5),
                    )
                )
            fig_diurnal.update_layout(
                **PLOTLY_LAYOUT,
                title="24-Hour Average Demand Curve by Station Cluster",
                height=380,
                xaxis=dict(title="Hour of Day (0-23)", tickmode="linear", dtick=2, gridcolor="#1E293B"),
                yaxis=dict(title="Avg Hourly Sessions", gridcolor="#1E293B"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig_diurnal, use_container_width=True)

        with col_d2:
            wk_df = raw_df if selected_cluster == "All Clusters" else raw_df[raw_df["cluster"] == selected_cluster]
            wk_grp = (
                wk_df.groupby(["is_weekend", "hour"], as_index=False)["total_demand"]
                .mean()
            )
            fig_wk = go.Figure()
            for wk_val, label, clr in [(0, "Weekday", "#22D3EE"), (1, "Weekend", "#FBBF24")]:
                sub = wk_grp[wk_grp["is_weekend"] == wk_val]
                fig_wk.add_trace(
                    go.Scatter(
                        x=sub["hour"],
                        y=sub["total_demand"],
                        mode="lines+markers",
                        name=label,
                        line=dict(color=clr, width=2.8),
                    )
                )
            fig_wk.update_layout(
                **PLOTLY_LAYOUT,
                title=f"Weekday vs. Weekend Profile ({selected_cluster})",
                height=380,
                xaxis=dict(title="Hour of Day (0-23)", tickmode="linear", dtick=2, gridcolor="#1E293B"),
                yaxis=dict(title="Avg Hourly Sessions", gridcolor="#1E293B"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig_wk, use_container_width=True)

        col_imp, col_wthr = st.columns([1.3, 1.0], gap="large")
        with col_imp:
            fi_df = pd.DataFrame(metrics["feature_importance"]).head(10).sort_values("importance", ascending=True)
            fig_fi = go.Figure(
                go.Bar(
                    x=fi_df["importance"],
                    y=fi_df["label"],
                    orientation="h",
                    marker=dict(color=fi_df["importance"], colorscale=[[0.0, "#0E7490"], [1.0, "#22D3EE"]]),
                    text=[f"{v:.3f}" for v in fi_df["importance"]],
                    textposition="outside",
                )
            )
            fig_fi.update_layout(
                **PLOTLY_LAYOUT,
                title="Top 10 XGBoost Forecast Feature Importances",
                height=360,
                xaxis=dict(title="Gain Share", gridcolor="#1E293B"),
                yaxis=dict(title="", gridcolor="#1E293B"),
            )
            st.plotly_chart(fig_fi, use_container_width=True)

        with col_wthr:
            rain_summary = (
                raw_df.groupby(["cluster", "is_rainy"], as_index=False)["total_demand"]
                .mean()
            )
            rain_summary["Condition"] = rain_summary["is_rainy"].map({0: "Dry", 1: "Rainy"})
            fig_rain = go.Figure()
            for cond, clr in [("Dry", "#38BDF8"), ("Rainy", "#A78BFA")]:
                sub = rain_summary[rain_summary["Condition"] == cond]
                fig_rain.add_trace(
                    go.Bar(x=sub["cluster"], y=sub["total_demand"], name=cond, marker_color=clr)
                )
            fig_rain.update_layout(
                **PLOTLY_LAYOUT,
                title="Weather Sensitivity: Dry vs. Rainy Mean Demand",
                barmode="group",
                height=360,
                xaxis=dict(title="Station Cluster", gridcolor="#1E293B"),
                yaxis=dict(title="Mean Hourly Sessions", gridcolor="#1E293B"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig_rain, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: Off-Peak Tariff Simulator
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Dynamic Off-Peak Tariff & Peak-Shaving Simulator")

        s1, s2 = st.columns(2)
        with s1:
            discount_pct = st.slider("Off-Peak Discount (%)", min_value=5, max_value=40, value=20, step=5)
        with s2:
            elasticity = st.slider("Driver Demand Elasticity", min_value=0.20, max_value=1.20, value=0.65, step=0.05)

        sim_df, sim_summary = simulate_offpeak_tariff(
            filtered_test, discount_pct=float(discount_pct), elasticity=float(elasticity)
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Peak Load Shaved (17–21h)", f"{sim_summary['peak_load_shaved_pct']:.1f}%", f"{sim_summary['peak_sessions_shifted']:.0f} sessions shifted")
        k2.metric("Overload Hours Avoided", f"{sim_summary['overload_hours_avoided']} hrs", f"{sim_summary['baseline_overload_hours']} → {sim_summary['simulated_overload_hours']} hrs")
        k3.metric("Baseline Forecast Revenue", f"${sim_summary['baseline_revenue_usd']:,.0f}", "TOU Baseline")
        k4.metric("Simulated Tariff Revenue", f"${sim_summary['simulated_revenue_usd']:,.0f}", f"{sim_summary['revenue_change_pct']:+.2f}% vs baseline")

        hourly_sim = (
            sim_df.groupby("hour", as_index=False)[["baseline_demand", "simulated_demand"]]
            .mean()
        )
        fig_sim = go.Figure()
        fig_sim.add_vrect(
            x0=17, x1=21, fillcolor="rgba(248, 113, 113, 0.14)", line_width=0,
            annotation_text="Peak Tariff Window (17:00-21:00)", annotation_position="top left",
            annotation_font_color="#FCA5A5",
        )
        fig_sim.add_trace(
            go.Scatter(
                x=hourly_sim["hour"],
                y=hourly_sim["baseline_demand"],
                mode="lines+markers",
                name="Baseline Forecast Load",
                line=dict(color="#F87171", width=2.8),
            )
        )
        fig_sim.add_trace(
            go.Scatter(
                x=hourly_sim["hour"],
                y=hourly_sim["simulated_demand"],
                mode="lines+markers",
                name=f"With {discount_pct}% Off-Peak Discount",
                line=dict(color="#34D399", width=2.8),
            )
        )
        fig_sim.update_layout(
            **PLOTLY_LAYOUT,
            title=f"Before vs. After Off-Peak Tariff Peak Shaving ({selected_cluster})",
            height=390,
            xaxis=dict(title="Hour of Day (0-23)", tickmode="linear", dtick=1, gridcolor="#1E293B"),
            yaxis=dict(title="Avg Sessions / Hour", gridcolor="#1E293B"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_sim, use_container_width=True)

        ov_by_cluster = (
            sim_df.groupby("cluster", as_index=False)[["baseline_overload", "simulated_overload"]]
            .sum()
        )
        fig_ov = go.Figure()
        fig_ov.add_trace(go.Bar(x=ov_by_cluster["cluster"], y=ov_by_cluster["baseline_overload"], name="Baseline Overload Hrs", marker_color="#F87171"))
        fig_ov.add_trace(go.Bar(x=ov_by_cluster["cluster"], y=ov_by_cluster["simulated_overload"], name="Simulated Overload Hrs", marker_color="#34D399"))
        fig_ov.update_layout(
            **PLOTLY_LAYOUT,
            title="Grid Overload Hours Avoided by Cluster",
            barmode="group",
            height=300,
            xaxis=dict(title="Station Cluster", gridcolor="#1E293B"),
            yaxis=dict(title="Overload Hours", gridcolor="#1E293B"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_ov, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: Plain-English Time-Series Guide
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Plain-English Time-Series Forecasting Guide")
        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.markdown(
                f"""
                <div class="insight-box">
                    <h4>Why Random Train/Test Splits Leak Future Data</h4>
                    In tabular classification, shuffling rows randomly works. In time-series forecasting, random splits allow the model to see Tuesday 18:00 and Thursday 18:00 while predicting Wednesday 18:00—effectively peeking into the future.<br/><br/>
                    Here, we enforce a <strong>strict chronological split</strong>: <strong>Days 8–70</strong> ({metrics['dataset']['train_rows']:,} rows) for training and <strong>Days 71–90</strong> ({metrics['dataset']['test_rows']:,} rows) exclusively in the future for testing.
                </div>
                <div class="insight-box">
                    <h4>How Past-Only Lags &amp; Cyclical Time Features Work</h4>
                    Trees cannot understand that Hour <code>23</code> and Hour <code>0</code> are 1 hour apart if treated as raw integers. Encoding <code>hour_sin</code>/<code>hour_cos</code> and <code>dow_sin</code>/<code>dow_cos</code> maps time onto a continuous circle.<br/><br/>
                    We also compute <code>lag_1h</code>, <code>lag_24h</code>, <code>lag_168h</code> (same hour last week), and <code>shift(1).rolling(24).mean()</code> strictly per cluster using <strong>only timestamps &lt; t</strong>.
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g2:
            xgb_m = metrics["models"]["xgboost"]
            naive_m = metrics["models"]["seasonal_naive_168h"]
            st.markdown(
                f"""
                <div class="insight-box">
                    <h4>MAE vs. RMSE vs. MAPE in Grid Operations</h4>
                    <strong>MAE ({xgb_m['mae']:.3f} sessions/hr vs. {naive_m['mae']:.3f} Naive)</strong> tells operators the average hourly error in natural units.<br/>
                    <strong>RMSE ({xgb_m['rmse']:.3f} vs. {naive_m['rmse']:.3f} Naive)</strong> squares large errors, heavily penalizing big misses during evening rush spikes that cause charger queues.<br/>
                    <strong>R² ({xgb_m['r2']:.4f})</strong> shows XGBoost explains <strong>{xgb_m['r2']*100:.2f}%</strong> of out-of-sample variance.
                </div>
                <div class="insight-box">
                    <h4>Turning Forecasts into Tariff Peak Shaving</h4>
                    Forecasting alone doesn't prevent transformer overloads—pricing does. By shifting price-elastic drivers out of the <strong>17:00–21:00</strong> peak window with an off-peak discount (20% discount @ 0.65 elasticity), utilities shave <strong>{metrics['default_tariff_simulation']['peak_load_shaved_pct']:.1f}%</strong> of peak load and avoid <strong>{metrics['default_tariff_simulation']['overload_hours_avoided']}</strong> overload hours over 20 test days.
                </div>
                """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
