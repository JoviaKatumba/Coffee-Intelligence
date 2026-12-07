"""CoffeeIQ — interactive dashboard (presentation layer).

Run with:  streamlit run dashboard/app.py

This module is deliberately thin: every call here goes through DataService,
ModelService, RiskService or FXRateService. No forecasting, risk or data-validation
logic lives in this file — that keeps the UI replaceable (a CLI or a notebook could sit
on top of the same services) and makes the OOP layers independently testable.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
import streamlit as st

from coffeeiq.exceptions import CoffeeIQError
from coffeeiq.services import DataService, FXRateService, ModelService, RiskService

st.set_page_config(page_title="CoffeeIQ", page_icon="☕", layout="wide")

data_service = DataService()
model_service = ModelService()
risk_service = RiskService()
fx_service = FXRateService()

st.title("☕ CoffeeIQ — Uganda Coffee Export Price Intelligence")
st.caption(
    "Real UCDA export statistics (FY2014/15-2024/25) · forecasting · risk analytics · "
    "built for CSC8101 (OOP with Python)"
)

series = data_service.price()
df = pd.DataFrame({"Year": series.years, "Price (USD/kg)": series.values})

with st.sidebar:
    st.header("Controls")
    model_name = st.selectbox("Forecasting model", model_service.available_models())
    horizon = st.slider("Forecast horizon (years)", 1, 5, 2)
    share_pct = st.slider("Exporter / cooperative market share (%)", 0.1, 20.0, 2.0, step=0.1)
    confidence = st.select_slider("Risk confidence level", options=[0.90, 0.95, 0.99], value=0.95)
    st.divider()
    st.caption("Exception handling demo: try horizon=0 or a tiny share to see a graceful error.")

st.subheader("1. Historical export price")
st.line_chart(df.set_index("Year"))
st.dataframe(df, use_container_width=True, hide_index=True)

st.subheader("2. Forecast")
try:
    model = model_service.fit(model_name, series)
    forecast = model.predict(horizon)
    future_years = [int(series.years[-1]) + i for i in range(1, horizon + 1)]
    fc_df = pd.DataFrame({"Year": future_years, "Forecast (USD/kg)": forecast})
    st.dataframe(fc_df, use_container_width=True, hide_index=True)

    backtest = model_service.backtest(series, train_end_year=int(series.years[-3]))
    st.caption("Backtest (train on all but the last 3 years, test on the rest):")
    st.dataframe(pd.DataFrame(backtest).T, use_container_width=True)
except CoffeeIQError as exc:
    st.error(f"Could not produce a forecast: {exc}")

st.subheader("3. Revenue risk")
try:
    volume = data_service.volume()
    risk = risk_service.assess(
        model, horizon=horizon, series=series,
        volume_million_bags=float(volume.values[-1]), share_pct=share_pct, confidence=confidence,
    )
    col1, col2 = st.columns(2)
    col1.metric("Price Value-at-Risk (USD/kg)", f"{risk['price_var_usd_per_kg']:.3f}")
    col2.metric("Revenue at risk (USD)", f"{risk['revenue_at_risk_usd']:,.0f}")

    fx = fx_service.convert_to_ugx(risk["revenue_at_risk_usd"])
    source_note = "live rate" if fx["source"] == "live" else "offline fallback rate (API unreachable)"
    st.caption(f"≈ UGX {fx['ugx_amount']:,.0f} at 1 USD = {fx['rate']:,.0f} UGX ({source_note})")
except CoffeeIQError as exc:
    st.error(f"Could not assess risk: {exc}")

st.divider()
st.caption(
    "Data: Uganda Coffee Development Authority (UCDA) export performance reports. "
    "FX rate: Frankfurter API (frankfurter.app), falling back to an offline estimate if unreachable."
)
