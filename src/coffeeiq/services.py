"""Service layer: the composition root the dashboard talks to.

DashboardApp (in dashboard/app.py) only ever calls these three services; it never touches
.data, .forecasting or .risk directly. That one layer of indirection is what lets any of
the lower layers change without the UI code changing (composition over inheritance for the
top-level application, inheritance/polymorphism inside each lower layer).
"""
from __future__ import annotations

import time
from typing import Type
from urllib.request import urlopen
from urllib.error import URLError, HTTPError
import json

import numpy as np

from .data import CoffeeExportSeries, OFFLINE_USD_TO_UGX_RATE, price_series, volume_series, value_series
from .exceptions import APIUnavailableError
from .forecasting import (
    Forecaster, MODEL_REGISTRY, bootstrap_intervals, evaluate_models, rolling_origin_backtest,
)
from .risk import BootstrapRiskModel, HybridRiskModel, MonteCarloRiskModel, revenue_at_risk
from .logging_config import get_logger

log = get_logger("services")


class DataService:
    """Loads and exposes the validated UCDA export series. The one place that would
    change if the data source moved from hard-coded constants to a CSV or a live API."""

    def price(self) -> CoffeeExportSeries:
        return price_series()

    def volume(self) -> CoffeeExportSeries:
        return volume_series()

    def value(self) -> CoffeeExportSeries:
        return value_series()


class ModelService:
    """Fits/evaluates forecasting models without the caller needing to know their
    concrete classes — it hands back names from MODEL_REGISTRY and lets the dashboard
    pick one polymorphically."""

    def available_models(self) -> list[str]:
        return list(MODEL_REGISTRY.keys())

    def fit(self, model_name: str, series: CoffeeExportSeries) -> Forecaster:
        cls = MODEL_REGISTRY[model_name]
        return cls().fit(series.years, series.values)

    def backtest(self, series: CoffeeExportSeries, train_end_year: int) -> dict:
        return evaluate_models(series, list(MODEL_REGISTRY.values()), train_end_year)

    def rolling_backtest(self, series: CoffeeExportSeries, model_name: str) -> dict:
        return rolling_origin_backtest(series, MODEL_REGISTRY[model_name])

    def bootstrap_interval(self, model_name: str, series: CoffeeExportSeries, horizon: int):
        cls = MODEL_REGISTRY[model_name]
        return bootstrap_intervals(cls, series.years, series.values, horizon)


class RiskService:
    """Wraps the risk layer: produces a single revenue-at-risk figure for the dashboard."""

    def __init__(self) -> None:
        self.hybrid = HybridRiskModel()

    def assess(self, model: Forecaster, horizon: int, series: CoffeeExportSeries,
               volume_million_bags: float, share_pct: float, confidence: float = 0.95) -> dict:
        mc = MonteCarloRiskModel()
        mc_paths = mc.simulate(model, horizon)
        lo, hi = bootstrap_intervals(type(model), series.years, series.values, horizon)
        boot_interval = np.array([lo, hi])
        price_var = self.hybrid.combined_var(mc_paths, boot_interval, confidence)
        revenue_var = revenue_at_risk(price_var, volume_million_bags, share_pct)
        return {
            "price_var_usd_per_kg": price_var,
            "revenue_at_risk_usd": revenue_var,
            "confidence": confidence,
            "bootstrap_lo": lo.tolist(), "bootstrap_hi": hi.tolist(),
        }


class FXRateService:
    """Live USD->UGX exchange-rate lookup (external-API integration), with a resilient
    offline fallback.

    This is the one place in the system that reaches the network. Any failure —
    timeout, DNS error, bad JSON, non-200 status — is converted into an
    APIUnavailableError and caught here, never left to crash the dashboard; the caller
    always gets a usable rate plus a flag saying whether it was live or cached.
    """

    API_URL = "https://api.frankfurter.app/latest?from=USD&to=UGX"

    def __init__(self, timeout_seconds: float = 5.0) -> None:
        self.timeout_seconds = timeout_seconds

    def _fetch_live(self) -> float:
        try:
            with urlopen(self.API_URL, timeout=self.timeout_seconds) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            return float(payload["rates"]["UGX"])
        except (URLError, HTTPError, KeyError, ValueError, TimeoutError) as exc:
            raise APIUnavailableError(f"FX API unreachable or malformed response: {exc}") from exc

    def get_rate(self) -> dict:
        start = time.monotonic()
        try:
            rate = self._fetch_live()
            log.info("live FX rate fetched: 1 USD = %.1f UGX (%.2fs)", rate, time.monotonic() - start)
            return {"rate": rate, "source": "live", "usd_to_ugx": rate}
        except APIUnavailableError as exc:
            log.warning("FX API unavailable, falling back to offline rate: %s", exc)
            return {"rate": OFFLINE_USD_TO_UGX_RATE, "source": "offline-fallback", "usd_to_ugx": OFFLINE_USD_TO_UGX_RATE}

    def convert_to_ugx(self, usd_amount: float) -> dict:
        info = self.get_rate()
        return {**info, "ugx_amount": usd_amount * info["rate"], "usd_amount": usd_amount}
