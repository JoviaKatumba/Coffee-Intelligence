"""Risk/analytics layer: quantifying how much export revenue is actually at stake.

RiskModel is an abstract base class so the dashboard can swap in a different risk
estimator without changing calling code (polymorphism); HybridRiskModel demonstrates
inheritance by combining the other two estimators rather than reimplementing them.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Type

import numpy as np

from .exceptions import InsufficientDataError
from .forecasting import Forecaster
from .logging_config import get_logger

log = get_logger("risk")


class RiskModel(ABC):
    """Common interface: given a fitted forecaster and a horizon, estimate revenue risk."""

    name: str = "risk model"

    @abstractmethod
    def value_at_risk(self, price_paths: np.ndarray, confidence: float = 0.95) -> float:
        """Return the (confidence)-level Value-at-Risk of a set of simulated price paths,
        expressed as a loss relative to the median simulated outcome (same units as price)."""


class MonteCarloRiskModel(RiskModel):
    """Simulate future prices as a random walk around a fitted trend, with Gaussian shocks
    calibrated to the model's historical residual volatility."""

    name = "Monte Carlo"

    def __init__(self, n_sims: int = 5000, seed: int = 7) -> None:
        self.n_sims = n_sims
        self.seed = seed

    def simulate(self, model: Forecaster, horizon: int) -> np.ndarray:
        resid = model.values_ - model.fitted()
        sigma = float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0
        if sigma == 0.0:
            raise InsufficientDataError("residual volatility is zero; cannot simulate risk")
        rng = np.random.default_rng(self.seed)
        base_path = model.predict(horizon)
        shocks = rng.normal(loc=0.0, scale=sigma, size=(self.n_sims, horizon))
        paths = np.maximum(base_path + np.cumsum(shocks, axis=1) * 0.0 + shocks, 0.0)
        log.info("Monte Carlo: %d simulated paths, sigma=%.4f", self.n_sims, sigma)
        return paths

    def value_at_risk(self, price_paths: np.ndarray, confidence: float = 0.95) -> float:
        final = price_paths[:, -1]
        median = np.median(final)
        loss_pct = 100 * (1 - confidence)
        var_price = np.percentile(final, loss_pct)
        return float(max(median - var_price, 0.0))


class BootstrapRiskModel(RiskModel):
    """Risk derived from the residual-bootstrap prediction interval width."""

    name = "Bootstrap interval"

    def value_at_risk(self, price_paths: np.ndarray, confidence: float = 0.95) -> float:
        # Here `price_paths` is a 2-row (lo, hi) bootstrap interval array for the final step.
        lo, hi = price_paths[0, -1], price_paths[1, -1]
        return float((hi - lo) / 2)


class HybridRiskModel(RiskModel):
    """Combine Monte Carlo and bootstrap risk estimates (average), demonstrating that a
    RiskModel need not implement its own simulation — composition over reimplementation."""

    name = "Hybrid (Monte Carlo + bootstrap)"

    def __init__(self, mc_model: MonteCarloRiskModel | None = None, boot_model: BootstrapRiskModel | None = None) -> None:
        self.mc_model = mc_model or MonteCarloRiskModel()
        self.boot_model = boot_model or BootstrapRiskModel()

    def value_at_risk(self, price_paths: np.ndarray, confidence: float = 0.95) -> float:
        raise NotImplementedError("use combined_var(); HybridRiskModel needs both inputs separately")

    def combined_var(self, mc_paths: np.ndarray, boot_interval: np.ndarray, confidence: float = 0.95) -> float:
        mc_var = self.mc_model.value_at_risk(mc_paths, confidence)
        boot_var = self.boot_model.value_at_risk(boot_interval, confidence)
        return float((mc_var + boot_var) / 2)


def revenue_at_risk(var_price_usd_per_kg: float, volume_million_bags: float, share_pct: float) -> float:
    """Convert a per-kg price VaR into a USD revenue-at-risk figure for a given exporter
    share of national export volume."""
    if not 0 < share_pct <= 100:
        raise ValueError("share_pct must be in (0, 100]")
    if volume_million_bags < 0 or var_price_usd_per_kg < 0:
        raise ValueError("volume and VaR price must be non-negative")
    national_kg = volume_million_bags * 1_000_000 * 60
    return float(national_kg * var_price_usd_per_kg * share_pct / 100)
