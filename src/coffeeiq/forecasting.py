"""Model layer: forecasting models behind one abstract interface, plus evaluation helpers.

Polymorphism in action: ModelService and the dashboard call `model.fit()` / `model.predict()`
on whichever concrete Forecaster subclass the user picked, without an if/elif chain on type.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence, Type

import numpy as np

from .exceptions import InsufficientDataError, ModelNotFittedError
from .logging_config import get_logger

log = get_logger("forecasting")


class Forecaster(ABC):
    """Abstract base class: fit on (years, values) then predict `horizon` future steps."""

    name: str = "forecaster"

    def __init__(self) -> None:
        self.years_: np.ndarray | None = None
        self.values_: np.ndarray | None = None

    def fit(self, years: Sequence[float], values: Sequence[float]) -> "Forecaster":
        y = np.asarray(years, dtype=float)
        v = np.asarray(values, dtype=float)
        if y.size < 2 or y.shape != v.shape:
            raise InsufficientDataError("need at least 2 observations with matching lengths")
        self.years_, self.values_ = y, v
        self._fit(y, v)
        log.info("fitted %s on %d observations (%.0f-%.0f)", self.name, y.size, y[0], y[-1])
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.years_ is None:
            raise ModelNotFittedError("call fit() before predict()")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        out = self._predict(int(horizon))
        log.info("%s predicted %d steps ahead", self.name, horizon)
        return out

    def fitted(self) -> np.ndarray:
        if self.years_ is None:
            raise ModelNotFittedError("call fit() before fitted()")
        return self._fitted()

    @abstractmethod
    def _fit(self, years: np.ndarray, values: np.ndarray) -> None: ...

    @abstractmethod
    def _predict(self, horizon: int) -> np.ndarray: ...

    @abstractmethod
    def _fitted(self) -> np.ndarray: ...


class LinearTrendForecaster(Forecaster):
    """Straight line fitted with np.polyfit(deg=1)."""

    name = "Linear trend"

    def _fit(self, years, values):
        self.coef_ = np.polyfit(years, values, 1)

    def _predict(self, horizon):
        future = self.years_[-1] + np.arange(1, horizon + 1)
        return np.polyval(self.coef_, future)

    def _fitted(self):
        return np.polyval(self.coef_, self.years_)


class CAGRForecaster(Forecaster):
    """Exponential growth at the historical CAGR, extrapolated from the last observation."""

    name = "CAGR / exponential"

    def _fit(self, years, values):
        periods = len(values) - 1
        self.rate_ = (values[-1] / values[0]) ** (1 / periods) - 1
        self.start_ = values[0]

    def _predict(self, horizon):
        return self.values_[-1] * (1 + self.rate_) ** np.arange(1, horizon + 1)

    def _fitted(self):
        return self.start_ * (1 + self.rate_) ** np.arange(len(self.values_))


class NaiveForecaster(Forecaster):
    """Persistence: tomorrow = today.

    The natural benchmark for a price series — commodity prices behave close to a random
    walk (weak-form market efficiency), so the best predictor of next year's price is
    often this year's price, not an extrapolated trend.
    """

    name = "Naive (persistence)"

    def _fit(self, years, values):
        self.last_ = values[-1]

    def _predict(self, horizon):
        return np.full(horizon, self.last_)

    def _fitted(self):
        return np.concatenate([[self.values_[0]], self.values_[:-1]])


class ExponentialSmoothingForecaster(Forecaster):
    """Simple exponential smoothing with a grid-searched smoothing constant alpha."""

    name = "Exponential smoothing"

    def __init__(self, alpha: float | None = None) -> None:
        super().__init__()
        self.alpha_param = alpha

    def _fit(self, years, values):
        if self.alpha_param is not None:
            self.alpha_ = self.alpha_param
        else:
            self.alpha_ = self._grid_search_alpha(values)
        level = values[0]
        levels = [level]
        for v in values[1:]:
            level = self.alpha_ * v + (1 - self.alpha_) * level
            levels.append(level)
        self.levels_ = np.array(levels)

    @staticmethod
    def _grid_search_alpha(values: np.ndarray) -> float:
        best_alpha, best_sse = 0.5, np.inf
        for alpha in np.arange(0.05, 1.0, 0.05):
            level = values[0]
            sse = 0.0
            for v in values[1:]:
                sse += (v - level) ** 2
                level = alpha * v + (1 - alpha) * level
            if sse < best_sse:
                best_sse, best_alpha = sse, alpha
        return float(best_alpha)

    def _predict(self, horizon):
        return np.full(horizon, self.levels_[-1])

    def _fitted(self):
        return np.concatenate([[self.values_[0]], self.levels_[:-1]])


MODEL_REGISTRY: dict[str, Type[Forecaster]] = {
    cls.name: cls
    for cls in (LinearTrendForecaster, CAGRForecaster, NaiveForecaster, ExponentialSmoothingForecaster)
}


# ------------------------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------------------------
def mae(actual, pred) -> float:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.mean(np.abs(a - p)))


def rmse(actual, pred) -> float:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.sqrt(np.mean((a - p) ** 2)))


def mape(actual, pred) -> float:
    """Mean absolute percentage error (%). Actual values must be non-zero."""
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    if np.any(a == 0):
        raise ValueError("MAPE undefined when an actual value is zero")
    return float(np.mean(np.abs((a - p) / a)) * 100)


def evaluate_models(series, models: Sequence[Type[Forecaster]], train_end_year: int) -> dict[str, dict[str, float]]:
    """Train on <= train_end_year, test on the rest; return MAE/RMSE/MAPE per model."""
    train, test = series.split(train_end_year)
    out: dict[str, dict[str, float]] = {}
    for cls in models:
        m = cls().fit(train.years, train.values)
        pred = m.predict(len(test))
        out[cls.name] = {"MAE": mae(test.values, pred), "RMSE": rmse(test.values, pred), "MAPE": mape(test.values, pred)}
    return out


def rolling_origin_backtest(series, model_cls: Type[Forecaster], min_train: int = 4) -> dict[str, float]:
    """Walk-forward (rolling-origin) one-step-ahead backtest: refit at every origin."""
    years, values = series.years, series.values
    if len(values) <= min_train:
        raise InsufficientDataError(f"need more than {min_train} observations for a rolling backtest")
    errors = []
    for i in range(min_train, len(values)):
        m = model_cls().fit(years[:i], values[:i])
        pred = m.predict(1)[0]
        errors.append(values[i] - pred)
    errors = np.array(errors)
    return {"MAE": float(np.mean(np.abs(errors))), "RMSE": float(np.sqrt(np.mean(errors ** 2))), "n_origins": len(errors)}


def bootstrap_intervals(model_cls: Type[Forecaster], years, values, horizon: int,
                         n_boot: int = 1000, alpha: float = 0.05, seed: int = 42):
    """Residual bootstrap prediction intervals (centred residuals, 1,000 resamples)."""
    rng = np.random.default_rng(seed)
    years = np.asarray(years, float)
    values = np.asarray(values, float)
    base = model_cls().fit(years, values)
    resid = values - base.fitted()
    resid = resid - resid.mean()
    sims = np.empty((n_boot, horizon))
    for b in range(n_boot):
        pseudo = base.fitted() + rng.choice(resid, size=resid.size, replace=True)
        m = model_cls().fit(years, pseudo)
        sims[b] = m.predict(horizon) + rng.choice(resid, size=horizon, replace=True)
    lo = np.percentile(sims, 100 * alpha / 2, axis=0)
    hi = np.percentile(sims, 100 * (1 - alpha / 2), axis=0)
    return lo, hi
