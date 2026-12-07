"""Data layer: real UCDA coffee export statistics and the validated series container.

Source
------
Uganda Coffee Development Authority (UCDA) monthly/annual export performance reports,
financial years 2014/15-2024/25 (a financial year runs July-June; FY2014/15 is labelled
2015 below, matching UCDA's own convention). `VOLUME_MILLION_BAGS` and `VALUE_USD_MILLION`
are the two independently reported UCDA figures; `PRICE_USD_PER_KG` is derived as
value / (volume_bags * 60 kg) and cross-checked against UCDA's published "average export
price per kilogram" series, which agree to within a few US cents. See README.md for the
full citation list.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .exceptions import InsufficientDataError, InvalidSeriesError

YEARS = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
VOLUME_MILLION_BAGS = [3.24, 3.56, 4.20, 4.50, 4.40, 5.11, 6.08, 5.86, 5.76, 6.13, 7.70]
VALUE_USD_MILLION = [403.0, 352.0, 490.0, 492.0, 433.95, 496.0, 559.0, 877.66, 846.02, 1140.0, 2200.0]
PRICE_USD_PER_KG = [
    round(v * 1_000_000 / (q * 1_000_000 * 60), 4)
    for v, q in zip(VALUE_USD_MILLION, VOLUME_MILLION_BAGS)
]

#: Offline fallback USD->UGX rate, used only when the live FX API is unreachable
#: (see services.FXRateService). Approximate mid-2025 interbank rate; always logged
#: as a fallback so a report reader can see when live data was not used.
OFFLINE_USD_TO_UGX_RATE = 3700.0


@dataclass(frozen=True)
class DataPoint:
    """One (year, value) observation — used when the dashboard needs a single row."""

    year: int
    value: float


class CoffeeExportSeries:
    """A validated container for one yearly UCDA export metric (price, volume or value).

    Encapsulation: the raw NumPy arrays are never mutated from outside; every derived
    statistic is computed through a method, and the constructor rejects malformed data
    before it can propagate into a model.
    """

    def __init__(self, name: str, years: Sequence[int], values: Sequence[float], unit: str) -> None:
        years_arr = np.asarray(years, dtype=float)
        vals_arr = np.asarray(values, dtype=float)
        if years_arr.size == 0 or vals_arr.size == 0:
            raise InvalidSeriesError("years and values must not be empty")
        if years_arr.shape != vals_arr.shape:
            raise InvalidSeriesError(
                f"years and values must have equal length ({years_arr.size} != {vals_arr.size})"
            )
        if np.any(vals_arr < 0):
            raise InvalidSeriesError("values must not be negative")
        if np.any(np.diff(years_arr) <= 0):
            raise InvalidSeriesError("years must be strictly increasing")
        self.name: str = name
        self.unit: str = unit
        self.years: np.ndarray = years_arr.astype(int)
        self.values: np.ndarray = vals_arr

    def __repr__(self) -> str:
        return (
            f"CoffeeExportSeries(name={self.name!r}, years={self.years[0]}-{self.years[-1]}, "
            f"n={len(self)}, last={self.values[-1]:,.2f} {self.unit})"
        )

    def __len__(self) -> int:
        return int(self.values.size)

    def __getitem__(self, year: int) -> float:
        idx = np.where(self.years == year)[0]
        if idx.size == 0:
            raise KeyError(f"no observation for year {year}")
        return float(self.values[idx[0]])

    # ---- descriptive statistics -------------------------------------------------
    def stats_statistics_module(self) -> dict[str, float]:
        """Mean/median/variance/std using the `statistics` module (sample, ddof=1)."""
        v = self.values.tolist()
        return {
            "mean": statistics.mean(v), "median": statistics.median(v),
            "variance": statistics.variance(v), "std": statistics.stdev(v),
        }

    def stats_numpy(self, ddof: int = 0) -> dict[str, float]:
        """Same statistics using NumPy. `ddof=0` (default) gives population variance."""
        v = self.values
        return {
            "mean": float(np.mean(v)), "median": float(np.median(v)),
            "variance": float(np.var(v, ddof=ddof)), "std": float(np.std(v, ddof=ddof)),
        }

    def coefficient_of_variation(self) -> float:
        m = float(np.mean(self.values))
        if m == 0:
            raise InsufficientDataError("mean is zero; coefficient of variation undefined")
        return float(np.std(self.values, ddof=1) / m)

    # ---- growth -------------------------------------------------------------------
    def growth_rates(self) -> np.ndarray:
        """Year-on-year growth rates as fractions (length n-1)."""
        return np.diff(self.values) / self.values[:-1]

    def cagr(self) -> float:
        """Compound annual growth rate between first and last observation."""
        periods = len(self) - 1
        if periods < 1:
            raise InsufficientDataError("CAGR needs at least two observations")
        if self.values[0] <= 0:
            raise InvalidSeriesError("first value must be positive for CAGR")
        return float((self.values[-1] / self.values[0]) ** (1 / periods) - 1)

    def split(self, train_end_year: int) -> tuple["CoffeeExportSeries", "CoffeeExportSeries"]:
        """Split into train (<= train_end_year) and test (> train_end_year)."""
        mask = self.years <= train_end_year
        if mask.all() or not mask.any():
            raise InsufficientDataError("train_end_year leaves an empty train or test set")
        return (
            CoffeeExportSeries(self.name, self.years[mask], self.values[mask], self.unit),
            CoffeeExportSeries(self.name, self.years[~mask], self.values[~mask], self.unit),
        )

    def to_records(self) -> list[DataPoint]:
        return [DataPoint(int(y), float(v)) for y, v in zip(self.years, self.values)]


def price_series() -> CoffeeExportSeries:
    return CoffeeExportSeries("Export price", YEARS, PRICE_USD_PER_KG, "USD/kg")


def volume_series() -> CoffeeExportSeries:
    return CoffeeExportSeries("Export volume", YEARS, VOLUME_MILLION_BAGS, "million 60kg bags")


def value_series() -> CoffeeExportSeries:
    return CoffeeExportSeries("Export value", YEARS, VALUE_USD_MILLION, "USD million")
