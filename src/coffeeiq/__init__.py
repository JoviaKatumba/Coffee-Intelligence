"""CoffeeIQ — an OOP decision-support system for Uganda coffee export price
forecasting and risk analytics.

Layers (see README.md for the architecture diagram):
    data.py        -> validated UCDA export-series container
    forecasting.py -> Forecaster ABC + concrete models, metrics, backtesting
    risk.py        -> RiskModel ABC + Monte Carlo / bootstrap / hybrid risk estimators
    services.py    -> DataService, ModelService, RiskService, FXRateService
"""
from __future__ import annotations

__version__ = "1.0.0"
