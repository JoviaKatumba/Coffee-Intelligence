"""Custom exception hierarchy for CoffeeIQ.

Every exception the system can deliberately raise descends from CoffeeIQError, so the
presentation layer (the Streamlit dashboard) can catch one base class and still show a
specific, actionable message to the user instead of a traceback.
"""
from __future__ import annotations


class CoffeeIQError(Exception):
    """Base class for all CoffeeIQ-specific errors."""


class InsufficientDataError(CoffeeIQError):
    """Raised when a model or statistic is asked to run on too few observations."""


class InvalidSeriesError(CoffeeIQError):
    """Raised when export-series data fails validation (bad shape, negative values, ...)."""


class ModelNotFittedError(CoffeeIQError):
    """Raised when predict()/fitted() is called before fit()."""


class APIUnavailableError(CoffeeIQError):
    """Raised when an external API (e.g. the FX-rate feed) cannot be reached in time.

    Callers are expected to catch this and fall back to a cached/offline rate rather
    than letting the dashboard crash — see services.FXRateService.get_rate().
    """
