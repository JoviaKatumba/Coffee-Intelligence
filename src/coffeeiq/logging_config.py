"""Centralised logging for CoffeeIQ.

Every model fit and every external API call is logged, so a run of the dashboard can be
reconstructed afterwards (reproducibility) and so failures are visible without crashing
the UI. Call `get_logger(__name__)` from any module rather than configuring logging
ad hoc.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

_LOG_PATH = Path(__file__).resolve().parent.parent.parent / "coffeeiq.log"
_CONFIGURED = False


def _configure() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    root = logging.getLogger("coffeeiq")
    root.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    root.addHandler(stream)

    try:
        file_handler = logging.FileHandler(_LOG_PATH, encoding="utf-8")
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
    except OSError:
        # Read-only filesystem, container without write access, etc. Console logging
        # alone is enough to keep the application functional.
        pass

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    _configure()
    return logging.getLogger(f"coffeeiq.{name}")
