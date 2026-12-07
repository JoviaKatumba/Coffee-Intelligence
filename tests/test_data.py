import numpy as np
import pytest

from coffeeiq.data import CoffeeExportSeries, price_series, volume_series, value_series
from coffeeiq.exceptions import InsufficientDataError, InvalidSeriesError


def test_real_price_series_loads():
    s = price_series()
    assert len(s) == 11
    assert s.years[0] == 2015 and s.years[-1] == 2025


def test_real_data_internally_consistent():
    """Cross-check: value == price * volume * 60kg for every year."""
    price, volume, value = price_series(), volume_series(), value_series()
    recomputed_usd_million = price.values * volume.values * 60
    assert recomputed_usd_million == pytest.approx(value.values, rel=0.02)


def test_rejects_mismatched_lengths():
    with pytest.raises(InvalidSeriesError):
        CoffeeExportSeries("x", [2020, 2021], [1.0], "usd")


def test_rejects_empty_series():
    with pytest.raises(InvalidSeriesError):
        CoffeeExportSeries("x", [], [], "usd")


def test_rejects_negative_values():
    with pytest.raises(InvalidSeriesError):
        CoffeeExportSeries("x", [2020, 2021], [1.0, -2.0], "usd")


def test_rejects_non_increasing_years():
    with pytest.raises(InvalidSeriesError):
        CoffeeExportSeries("x", [2021, 2020], [1.0, 2.0], "usd")


def test_stats_statistics_vs_numpy_ddof():
    s = CoffeeExportSeries("x", [2020, 2021, 2022], [1.0, 2.0, 3.0], "usd")
    stat_stats = s.stats_statistics_module()
    np_pop = s.stats_numpy(ddof=0)
    np_sample = s.stats_numpy(ddof=1)
    assert stat_stats["variance"] == pytest.approx(np_sample["variance"])
    assert np_pop["variance"] < np_sample["variance"]


def test_cagr_hand_calc():
    s = CoffeeExportSeries("x", [2020, 2021, 2022], [100.0, 110.0, 121.0], "usd")
    assert s.cagr() == pytest.approx(0.10, abs=1e-9)


def test_cagr_needs_two_points():
    s = CoffeeExportSeries("x", [2020], [100.0], "usd")
    with pytest.raises(InsufficientDataError):
        s.cagr()


def test_split_train_test():
    s = price_series()
    train, test = s.split(2022)
    assert len(train) + len(test) == len(s)
    assert train.years[-1] == 2022
    assert test.years[0] == 2023


def test_split_rejects_empty_partition():
    s = price_series()
    with pytest.raises(InsufficientDataError):
        s.split(2030)


def test_getitem_by_year():
    s = price_series()
    assert s[2025] == pytest.approx(4.7619, abs=0.01)
    with pytest.raises(KeyError):
        s[1999]


def test_growth_rates_shape():
    s = price_series()
    gr = s.growth_rates()
    assert gr.shape[0] == len(s) - 1
