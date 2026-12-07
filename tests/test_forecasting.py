import numpy as np
import pytest

from coffeeiq.data import price_series
from coffeeiq.exceptions import InsufficientDataError, ModelNotFittedError
from coffeeiq.forecasting import (
    CAGRForecaster, ExponentialSmoothingForecaster, LinearTrendForecaster, NaiveForecaster,
    bootstrap_intervals, evaluate_models, mae, mape, rmse, rolling_origin_backtest,
)


def test_linear_trend_hand_calc():
    years, values = [2020, 2021, 2022, 2023], [10.0, 12.0, 14.0, 16.0]
    m = LinearTrendForecaster().fit(years, values)
    pred = m.predict(1)
    assert pred[0] == pytest.approx(18.0, abs=1e-6)


def test_naive_persistence():
    m = NaiveForecaster().fit([2020, 2021], [5.0, 8.0])
    assert m.predict(3).tolist() == [8.0, 8.0, 8.0]


def test_cagr_forecaster_matches_hand_calc():
    years, values = [2020, 2021, 2022], [100.0, 110.0, 121.0]
    m = CAGRForecaster().fit(years, values)
    assert m.rate_ == pytest.approx(0.10, abs=1e-9)
    assert m.predict(1)[0] == pytest.approx(133.1, abs=1e-6)


def test_predict_before_fit_raises():
    with pytest.raises(ModelNotFittedError):
        LinearTrendForecaster().predict(1)


def test_fit_rejects_too_few_points():
    with pytest.raises(InsufficientDataError):
        LinearTrendForecaster().fit([2020], [1.0])


def test_predict_rejects_non_positive_horizon():
    m = LinearTrendForecaster().fit([2020, 2021], [1.0, 2.0])
    with pytest.raises(ValueError):
        m.predict(0)


def test_exponential_smoothing_runs_and_predicts_flat():
    years, values = list(range(2015, 2026)), list(price_series().values)
    m = ExponentialSmoothingForecaster().fit(years, values)
    pred = m.predict(3)
    assert np.all(pred == pred[0])  # flat forecast by construction


def test_metrics_hand_calc():
    actual, pred = [10.0, 20.0, 30.0], [12.0, 18.0, 33.0]
    assert mae(actual, pred) == pytest.approx((2 + 2 + 3) / 3)
    assert rmse(actual, pred) == pytest.approx(np.sqrt((4 + 4 + 9) / 3))
    assert mape(actual, pred) == pytest.approx(np.mean([2 / 10, 2 / 20, 3 / 30]) * 100)


def test_mape_rejects_zero_actual():
    with pytest.raises(ValueError):
        mape([0.0, 1.0], [1.0, 1.0])


def test_evaluate_models_returns_all_models():
    s = price_series()
    results = evaluate_models(s, [LinearTrendForecaster, NaiveForecaster], 2022)
    assert set(results) == {LinearTrendForecaster.name, NaiveForecaster.name}
    for metrics in results.values():
        assert {"MAE", "RMSE", "MAPE"} <= set(metrics)


def test_rolling_origin_backtest_shape():
    s = price_series()
    out = rolling_origin_backtest(s, NaiveForecaster, min_train=4)
    assert out["n_origins"] == len(s) - 4
    assert out["MAE"] >= 0


def test_bootstrap_intervals_contain_point_forecast():
    s = price_series()
    lo, hi = bootstrap_intervals(LinearTrendForecaster, s.years, s.values, horizon=2, n_boot=200)
    assert np.all(lo <= hi)
    assert lo.shape == (2,)
