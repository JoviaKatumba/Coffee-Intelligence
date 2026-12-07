import pytest

from coffeeiq.data import OFFLINE_USD_TO_UGX_RATE
from coffeeiq.exceptions import APIUnavailableError
from coffeeiq.services import DataService, FXRateService, ModelService, RiskService


def test_data_service_returns_series_for_all_metrics():
    ds = DataService()
    assert len(ds.price()) == len(ds.volume()) == len(ds.value())


def test_model_service_lists_all_registered_models():
    ms = ModelService()
    names = ms.available_models()
    assert "Linear trend" in names and "Naive (persistence)" in names
    assert len(names) == 4


def test_model_service_fit_returns_usable_forecaster():
    ms = ModelService()
    s = DataService().price()
    model = ms.fit("CAGR / exponential", s)
    pred = model.predict(2)
    assert len(pred) == 2


def test_model_service_backtest_covers_every_model():
    ms = ModelService()
    s = DataService().price()
    out = ms.backtest(s, train_end_year=2022)
    assert len(out) == len(ms.available_models())


def test_risk_service_assess_returns_expected_keys():
    ms, rs, ds = ModelService(), RiskService(), DataService()
    s = ds.price()
    model = ms.fit("Linear trend", s)
    out = rs.assess(model, horizon=2, series=s, volume_million_bags=7.7, share_pct=2.0)
    assert {"price_var_usd_per_kg", "revenue_at_risk_usd", "confidence"} <= set(out)
    assert out["price_var_usd_per_kg"] >= 0
    assert out["revenue_at_risk_usd"] >= 0


def test_fx_service_falls_back_offline_when_api_unreachable(monkeypatch):
    fx = FXRateService(timeout_seconds=0.01)

    def _boom():
        raise APIUnavailableError("simulated outage")

    monkeypatch.setattr(fx, "_fetch_live", _boom)
    result = fx.get_rate()
    assert result["source"] == "offline-fallback"
    assert result["rate"] == OFFLINE_USD_TO_UGX_RATE


def test_fx_service_uses_live_rate_when_available(monkeypatch):
    fx = FXRateService()
    monkeypatch.setattr(fx, "_fetch_live", lambda: 3650.0)
    result = fx.get_rate()
    assert result == {"rate": 3650.0, "source": "live", "usd_to_ugx": 3650.0}


def test_fx_service_convert_to_ugx(monkeypatch):
    fx = FXRateService()
    monkeypatch.setattr(fx, "_fetch_live", lambda: 3700.0)
    out = fx.convert_to_ugx(100.0)
    assert out["ugx_amount"] == pytest.approx(370_000.0)
