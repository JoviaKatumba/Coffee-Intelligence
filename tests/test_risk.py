import numpy as np
import pytest

from coffeeiq.data import price_series
from coffeeiq.forecasting import LinearTrendForecaster
from coffeeiq.risk import BootstrapRiskModel, HybridRiskModel, MonteCarloRiskModel, revenue_at_risk


def test_monte_carlo_var_non_negative():
    s = price_series()
    m = LinearTrendForecaster().fit(s.years, s.values)
    mc = MonteCarloRiskModel(n_sims=500, seed=1)
    paths = mc.simulate(m, horizon=2)
    var = mc.value_at_risk(paths, confidence=0.95)
    assert var >= 0


def test_higher_confidence_gives_larger_or_equal_var():
    s = price_series()
    m = LinearTrendForecaster().fit(s.years, s.values)
    mc = MonteCarloRiskModel(n_sims=2000, seed=1)
    paths = mc.simulate(m, horizon=2)
    var_90 = mc.value_at_risk(paths, confidence=0.90)
    var_99 = mc.value_at_risk(paths, confidence=0.99)
    assert var_99 >= var_90


def test_bootstrap_risk_half_interval_width():
    boot = BootstrapRiskModel()
    interval = np.array([[1.0, 2.0], [3.0, 6.0]])  # lo row, hi row; last column = final step
    var = boot.value_at_risk(interval)
    assert var == pytest.approx((6.0 - 2.0) / 2)


def test_hybrid_model_averages_mc_and_bootstrap():
    s = price_series()
    m = LinearTrendForecaster().fit(s.years, s.values)
    hybrid = HybridRiskModel(MonteCarloRiskModel(n_sims=500, seed=3), BootstrapRiskModel())
    mc_paths = hybrid.mc_model.simulate(m, horizon=2)
    boot_interval = np.array([[1.0, 2.0], [3.0, 6.0]])
    combined = hybrid.combined_var(mc_paths, boot_interval)
    mc_only = hybrid.mc_model.value_at_risk(mc_paths)
    boot_only = hybrid.boot_model.value_at_risk(boot_interval)
    assert combined == pytest.approx((mc_only + boot_only) / 2)


def test_hybrid_value_at_risk_not_implemented_directly():
    hybrid = HybridRiskModel()
    with pytest.raises(NotImplementedError):
        hybrid.value_at_risk(np.zeros((1, 1)))


def test_revenue_at_risk_hand_calc():
    # 1 million bags * 60kg = 60,000,000 kg; 10% share; $0.50/kg VaR
    rev = revenue_at_risk(var_price_usd_per_kg=0.50, volume_million_bags=1.0, share_pct=10.0)
    assert rev == pytest.approx(60_000_000 * 0.50 * 0.10)


def test_revenue_at_risk_rejects_bad_share():
    with pytest.raises(ValueError):
        revenue_at_risk(0.5, 1.0, 0.0)
    with pytest.raises(ValueError):
        revenue_at_risk(0.5, 1.0, 150.0)


def test_revenue_at_risk_rejects_negative_inputs():
    with pytest.raises(ValueError):
        revenue_at_risk(-0.5, 1.0, 10.0)
