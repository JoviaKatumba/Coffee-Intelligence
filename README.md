# Coffeeiq

Coffeeiq in full is coffee intelligence which is an object-oriented decision-support dashboard for Uganda coffee export price forecasting and revenue-risk analytics.
,
## How it functions

CoffeeIQ uses Uganda Coffee Development Authority (UCDA) export statistics from FY201415-FY2024/25. It fits different forecasting models, quantifies the forecast and the revenue risk (residual bootstrap + Monte Carlo Value-at-Risk) and then converts the
risk figure to Ugandan shillings via a live exchange-rate API. It later presents all of it
through an interactive Streamlit dashboard.

## Architecture

```
src/coffeeiq/
    data.py          Data layer   — real UCDA series + validated CoffeeExportSeries
    forecasting.py   Model layer  — Forecaster ABC + 4 concrete models, metrics, backtesting
    risk.py          Risk layer   — RiskModel ABC + Monte Carlo / bootstrap / hybrid VaR
    services.py      Service layer— DataService, ModelService, RiskService, FXRateService
    exceptions.py    Custom exception hierarchy (CoffeeIQError and subclasses)
    logging_config.py Shared logger (console + coffeeiq.log)
dashboard/app.py      Presentation layer — Streamlit UI, talks only to the services
notebooks/            Model development, backtesting and risk analysis (executed, 0 errors)
tests/                41 pytest tests across every layer
data/                 Cited UCDA source data (CSV) + data dictionary
```

```
 ┌──────────────┐      ┌───────────────┐      ┌─────────────┐      ┌──────────────┐
 │ dashboard/    │ ───▶ │ services.py   │ ───▶ │ forecasting │      │ data.py      │
 │ app.py (UI)   │      │ (composition  │ ───▶ │ risk.py     │ ───▶ │ (validated   │
 │               │ ◀─── │  root)        │ ◀─── │ (abstract + │      │  series)     │
 └──────────────┘      └───────────────┘      │  concrete)  │      └──────────────┘
                                                └─────────────┘
```

### OOP principles

| Principle | Where |
|---|---|
| Abstraction | `Forecaster` and `RiskModel` are `abc.ABC` classes defining `fit()`/`predict()` and `value_at_risk()` contracts. |
| Inheritance | `LinearTrendForecaster`, `CAGRForecaster`, `NaiveForecaster`, `ExponentialSmoothingForecaster` extend `Forecaster`; `MonteCarloRiskModel`, `BootstrapRiskModel`, `HybridRiskModel` extend `RiskModel`. |
| Polymorphism | `ModelService`/`RiskService`/the dashboard call `.fit()`/`.predict()`/`.value_at_risk()` through the base-class interface, never on a concrete type. |
| Encapsulation | `CoffeeExportSeries` validates and hides its NumPy arrays behind typed accessors; invalid data never leaves the constructor. |
| Composition | `services.py` composes `DataService` + `ModelService` + `RiskService` + `FXRateService` rather than inheriting between them. |

Custom exceptions (`exceptions.py`) and a shared logger (`logging_config.py`) give every
layer consistent error handling and an audit trail of every model fit and API call.

## External API integration

`services.FXRateService` fetches a live USD→UGX rate from the free
[Frankfurter API](https://www.frankfurter.app/) so forecast revenue figures can be shown in
local currency. If the API is unreachable (no network, timeout, bad response), it logs a
warning and falls back to a documented offline rate (`OFFLINE_USD_TO_UGX_RATE` in
`data.py`) — the dashboard always shows a usable number, clearly labelled as live or
fallback.

## Setup and running

```bash
pip install -r requirements.txt

# run the dashboard
streamlit run dashboard/app.py

# run the test suite
pytest tests/ -v

# rebuild and re-execute the development notebook
cd notebooks && python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace model_development.ipynb
```

## Data sources

- Uganda Coffee Development Authority (UCDA), *Coffee Export Performance* monthly/annual
  reports, FY2014/15-FY2024/25 — national export volume (million 60 kg bags) and value
  (USD million). https://ugandacoffee.go.ug
- Export price (USD/kg) is derived as `value / (volume_bags * 60 kg)` and cross-checked
  against UCDA's published average export price per kilogram (agrees within a few US
  cents). See `data/DATA_DICTIONARY.md`.
- Live FX rate: Frankfurter API (European Central Bank reference rates), https://www.frankfurter.app/

## Key finding

All the extrapolative models (linear trend, exponential smoothing) under-predicted the
FY2022/23-FY2024/25 robusta/arabica price cycle. The naive persistence and CAGR
extrapolation ended up being the stronger benchmarks because they were consistent with coffee export prices behaving close to a random walk with occasional large shocks. This is why CoffeeIQ reports a *risk* figure (bootstrap interval + Monte Carlo VaR) alongside every point forecast, rather than treating the point forecast as the answer. Full discussion in
`notebooks/model_development.ipynb` and the project report.

## Limitations

- It focuses on a single commodity (coffee) and a single exporter-share parameter rather than
  multi-commodity and multi-actor modelling.
- Monte Carlo risk assumes Gaussian (normally distributed) residual shocks around the fitted trend and yet real coffee price shocks have heavier tails, which would widen the VaR estimate further.
- Since Foreign exchange rate integration depends on a third-party free Application Programming Interface with no Service Level Agreement, the offline fallback rate has to be updated manually from time to time to stay aligned with live market rates.

## AI-use declaration

Claude (Anthropic) supported some coding and design testing.
