---
title: French Electricity Probabilistic Forecasting
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Foundation models vs statistical models, conformal intervals
---

# French electricity consumption: probabilistic forecasts

Zero-shot time-series foundation models (Chronos-Bolt, TimesFM 2.5) compared with tuned statistical
and thermosensitive models on RTE eCO2mix data, with conformal prediction intervals.

- **Forecast of the day**: Chronos-Bolt from the latest complete day of the ODRÉ real-time feed,
  with conformal (CQR) 80 % and 95 % intervals. Computed on demand and cached for the day.
- **Backtest explorer**: every model of the rolling-origin backtest (194 daily origins, 81 monthly),
  with native or conformal intervals.
- **Metrics**: point and interval metrics, Diebold-Mariano tests.

Backtest results are precomputed (`assets/`, built by `scripts/build_app_assets.py` in the source
repository). Code, protocol and limitations: https://github.com/islem1213/PREDICTION_ELECTRICITE_FR

Data: RTE eCO2mix and Weathernews France via ODRÉ, Licence Ouverte v2.0.
