---
title: French Electricity Probabilistic Forecasting
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Foundation models vs statistical models, conformal intervals
---

# French electricity consumption: probabilistic forecasts

Zero-shot time-series foundation models (Chronos-Bolt, TimesFM 2.5) compared with tuned statistical
and thermosensitive models on RTE eCO2mix data, with conformal prediction intervals.

- **Forecast of the day**: Chronos-Bolt from the latest complete day of the ODRÉ real-time feed,
  with conformal (CQR) 80 % and 95 % intervals. Recomputed once a day by a GitHub Actions job.
- **Backtest explorer**: every model of the rolling-origin backtest (194 daily origins, 81 monthly),
  with native or conformal intervals.
- **Metrics**: point and interval metrics, Diebold-Mariano tests.

This is a static site: the files are built by `app/build_site.py` in the source repository and no
model runs in the browser. Code, protocol and limitations:
https://github.com/islem1213/PREDICTION_ELECTRICITE_FR

Data: RTE eCO2mix and Weathernews France via ODRÉ, Licence Ouverte v2.0.
