# Probabilistic forecasting of French electricity consumption

Zero-shot time-series foundation models (Chronos-Bolt, TimesFM 2.5) against tuned statistical and
thermosensitive models, with conformal prediction intervals, evaluated by rolling-origin backtesting
on RTE eCO2mix data, 2012-2026.

**Demo: [huggingface.co/spaces/islem231323/french-electricity-forecasting](https://huggingface.co/spaces/islem231323/french-electricity-forecasting)**
(forecast of the day with conformal intervals, backtest explorer, metric tables).

**Status: phase 3 of 4** (data, baselines, foundation models, conformal intervals, expert aggregation,
demo). Next: CI and final write-up (phase 4).

**Research question.** Does a time-series foundation model used zero-shot do better than well-tuned
statistical models on French load, for point accuracy and for the quality of its uncertainty? Does
conformal prediction improve interval calibration?

## Key findings

All figures come from the tables in [Results](#results), generated from `results/`.

1. **Zero-shot foundation models match the best weather-free statistical models, not the best model
   with temperature.** Daily, 90 days ahead: Chronos-Bolt base MAE 3,062 MW, harmonic regression
   without temperature 3,088 MW, the same regression with climatological temperature 2,942 MW. At
   30 days all three foundation models are significantly less accurate than that regression
   (Diebold-Mariano p = 0.044, 0.003, 0.012). Monthly, one month ahead, TimesFM has the lowest MAE
   of all ex ante models (1,241 GWh vs 1,260 GWh for AutoARIMA), a difference that is not
   significant (p = 0.23).
2. **After conformal recalibration, foundation models give the best daily uncertainty.** Over 90
   days, the interval quantile loss is 696 (Chronos-Bolt base) and 705 (TimesFM) against 717 for the
   best classical model, with no significant difference (p = 0.36 and 0.58). Monthly, over 12
   months, the classical models keep the edge, significantly against both Chronos-Bolt sizes
   (p = 0.03 and 0.01).
3. **Native intervals are often miscalibrated, and conformal prediction fixes it.** The native 80 %
   band of the foundation models covers 68 % to 77 % of daily outcomes at 7 days. The harmonic
   regression with temperature treats the weather scenario as known, so its 95 % intervals cover
   65 % of outcomes at 7 days. After conformal calibration, daily coverage of every ex ante model
   lies between 78.7 % and 82.5 % (nominal 80 %) and between 92.9 % and 95.4 % (nominal 95 %).
   Monthly, conformal intervals tend to over-cover (AutoARIMA 95 %: 93.3 % native, 97.6 % conformal
   over 12 months), because the calibration window contains the COVID shock.
4. **Weather information matters more than the model.** With realised temperature, the daily
   regression's 30-day MAE falls to 1,221 MW, against 2,816 MW with climatology. The foundation
   models used here are univariate and cannot exploit a weather forecast.
5. **Foundation models are useful experts in an aggregation.** Adding them to the pool of monthly
   ex ante experts lowers the ML-Poly aggregate's MAE from 1,337 to 1,232 GWh. Online aggregation
   does not beat the uniform average of the same pool, though (1,232 GWh).

## Pipeline

```mermaid
flowchart LR
    A[ODRE API<br/>eco2mix-national-cons-def<br/>temperature-quotidienne-regionale] -->|download_data.py| B[(data/raw<br/>parquet cache)]
    B --> C[Daily table<br/>local days, DST-aware]
    B --> D[National temperature<br/>12 mainland regions]
    D --> C
    C --> E[Monthly table]
    C -->|run_backtest.py| F[Daily backtests<br/>194 origins, H = 90 days]
    E -->|run_backtest.py| G[Monthly backtests<br/>81 origins, H = 12 months]
    F --> H[results/backtest]
    G --> H
    H -->|evaluate.py| I[Conformal intervals<br/>metrics, DM tests<br/>aggregation]
    I -->|make_tables.py| J[README tables]
```

## Data

| Dataset (ODRÉ id) | Content | Coverage used |
|---|---|---|
| `eco2mix-national-cons-def` (RTE) | national consumption, MW, every 30 min; "définitives" up to 2025, "consolidées" in 2026 | 2012-01-01 to 2026-08-31 |
| `temperature-quotidienne-regionale` (Weathernews France) | daily min / mean / max temperature per region | 2016-01-01 to 2026-08-31 |

Both are published on ODRÉ under the Licence Ouverte v2.0 (Etalab) and are downloaded through the
Opendatasoft Explore API v2.1 (`https://odre.opendatasoft.com/api/explore/v2.1`, full-table
`exports/parquet` endpoint), then cached in `data/raw/`. The modelling end date is frozen in
`configs/config.yaml` because consolidated data keep being revised.

Processing choices (`src/elecfr/data/build.py`, covered by tests):
- Days are Europe/Paris local days. A day needs at least 44 of its half-hours (46 on the spring DST
  day, 50 on the autumn one). No day was dropped over 2012-2026.
- Daily target: mean power (MW). Monthly target: energy (GWh), the sum of daily energies.
- National temperature: unweighted mean of the 12 mainland regions. Corsica is excluded because it
  is outside the eCO2mix national perimeter. The source misses isolated days (since 2024, the last
  day of most months): 37 days are linearly interpolated and flagged.

## Models

| Family | Models |
|---|---|
| Naive | seasonal naive: 7 days, 364 days (same weekday last year), 12 months |
| Exponential smoothing | AutoETS (weekly season for daily data, yearly for monthly); MSTL (7 and 365 days) with an AutoETS trend |
| ARIMA | AutoARIMA (monthly); dynamic harmonic regression (DHR, daily): stationary ARIMA errors with weekly seasonal terms, 4 yearly Fourier pairs and calendar dummies, fitted on the last 3 years; optionally with heating / cooling degree days |
| Machine learning | LightGBM via mlforecast: lags 1, 7, 14, 28, 364, rolling means, calendar, optionally smoothed temperature and degree days; recursive |
| Thermosensitive (monthly, from v0.1) | degree-day regression, the same with AR(1) errors, monthly GAM, gradient boosting, hybrid regression + boosting, daily GAM summed over the month |
| Foundation models (zero-shot) | Chronos-Bolt small (48 M parameters) and base (205 M), TimesFM 2.5 (200 M), context of up to 2,048 points, nine deciles |

Foundation models are used without fine-tuning and on the target series only. On CPU (12 cores),
forecasting the 194 daily origins over 90 days takes 63 s (Chronos-Bolt small), 253 s (base) and
126 s (TimesFM). TimesFM was kept because it installs with pip like Chronos (`timesfm[torch]`).

With the default search, AutoARIMA chose d = 1 for the harmonic regression and produced collapsing
winter forecasts (origin 2023-01-01: 30-day MAE of 27,776 MW, against 3,959 MW with d = 0).
Stationary errors (d = D = 0) are the usual specification when Fourier terms carry the seasonality,
and are imposed.

## Evaluation protocol

- **Rolling origin, expanding window.** Daily: one origin every 14 days, first forecast day
  2019-01-07, horizon 90 days, scored on steps 1..7, 1..30 and 1..90. Monthly: one origin per month,
  cutoffs 2018-12 to 2025-08, horizon 12 months. Only origins with a complete horizon are kept.
- **No leakage.** Models receive the training rows up to the cutoff and, for the forecast period,
  only features known in advance (calendar). Tests check that perturbing post-cutoff targets does
  not change a forecast.
- **Weather regimes** for models with temperature: *realised* weather (conditional forecast: it
  measures model quality but is not available in operations) and *normal* weather (day-of-year
  climatology computed on data up to the cutoff only). Only ex ante models (no realised weather) are
  compared with the foundation models.
- **Conformal intervals** (`src/elecfr/conformal.py`). At each origin, the calibration set is made
  of the errors of earlier origins whose target date is at or before the cutoff, so it strictly
  precedes the test period. Point models get split conformal intervals on absolute errors; models
  with native intervals or quantiles get conformalized quantile regression (CQR, Romano et al.
  2019). Chronos and TimesFM only output deciles, so their 95 % interval is obtained by CQR on top
  of the 10-90 % band. Scores are pooled by step bucket (daily 1-7, 8-30, 31-90; monthly 1-3, 4-12)
  over a rolling window (2 years daily, 3 years monthly), with at least 50 (daily) or 30 (monthly)
  scores. Probabilistic metrics are computed on the origins where every model has a conformal
  interval (186 daily, 70 monthly), for native and conformal intervals alike.
- **Metrics.** Point: MAE, RMSE, MASE (scaled by the in-sample seasonal-naive MAE at each origin,
  m = 7 daily, m = 12 monthly), sMAPE. Intervals: empirical coverage at 80 % and 95 %, mean width,
  Winkler score, and an interval quantile loss (QL): the mean pinball loss over the quantiles 0.025,
  0.1, 0.5, 0.9, 0.975, a coarse discretisation of CRPS / 2 that puts point and quantile models on
  the same footing.
- **Diebold-Mariano tests** (Harvey-Leybourne-Newbold correction) between each foundation model and
  the best ex ante classical model, on per-origin mean squared errors and quantile losses. Forecast
  windows of successive origins overlap, so the HAC variance uses ceil(H / step) - 1 lags.
- **Sub-periods** by target date: pre-COVID (2019-01 to 2020-02), COVID (2020-03 to 2021-06),
  pre-crisis (2021-07 to 2022-08), energy crisis (2022-09 to 2023-12), post-crisis (2024-01 to
  2026-08). They are reported separately rather than excluded: the breaks are part of what an
  operational forecaster faces.
- **Sequential aggregation** of the monthly ex ante experts one month ahead (EWA, EG, ridge with
  online-calibrated parameters, ML-Poly), compared with a posteriori oracles.

## Results

All numbers in this section are generated by `scripts/make_tables.py` from the files in `results/`.
"(FM)" marks foundation models.

<!-- RESULTS:BEGIN -->

### Daily (target: daily mean load, MW; 194 origins, one every 14 days, from 2019-01-06)

#### Point forecasts, days 1..7

| Model                                   |   MAE (MW) |   RMSE (MW) |   MASE |   sMAPE (%) |
|:----------------------------------------|-----------:|------------:|-------:|------------:|
| DHR-AutoARIMA + temp [realised weather] |      1,006 |       1,370 |  0.296 |        1.97 |
| LightGBM + temp [realised weather]      |      1,505 |       2,199 |  0.443 |        2.78 |
| LightGBM + temp [normal weather]        |      2,355 |       3,435 |  0.694 |        4.32 |
| LightGBM                                |      2,370 |       3,571 |  0.698 |        4.31 |
| DHR-AutoARIMA                           |      2,378 |       3,576 |  0.701 |        4.4  |
| DHR-AutoARIMA + temp [normal weather]   |      2,433 |       3,432 |  0.717 |        4.53 |
| AutoETS (weekly)                        |      2,509 |       3,990 |  0.739 |        4.61 |
| MSTL + AutoETS                          |      2,582 |       3,805 |  0.76  |        4.81 |
| Chronos-Bolt base (FM)                  |      2,586 |       3,714 |  0.761 |        4.87 |
| TimesFM 2.5 (FM)                        |      2,603 |       3,695 |  0.767 |        4.84 |
| Chronos-Bolt small (FM)                 |      2,692 |       3,885 |  0.793 |        5.07 |
| Seasonal naive (7d)                     |      3,369 |       4,973 |  0.992 |        6.11 |
| Seasonal naive (364d)                   |      3,901 |       5,507 |  1.148 |        7.17 |

#### Point forecasts, days 1..30

| Model                                   |   MAE (MW) |   RMSE (MW) |   MASE |   sMAPE (%) |
|:----------------------------------------|-----------:|------------:|-------:|------------:|
| DHR-AutoARIMA + temp [realised weather] |      1,221 |       1,685 |  0.36  |        2.4  |
| LightGBM + temp [realised weather]      |      1,788 |       2,549 |  0.526 |        3.35 |
| DHR-AutoARIMA + temp [normal weather]   |      2,816 |       3,922 |  0.83  |        5.21 |
| DHR-AutoARIMA                           |      2,950 |       4,280 |  0.87  |        5.42 |
| TimesFM 2.5 (FM)                        |      2,969 |       4,138 |  0.875 |        5.52 |
| LightGBM + temp [normal weather]        |      3,013 |       4,271 |  0.888 |        5.5  |
| Chronos-Bolt base (FM)                  |      3,035 |       4,324 |  0.895 |        5.62 |
| LightGBM                                |      3,204 |       4,688 |  0.944 |        5.76 |
| Chronos-Bolt small (FM)                 |      3,350 |       4,824 |  0.988 |        6.2  |
| MSTL + AutoETS                          |      3,456 |       4,902 |  1.018 |        6.4  |
| Seasonal naive (364d)                   |      3,971 |       5,651 |  1.17  |        7.29 |
| AutoETS (weekly)                        |      4,120 |       6,049 |  1.214 |        7.5  |
| Seasonal naive (7d)                     |      4,785 |       6,799 |  1.411 |        8.72 |

#### Point forecasts, days 1..90

| Model                                   |   MAE (MW) |   RMSE (MW) |   MASE |   sMAPE (%) |
|:----------------------------------------|-----------:|------------:|-------:|------------:|
| DHR-AutoARIMA + temp [realised weather] |      1,364 |       1,875 |  0.402 |        2.69 |
| LightGBM + temp [realised weather]      |      1,944 |       2,734 |  0.573 |        3.66 |
| DHR-AutoARIMA + temp [normal weather]   |      2,942 |       4,088 |  0.869 |        5.48 |
| Chronos-Bolt base (FM)                  |      3,062 |       4,293 |  0.904 |        5.73 |
| DHR-AutoARIMA                           |      3,088 |       4,326 |  0.912 |        5.74 |
| TimesFM 2.5 (FM)                        |      3,099 |       4,275 |  0.914 |        5.82 |
| LightGBM + temp [normal weather]        |      3,217 |       4,503 |  0.949 |        5.91 |
| LightGBM                                |      3,592 |       5,203 |  1.06  |        6.46 |
| Chronos-Bolt small (FM)                 |      3,606 |       5,132 |  1.064 |        6.74 |
| MSTL + AutoETS                          |      3,749 |       5,061 |  1.105 |        7.15 |
| Seasonal naive (364d)                   |      3,920 |       5,578 |  1.156 |        7.24 |
| AutoETS (weekly)                        |      6,829 |       9,532 |  2.013 |       12.58 |
| Seasonal naive (7d)                     |      7,344 |      10,038 |  2.166 |       13.61 |

#### Intervals, days 1..7 (186 origins with a conformal calibration set; ex ante models)

| Model                                 | Intervals       |   Cov. 80 |   Cov. 95 |   Width 95 |   Winkler 95 |    QL |
|:--------------------------------------|:----------------|----------:|----------:|-----------:|-------------:|------:|
| TimesFM 2.5 (FM)                      | conformal (CQR) |     0.795 |     0.944 |     13,184 |       18,193 | 588.9 |
| DHR-AutoARIMA + temp [normal weather] | conformal (CQR) |     0.806 |     0.945 |     14,579 |       18,939 | 590.3 |
| Chronos-Bolt base (FM)                | conformal (CQR) |     0.806 |     0.947 |     13,336 |       19,710 | 590.9 |
| LightGBM + temp [normal weather]      | conformal (abs) |     0.803 |     0.945 |     14,411 |       20,130 | 593.6 |
| DHR-AutoARIMA                         | native          |     0.824 |     0.929 |     12,208 |       21,290 | 594.8 |
| DHR-AutoARIMA                         | conformal (CQR) |     0.81  |     0.941 |     14,314 |       21,484 | 597.9 |
| LightGBM                              | conformal (abs) |     0.813 |     0.953 |     15,400 |       22,342 | 612.5 |
| AutoETS (weekly)                      | conformal (CQR) |     0.803 |     0.949 |     15,550 |       22,859 | 628.9 |
| AutoETS (weekly)                      | native          |     0.866 |     0.935 |     13,914 |       22,287 | 630.4 |
| Chronos-Bolt small (FM)               | conformal (CQR) |     0.808 |     0.948 |     14,658 |       21,423 | 636.2 |
| MSTL + AutoETS                        | conformal (CQR) |     0.81  |     0.952 |     16,045 |       22,519 | 642.1 |
| MSTL + AutoETS                        | native          |     0.751 |     0.873 |     10,745 |       24,853 | 651.7 |
| DHR-AutoARIMA + temp [normal weather] | native          |     0.506 |     0.647 |      5,035 |       38,889 | 741.1 |
| Seasonal naive (7d)                   | native          |     0.835 |     0.924 |     19,252 |       29,491 | 858.6 |
| Seasonal naive (7d)                   | conformal (CQR) |     0.804 |     0.944 |     21,430 |       29,452 | 859.6 |
| Seasonal naive (364d)                 | native          |     0.861 |     0.945 |     23,456 |       29,961 | 939.2 |
| Seasonal naive (364d)                 | conformal (CQR) |     0.825 |     0.954 |     25,426 |       31,025 | 941.1 |
| Chronos-Bolt small (FM)               | native          |     0.676 |           |            |              |       |
| TimesFM 2.5 (FM)                      | native          |     0.708 |           |            |              |       |
| Chronos-Bolt base (FM)                | native          |     0.767 |           |            |              |       |

#### Intervals, days 1..90 (186 origins with a conformal calibration set; ex ante models)

| Model                                 | Intervals       |   Cov. 80 |   Cov. 95 |   Width 95 |   Winkler 95 |     QL |
|:--------------------------------------|:----------------|----------:|----------:|-----------:|-------------:|-------:|
| Chronos-Bolt base (FM)                | conformal (CQR) |     0.8   |     0.944 |     15,966 |       21,028 |  696.2 |
| TimesFM 2.5 (FM)                      | conformal (CQR) |     0.792 |     0.945 |     16,114 |       21,063 |  705.1 |
| DHR-AutoARIMA + temp [normal weather] | conformal (CQR) |     0.793 |     0.94  |     17,610 |       22,334 |  716.7 |
| DHR-AutoARIMA                         | native          |     0.849 |     0.95  |     18,553 |       24,383 |  760.9 |
| DHR-AutoARIMA                         | conformal (CQR) |     0.796 |     0.942 |     18,992 |       25,135 |  765.4 |
| LightGBM + temp [normal weather]      | conformal (abs) |     0.787 |     0.929 |     18,859 |       25,331 |  804   |
| Chronos-Bolt small (FM)               | conformal (CQR) |     0.801 |     0.944 |     19,337 |       25,378 |  825.7 |
| DHR-AutoARIMA + temp [normal weather] | native          |     0.57  |     0.702 |      7,511 |       41,154 |  854.9 |
| MSTL + AutoETS                        | conformal (CQR) |     0.804 |     0.952 |     23,955 |       30,169 |  910.7 |
| LightGBM                              | conformal (abs) |     0.791 |     0.936 |     22,487 |       31,216 |  924.9 |
| Seasonal naive (364d)                 | native          |     0.845 |     0.941 |     23,456 |       30,545 |  962.6 |
| Seasonal naive (364d)                 | conformal (CQR) |     0.808 |     0.948 |     25,211 |       31,001 |  966.4 |
| MSTL + AutoETS                        | native          |     0.936 |     0.976 |     35,658 |       38,478 | 1067.9 |
| AutoETS (weekly)                      | conformal (CQR) |     0.792 |     0.931 |     35,289 |       48,802 | 1545.7 |
| AutoETS (weekly)                      | native          |     0.907 |     0.977 |     45,864 |       49,349 | 1594.8 |
| Seasonal naive (7d)                   | conformal (CQR) |     0.802 |     0.947 |     39,350 |       46,322 | 1660.7 |
| Seasonal naive (7d)                   | native          |     0.878 |     0.981 |     48,424 |       50,866 | 1705.3 |
| TimesFM 2.5 (FM)                      | native          |     0.716 |           |            |              |        |
| Chronos-Bolt small (FM)               | native          |     0.77  |           |            |              |        |
| Chronos-Bolt base (FM)                | native          |     0.853 |           |            |              |        |

#### Diebold-Mariano: foundation models vs the best ex ante classical model

DM < 0 means the foundation model has the lower loss.

|   H | Loss                      | Foundation model   | Best ex ante classical                |    DM |   p-value |   Origins |
|----:|:--------------------------|:-------------------|:--------------------------------------|------:|----------:|----------:|
|   7 | squared error             | Chronos-Bolt base  | LightGBM + temp [normal weather]      |  1.45 |     0.149 |       194 |
|   7 | squared error             | Chronos-Bolt small | LightGBM + temp [normal weather]      |  1.96 |     0.051 |       194 |
|   7 | squared error             | TimesFM 2.5        | LightGBM + temp [normal weather]      |  1.59 |     0.114 |       194 |
|   7 | quantile loss (conformal) | Chronos-Bolt base  | DHR-AutoARIMA + temp [normal weather] |  0.02 |     0.985 |       186 |
|   7 | quantile loss (conformal) | Chronos-Bolt small | DHR-AutoARIMA + temp [normal weather] |  1.26 |     0.208 |       186 |
|   7 | quantile loss (conformal) | TimesFM 2.5        | DHR-AutoARIMA + temp [normal weather] | -0.08 |     0.94  |       186 |
|  30 | squared error             | Chronos-Bolt base  | DHR-AutoARIMA + temp [normal weather] |  2.03 |     0.044 |       194 |
|  30 | squared error             | Chronos-Bolt small | DHR-AutoARIMA + temp [normal weather] |  3.05 |     0.003 |       194 |
|  30 | squared error             | TimesFM 2.5        | DHR-AutoARIMA + temp [normal weather] |  2.53 |     0.012 |       194 |
|  30 | quantile loss (conformal) | Chronos-Bolt base  | DHR-AutoARIMA + temp [normal weather] |  0.17 |     0.867 |       186 |
|  30 | quantile loss (conformal) | Chronos-Bolt small | DHR-AutoARIMA + temp [normal weather] |  2.61 |     0.01  |       186 |
|  30 | quantile loss (conformal) | TimesFM 2.5        | DHR-AutoARIMA + temp [normal weather] | -0.21 |     0.832 |       186 |
|  90 | squared error             | Chronos-Bolt base  | DHR-AutoARIMA + temp [normal weather] |  1.54 |     0.124 |       194 |
|  90 | squared error             | Chronos-Bolt small | DHR-AutoARIMA + temp [normal weather] |  3.34 |     0.001 |       194 |
|  90 | squared error             | TimesFM 2.5        | DHR-AutoARIMA + temp [normal weather] |  1.75 |     0.082 |       194 |
|  90 | quantile loss (conformal) | Chronos-Bolt base  | DHR-AutoARIMA + temp [normal weather] | -0.93 |     0.355 |       186 |
|  90 | quantile loss (conformal) | Chronos-Bolt small | DHR-AutoARIMA + temp [normal weather] |  2.48 |     0.014 |       186 |
|  90 | quantile loss (conformal) | TimesFM 2.5        | DHR-AutoARIMA + temp [normal weather] | -0.56 |     0.579 |       186 |

#### sMAPE (%) by sub-period, steps 1..30

| model                                   |   pre_covid |   covid |   pre_crisis |   energy_crisis |   post_crisis |
|:----------------------------------------|------------:|--------:|-------------:|----------------:|--------------:|
| LightGBM + temp [realised weather]      |        2.46 |    4.61 |         2.36 |            4.5  |          2.92 |
| DHR-AutoARIMA + temp [realised weather] |        2.49 |    2.81 |         2.29 |            2.57 |          2.09 |
| LightGBM + temp [normal weather]        |        4.71 |    6.58 |         3.99 |            6.36 |          5.53 |
| LightGBM                                |        5.08 |    6.9  |         4.85 |            6.49 |          5.51 |
| Chronos-Bolt base                       |        5.17 |    6.58 |         4.88 |            6.49 |          5.19 |
| DHR-AutoARIMA                           |        5.3  |    5.87 |         4.62 |            6.51 |          5.03 |
| DHR-AutoARIMA + temp [normal weather]   |        5.38 |    6.23 |         3.97 |            5.52 |          5    |
| TimesFM 2.5                             |        5.44 |    6.4  |         4.71 |            6.17 |          5.12 |
| MSTL + AutoETS                          |        5.48 |    7.36 |         5.45 |            6.59 |          6.66 |
| Chronos-Bolt small                      |        5.97 |    6.73 |         5.69 |            7.33 |          5.66 |
| Seasonal naive (364d)                   |        6.94 |    9.62 |         6.08 |            7.88 |          6.45 |
| AutoETS (weekly)                        |        7.05 |    7.64 |         7.32 |            8.87 |          6.99 |
| Seasonal naive (7d)                     |        8.12 |    8.81 |         8.48 |            9.91 |          8.43 |

### Monthly (target: monthly energy, GWh; 81 origins, cutoffs 2018-12 to 2025-08)

#### Point forecasts, months 1..1

| Model                                     |   MAE (GWh) |   RMSE (GWh) |   MASE |   sMAPE (%) |
|:------------------------------------------|------------:|-------------:|-------:|------------:|
| GAM daily (aggregated) [realised weather] |         761 |        1,087 |  0.377 |        2.08 |
| Hybrid HDD + GBM [realised weather]       |         770 |        1,063 |  0.38  |        2.09 |
| Regression HDD + AR(1) [realised weather] |         777 |        1,130 |  0.382 |        2.1  |
| GAM monthly [realised weather]            |         834 |        1,171 |  0.413 |        2.29 |
| Regression HDD [realised weather]         |         886 |        1,237 |  0.436 |        2.39 |
| TimesFM 2.5 (FM)                          |       1,241 |        1,672 |  0.613 |        3.2  |
| AutoARIMA                                 |       1,260 |        1,798 |  0.621 |        3.25 |
| Chronos-Bolt base (FM)                    |       1,274 |        1,689 |  0.628 |        3.35 |
| Chronos-Bolt small (FM)                   |       1,281 |        1,710 |  0.631 |        3.35 |
| GBM monthly [realised weather]            |       1,310 |        1,741 |  0.646 |        3.41 |
| GAM monthly [normal weather]              |       1,362 |        1,847 |  0.673 |        3.54 |
| GAM daily (aggregated) [normal weather]   |       1,371 |        1,811 |  0.676 |        3.59 |
| AutoETS                                   |       1,380 |        1,923 |  0.682 |        3.55 |
| Hybrid HDD + GBM [normal weather]         |       1,386 |        1,884 |  0.684 |        3.64 |
| Regression HDD + AR(1) [normal weather]   |       1,483 |        2,002 |  0.732 |        3.87 |
| Regression HDD [normal weather]           |       1,526 |        2,030 |  0.754 |        4    |
| Seasonal naive (12m)                      |       1,796 |        2,567 |  0.883 |        4.6  |
| GBM monthly [normal weather]              |       1,823 |        2,406 |  0.901 |        4.65 |

#### Point forecasts, months 1..12

| Model                                     |   MAE (GWh) |   RMSE (GWh) |   MASE |   sMAPE (%) |
|:------------------------------------------|------------:|-------------:|-------:|------------:|
| Hybrid HDD + GBM [realised weather]       |         838 |        1,149 |  0.414 |        2.29 |
| GAM daily (aggregated) [realised weather] |         905 |        1,225 |  0.447 |        2.48 |
| Regression HDD + AR(1) [realised weather] |         937 |        1,308 |  0.462 |        2.54 |
| Regression HDD [realised weather]         |         949 |        1,320 |  0.468 |        2.57 |
| GAM monthly [realised weather]            |         956 |        1,311 |  0.472 |        2.62 |
| GBM monthly [realised weather]            |       1,332 |        1,771 |  0.656 |        3.45 |
| Hybrid HDD + GBM [normal weather]         |       1,422 |        1,942 |  0.7   |        3.75 |
| GAM daily (aggregated) [normal weather]   |       1,433 |        1,904 |  0.705 |        3.78 |
| GAM monthly [normal weather]              |       1,446 |        1,948 |  0.712 |        3.79 |
| AutoARIMA                                 |       1,450 |        2,001 |  0.711 |        3.74 |
| TimesFM 2.5 (FM)                          |       1,495 |        2,095 |  0.734 |        3.85 |
| AutoETS                                   |       1,507 |        2,071 |  0.741 |        3.91 |
| Chronos-Bolt small (FM)                   |       1,530 |        2,033 |  0.752 |        3.99 |
| Chronos-Bolt base (FM)                    |       1,537 |        2,081 |  0.755 |        4.01 |
| Regression HDD + AR(1) [normal weather]   |       1,592 |        2,099 |  0.785 |        4.2  |
| Regression HDD [normal weather]           |       1,599 |        2,104 |  0.789 |        4.22 |
| Seasonal naive (12m)                      |       1,661 |        2,386 |  0.816 |        4.33 |
| GBM monthly [normal weather]              |       1,934 |        2,596 |  0.951 |        4.9  |

#### Intervals, months 1..1 (70 origins with a conformal calibration set; ex ante models)

| Model                                   | Intervals       |   Cov. 80 |   Cov. 95 |   Width 95 |   Winkler 95 |    QL |
|:----------------------------------------|:----------------|----------:|----------:|-----------:|-------------:|------:|
| TimesFM 2.5 (FM)                        | conformal (CQR) |     0.786 |     0.971 |      9,001 |       11,484 | 303.6 |
| Chronos-Bolt base (FM)                  | conformal (CQR) |     0.8   |     0.957 |      9,101 |       11,737 | 309.3 |
| Chronos-Bolt small (FM)                 | conformal (CQR) |     0.829 |     0.957 |      9,935 |       12,430 | 314.5 |
| AutoARIMA                               | native          |     0.814 |     0.929 |      7,686 |       10,362 | 329.4 |
| GAM daily (aggregated) [normal weather] | conformal (abs) |     0.814 |     0.929 |      8,556 |       11,192 | 335.4 |
| AutoETS                                 | native          |     0.857 |     0.929 |      6,637 |       11,403 | 336.3 |
| AutoARIMA                               | conformal (CQR) |     0.871 |     0.957 |      9,876 |       11,633 | 336.4 |
| AutoETS                                 | conformal (CQR) |     0.886 |     0.971 |     10,146 |       12,340 | 341.6 |
| GAM monthly [normal weather]            | conformal (abs) |     0.843 |     0.943 |      8,915 |       12,217 | 345.5 |
| Hybrid HDD + GBM [normal weather]       | conformal (abs) |     0.843 |     0.957 |      9,340 |       12,061 | 347.8 |
| Regression HDD + AR(1) [normal weather] | conformal (abs) |     0.829 |     0.957 |      9,604 |       12,672 | 366.4 |
| Regression HDD [normal weather]         | conformal (abs) |     0.814 |     0.957 |      9,675 |       12,570 | 373.6 |
| Seasonal naive (12m)                    | conformal (CQR) |     0.886 |     0.971 |     13,235 |       14,157 | 435.8 |
| Seasonal naive (12m)                    | native          |     0.843 |     0.957 |     11,347 |       14,125 | 443.5 |
| GBM monthly [normal weather]            | conformal (abs) |     0.829 |     0.971 |     12,400 |       12,639 | 445.1 |
| Chronos-Bolt small (FM)                 | native          |     0.814 |           |            |              |       |
| Chronos-Bolt base (FM)                  | native          |     0.814 |           |            |              |       |
| TimesFM 2.5 (FM)                        | native          |     0.871 |           |            |              |       |

#### Intervals, months 1..12 (70 origins with a conformal calibration set; ex ante models)

| Model                                   | Intervals       |   Cov. 80 |   Cov. 95 |   Width 95 |   Winkler 95 |    QL |
|:----------------------------------------|:----------------|----------:|----------:|-----------:|-------------:|------:|
| AutoARIMA                               | native          |     0.842 |     0.933 |      8,134 |        9,991 | 326   |
| GAM daily (aggregated) [normal weather] | conformal (abs) |     0.88  |     0.944 |      8,809 |       11,456 | 330.9 |
| GAM monthly [normal weather]            | conformal (abs) |     0.885 |     0.956 |      9,152 |       11,485 | 333.6 |
| Hybrid HDD + GBM [normal weather]       | conformal (abs) |     0.861 |     0.961 |      9,467 |       12,078 | 335.8 |
| AutoETS                                 | native          |     0.792 |     0.911 |      6,823 |       11,171 | 340.1 |
| AutoARIMA                               | conformal (CQR) |     0.879 |     0.976 |     10,050 |       11,418 | 344.9 |
| TimesFM 2.5 (FM)                        | conformal (CQR) |     0.846 |     0.963 |     11,127 |       13,164 | 350.6 |
| Regression HDD + AR(1) [normal weather] | conformal (abs) |     0.829 |     0.964 |      9,767 |       12,221 | 357.9 |
| Regression HDD [normal weather]         | conformal (abs) |     0.826 |     0.964 |      9,788 |       12,232 | 359.3 |
| AutoETS                                 | conformal (CQR) |     0.861 |     0.97  |     10,963 |       12,576 | 359.4 |
| Chronos-Bolt small (FM)                 | conformal (CQR) |     0.869 |     0.961 |     10,920 |       12,772 | 364.5 |
| Chronos-Bolt base (FM)                  | conformal (CQR) |     0.857 |     0.952 |     10,995 |       13,128 | 365.2 |
| Seasonal naive (12m)                    | conformal (CQR) |     0.862 |     0.967 |     12,806 |       14,419 | 415.3 |
| Seasonal naive (12m)                    | native          |     0.87  |     0.965 |     11,344 |       13,495 | 417.1 |
| GBM monthly [normal weather]            | conformal (abs) |     0.857 |     0.957 |     13,081 |       14,691 | 456.4 |
| Chronos-Bolt base (FM)                  | native          |     0.849 |           |            |              |       |
| Chronos-Bolt small (FM)                 | native          |     0.869 |           |            |              |       |
| TimesFM 2.5 (FM)                        | native          |     0.879 |           |            |              |       |

#### Diebold-Mariano: foundation models vs the best ex ante classical model

DM < 0 means the foundation model has the lower loss.

|   H | Loss                      | Foundation model   | Best ex ante classical                  |    DM |   p-value |   Origins |
|----:|:--------------------------|:-------------------|:----------------------------------------|------:|----------:|----------:|
|   1 | squared error             | Chronos-Bolt base  | AutoARIMA                               | -0.94 |     0.35  |        81 |
|   1 | squared error             | Chronos-Bolt small | AutoARIMA                               | -0.85 |     0.399 |        81 |
|   1 | squared error             | TimesFM 2.5        | AutoARIMA                               | -1.2  |     0.233 |        81 |
|   1 | quantile loss (conformal) | Chronos-Bolt base  | GAM daily (aggregated) [normal weather] | -1.02 |     0.312 |        70 |
|   1 | quantile loss (conformal) | Chronos-Bolt small | GAM daily (aggregated) [normal weather] | -0.84 |     0.405 |        70 |
|   1 | quantile loss (conformal) | TimesFM 2.5        | GAM daily (aggregated) [normal weather] | -1.5  |     0.137 |        70 |
|   3 | squared error             | Chronos-Bolt base  | AutoARIMA                               | -0.42 |     0.675 |        81 |
|   3 | squared error             | Chronos-Bolt small | AutoARIMA                               | -0.79 |     0.43  |        81 |
|   3 | squared error             | TimesFM 2.5        | AutoARIMA                               | -0.82 |     0.417 |        81 |
|   3 | quantile loss (conformal) | Chronos-Bolt base  | GAM daily (aggregated) [normal weather] |  0.42 |     0.673 |        70 |
|   3 | quantile loss (conformal) | Chronos-Bolt small | GAM daily (aggregated) [normal weather] |  0.22 |     0.83  |        70 |
|   3 | quantile loss (conformal) | TimesFM 2.5        | GAM daily (aggregated) [normal weather] | -0.15 |     0.879 |        70 |
|  12 | squared error             | Chronos-Bolt base  | Hybrid HDD + GBM [normal weather]       |  0.86 |     0.391 |        81 |
|  12 | squared error             | Chronos-Bolt small | Hybrid HDD + GBM [normal weather]       |  0.71 |     0.48  |        81 |
|  12 | squared error             | TimesFM 2.5        | Hybrid HDD + GBM [normal weather]       |  0.95 |     0.346 |        81 |
|  12 | quantile loss (conformal) | Chronos-Bolt base  | GAM daily (aggregated) [normal weather] |  2.22 |     0.03  |        70 |
|  12 | quantile loss (conformal) | Chronos-Bolt small | GAM daily (aggregated) [normal weather] |  2.66 |     0.01  |        70 |
|  12 | quantile loss (conformal) | TimesFM 2.5        | GAM daily (aggregated) [normal weather] |  0.94 |     0.348 |        70 |

#### sMAPE (%) by sub-period, steps 1..12

| model                                     |   pre_covid |   covid |   pre_crisis |   energy_crisis |   post_crisis |
|:------------------------------------------|------------:|--------:|-------------:|----------------:|--------------:|
| GAM daily (aggregated) [realised weather] |        0.98 |    3.46 |         2.11 |            3.04 |          2.23 |
| Hybrid HDD + GBM [realised weather]       |        1.18 |    3.85 |         1.46 |            2.53 |          2    |
| GAM monthly [realised weather]            |        1.52 |    3.74 |         2.18 |            3.15 |          2.22 |
| Regression HDD + AR(1) [realised weather] |        1.63 |    4.28 |         1.55 |            2.57 |          2.27 |
| Regression HDD [realised weather]         |        1.63 |    4.32 |         1.56 |            2.61 |          2.31 |
| GBM monthly [realised weather]            |        2.68 |    4.94 |         1.72 |            5.12 |          2.7  |
| Hybrid HDD + GBM [normal weather]         |        3.15 |    5.67 |         2.54 |            4.11 |          3.22 |
| Regression HDD [normal weather]           |        3.34 |    5.92 |         3.14 |            4.05 |          4.16 |
| Regression HDD + AR(1) [normal weather]   |        3.35 |    5.95 |         3.12 |            4    |          4.12 |
| GAM daily (aggregated) [normal weather]   |        3.42 |    5.48 |         2.81 |            4.12 |          3.19 |
| Seasonal naive (12m)                      |        3.49 |    7.47 |         2.59 |            5.93 |          2.65 |
| GAM monthly [normal weather]              |        3.81 |    5.52 |         2.38 |            4.59 |          2.99 |
| Chronos-Bolt small                        |        3.83 |    5.06 |         2.98 |            5.29 |          3.14 |
| AutoETS                                   |        3.86 |    5.83 |         2.44 |            5.01 |          2.88 |
| Chronos-Bolt base                         |        4.12 |    5.31 |         2.87 |            5.77 |          2.74 |
| AutoARIMA                                 |        4.43 |    5.24 |         2.32 |            4.93 |          2.63 |
| TimesFM 2.5                               |        4.43 |    5.31 |         2.47 |            5.59 |          2.44 |
| GBM monthly [normal weather]              |        5.41 |    5.99 |         2.4  |            7.21 |          4    |

### Sequential aggregation of ex ante monthly experts (one month ahead, 81 months)

| Experts                   | Method                                    |   MAE (GWh) |   RMSE (GWh) |   sMAPE (%) |
|:--------------------------|:------------------------------------------|------------:|-------------:|------------:|
| all ex ante experts       | Uniform average                           |       1,232 |        1,738 |        3.17 |
| all ex ante experts       | EWA                                       |       1,265 |        1,736 |        3.27 |
| all ex ante experts       | EG                                        |       1,250 |        1,733 |        3.22 |
| all ex ante experts       | Ridge                                     |       1,418 |        1,832 |        3.72 |
| all ex ante experts       | ML-Poly                                   |       1,232 |        1,704 |        3.17 |
| all ex ante experts       | Oracle: best expert by RMSE (TimesFM 2.5) |       1,241 |        1,672 |        3.2  |
| all ex ante experts       | Oracle: best convex combination           |       1,177 |        1,600 |        3.06 |
| without foundation models | Uniform average                           |       1,300 |        1,847 |        3.34 |
| without foundation models | EWA                                       |       1,358 |        1,853 |        3.53 |
| without foundation models | EG                                        |       1,330 |        1,852 |        3.43 |
| without foundation models | Ridge                                     |       1,497 |        1,920 |        3.97 |
| without foundation models | ML-Poly                                   |       1,337 |        1,844 |        3.47 |
| without foundation models | Oracle: best expert by RMSE (AutoARIMA)   |       1,260 |        1,798 |        3.25 |
| without foundation models | Oracle: best convex combination           |       1,262 |        1,748 |        3.26 |

<!-- RESULTS:END -->

## Limitations

- Temperature starts in 2016 in the open source used, so weather-based models have a shorter
  training history (3 years at the first origin) than the statistical baselines (7 years).
- The national temperature is an unweighted regional mean; weighting by population or regional load
  would be more representative.
- The "normal weather" regime uses climatology, not an actual weather forecast; the realised regime
  is an upper bound on what a perfect forecast would give.
- Collective-leave periods are approximated by fixed windows (25 July to 20 August, 22 December to
  2 January) rather than official school-holiday calendars.
- Foundation models are used univariate and zero-shot; models that accept covariates (e.g.
  Chronos-2) or fine-tuning were not tested.
- Conformal guarantees assume exchangeable scores; with regime changes (COVID, energy crisis) the
  rolling window trades part of that guarantee for adaptivity, and monthly calibration sets are
  small.
- LightGBM is recursive over 90 days, so its errors can compound at long horizons.
- The demo's forecast of the day starts from RTE real-time data, which are revised later, and is
  refreshed by a scheduled GitHub Actions job; GitHub suspends scheduled jobs after 60 days without
  activity in the repository, after which the page shows the last forecast computed.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.11 itself.

```bash
uv sync                                    # environment from uv.lock
uv run python scripts/download_data.py     # ODRE download (cached) + daily / monthly tables
uv run python scripts/run_backtest.py && uv run python scripts/evaluate.py
```

The backtests take about 1 h 45 min on 12 CPU cores (most of it for the ARIMA models with
temperature) and download the foundation model weights from the Hugging Face Hub. One family can be
rerun alone, e.g. `--family daily_foundation`. `uv run python scripts/make_tables.py` refreshes the
tables above and `uv run pytest` runs the tests. With `make`: `make install data backtest evaluate`.

## Repository layout

```
configs/config.yaml        all settings (dates, horizons, periods, thresholds, conformal, seed)
src/elecfr/data/           ODRE download, daily and monthly tables
src/elecfr/models/         statsforecast / mlforecast wrappers, monthly experts, foundation models
src/elecfr/evaluation/     splits, backtest engine, metrics, DM test, weather scenarios, reports
src/elecfr/conformal.py    sequential split conformal and CQR
src/elecfr/aggregation.py  sequential expert aggregation (from v0.1)
scripts/                   download_data.py, run_backtest.py, evaluate.py, make_tables.py
tests/                     leakage, metrics, conformal coverage, aggregation, data (no network)
results/                   backtests, metrics, forecasts with intervals (the app reads them)
app/                       demo: build_site.py (static site + forecast of the day), live.py, site/
                           front-end, app.py (interactive Gradio version, local only)
.github/workflows/         daily job that recomputes the forecast and publishes the Space
legacy/                    v0.1 of the study (2012-2020, expert aggregation), kept for reference
```

## Background

Version 0.1 (`legacy/`) studied monthly forecasting over 2012-2020 with 17 experts and sequential
expert aggregation (EWA, Fixed-Share, ML-Poly, after Devaine, Goude and Stoltz), building on the
thermosensitivity analysis of Barbier (2017). Its data were a manual RTE export and course challenge
files ending in April 2020. The current version replaces them with a reproducible source, extends
the test period to 2026 (COVID, the 2022 energy crisis and its aftermath) and adds foundation models
and conformal intervals.

## License

Code: MIT, see `LICENSE`. Data: RTE eCO2mix and Weathernews France via ODRÉ, Licence Ouverte v2.0.
Model weights: Chronos-Bolt and TimesFM 2.5 under their own licences on the Hugging Face Hub.
