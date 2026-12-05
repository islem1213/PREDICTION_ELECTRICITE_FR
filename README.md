# Probabilistic forecasting of French electricity consumption

Statistical baselines, thermosensitive experts and (next) a time-series foundation model with conformal
intervals, evaluated by rolling-origin backtesting on RTE eCO2mix data, 2012-2026.

**Status: phase 1 of 4** (reproducible data, baselines, backtest). Next: Chronos-Bolt and conformal
prediction (phase 2), Gradio app on Hugging Face Spaces (phase 3), CI and final write-up (phase 4).
The live demo link will be added here in phase 3.

**Research question.** Does a time-series foundation model used zero-shot do better than well-tuned
statistical models on French load, for point accuracy and for the quality of its uncertainty? Does
conformal prediction improve interval calibration?

## Pipeline

```mermaid
flowchart LR
    A[ODRE API<br/>eco2mix-national-cons-def<br/>temperature-quotidienne-regionale] -->|download_data.py| B[(data/raw<br/>parquet cache)]
    B --> C[Daily table<br/>local days, DST-aware]
    B --> D[National temperature<br/>12 mainland regions]
    D --> C
    C --> E[Monthly table]
    C --> F[Daily backtest<br/>194 origins, H = 7 / 30 / 90 days]
    E --> G[Monthly backtest<br/>81 origins, H = 12 months]
    F --> H[results/]
    G --> H
    H -->|make_tables.py| I[README tables]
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

## Evaluation protocol

- Expanding-window rolling origin. Daily: one origin every 14 days, first forecast day 2019-01-07,
  horizon 90 days, scored on steps 1..7, 1..30 and 1..90. Monthly: one origin per month, cutoffs
  2018-12 to 2025-08, horizon 12 months. Only origins with a complete horizon are kept.
- No leakage: models receive the training rows up to the cutoff and, for the forecast period, only
  features known in advance (calendar). A test checks that perturbing post-cutoff targets does not
  change a forecast (`tests/test_splits_leakage.py`).
- Weather regimes for the thermosensitive monthly experts: *realised* weather (conditional
  forecast, measures model quality) and *normal* weather (day-of-year climatology computed on data
  up to the cutoff only: the ex ante situation). Statistical baselines do not use weather.
- Metrics: MAE, RMSE, MASE (scaled by the in-sample seasonal-naive MAE at each origin, m = 7 daily,
  m = 12 monthly), sMAPE; for models with intervals, empirical coverage at 80 % and 95 %, mean width
  and Winkler score.
- Diebold-Mariano test (Harvey-Leybourne-Newbold correction) on per-origin mean squared errors.
  Forecast windows of successive origins overlap, so the HAC variance uses ceil(H / step) - 1 lags.
- Sub-periods by target date: pre-COVID (2019-01 to 2020-02), COVID (2020-03 to 2021-06), pre-crisis
  (2021-07 to 2022-08), energy crisis (2022-09 to 2023-12), post-crisis (2024-01 to 2026-08).

## Models (phase 1)

| Family | Models |
|---|---|
| Naive | seasonal naive: 7 days, 364 days (same weekday last year), 12 months |
| Exponential smoothing | AutoETS (weekly season for daily data, yearly for monthly); MSTL (7 and 365 days) with an AutoETS trend |
| ARIMA | AutoARIMA (monthly); dynamic harmonic regression (daily): stationary ARIMA errors with weekly seasonal terms, 4 yearly Fourier pairs and calendar dummies, fitted on the last 3 years |
| Machine learning | LightGBM via mlforecast: lags 1, 7, 14, 28, 364, rolling means, calendar; recursive |
| Thermosensitive (monthly, from v0.1) | degree-day regression, the same with AR(1) errors, monthly GAM, gradient boosting, hybrid regression + boosting, daily GAM summed over the month |

One modelling decision is worth stating: with the default search, AutoARIMA chose d = 1 for the
harmonic regression and produced collapsing winter forecasts (origin 2023-01-01: 30-day MAE of
27,776 MW, against 3,959 MW with d = 0). Stationary errors (d = D = 0) are the usual specification
when Fourier terms carry the seasonality, and are imposed.

## Results

All numbers in this section are generated by `scripts/make_tables.py` from the files in `results/`.

<!-- RESULTS:BEGIN -->

### Daily backtest (target: daily mean load, MW)

194 origins, one every 14 days, first forecast day 2019-01-07. Metrics over steps 1..H.


#### Horizon 7 days

| Model                 |   MAE (MW) |   RMSE (MW) |   MASE |   sMAPE (%) |   Cov. 80% |   Cov. 95% |   Winkler 95 |
|:----------------------|-----------:|------------:|-------:|------------:|-----------:|-----------:|-------------:|
| LightGBM              |      2,370 |       3,571 |  0.698 |        4.31 |            |            |              |
| DHR-AutoARIMA         |      2,378 |       3,576 |  0.701 |        4.4  |      0.817 |      0.926 |       21,114 |
| AutoETS (weekly)      |      2,509 |       3,990 |  0.739 |        4.61 |      0.864 |      0.935 |       22,241 |
| MSTL + AutoETS        |      2,582 |       3,805 |  0.76  |        4.81 |      0.741 |      0.865 |       25,439 |
| Seasonal naive (7d)   |      3,369 |       4,973 |  0.992 |        6.11 |      0.831 |      0.924 |       29,309 |
| Seasonal naive (364d) |      3,901 |       5,507 |  1.148 |        7.17 |      0.852 |      0.94  |       30,457 |

#### Horizon 30 days

| Model                 |   MAE (MW) |   RMSE (MW) |   MASE |   sMAPE (%) |   Cov. 80% |   Cov. 95% |   Winkler 95 |
|:----------------------|-----------:|------------:|-------:|------------:|-----------:|-----------:|-------------:|
| DHR-AutoARIMA         |      2,950 |       4,280 |  0.87  |        5.42 |      0.837 |      0.938 |       24,861 |
| LightGBM              |      3,204 |       4,688 |  0.944 |        5.76 |            |            |              |
| MSTL + AutoETS        |      3,456 |       4,902 |  1.018 |        6.4  |      0.837 |      0.93  |       29,282 |
| Seasonal naive (364d) |      3,971 |       5,651 |  1.17  |        7.29 |      0.838 |      0.939 |       31,406 |
| AutoETS (weekly)      |      4,120 |       6,049 |  1.214 |        7.5  |      0.893 |      0.963 |       31,601 |
| Seasonal naive (7d)   |      4,785 |       6,799 |  1.411 |        8.72 |      0.859 |      0.955 |       36,705 |

#### Horizon 90 days

| Model                 |   MAE (MW) |   RMSE (MW) |   MASE |   sMAPE (%) |   Cov. 80% |   Cov. 95% |   Winkler 95 |
|:----------------------|-----------:|------------:|-------:|------------:|-----------:|-----------:|-------------:|
| DHR-AutoARIMA         |      3,088 |       4,326 |  0.912 |        5.74 |      0.849 |      0.95  |       24,223 |
| LightGBM              |      3,592 |       5,203 |  1.06  |        6.46 |            |            |              |
| MSTL + AutoETS        |      3,749 |       5,061 |  1.105 |        7.15 |      0.933 |      0.975 |       38,541 |
| Seasonal naive (364d) |      3,920 |       5,578 |  1.156 |        7.24 |      0.843 |      0.94  |       31,056 |
| AutoETS (weekly)      |      6,829 |       9,532 |  2.013 |       12.58 |      0.909 |      0.978 |       49,710 |
| Seasonal naive (7d)   |      7,344 |      10,038 |  2.166 |       13.61 |      0.878 |      0.981 |       50,816 |


#### Diebold-Mariano (squared loss) against the best model per horizon

|   H | Reference     | Model                 |   DM |   p-value |
|----:|:--------------|:----------------------|-----:|----------:|
|   7 | LightGBM      | AutoETS (weekly)      | 1.82 |    0.0703 |
|   7 | LightGBM      | DHR-AutoARIMA         | 0.03 |    0.9741 |
|   7 | LightGBM      | MSTL + AutoETS        | 1.7  |    0.091  |
|   7 | LightGBM      | Seasonal naive (364d) | 5.79 |    0      |
|   7 | LightGBM      | Seasonal naive (7d)   | 5.91 |    0      |
|  30 | DHR-AutoARIMA | AutoETS (weekly)      | 5.72 |    0      |
|  30 | DHR-AutoARIMA | LightGBM              | 1.82 |    0.0704 |
|  30 | DHR-AutoARIMA | MSTL + AutoETS        | 3.18 |    0.0017 |
|  30 | DHR-AutoARIMA | Seasonal naive (364d) | 4.26 |    0      |
|  30 | DHR-AutoARIMA | Seasonal naive (7d)   | 7.34 |    0      |
|  90 | DHR-AutoARIMA | AutoETS (weekly)      | 8.2  |    0      |
|  90 | DHR-AutoARIMA | LightGBM              | 2.94 |    0.0037 |
|  90 | DHR-AutoARIMA | MSTL + AutoETS        | 2.87 |    0.0045 |
|  90 | DHR-AutoARIMA | Seasonal naive (364d) | 4.45 |    0      |
|  90 | DHR-AutoARIMA | Seasonal naive (7d)   | 8.39 |    0      |

### Monthly backtest (target: monthly energy, GWh)

81 origins (cutoffs 2018-12 to 2025-08), 12-month horizon. Thermosensitive experts are evaluated with realised weather (conditional) and with climatological normals (ex ante).


#### Steps 1..1

| Model                                     |   MAE (GWh) |   RMSE (GWh) |   MASE |   sMAPE (%) |   Cov. 80% |   Cov. 95% |
|:------------------------------------------|------------:|-------------:|-------:|------------:|-----------:|-----------:|
| GAM daily (aggregated) [realised weather] |         761 |        1,087 |  0.377 |        2.08 |            |            |
| Hybrid HDD + GBM [realised weather]       |         770 |        1,063 |  0.38  |        2.09 |            |            |
| Regression HDD + AR(1) [realised weather] |         777 |        1,130 |  0.382 |        2.1  |            |            |
| GAM monthly [realised weather]            |         834 |        1,171 |  0.413 |        2.29 |            |            |
| Regression HDD [realised weather]         |         886 |        1,237 |  0.436 |        2.39 |            |            |
| AutoARIMA                                 |       1,260 |        1,798 |  0.621 |        3.25 |      0.84  |      0.938 |
| GBM monthly [realised weather]            |       1,310 |        1,741 |  0.646 |        3.41 |            |            |
| GAM monthly [normal weather]              |       1,362 |        1,847 |  0.673 |        3.54 |            |            |
| GAM daily (aggregated) [normal weather]   |       1,371 |        1,811 |  0.676 |        3.59 |            |            |
| AutoETS                                   |       1,380 |        1,923 |  0.682 |        3.55 |      0.852 |      0.938 |
| Hybrid HDD + GBM [normal weather]         |       1,386 |        1,884 |  0.684 |        3.64 |            |            |
| Regression HDD + AR(1) [normal weather]   |       1,483 |        2,002 |  0.732 |        3.87 |            |            |
| Regression HDD [normal weather]           |       1,526 |        2,030 |  0.754 |        4    |            |            |
| Seasonal naive (12m)                      |       1,796 |        2,567 |  0.883 |        4.6  |      0.827 |      0.951 |
| GBM monthly [normal weather]              |       1,823 |        2,406 |  0.901 |        4.65 |            |            |

#### Steps 1..12

| Model                                     |   MAE (GWh) |   RMSE (GWh) |   MASE |   sMAPE (%) |   Cov. 80% |   Cov. 95% |
|:------------------------------------------|------------:|-------------:|-------:|------------:|-----------:|-----------:|
| Hybrid HDD + GBM [realised weather]       |         838 |        1,149 |  0.414 |        2.29 |            |            |
| GAM daily (aggregated) [realised weather] |         905 |        1,225 |  0.447 |        2.48 |            |            |
| Regression HDD + AR(1) [realised weather] |         937 |        1,308 |  0.462 |        2.54 |            |            |
| Regression HDD [realised weather]         |         949 |        1,320 |  0.468 |        2.57 |            |            |
| GAM monthly [realised weather]            |         956 |        1,311 |  0.472 |        2.62 |            |            |
| GBM monthly [realised weather]            |       1,332 |        1,771 |  0.656 |        3.45 |            |            |
| Hybrid HDD + GBM [normal weather]         |       1,422 |        1,942 |  0.7   |        3.75 |            |            |
| GAM daily (aggregated) [normal weather]   |       1,433 |        1,904 |  0.705 |        3.78 |            |            |
| GAM monthly [normal weather]              |       1,446 |        1,948 |  0.712 |        3.79 |            |            |
| AutoARIMA                                 |       1,450 |        2,001 |  0.711 |        3.74 |      0.812 |      0.925 |
| AutoETS                                   |       1,507 |        2,071 |  0.741 |        3.91 |      0.771 |      0.892 |
| Regression HDD + AR(1) [normal weather]   |       1,592 |        2,099 |  0.785 |        4.2  |            |            |
| Regression HDD [normal weather]           |       1,599 |        2,104 |  0.789 |        4.22 |            |            |
| Seasonal naive (12m)                      |       1,661 |        2,386 |  0.816 |        4.33 |      0.858 |      0.961 |
| GBM monthly [normal weather]              |       1,934 |        2,596 |  0.951 |        4.9  |            |            |

### By period (sMAPE %, daily horizon 30 days / monthly steps 1..12)


#### Daily

| model                 |   pre_covid |   covid |   pre_crisis |   energy_crisis |   post_crisis |
|:----------------------|------------:|--------:|-------------:|----------------:|--------------:|
| LightGBM              |        5.08 |    6.9  |         4.85 |            6.49 |          5.51 |
| DHR-AutoARIMA         |        5.3  |    5.87 |         4.62 |            6.51 |          5.03 |
| MSTL + AutoETS        |        5.48 |    7.36 |         5.45 |            6.59 |          6.66 |
| Seasonal naive (364d) |        6.94 |    9.62 |         6.08 |            7.88 |          6.45 |
| AutoETS (weekly)      |        7.05 |    7.64 |         7.32 |            8.87 |          6.99 |
| Seasonal naive (7d)   |        8.12 |    8.81 |         8.48 |            9.91 |          8.43 |

#### Monthly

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
| AutoETS                                   |        3.86 |    5.83 |         2.44 |            5.01 |          2.88 |
| AutoARIMA                                 |        4.43 |    5.24 |         2.32 |            4.93 |          2.63 |
| GBM monthly [normal weather]              |        5.41 |    5.99 |         2.4  |            7.21 |          4    |
<!-- RESULTS:END -->

## Key findings (phase 1)

1. **Daily: a classical regression with ARIMA errors is the model to beat.** The dynamic harmonic
   regression ranks first at 30 and 90 days (sMAPE 5.42 % and 5.74 %) and is significantly better
   than LightGBM and MSTL at 90 days (DM p = 0.004 and 0.005). At 7 days it ties with LightGBM
   (MAE 2,378 vs 2,370 MW, DM p = 0.97).
2. **Monthly: weather knowledge, not the model, drives accuracy.** With realised weather the best
   experts reach a one-month-ahead sMAPE of about 2.1 %; with climatological normals they fall to
   3.5-3.6 %. Over 12 months ex ante, the best weather-based expert (3.75 %) is level with AutoARIMA
   (3.74 %), which uses no weather at all.
3. **Structural breaks dominate the error.** Over steps 1..12, the daily GAM with realised weather
   has an sMAPE of 0.98 % before COVID, 3.46 % during COVID and 3.04 % during the energy crisis.
   After the crisis (2024-2026) the 12-month seasonal naive (2.65 %) beats every ex ante
   weather-based expert: the post-crisis drop in consumption is not captured by their trend terms.
4. **Native intervals are not reliably calibrated.** At 7 days, MSTL covers 74 % and 87 % of outcomes
   for nominal 80 % and 95 % intervals; at 90 days it over-covers (93 % and 97.5 %) with the widest
   intervals of the leading models. This is the motivation for conformal calibration in phase 2.

## Limitations

- Temperature starts in 2016 in the open source used, so weather-based models have a shorter
  training history (3 years at the first origin) than the statistical baselines (7 years).
- The national temperature is an unweighted regional mean; weighting by population or regional load
  would be more representative.
- Collective-leave periods are approximated by fixed windows (25 July to 20 August, 22 December to
  2 January) rather than official school-holiday calendars.
- Daily models do not use temperature yet; this is planned for phase 2 for the models that accept
  exogenous variables.
- LightGBM is recursive over 90 days, so its errors can compound at long horizons.
- Thermosensitive experts and LightGBM give point forecasts only; intervals come with conformal
  prediction in phase 2.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.11 itself.

```bash
uv sync                                    # environment from uv.lock
uv run python scripts/download_data.py     # ODRE download (cached) + daily / monthly tables
uv run python scripts/run_backtest.py      # backtests, about 40 min on 12 CPU cores
```

`uv run python scripts/make_tables.py` refreshes the tables above and `uv run pytest` runs the tests.
With `make`: `make install data backtest test`.

## Repository layout

```
configs/config.yaml        all settings (dates, horizons, periods, thresholds, seed)
src/elecfr/data/           ODRE download, daily and monthly tables
src/elecfr/models/         statsforecast / mlforecast wrappers, monthly experts, model registry
src/elecfr/evaluation/     splits, backtest engine, metrics, DM test, weather scenarios, reports
scripts/                   download_data.py, run_backtest.py, make_tables.py
tests/                     leakage, metrics, data and weather tests (synthetic data, no network)
results/                   backtest outputs (versioned; the app of phase 3 reads them)
legacy/                    v0.1 of the study (2012-2020, expert aggregation), kept for reference
```

## Background

Version 0.1 (`legacy/`) studied monthly forecasting over 2012-2020 with 17 experts and sequential
expert aggregation (EWA, Fixed-Share, ML-Poly, after Devaine, Goude and Stoltz), building on the
thermosensitivity analysis of Barbier (2017). Its data were a manual RTE export and course challenge
files ending in April 2020. Phase 1 replaces them with a reproducible source and extends the test
period to 2026, which adds COVID, the 2022 energy crisis and its aftermath. Expert aggregation comes
back in phase 2, with the foundation model as an additional expert.

## License

Code: MIT, see `LICENSE`. Data: RTE eCO2mix and Weathernews France via ODRÉ, Licence Ouverte v2.0.
