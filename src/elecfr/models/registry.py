"""Model line-ups used by the backtests (single place to change what is compared)."""

from __future__ import annotations

from statsforecast.models import MSTL, AutoARIMA, AutoETS, SeasonalNaive

from .experts import thermo_experts
from .ml import LightGBMModel
from .stats import StatsForecastModel

CALENDAR = ["holiday", "workday", "summer_break", "christmas_break"]


def daily_models(seed: int = 0) -> list:
    t = "load_mw"
    return [
        StatsForecastModel("Seasonal naive (7d)", lambda: SeasonalNaive(7), "D", t),
        StatsForecastModel("Seasonal naive (364d)", lambda: SeasonalNaive(364), "D", t),
        StatsForecastModel("AutoETS (weekly)", lambda: AutoETS(season_length=7), "D", t),
        StatsForecastModel(
            "MSTL + AutoETS",
            lambda: MSTL(season_length=[7, 365], trend_forecaster=AutoETS(model="ZZN")),
            "D",
            t,
        ),
        # Dynamic harmonic regression: stationary ARIMA errors (weekly seasonal AR/MA terms) + yearly
        # Fourier + calendar. d = D = 0 is imposed: with d = 1 the automatic search differenced the
        # regressors and produced collapsing winter forecasts (e.g. origin 2023-01-01: 30-day MAE
        # 27,776 MW vs 3,959 MW with d = 0). Fitted on the last 3 years to keep the search tractable.
        StatsForecastModel(
            "DHR-AutoARIMA",
            lambda: AutoARIMA(season_length=7, d=0, D=0),
            "D",
            t,
            exog_cols=CALENDAR,
            fourier_k=4,
            max_train=3 * 365,
        ),
        LightGBMModel("LightGBM", target=t, exog_cols=CALENDAR, seed=seed),
    ]


def daily_temperature_models(seed: int = 0) -> list:
    """Daily models that accept exogenous temperature (smoothed temperature, heating / cooling
    degree days). They are run under the realised and the normal weather regimes."""
    t = "load_mw"
    weather = ["hdd", "cdd"]
    return [
        StatsForecastModel(
            "DHR-AutoARIMA + temp",
            lambda: AutoARIMA(season_length=7, d=0, D=0),
            "D",
            t,
            exog_cols=CALENDAR + weather,
            fourier_k=4,
            max_train=3 * 365,
        ),
        LightGBMModel("LightGBM + temp", target=t, exog_cols=CALENDAR + ["temp_s", *weather], seed=seed),
    ]


def foundation_models(names: tuple[str, ...] = ("bolt-small", "bolt-base", "timesfm")) -> list:
    """Loaded lazily: each model downloads its weights from the Hugging Face Hub on first use."""
    from .foundation import ChronosBolt, TimesFM

    makers = {
        "bolt-small": lambda: ChronosBolt("small"),
        "bolt-base": lambda: ChronosBolt("base"),
        "timesfm": TimesFM,
    }
    return [makers[n]() for n in names]


def monthly_stat_models() -> list:
    t = "energy_per_day"
    kw = dict(freq="MS", target=t, multiplier_col="n_days")
    return [
        StatsForecastModel("Seasonal naive (12m)", lambda: SeasonalNaive(12), **kw),
        StatsForecastModel("AutoETS", lambda: AutoETS(season_length=12), **kw),
        StatsForecastModel("AutoARIMA", lambda: AutoARIMA(season_length=12), **kw),
    ]


def monthly_thermo_models(daily, seed: int = 0) -> list:
    return thermo_experts(daily, seed)
