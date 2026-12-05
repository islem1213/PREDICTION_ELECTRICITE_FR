"""Rolling-origin backtests, one parquet file per (frequency, model family) in results/backtest/.

Usage:
  uv run python scripts/run_backtest.py                       # every family
  uv run python scripts/run_backtest.py --family daily_foundation monthly_foundation
  uv run python scripts/run_backtest.py --quick               # subsampled origins (smoke test)

Families
  daily_baselines      statsforecast baselines + LightGBM (calendar only)        ~33 min, 12 cores
  daily_temperature    DHR-ARIMA and LightGBM with temperature, 2 weather regimes ~20 min
  daily_foundation     Chronos-Bolt small / base, TimesFM 2.5, zero-shot          ~10 min (+ downloads)
  monthly_baselines    statsforecast baselines + thermosensitive experts         ~6 min
  monthly_foundation   same foundation models on the monthly series               ~2 min

Metrics, conformal intervals and tests are computed afterwards by scripts/evaluate.py.
"""

from __future__ import annotations

import argparse
import time
import warnings

import pandas as pd

from elecfr.config import RESULTS_DIR, load_config, set_seed
from elecfr.data.build import load_daily, load_monthly
from elecfr.evaluation.backtest import run_backtest
from elecfr.evaluation.splits import rolling_cutoffs
from elecfr.evaluation.weather import REGIMES, DailyWeatherFuture, MonthlyWeatherFuture
from elecfr.models.foundation import batch_backtest
from elecfr.models.registry import (
    daily_models,
    daily_temperature_models,
    foundation_models,
    monthly_stat_models,
    monthly_thermo_models,
)

OUT = RESULTS_DIR / "backtest"
DAILY_FUTURE = ["holiday", "workday", "summer_break", "christmas_break", "dow"]
FOUNDATION = ("bolt-small", "bolt-base", "timesfm")


def _cutoffs(kind: str, cfg, quick: bool) -> pd.DatetimeIndex:
    c = cfg["backtest"][kind]
    idx = load_daily().index if kind == "daily" else load_monthly().index
    step = c["step_days"] if kind == "daily" else c["step_months"]
    cuts = rolling_cutoffs(idx, c["first_cutoff"], step, c["horizon"])
    return cuts[:: 8 if kind == "daily" else 12] if quick else cuts


def daily_baselines(cfg, n_jobs, quick):
    c = cfg["backtest"]["daily"]
    bt = run_backtest(
        load_daily(),
        "load_mw",
        daily_models(cfg["seed"]),
        _cutoffs("daily", cfg, quick),
        c["horizon"],
        future_cols=DAILY_FUTURE,
        levels=cfg["backtest"]["levels"],
        season=c["season_length"],
        n_jobs=n_jobs,
        verbose=5,
    )
    return bt.assign(regime="none")


def daily_temperature(cfg, n_jobs, quick):
    c, d = cfg["backtest"]["daily"], load_daily()
    parts = []
    for regime in REGIMES:
        bt = run_backtest(
            d,
            "load_mw",
            daily_temperature_models(cfg["seed"]),
            _cutoffs("daily", cfg, quick),
            c["horizon"],
            future_cols=DAILY_FUTURE,
            levels=cfg["backtest"]["levels"],
            season=c["season_length"],
            future_builder=DailyWeatherFuture(d, regime),
            n_jobs=n_jobs,
            verbose=5,
        )
        parts.append(bt.assign(regime=regime, model=bt["model"] + f" [{regime} weather]"))
    return pd.concat(parts, ignore_index=True)


def _foundation(kind, cfg, quick):
    c = cfg["backtest"][kind]
    if kind == "daily":
        df, kw = load_daily(), dict(target="load_mw")
    else:
        df, kw = load_monthly(), dict(target="energy_gwh", fit_col="energy_per_day", multiplier_col="n_days")
    cuts = _cutoffs(kind, cfg, quick)
    parts = []
    for name in FOUNDATION:  # one model in memory at a time
        (model,) = foundation_models((name,))
        t0 = time.time()
        bt = batch_backtest(model, df, cutoffs=cuts, horizon=c["horizon"], season=c["season_length"], **kw)
        print(f"  {model.name}: {time.time() - t0:.0f}s")
        parts.append(bt.assign(regime="none"))
        del model
    return pd.concat(parts, ignore_index=True)


def daily_foundation(cfg, n_jobs, quick):
    return _foundation("daily", cfg, quick)


def monthly_foundation(cfg, n_jobs, quick):
    return _foundation("monthly", cfg, quick)


def monthly_baselines(cfg, n_jobs, quick):
    c = cfg["backtest"]["monthly"]
    m, d = load_monthly(), load_daily()
    cuts = _cutoffs("monthly", cfg, quick)
    common = dict(levels=cfg["backtest"]["levels"], season=c["season_length"], n_jobs=n_jobs)
    parts = [
        run_backtest(
            m, "energy_gwh", monthly_stat_models(), cuts, c["horizon"], future_cols=["n_days"], **common
        ).assign(regime="none")
    ]
    for regime in REGIMES:
        bt = run_backtest(
            m,
            "energy_gwh",
            monthly_thermo_models(d, cfg["seed"]),
            cuts,
            c["horizon"],
            future_builder=MonthlyWeatherFuture(d, regime),
            **common,
        )
        parts.append(bt.assign(regime=regime, model=bt["model"] + f" [{regime} weather]"))
    return pd.concat(parts, ignore_index=True)


FAMILIES = {
    "monthly_baselines": monthly_baselines,
    "monthly_foundation": monthly_foundation,
    "daily_foundation": daily_foundation,
    "daily_temperature": daily_temperature,
    "daily_baselines": daily_baselines,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", nargs="+", choices=list(FAMILIES), default=list(FAMILIES))
    ap.add_argument("--n-jobs", type=int, default=-2)
    ap.add_argument("--quick", action="store_true", help="subsample origins (smoke test)")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    cfg = load_config()
    set_seed(cfg["seed"])
    out = OUT / "quick" if args.quick else OUT
    out.mkdir(parents=True, exist_ok=True)
    for fam in args.family:
        t0 = time.time()
        print(f"{fam} ...", flush=True)
        bt = FAMILIES[fam](cfg, args.n_jobs, args.quick)
        bt.to_parquet(out / f"{fam}.parquet", index=False)
        print(
            f"{fam}: {bt['model'].nunique()} models, {bt['cutoff'].nunique()} origins, "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
