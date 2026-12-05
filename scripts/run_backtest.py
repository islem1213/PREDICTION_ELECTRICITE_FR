"""Rolling-origin backtests (daily and monthly) and metric tables.

Usage: uv run python scripts/run_backtest.py [--only daily|monthly] [--n-jobs 8] [--quick]

Writes to results/:
  backtest_daily.parquet, backtest_monthly.parquet   one row per (model, origin, target date)
  metrics_daily.csv, metrics_monthly.csv             metrics per model and horizon
  metrics_daily_by_period.csv, metrics_monthly_by_period.csv
  dm_daily.csv, dm_monthly.csv                       Diebold-Mariano vs the best model
"""

from __future__ import annotations

import argparse
import time
import warnings

import pandas as pd

from elecfr.config import RESULTS_DIR, load_config, set_seed
from elecfr.data.build import build_monthly, load_daily, load_monthly
from elecfr.evaluation.backtest import run_backtest
from elecfr.evaluation.report import assign_period, dm_tests, summarize
from elecfr.evaluation.splits import rolling_cutoffs
from elecfr.evaluation.weather import daily_scenario
from elecfr.models.registry import daily_models, monthly_stat_models, monthly_thermo_models


def _save(bt: pd.DataFrame, name: str, horizons, levels, periods, step) -> None:
    bt.to_parquet(RESULTS_DIR / f"backtest_{name}.parquet", index=False)
    summ = summarize(bt, horizons, levels).sort_values(["horizon", "RMSE"])
    summ.to_csv(RESULTS_DIR / f"metrics_{name}.csv", index=False)
    bt = bt.assign(period=assign_period(bt["ds"], periods))
    summarize(bt, horizons, levels, by=["period"]).to_csv(
        RESULTS_DIR / f"metrics_{name}_by_period.csv", index=False
    )
    dms = []
    for H in horizons:
        best = summ[summ.horizon == H].iloc[0]["model"]
        dms.append(dm_tests(bt, best, H, step))
    pd.concat(dms).to_csv(RESULTS_DIR / f"dm_{name}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 3):
        print(summ.drop(columns=["n"]).to_string(index=False))


def run_daily(cfg, n_jobs, quick):
    c = cfg["backtest"]["daily"]
    d = load_daily()
    cutoffs = rolling_cutoffs(d.index, c["first_cutoff"], c["step_days"], c["horizon"])
    if quick:
        cutoffs = cutoffs[::8]
    print(f"daily: {len(cutoffs)} origins {cutoffs[0]:%Y-%m-%d} -> {cutoffs[-1]:%Y-%m-%d}")
    t0 = time.time()
    bt = run_backtest(
        d,
        "load_mw",
        daily_models(cfg["seed"]),
        cutoffs,
        c["horizon"],
        future_cols=["holiday", "workday", "summer_break", "christmas_break", "dow"],
        levels=cfg["backtest"]["levels"],
        season=c["season_length"],
        n_jobs=n_jobs,
        verbose=5,
    )
    bt["regime"] = "none"
    print(f"daily backtest: {time.time() - t0:.0f}s")
    _save(bt, "daily", c["report_horizons"], cfg["backtest"]["levels"], cfg["periods"], c["step_days"])


class MonthlyFuture:
    """Builds monthly regressors for the forecast months under a weather regime (picklable)."""

    def __init__(self, daily: pd.DataFrame, regime: str):
        self.daily, self.regime = daily, regime

    def __call__(self, train, future, cutoff):
        end_day = future.index[-1] + pd.offsets.MonthEnd(0)
        scen = daily_scenario(self.daily, cutoff + pd.offsets.MonthEnd(0), end_day, self.regime)
        out = (
            build_monthly(scen).loc[future.index].drop(columns=["energy_gwh", "energy_per_day", "n_days_obs"])
        )
        out.attrs["daily"] = scen
        return out


def run_monthly(cfg, n_jobs, quick):
    c = cfg["backtest"]["monthly"]
    m, d = load_monthly(), load_daily()
    cutoffs = rolling_cutoffs(m.index, c["first_cutoff"], c["step_months"], c["horizon"])
    if quick:
        cutoffs = cutoffs[::12]
    print(f"monthly: {len(cutoffs)} origins {cutoffs[0]:%Y-%m} -> {cutoffs[-1]:%Y-%m}")
    common = dict(levels=cfg["backtest"]["levels"], season=c["season_length"], n_jobs=n_jobs)
    parts = []
    bt = run_backtest(
        m, "energy_gwh", monthly_stat_models(), cutoffs, c["horizon"], future_cols=["n_days"], **common
    )
    parts.append(bt.assign(regime="none"))
    for regime in ("realised", "normal"):
        bt = run_backtest(
            m,
            "energy_gwh",
            monthly_thermo_models(d, cfg["seed"]),
            cutoffs,
            c["horizon"],
            future_builder=MonthlyFuture(d, regime),
            **common,
        )
        parts.append(bt.assign(regime=regime, model=bt["model"] + f" [{regime} weather]"))
    bt = pd.concat(parts, ignore_index=True)
    _save(bt, "monthly", [1, 3, 12], cfg["backtest"]["levels"], cfg["periods"], c["step_months"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["daily", "monthly"])
    ap.add_argument("--n-jobs", type=int, default=-2)
    ap.add_argument("--quick", action="store_true", help="subsample origins (smoke test)")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    cfg = load_config()
    set_seed(cfg["seed"])
    RESULTS_DIR.mkdir(exist_ok=True)
    if args.only in (None, "monthly"):
        run_monthly(cfg, args.n_jobs, args.quick)
    if args.only in (None, "daily"):
        run_daily(cfg, args.n_jobs, args.quick)


if __name__ == "__main__":
    main()
