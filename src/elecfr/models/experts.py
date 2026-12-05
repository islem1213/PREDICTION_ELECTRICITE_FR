"""Thermosensitive monthly "experts" ported from the original study (v0.1, notebooks 01-02).

Each expert models the energy **per day** of the month (``energy_per_day``, GWh/day) to neutralise
month length, then multiplies by ``n_days``. ``forecast(train, future, levels)`` follows the backtest
interface; ``future`` carries the weather of the chosen regime (realised or normal) and, for the daily
GAM, the daily scenario in ``future.attrs["daily"]``.

Temperature is available from 2016 only (ODRÉ source), so these experts train on 2016 onwards,
whereas the purely statistical baselines use the full 2012+ history.

Changes vs v0.1: single data source (no RTE/challenge perimeter ratio needed any more), explicit
weather scenarios, no global warning suppression.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lightgbm import LGBMRegressor
from pygam import LinearGAM, f, l, s

REG_COLS = ["hdd_d", "cdd_d", "workday_share", "t", "august", "december"]
TREE_COLS = ["hdd_d", "cdd_d", "temp_s", "workday_share", "month"]
WEATHER_COLS = ["temp", "temp_s", "hdd_d", "cdd_d"]
TARGET = "energy_per_day"


def _months_ahead(cutoff: pd.Timestamp, index: pd.DatetimeIndex) -> np.ndarray:
    return np.array([(d.year - cutoff.year) * 12 + d.month - cutoff.month for d in index])


class MonthlyExpert:
    name = "expert"

    def _train(self, train: pd.DataFrame) -> pd.DataFrame:
        return train.dropna(subset=[TARGET, *WEATHER_COLS])

    def fit(self, train: pd.DataFrame): ...

    def predict_per_day(self, future: pd.DataFrame) -> np.ndarray: ...

    def forecast(self, train: pd.DataFrame, future: pd.DataFrame, levels) -> pd.DataFrame:
        self.cutoff = train.index[-1]
        self.fit(self._train(train))
        p = self.predict_per_day(future) * future["n_days"].to_numpy()
        return pd.DataFrame({"mean": p}, index=future.index)


class RegHDD(MonthlyExpert):
    """Energy signature: e_d = a + b HDD + c CDD + calendar + linear trend (OLS)."""

    name = "Regression HDD"

    def fit(self, tr):
        self.m = sm.OLS(tr[TARGET], sm.add_constant(tr[REG_COLS], has_constant="add")).fit()

    def predict_per_day(self, fu):
        return self.m.predict(sm.add_constant(fu[REG_COLS], has_constant="add")).to_numpy()


class RegHDD_AR1(RegHDD):
    """Regression HDD with AR(1) errors (two-step): forecast = regression + phi^h * last residual."""

    name = "Regression HDD + AR(1)"

    def fit(self, tr):
        super().fit(tr)
        r = self.m.resid.to_numpy()
        self.phi = float(np.dot(r[1:], r[:-1]) / np.dot(r[:-1], r[:-1]))
        self.last_resid, self.last_month = r[-1], tr.index[-1]

    def predict_per_day(self, fu):
        h = _months_ahead(self.last_month, fu.index)
        return super().predict_per_day(fu) + self.phi**h * self.last_resid


class GAMMonthly(MonthlyExpert):
    """GAM: smooth effect of smoothed temperature + cyclic month effect + linear trend + workdays."""

    name = "GAM monthly"
    cols = ["temp_s", "month", "t", "workday_share"]

    def fit(self, tr):
        X = tr[self.cols].to_numpy()
        terms = s(0, n_splines=8) + s(1, basis="cp", n_splines=6) + l(2) + l(3)
        self.m = LinearGAM(terms).gridsearch(
            X, tr[TARGET].to_numpy(), lam=np.logspace(-2, 3, 8), progress=False
        )

    def predict_per_day(self, fu):
        return self.m.predict(fu[self.cols].to_numpy())


class GBMMonthly(MonthlyExpert):
    """Small gradient boosting on weather / calendar (no trend: trees cannot extrapolate one)."""

    name = "GBM monthly"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, tr):
        self.m = LGBMRegressor(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=4,
            min_child_samples=5,
            subsample=0.8,
            subsample_freq=1,
            verbose=-1,
            random_state=self.seed,
            n_jobs=1,
        ).fit(tr[TREE_COLS], tr[TARGET])

    def predict_per_day(self, fu):
        return self.m.predict(fu[TREE_COLS])


class Hybrid(GBMMonthly):
    """Regression HDD (physical structure, extrapolates) + boosting on its residuals."""

    name = "Hybrid HDD + GBM"

    def fit(self, tr):
        self.lin = RegHDD()
        self.lin.fit(tr)
        resid = tr[TARGET] - self.lin.m.fittedvalues
        super().fit(tr.assign(**{TARGET: resid}))

    def predict_per_day(self, fu):
        return self.lin.predict_per_day(fu) + super().predict_per_day(fu)


class GAMDaily(MonthlyExpert):
    """Daily GAM (EDF R&D style) summed over the month:
    load = s(smoothed temp) + cyclic s(time of year) + day of week + holiday + breaks + trend.
    Uses ~30x more observations than the monthly models."""

    name = "GAM daily (aggregated)"

    def __init__(self, daily: pd.DataFrame):
        self.daily = daily

    @staticmethod
    def _X(d: pd.DataFrame) -> np.ndarray:
        trend = (d.index - pd.Timestamp("2012-01-01")).days / 365.25
        return np.column_stack(
            [d["temp_s"], d["toy"], d["dow"], d["holiday"], d["summer_break"], d["christmas_break"], trend]
        )

    def forecast(self, train, future, levels):
        end = train.index[-1] + pd.offsets.MonthEnd(0)
        d = self.daily.loc[:end].dropna(subset=["load_mw", "temp_s"])
        terms = s(0, n_splines=15) + s(1, basis="cp", n_splines=20) + f(2) + l(3) + l(4) + l(5) + l(6)
        m = LinearGAM(terms).gridsearch(
            self._X(d), d["load_mw"].to_numpy() / 1000, lam=np.logspace(-1, 3, 5), progress=False
        )
        scen = future.attrs["daily"]
        out = []
        for month in future.index:
            days = scen.loc[month : month + pd.offsets.MonthEnd(0)]
            out.append(float(m.predict(self._X(days)).sum() * 24))  # GW * 24 h = GWh
        return pd.DataFrame({"mean": out}, index=future.index)


def thermo_experts(daily: pd.DataFrame, seed: int = 0) -> list:
    return [RegHDD(), RegHDD_AR1(), GAMMonthly(), GBMMonthly(seed), Hybrid(seed), GAMDaily(daily)]
