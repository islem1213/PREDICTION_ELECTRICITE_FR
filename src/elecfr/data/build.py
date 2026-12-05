"""Build the modelling tables from the cached raw parquet files.

Outputs (``data/processed``):
- ``daily.parquet``  : one row per local (Europe/Paris) day: ``load_mw`` (mean power, MW),
  ``energy_gwh`` (= load_mw * 24 / 1000), ``n_obs``, ``temp`` (national daily mean, °C, from 2016),
  calendar features.
- ``monthly.parquet``: monthly energy (GWh), energy per day, and weather / calendar regressors.

Units. RTE publishes power in MW every 30 min; daily *mean* power is the target of the daily models
(it is insensitive to the 23/25-hour DST days). Monthly energy is the sum of daily energies.
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from ..config import load_config, path
from .odre import download_consumption, download_temperature

TZ = "Europe/Paris"


# --------------------------------------------------------------------------- consumption
def daily_consumption(raw: pd.DataFrame, min_obs: int) -> pd.DataFrame:
    s = raw.set_index("date_heure")["consommation"].sort_index()
    s = s[~s.index.duplicated(keep="first")]
    local_day = s.index.tz_convert(TZ).tz_localize(None).normalize()
    g = s.groupby(local_day)
    d = pd.DataFrame({"load_mw": g.mean(), "n_obs": g.size()})
    d.index.name = "date"
    d.loc[d["n_obs"] < min_obs, "load_mw"] = np.nan
    return d


# --------------------------------------------------------------------------- temperature
CORSICA = 94  # INSEE region code; Corsica is outside the eCO2mix national perimeter (mainland grid)
MAX_TEMP_GAP_DAYS = 2


def national_temperature(raw: pd.DataFrame) -> pd.DataFrame:
    """Unweighted mean of the 12 mainland regional daily mean temperatures.

    A day is kept only if all regions are present. The source misses isolated days (from 2024,
    systematically the last day of most months); gaps of at most ``MAX_TEMP_GAP_DAYS`` are filled
    by linear interpolation and flagged in ``temp_imputed``. Weighting by regional population or
    consumption would be more representative; the simple average is a documented approximation.
    """
    raw = raw[raw["code_insee_region"] != CORSICA]
    t = raw.assign(date=pd.to_datetime(raw["date"])).pivot_table(
        index="date", columns="code_insee_region", values="tmoy"
    )
    temp = t.mean(axis=1).where(t.notna().all(axis=1))
    temp = temp.reindex(pd.date_range(temp.index.min(), temp.index.max(), freq="D"))
    filled = temp.interpolate(limit=MAX_TEMP_GAP_DAYS, limit_area="inside")
    return pd.DataFrame({"temp": filled, "temp_imputed": (temp.isna() & filled.notna()).astype(int)})


def smooth(x: pd.Series, alpha: float) -> pd.Series:
    """Exponential smoothing s_t = alpha * s_{t-1} + (1 - alpha) * x_t (thermal inertia of buildings).
    NaN inputs keep the previous state; the output starts at the first non-missing value."""
    out = np.full(len(x), np.nan)
    state = np.nan
    for i, v in enumerate(x.to_numpy(dtype=float)):
        if np.isnan(state):
            state = v
        elif not np.isnan(v):
            state = alpha * state + (1 - alpha) * v
        out[i] = state
    return pd.Series(out, index=x.index, name=f"{x.name}_s")


# --------------------------------------------------------------------------- calendar
def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Deterministic calendar variables, known in advance for any future date (no leakage)."""
    fr = holidays.France(years=range(index.year.min(), index.year.max() + 2))
    c = pd.DataFrame(index=index)
    c["dow"] = index.dayofweek
    c["holiday"] = np.array([d in fr for d in index.date], dtype=int)
    c["workday"] = ((c["dow"] < 5) & (c["holiday"] == 0)).astype(int)
    c["toy"] = (index.dayofyear - 1) / 365.25
    # Proxies for the two main collective-leave periods (industrial slowdown). School-holiday
    # calendars vary by zone and year; these fixed windows are a deliberate simplification.
    md = index.month * 100 + index.day
    c["summer_break"] = ((md >= 725) & (md <= 820)).astype(int)
    c["christmas_break"] = ((md >= 1222) | (md <= 102)).astype(int)
    return c


# --------------------------------------------------------------------------- tables
def build_daily() -> pd.DataFrame:
    cfg = load_config()
    dcfg, th = cfg["data"], cfg["thermal"]
    cons = pd.read_parquet(download_consumption())
    temp = pd.read_parquet(download_temperature())
    d = daily_consumption(cons, dcfg["min_obs_per_day"])
    d = d.loc[dcfg["start"] : dcfg["end"]]
    idx = pd.date_range(dcfg["start"], dcfg["end"], freq="D", name="date")
    d = d.reindex(idx)
    d["n_obs"] = d["n_obs"].fillna(0).astype(int)
    d["energy_gwh"] = d["load_mw"] * 24 / 1000
    d = d.join(national_temperature(temp).reindex(idx))
    d["temp_imputed"] = d["temp_imputed"].fillna(0).astype(int)
    d["temp_s"] = smooth(d["temp"], th["smoothing_alpha"]).where(d["temp"].notna())
    d["hdd"] = np.maximum(0, th["heating_threshold"] - d["temp_s"])
    d["cdd"] = np.maximum(0, d["temp_s"] - th["cooling_threshold"])
    return d.join(calendar_features(idx))


def build_monthly(daily: pd.DataFrame) -> pd.DataFrame:
    m = daily.resample("MS").agg(
        energy_gwh=("energy_gwh", "sum"),
        n_days_obs=("energy_gwh", "count"),
        temp=("temp", "mean"),
        temp_s=("temp_s", "mean"),
        hdd=("hdd", "sum"),
        cdd=("cdd", "sum"),
        workdays=("workday", "sum"),
        holidays=("holiday", "sum"),
        n_temp=("temp", "count"),
    )
    m["n_days"] = m.index.days_in_month
    complete = m["n_days_obs"] == m["n_days"]
    m.loc[~complete, "energy_gwh"] = np.nan  # incomplete months are not used as targets
    m.loc[m["n_temp"] < m["n_days"], ["temp", "temp_s", "hdd", "cdd"]] = np.nan
    m["energy_per_day"] = m["energy_gwh"] / m["n_days"]
    m["workday_share"] = m["workdays"] / m["n_days"]
    m["hdd_d"] = m["hdd"] / m["n_days"]
    m["cdd_d"] = m["cdd"] / m["n_days"]
    m["month"] = m.index.month
    m["t"] = (m.index.year - 2012) + (m.index.month - 1) / 12
    m["august"] = (m["month"] == 8).astype(int)
    m["december"] = (m["month"] == 12).astype(int)
    m.index.name = "date"
    return m.drop(columns=["n_temp"])


def build_all() -> dict[str, pd.DataFrame]:
    daily = build_daily()
    monthly = build_monthly(daily)
    out = path("processed_dir")
    daily.to_parquet(out / "daily.parquet")
    monthly.to_parquet(out / "monthly.parquet")
    return {"daily": daily, "monthly": monthly}


def load_daily() -> pd.DataFrame:
    return pd.read_parquet(path("processed_dir") / "daily.parquet")


def load_monthly() -> pd.DataFrame:
    return pd.read_parquet(path("processed_dir") / "monthly.parquet")
