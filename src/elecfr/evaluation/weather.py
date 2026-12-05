"""Weather scenarios for the forecast period.

Two regimes, as in the original study:
- ``realised``: observed temperatures over the forecast period. Conditional forecast, measures the
  quality of the *model* given perfect weather knowledge (not available in operations).
- ``normal``: day-of-year climatology computed **only on data up to the cutoff** (ex ante forecast,
  the operational situation).

In both regimes, the smoothed temperature carries the thermal state observed at the cutoff.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import load_config
from ..data.build import smooth

REGIMES = ("realised", "normal")


def climatology(temp: pd.Series, window: int = 15) -> pd.Series:
    """Mean temperature by day of year (1..365, 29 Feb merged into 28 Feb), circularly smoothed."""
    temp = temp.dropna()
    doy = np.minimum(temp.index.dayofyear - ((temp.index.is_leap_year) & (temp.index.dayofyear > 59)), 365)
    clim = temp.groupby(doy).mean().reindex(range(1, 366)).interpolate(limit_direction="both")
    half = window // 2
    ext = pd.concat([clim.iloc[-half:], clim, clim.iloc[:half]])
    return ext.rolling(window, center=True).mean().iloc[half:-half]


def _doy(index: pd.DatetimeIndex) -> np.ndarray:
    return np.minimum(index.dayofyear - ((index.is_leap_year) & (index.dayofyear > 59)), 365)


def daily_scenario(daily: pd.DataFrame, cutoff_day: pd.Timestamp, end_day: pd.Timestamp, regime: str):
    """Daily table up to ``end_day`` where the days after ``cutoff_day`` follow the weather regime.
    Target columns of future days are removed."""
    if regime not in REGIMES:
        raise ValueError(regime)
    th = load_config()["thermal"]
    hist = daily.loc[:cutoff_day]
    fut = daily.loc[cutoff_day + pd.Timedelta(days=1) : end_day].copy()
    fut[["load_mw", "energy_gwh"]] = np.nan
    if regime == "normal":
        clim = climatology(hist["temp"])
        fut["temp"] = clim.reindex(_doy(fut.index)).to_numpy()
    both = pd.concat([hist, fut])
    temp_s = smooth(both["temp"], th["smoothing_alpha"]).where(both["temp"].notna())
    both["temp_s"] = temp_s
    both["hdd"] = np.maximum(0, th["heating_threshold"] - temp_s)
    both["cdd"] = np.maximum(0, temp_s - th["cooling_threshold"])
    return both
