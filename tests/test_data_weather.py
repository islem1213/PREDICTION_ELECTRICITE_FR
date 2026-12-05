"""Data building and weather scenarios on synthetic inputs (no network access)."""

import numpy as np
import pandas as pd

from elecfr.data.build import CORSICA, calendar_features, daily_consumption, national_temperature, smooth
from elecfr.evaluation.weather import climatology, daily_scenario


def test_daily_consumption_local_days_and_dst():
    # 2024-03-31 is the spring DST day in Paris: 23 hours -> 46 half-hours
    utc = pd.date_range("2024-03-30 23:00", "2024-04-01 21:30", freq="30min", tz="UTC")
    raw = pd.DataFrame({"date_heure": utc, "consommation": 50000})
    d = daily_consumption(raw, min_obs=44)
    assert d.loc["2024-03-31", "n_obs"] == 46
    assert d.loc["2024-03-31", "load_mw"] == 50000
    d_strict = daily_consumption(raw, min_obs=47)
    assert np.isnan(d_strict.loc["2024-03-31", "load_mw"])


def test_national_temperature_excludes_corsica_and_fills_short_gaps():
    dates = pd.date_range("2024-01-01", periods=6, freq="D")
    rows = []
    for k, dt in enumerate(dates):
        if k == 3:  # one missing day for every region
            continue
        rows += [
            {"date": dt.strftime("%Y-%m-%d"), "code_insee_region": 11, "tmoy": 10.0 + k},
            {"date": dt.strftime("%Y-%m-%d"), "code_insee_region": 84, "tmoy": 12.0 + k},
            {"date": dt.strftime("%Y-%m-%d"), "code_insee_region": CORSICA, "tmoy": 99.0},
        ]
    t = national_temperature(pd.DataFrame(rows))
    assert t["temp"].iloc[0] == 11.0  # Corsica ignored
    assert t["temp"].iloc[3] == 14.0  # interpolated between 13 and 15
    assert t["temp_imputed"].tolist() == [0, 0, 0, 1, 0, 0]


def test_smooth_recursion():
    x = pd.Series([10.0, 0.0, 0.0], name="temp")
    s = smooth(x, 0.5)
    assert s.tolist() == [10.0, 5.0, 2.5]


def test_calendar_known_values():
    c = calendar_features(pd.DatetimeIndex(["2024-07-14", "2024-07-15", "2024-12-25"]))
    assert c["holiday"].tolist() == [1, 0, 1]
    assert c["workday"].tolist() == [0, 1, 0]
    assert c["christmas_break"].tolist() == [0, 0, 1]


def _synthetic_daily(n_years=4):
    idx = pd.date_range("2016-01-01", periods=365 * n_years, freq="D")
    rng = np.random.default_rng(0)
    temp = 12 - 8 * np.cos(2 * np.pi * (idx.dayofyear - 15) / 365.25) + rng.normal(0, 2, len(idx))
    d = pd.DataFrame({"temp": temp, "load_mw": 50000 - 1000 * temp, "energy_gwh": 1.0}, index=idx)
    return d


def test_normal_scenario_uses_only_past_temperatures():
    d = _synthetic_daily()
    cut, end = pd.Timestamp("2018-06-30"), pd.Timestamp("2018-12-31")
    a = daily_scenario(d, cut, end, "normal")
    d2 = d.copy()
    d2.loc[d2.index > cut, "temp"] += 30  # future weather changes...
    b = daily_scenario(d2, cut, end, "normal")
    pd.testing.assert_series_equal(a["temp"], b["temp"])  # ...normal scenario does not
    assert a.loc[cut + pd.Timedelta(days=1) :, "load_mw"].isna().all()
    r = daily_scenario(d2, cut, end, "realised")
    assert np.allclose(r.loc["2018-07-01":, "temp"], d2.loc["2018-07-01":"2018-12-31", "temp"])


def test_climatology_is_smooth_and_complete():
    clim = climatology(_synthetic_daily()["temp"])
    assert len(clim) == 365 and clim.notna().all()
    assert clim.idxmin() < 60 or clim.idxmin() > 330  # coldest in winter
