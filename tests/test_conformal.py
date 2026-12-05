"""Conformal intervals: finite-sample quantile, coverage on synthetic data, no leakage."""

import numpy as np
import pandas as pd
import pytest

from elecfr.conformal import conformal_quantile, sequential_conformal


def test_conformal_quantile_rank():
    s = np.arange(1, 20, dtype=float)  # n = 19
    assert conformal_quantile(s, 0.95) == 19.0  # ceil(20 * 0.95) = 19
    assert conformal_quantile(s, 0.80) == 16.0  # ceil(20 * 0.80) = 16
    assert conformal_quantile(s[:10], 0.95) == np.inf  # ceil(11 * 0.95) = 11 > 10


def _synthetic_backtest(n_origins=300, horizon=5, step_days=7, sigma=1.0, seed=0, model="m"):
    """Origins every ``step_days``; errors i.i.d. N(0, sigma * step) so they grow with the horizon.
    The base interval of a 'quantile model' is deliberately too narrow (mis-calibrated)."""
    rng = np.random.default_rng(seed)
    rows = []
    t0 = pd.Timestamp("2015-01-01")
    for k in range(n_origins):
        c = t0 + pd.Timedelta(days=step_days * k)
        for h in range(1, horizon + 1):
            y = rng.normal(0, sigma * h)
            rows.append(
                {
                    "model": model,
                    "cutoff": c,
                    "ds": c + pd.Timedelta(days=h),
                    "step": h,
                    "y": y,
                    "mean": 0.0,
                    "lo-80": -0.5 * h,
                    "hi-80": 0.5 * h,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("method", ["abs", "cqr"])
def test_coverage_close_to_nominal_on_exchangeable_data(method):
    bt = _synthetic_backtest()
    res = sequential_conformal(
        bt,
        levels=[80, 95],
        step_edges=[1, 2, 3, 4, 5],
        method=method,
        base_levels={80: 80, 95: 80},
        min_scores=50,
    )
    ok = res["lo-95"].notna()
    assert ok.mean() > 0.7
    r = res[ok]
    for lv in (80, 95):
        cov = ((r["y"] >= r[f"lo-{lv}"]) & (r["y"] <= r[f"hi-{lv}"])).mean()
        assert abs(cov - lv / 100) < 0.03, (lv, cov)
    # the native 80 % band of the synthetic quantile model is far too narrow
    native = ((bt["y"] >= bt["lo-80"]) & (bt["y"] <= bt["hi-80"])).mean()
    assert native < 0.45


def test_width_grows_with_step_bucket():
    res = sequential_conformal(_synthetic_backtest(), [80], step_edges=[1, 5], min_scores=50)
    r = res.dropna(subset=["lo-80"])
    w = (r["hi-80"] - r["lo-80"]).groupby(r["step"] > 1).mean()
    assert w[True] > w[False]


def test_calibration_uses_only_targets_realised_before_cutoff():
    bt = _synthetic_backtest(n_origins=120)
    a = sequential_conformal(bt, [80, 95], step_edges=[5], min_scores=20)
    c = bt["cutoff"].sort_values().unique()[80]
    bt2 = bt.copy()
    bt2.loc[bt2["ds"] > c, "y"] += 1e6  # outcomes not yet observed at cutoff c
    b = sequential_conformal(bt2, [80, 95], step_edges=[5], min_scores=20)
    sel_a, sel_b = a[a["cutoff"] <= c], b[b["cutoff"] <= c]
    np.testing.assert_allclose(sel_a["lo-95"].to_numpy(), sel_b["lo-95"].to_numpy())
    # and calibration counts never include the origin itself
    first = a[a["cutoff"] == a["cutoff"].min()]
    assert (first["n_cal-80"] == 0).all() and first["lo-80"].isna().all()


def test_window_limits_calibration_set():
    bt = _synthetic_backtest(n_origins=200)
    full = sequential_conformal(bt, [80], step_edges=[5], min_scores=10)
    win = sequential_conformal(bt, [80], step_edges=[5], min_scores=10, window_days=70)
    assert win["n_cal-80"].max() < full["n_cal-80"].max()
    assert win["n_cal-80"].max() <= 10 * 5
