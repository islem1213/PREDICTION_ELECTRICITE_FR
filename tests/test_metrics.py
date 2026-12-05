"""Metrics against hand-computed values and known properties."""

import numpy as np
import pytest
from scipy import stats

from elecfr.evaluation import metrics as M


def test_point_metrics_hand_values():
    y = np.array([10.0, 20.0, 30.0])
    p = np.array([12.0, 18.0, 33.0])
    assert M.mae(y, p) == pytest.approx(7 / 3)
    assert M.rmse(y, p) == pytest.approx(np.sqrt((4 + 4 + 9) / 3))
    assert M.smape(y, p) == pytest.approx(np.mean([200 * 2 / 22, 200 * 2 / 38, 200 * 3 / 63]))
    assert M.mase(y, p, 2.0) == pytest.approx(7 / 6)


def test_seasonal_naive_scale():
    y = np.array([1, 2, 3, 1, 2, 4], dtype=float)
    assert M.seasonal_naive_scale(y, 3) == pytest.approx((0 + 0 + 1) / 3)


def test_perfect_forecast():
    y = np.arange(1.0, 6.0)
    assert M.mae(y, y) == 0 and M.rmse(y, y) == 0 and M.smape(y, y) == 0


def test_pinball_and_crps_reduce_to_mae_at_median():
    y = np.array([1.0, 2.0, 4.0])
    q = np.array([2.0, 2.0, 2.0])
    assert M.pinball(y, q, 0.5) == pytest.approx(0.5 * M.mae(y, q))
    # CRPS of a point forecast (all quantiles equal) equals the MAE
    taus = np.linspace(0.05, 0.95, 19)
    assert M.crps_from_quantiles(y, np.repeat(q[:, None], 19, axis=1), taus) == pytest.approx(M.mae(y, q))


def test_crps_gaussian_close_to_closed_form():
    rng = np.random.default_rng(0)
    y = rng.normal(size=20000)
    taus = np.linspace(0.005, 0.995, 199)
    qs = np.tile(stats.norm.ppf(taus), (len(y), 1))
    # CRPS(N(0,1), y) = y(2Phi(y)-1) + 2phi(y) - 1/sqrt(pi); its mean under Y ~ N(0,1) is 1/sqrt(pi)
    closed = 1 / np.sqrt(np.pi)
    assert M.crps_from_quantiles(y, qs, taus) == pytest.approx(closed, rel=0.03)


def test_interval_metrics():
    y = np.array([0.0, 5.0, 10.0, 12.0])
    lo = np.array([-1.0, 0.0, 0.0, 0.0])
    hi = np.array([1.0, 10.0, 10.0, 10.0])
    assert M.coverage(y, lo, hi) == 0.75
    assert M.width(lo, hi) == pytest.approx((2 + 10 + 10 + 10) / 4)
    # level 80 -> alpha 0.2, penalty 2/0.2 = 10 per unit outside; last point is 2 above
    assert M.winkler(y, lo, hi, 80) == pytest.approx((2 + 10 + 10 + 10 + 10 * 2) / 4)


def test_dm_detects_clearly_better_model_and_not_equal_ones():
    rng = np.random.default_rng(1)
    e_good, e_bad = rng.normal(0, 1, 300), rng.normal(0, 2, 300)
    stat, p = M.diebold_mariano(e_good, e_bad)
    assert stat < 0 and p < 1e-6
    e1, e2 = rng.normal(0, 1, 300), rng.normal(0, 1, 300)
    _, p_eq = M.diebold_mariano(e1, e2)
    assert p_eq > 0.01


def test_interval_quantile_loss_matches_pinball_average():
    y = np.array([0.0, 3.0, -4.0])
    med, lo80, hi80, lo95, hi95 = (np.zeros(3), -np.ones(3), np.ones(3), -2 * np.ones(3), 2 * np.ones(3))
    ql = M.interval_quantile_loss(y, med, lo80, hi80, lo95, hi95).mean()
    taus = M.INTERVAL_TAUS
    qs = [lo95, lo80, med, hi80, hi95]
    expected = np.mean([M.pinball(y, q, t) for t, q in zip(taus, qs, strict=True)])
    assert ql == pytest.approx(expected)
