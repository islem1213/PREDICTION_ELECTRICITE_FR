"""Sequential aggregation: convergence to the best expert, sleeping experts, no look-ahead."""

import numpy as np

from elecfr import aggregation as ag


def _experts(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(10, 1, n)
    F = np.column_stack([y + rng.normal(0, 0.2, n), y + rng.normal(1, 0.5, n), y + rng.normal(-2, 1, n)])
    return F, y


def test_ewa_and_mlpoly_concentrate_on_best_expert():
    F, y = _experts()
    for yhat, P in (ag.ewa(F, y, eta=1.0), ag.ml_poly(F, y)):
        assert P[-50:, 0].mean() > 0.8
        assert np.mean((yhat - y) ** 2) < np.mean((F[:, 1] - y) ** 2)


def test_sleeping_expert_gets_zero_weight_when_inactive():
    F, y = _experts()
    F[::3, 0] = np.nan
    _, P = ag.ewa(F, y, eta=1.0)
    assert np.allclose(P[::3, 0], 0)
    assert np.allclose(P.sum(1), 1)


def test_no_look_ahead():
    """The forecast at round t must not change when y_t, y_{t+1}, ... change."""
    F, y = _experts()
    t = 200
    y2 = y.copy()
    y2[t:] += 100
    for algo in (
        lambda F_, y_: ag.ewa(F_, y_, 1.0),
        ag.ml_poly,
        lambda F_, y_: ag.online_calibration(ag.ewa, F_, y_, [0.1, 1.0])[:2],
    ):
        a, _ = algo(F, y)
        b, _ = algo(F, y2)
        np.testing.assert_allclose(a[: t + 1], b[: t + 1])
