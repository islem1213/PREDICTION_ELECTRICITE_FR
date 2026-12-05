"""Point and probabilistic forecast metrics, and the Diebold-Mariano test.

All functions take aligned 1-D arrays. Interval metrics use central intervals at nominal level
``level`` (in %), i.e. lower/upper quantiles at alpha/2 and 1 - alpha/2 with alpha = 1 - level/100.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _a(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


# ----------------------------------------------------------------------------- point
def mae(y, yhat) -> float:
    return float(np.mean(np.abs(_a(yhat) - _a(y))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((_a(yhat) - _a(y)) ** 2)))


def smape(y, yhat) -> float:
    """Symmetric MAPE in %, bounded in [0, 200]."""
    y, yhat = _a(y), _a(yhat)
    return float(np.mean(200 * np.abs(yhat - y) / (np.abs(y) + np.abs(yhat))))


def mase(y, yhat, scale) -> float:
    """Mean absolute scaled error. ``scale`` is the in-sample MAE of the seasonal naive forecast on
    the training window of each origin (scalar or per-row array)."""
    return float(np.mean(np.abs(_a(yhat) - _a(y)) / _a(scale)))


def seasonal_naive_scale(train_y, m: int) -> float:
    y = _a(train_y)
    return float(np.mean(np.abs(y[m:] - y[:-m])))


# ----------------------------------------------------------------------------- probabilistic
def pinball(y, q, tau: float) -> float:
    """Mean quantile (pinball) loss of quantile forecast ``q`` at level ``tau`` in (0, 1)."""
    diff = _a(y) - _a(q)
    return float(np.mean(np.maximum(tau * diff, (tau - 1) * diff)))


def crps_from_quantiles(y, quantiles: np.ndarray, taus) -> float:
    """CRPS approximated by twice the average pinball loss over a grid of quantile levels.

    ``quantiles`` has shape (n, len(taus)). With an evenly spaced grid this is the standard
    discretisation of CRPS = 2 * integral_0^1 pinball_tau d tau.
    """
    quantiles = _a(quantiles)
    return float(2 * np.mean([pinball(y, quantiles[:, j], t) for j, t in enumerate(taus)]))


def coverage(y, lo, hi) -> float:
    y = _a(y)
    return float(np.mean((y >= _a(lo)) & (y <= _a(hi))))


def width(lo, hi) -> float:
    return float(np.mean(_a(hi) - _a(lo)))


def winkler(y, lo, hi, level: float) -> float:
    """Winkler (interval) score: width + (2/alpha) * distance outside the interval. Lower is better."""
    y, lo, hi = _a(y), _a(lo), _a(hi)
    alpha = 1 - level / 100
    s = hi - lo
    s = s + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)
    return float(np.mean(s))


# ----------------------------------------------------------------------------- tests
def diebold_mariano(e1, e2, h: int = 1, power: int = 2) -> tuple[float, float]:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction.

    H0: equal expected loss |e|^power. Uses a rectangular HAC variance with h-1 autocovariances
    (h = forecast horizon, the usual choice for h-step-ahead forecast errors).
    Returns (statistic, two-sided p-value) from a Student t(n-1). Statistic < 0 => model 1 better.
    """
    d = np.abs(_a(e1)) ** power - np.abs(_a(e2)) ** power
    n = len(d)
    if n < 2 * h + 1:
        return float("nan"), float("nan")  # too few observations for the HAC variance / HLN factor
    dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[: n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:  # can happen with large h and short samples; fall back to lag-0 variance
        var = gamma[0] / n
    dm = dbar / np.sqrt(var)
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.cdf(-abs(hln), df=n - 1)
    return float(hln), float(p)


INTERVAL_TAUS = (0.025, 0.1, 0.5, 0.9, 0.975)


def interval_quantile_loss(y, median, lo80, hi80, lo95, hi95) -> np.ndarray:
    """Per-observation mean pinball loss over the five quantiles implied by a median and central
    80 % / 95 % intervals (tau = 0.025, 0.1, 0.5, 0.9, 0.975). Lower is better. It is a coarse
    discretisation of CRPS / 2 and puts point and quantile models on the same footing."""
    y = _a(y)
    qs = [_a(lo95), _a(lo80), _a(median), _a(hi80), _a(hi95)]
    losses = [np.maximum(t * (y - q), (t - 1) * (y - q)) for t, q in zip(INTERVAL_TAUS, qs, strict=True)]
    return np.mean(losses, axis=0)
