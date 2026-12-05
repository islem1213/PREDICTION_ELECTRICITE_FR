"""Conformal prediction intervals computed sequentially on a rolling-origin backtest.

At each forecast origin (cutoff) c, the calibration set is made of the forecasts issued at *earlier*
origins whose target date is at most c, i.e. errors that are already observed at time c. No score
from a target after the cutoff is ever used: the calibration set strictly precedes the test point.

Two methods:
- ``abs`` (split conformal for point forecasts): score = |y - mean|; interval = mean +/- q.
- ``cqr`` (conformalized quantile regression, Romano et al. 2019): given a base interval [lo, hi],
  score = max(lo - y, y - hi); interval = [lo - q, hi + q]. It recalibrates the quantiles of a
  probabilistic model (e.g. Chronos) and can widen or shrink them (q may be negative).

q is the ceil((n + 1) * level) / n empirical quantile of the n calibration scores, which gives
marginal coverage >= level under exchangeability. Scores are pooled by buckets of forecast steps
(errors grow with the horizon) and restricted to a recent calibration window to follow regime
changes; the window trades part of the exchangeability guarantee for adaptivity.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """Finite-sample conformal quantile at ``level`` in (0, 1). Returns +inf if n is too small."""
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    k = math.ceil((n + 1) * level)
    if n == 0 or k > n:
        return float("inf")
    return float(scores[k - 1])


def _bucket(step: pd.Series, edges: Sequence[int]) -> pd.Series:
    """Bucket index for each forecast step; edges are inclusive upper bounds, e.g. [7, 30, 90]."""
    return pd.Series(np.searchsorted(np.asarray(edges), step.to_numpy(), side="left"), index=step.index)


def _scores(cal: pd.DataFrame, method: str, base: int | None) -> np.ndarray:
    y = cal["y"].to_numpy()
    if method == "abs":
        return np.abs(y - cal["mean"].to_numpy())
    lo, hi = cal[f"lo-{base}"].to_numpy(), cal[f"hi-{base}"].to_numpy()
    return np.maximum(lo - y, y - hi)


def sequential_conformal(
    bt: pd.DataFrame,
    levels: Sequence[int],
    step_edges: Sequence[int],
    method: str = "abs",
    base_levels: dict[int, int] | None = None,
    window_days: int | None = None,
    min_scores: int = 30,
) -> pd.DataFrame:
    """Conformal intervals for one model's backtest table (columns cutoff, ds, step, y, mean, ...).

    Returns a copy with ``lo-L`` / ``hi-L`` replaced by conformal intervals (NaN when fewer than
    ``min_scores`` calibration scores are available) and ``n_cal-L`` columns.
    ``base_levels`` maps each target level to the native interval used by CQR.
    """
    if bt["model"].nunique() != 1:
        raise ValueError("one model at a time")
    if method not in ("abs", "cqr"):
        raise ValueError(method)
    bt = bt.sort_values(["cutoff", "step"]).reset_index(drop=True)
    bt["_bucket"] = _bucket(bt["step"], step_edges)
    out = bt.copy()
    for lv in levels:
        out[f"lo-{lv}"] = np.nan
        out[f"hi-{lv}"] = np.nan
        out[f"n_cal-{lv}"] = 0
    for c in bt["cutoff"].unique():
        past = bt[(bt["cutoff"] < c) & (bt["ds"] <= c)]
        if window_days is not None:
            past = past[past["ds"] > c - pd.Timedelta(days=window_days)]
        rows = bt.index[bt["cutoff"] == c]
        for b in bt.loc[rows, "_bucket"].unique():
            cal = past[past["_bucket"] == b]
            target = rows[bt.loc[rows, "_bucket"] == b]
            for lv in levels:
                base = None if method == "abs" else (base_levels or {}).get(lv, lv)
                sc = _scores(cal, method, base)
                q = conformal_quantile(sc, lv / 100) if len(sc) >= min_scores else np.nan
                if method == "abs":
                    lo, hi = bt.loc[target, "mean"] - q, bt.loc[target, "mean"] + q
                else:
                    lo, hi = bt.loc[target, f"lo-{base}"] - q, bt.loc[target, f"hi-{base}"] + q
                out.loc[target, f"lo-{lv}"] = lo
                out.loc[target, f"hi-{lv}"] = hi
                out.loc[target, f"n_cal-{lv}"] = len(sc)
    return out.drop(columns="_bucket")
