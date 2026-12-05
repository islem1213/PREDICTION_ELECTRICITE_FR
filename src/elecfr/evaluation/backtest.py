"""Generic rolling-origin backtest engine.

A model is any object with a ``name`` and a method
``forecast(train, future, levels) -> DataFrame`` returning, on ``future.index``, a ``mean`` column
and optional ``lo-<L>`` / ``hi-<L>`` interval columns.

Leakage guard: ``future`` only contains the columns listed in ``future_cols`` (features known in
advance, e.g. calendar, or weather in an explicitly *conditional* regime). The target column is never
passed in ``future``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .metrics import seasonal_naive_scale
from .splits import split

FutureBuilder = Callable[[pd.DataFrame, pd.DataFrame, pd.Timestamp], pd.DataFrame]


def _one_origin(df, cutoff, horizon, target, models, future_cols, levels, season, future_builder):
    train, test = split(df, cutoff, horizon)
    future = test[list(future_cols)].copy()
    if future_builder is not None:
        future = future_builder(train, future, cutoff)
    assert target not in future.columns
    scale = seasonal_naive_scale(train[target].dropna().to_numpy(), season)
    out = []
    for m in models:
        t0 = time.perf_counter()
        fc = m.forecast(train, future, levels)
        fc = fc.reindex(test.index)
        fc.insert(0, "y", test[target].to_numpy())
        fc.insert(0, "step", np.arange(1, len(test) + 1))
        fc.insert(0, "cutoff", cutoff)
        fc.insert(0, "model", m.name)
        fc["scale"] = scale
        fc["fit_seconds"] = time.perf_counter() - t0
        out.append(fc)
    return pd.concat(out)


def run_backtest(
    df: pd.DataFrame,
    target: str,
    models: Sequence,
    cutoffs: pd.DatetimeIndex,
    horizon: int,
    future_cols: Sequence[str] = (),
    levels: Sequence[int] = (80, 95),
    season: int = 7,
    future_builder: FutureBuilder | None = None,
    n_jobs: int = 1,
    verbose: int = 0,
) -> pd.DataFrame:
    """Return a long table: model, cutoff, step, y, mean, [lo-L, hi-L], scale, with index = target date."""
    jobs = (
        delayed(_one_origin)(df, c, horizon, target, models, future_cols, levels, season, future_builder)
        for c in cutoffs
    )
    parts = Parallel(n_jobs=n_jobs, verbose=verbose)(jobs)
    res = pd.concat(parts)
    res.index.name = "ds"
    return res.reset_index()
