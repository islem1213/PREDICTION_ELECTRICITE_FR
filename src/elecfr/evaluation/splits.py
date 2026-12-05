"""Rolling-origin (expanding window) splits.

Convention: a *cutoff* is the last observation available for training. Forecasts cover the
``horizon`` periods strictly after the cutoff. Only cutoffs with a complete horizon inside the data
are kept, so every horizon step is evaluated on the same number of origins.
"""

from __future__ import annotations

import pandas as pd


def rolling_cutoffs(
    index: pd.DatetimeIndex, first_cutoff: str | pd.Timestamp, step: int, horizon: int
) -> pd.DatetimeIndex:
    """Cutoffs every ``step`` positions from ``first_cutoff`` (index must be regular and sorted)."""
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("index must be sorted and unique")
    start = index.get_indexer([pd.Timestamp(first_cutoff)])[0]
    if start < 0:
        raise ValueError(f"first cutoff {first_cutoff} not in index")
    last = len(index) - 1 - horizon
    return pd.DatetimeIndex(index[start : last + 1 : step])


def split(df: pd.DataFrame, cutoff: pd.Timestamp, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train = rows up to and including ``cutoff``; test = the next ``horizon`` rows."""
    pos = df.index.get_loc(cutoff)
    return df.iloc[: pos + 1], df.iloc[pos + 1 : pos + 1 + horizon]
