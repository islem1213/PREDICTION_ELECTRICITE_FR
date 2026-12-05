"""Aggregate backtest tables into metric tables and pairwise Diebold-Mariano tests."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from . import metrics as M


def assign_period(ds: pd.Series, periods: dict[str, Sequence[str]]) -> pd.Series:
    out = pd.Series("other", index=ds.index, dtype=object)
    for name, (a, b) in periods.items():
        out[(ds >= pd.Timestamp(a)) & (ds <= pd.Timestamp(b))] = name
    return out


def _scores(g: pd.DataFrame, levels: Sequence[int]) -> dict:
    y, p = g["y"].to_numpy(), g["mean"].to_numpy()
    out = {
        "MAE": M.mae(y, p),
        "RMSE": M.rmse(y, p),
        "MASE": M.mase(y, p, g["scale"].to_numpy()),
        "sMAPE": M.smape(y, p),
    }
    for lv in levels:
        lo, hi = f"lo-{lv}", f"hi-{lv}"
        if lo in g and g[lo].notna().all():
            out[f"cov{lv}"] = M.coverage(y, g[lo], g[hi])
            out[f"width{lv}"] = M.width(g[lo], g[hi])
            out[f"winkler{lv}"] = M.winkler(y, g[lo], g[hi], lv)
    if all(c in g and g[c].notna().all() for c in ("lo-80", "hi-80", "lo-95", "hi-95")):
        out["QL"] = float(
            M.interval_quantile_loss(y, p, g["lo-80"], g["hi-80"], g["lo-95"], g["hi-95"]).mean()
        )
    out["n_origins"] = g["cutoff"].nunique()
    out["n"] = len(g)
    return out


def summarize(
    bt: pd.DataFrame,
    horizons: Sequence[int],
    levels: Sequence[int] = (80, 95),
    by: Sequence[str] = (),
) -> pd.DataFrame:
    """Metrics per model (and optional grouping columns) over forecast steps 1..H for each H."""
    rows = []
    for H in horizons:
        sub = bt[bt["step"] <= H]
        for keys, g in sub.groupby(["model", *by], sort=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            rows.append({"horizon": H, **dict(zip(["model", *by], keys, strict=True)), **_scores(g, levels)})
    return pd.DataFrame(rows)


def dm_tests(
    bt: pd.DataFrame, reference: str, horizon: int, step_between_origins: int, power: int = 2
) -> pd.DataFrame:
    """DM test of every model against ``reference`` over steps 1..horizon.

    The loss of each origin is averaged over its steps, giving one loss differential per origin.
    Forecast windows of successive origins overlap, so differentials are autocorrelated up to lag
    ceil(horizon / step_between_origins) - 1; this is the truncation lag used in the HAC variance.
    Statistic < 0 means the model is more accurate than the reference.
    """
    sub = bt[bt["step"] <= horizon].assign(loss=lambda d: np.abs(d["y"] - d["mean"]) ** power)
    per_origin = sub.pivot_table(index="cutoff", columns="model", values="loss", aggfunc="mean")
    lag = max(1, math.ceil(horizon / step_between_origins))
    rows = []
    for m in per_origin.columns:
        if m == reference:
            continue
        d = per_origin[[m, reference]].dropna()
        # DM on the per-origin mean losses: pass them as "errors" with power=1 (already losses)
        stat, p = M.diebold_mariano(d[m].to_numpy(), d[reference].to_numpy(), h=lag, power=1)
        rows.append(
            {
                "model": m,
                "reference": reference,
                "horizon": horizon,
                "dm_stat": stat,
                "p_value": p,
                "n_origins": len(d),
                "hac_lag": lag,
            }
        )
    return pd.DataFrame(rows)


def row_loss(bt: pd.DataFrame, loss: str) -> pd.Series:
    """Per-row loss: 'se' (squared error of the point forecast) or 'ql' (interval quantile loss)."""
    if loss == "se":
        return (bt["y"] - bt["mean"]) ** 2
    if loss == "ql":
        return pd.Series(
            M.interval_quantile_loss(bt["y"], bt["mean"], bt["lo-80"], bt["hi-80"], bt["lo-95"], bt["hi-95"]),
            index=bt.index,
        )
    raise ValueError(loss)


def dm_pairs(
    bt: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    horizon: int,
    step_between_origins: int,
    loss: str = "se",
) -> pd.DataFrame:
    """DM tests for (model, reference) pairs on per-origin mean losses over steps 1..horizon
    (same HAC lag rule as ``dm_tests``). Statistic < 0 means ``model`` is more accurate."""
    sub = bt[bt["step"] <= horizon]
    sub = sub.assign(loss=row_loss(sub, loss))
    per_origin = sub.pivot_table(index="cutoff", columns="model", values="loss", aggfunc="mean")
    lag = max(1, math.ceil(horizon / step_between_origins))
    rows = []
    for m, ref in pairs:
        d = per_origin[[m, ref]].dropna()
        stat, p = M.diebold_mariano(d[m].to_numpy(), d[ref].to_numpy(), h=lag, power=1)
        rows.append(
            {
                "model": m,
                "reference": ref,
                "horizon": horizon,
                "loss": loss,
                "dm_stat": stat,
                "p_value": p,
                "n_origins": len(d),
                "hac_lag": lag,
                "mean_loss_model": d[m].mean(),
                "mean_loss_reference": d[ref].mean(),
            }
        )
    return pd.DataFrame(rows)
