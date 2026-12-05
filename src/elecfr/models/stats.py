"""Statistical baselines through ``statsforecast``, wrapped in the backtest interface."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from statsforecast import StatsForecast

UID = "FR"


def fourier_terms(index: pd.DatetimeIndex, period: float = 365.25, k: int = 4) -> pd.DataFrame:
    """Deterministic yearly Fourier terms (functions of the date only: no leakage)."""
    t = (index - pd.Timestamp("2000-01-01")).days.to_numpy(dtype=float)
    cols = {}
    for j in range(1, k + 1):
        cols[f"sin{j}"] = np.sin(2 * np.pi * j * t / period)
        cols[f"cos{j}"] = np.cos(2 * np.pi * j * t / period)
    return pd.DataFrame(cols, index=index)


class StatsForecastModel:
    """Fit a single statsforecast model at each origin.

    Parameters
    ----------
    factory : zero-argument callable returning a fresh statsforecast model (alias is overwritten).
    exog_cols : columns of ``train`` / ``future`` used as regressors (must be known in advance).
    fourier_k : add ``fourier_k`` pairs of yearly Fourier regressors (dynamic harmonic regression).
    multiplier_col : if set, forecasts (and intervals) are multiplied by this future column, e.g. to
        turn an energy-per-day forecast into a monthly total with ``n_days``.
    max_train : keep only the last ``max_train`` observations for fitting (None = all).
    """

    def __init__(
        self,
        name: str,
        factory: Callable,
        freq: str,
        target: str,
        exog_cols: Sequence[str] = (),
        fourier_k: int = 0,
        multiplier_col: str | None = None,
        max_train: int | None = None,
    ):
        self.name, self.factory, self.freq, self.target = name, factory, freq, target
        self.exog_cols, self.fourier_k = list(exog_cols), fourier_k
        self.multiplier_col, self.max_train = multiplier_col, max_train

    def _design(self, frame: pd.DataFrame) -> pd.DataFrame:
        X = frame[self.exog_cols].astype(float)
        if self.fourier_k:
            X = X.join(fourier_terms(frame.index, k=self.fourier_k))
        return X

    def forecast(self, train: pd.DataFrame, future: pd.DataFrame, levels) -> pd.DataFrame:
        tr = train.dropna(subset=[self.target])
        if self.max_train:
            tr = tr.iloc[-self.max_train :]
        df = pd.DataFrame({"unique_id": UID, "ds": tr.index, "y": tr[self.target].to_numpy()})
        X_df = None
        if self.exog_cols or self.fourier_k:
            df = pd.concat([df, self._design(tr).reset_index(drop=True)], axis=1)
            X_df = pd.concat(
                [
                    pd.DataFrame({"unique_id": UID, "ds": future.index}),
                    self._design(future).reset_index(drop=True),
                ],
                axis=1,
            )
        model = self.factory()
        model.alias = "m"
        sf = StatsForecast(models=[model], freq=self.freq, n_jobs=1)
        fc = sf.forecast(df=df, h=len(future), level=list(levels), X_df=X_df)
        out = pd.DataFrame(index=future.index)
        out["mean"] = fc["m"].to_numpy()
        for lv in levels:
            out[f"lo-{lv}"] = fc[f"m-lo-{lv}"].to_numpy()
            out[f"hi-{lv}"] = fc[f"m-hi-{lv}"].to_numpy()
        if self.multiplier_col:
            out = out.mul(future[self.multiplier_col].to_numpy(), axis=0)
        return out
