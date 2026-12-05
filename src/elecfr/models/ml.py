"""LightGBM with lag and calendar features through ``mlforecast`` (recursive multi-step)."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from lightgbm import LGBMRegressor
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean

UID = "FR"

DEFAULT_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    n_jobs=1,
    verbose=-1,
)


class LightGBMModel:
    """Global LightGBM on lags (1, 7, 14, 28, 364), rolling means and calendar features.

    Multi-step forecasts are produced recursively (lag 1 is fed back), so errors can compound at long
    horizons; this is the standard ``mlforecast`` setting and is kept on purpose for comparability.
    Point forecast only (intervals are added by conformal prediction in phase 2).
    """

    def __init__(
        self,
        name: str = "LightGBM",
        target: str = "load_mw",
        exog_cols: Sequence[str] = ("holiday", "workday", "summer_break", "christmas_break"),
        seed: int = 0,
        params: dict | None = None,
    ):
        self.name, self.target, self.exog_cols, self.seed = name, target, list(exog_cols), seed
        self.params = {**DEFAULT_PARAMS, **(params or {}), "random_state": seed}

    def _mlf(self) -> MLForecast:
        return MLForecast(
            models={"m": LGBMRegressor(**self.params)},
            freq="D",
            lags=[1, 7, 14, 28, 364],
            lag_transforms={1: [RollingMean(7), RollingMean(28)], 7: [RollingMean(4)]},
            date_features=["dayofweek", "dayofyear", "month"],
        )

    def forecast(self, train: pd.DataFrame, future: pd.DataFrame, levels) -> pd.DataFrame:
        tr = train.dropna(subset=[self.target])
        df = pd.DataFrame({"unique_id": UID, "ds": tr.index, "y": tr[self.target].to_numpy()})
        for c in self.exog_cols:
            df[c] = tr[c].to_numpy()
        mlf = self._mlf().fit(df, static_features=[])
        X_df = pd.DataFrame({"unique_id": UID, "ds": future.index})
        for c in self.exog_cols:
            X_df[c] = future[c].to_numpy()
        fc = mlf.predict(len(future), X_df=X_df)
        return pd.DataFrame({"mean": fc["m"].to_numpy()}, index=future.index)
