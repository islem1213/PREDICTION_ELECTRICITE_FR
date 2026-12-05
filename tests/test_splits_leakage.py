"""Temporal splitting: no target date leaks into training, cutoffs are well formed."""

import numpy as np
import pandas as pd
import pytest

from elecfr.evaluation.backtest import run_backtest
from elecfr.evaluation.splits import rolling_cutoffs, split


@pytest.fixture
def daily():
    idx = pd.date_range("2020-01-01", periods=400, freq="D")
    rng = np.random.default_rng(0)
    return pd.DataFrame({"y": rng.normal(size=400), "x": idx.dayofweek}, index=idx)


def test_cutoffs_have_full_horizon_and_regular_step(daily):
    cuts = rolling_cutoffs(daily.index, "2020-03-01", step=14, horizon=30)
    assert cuts[0] == pd.Timestamp("2020-03-01")
    assert (np.diff(cuts.values).astype("timedelta64[D]").astype(int) == 14).all()
    assert cuts[-1] + pd.Timedelta(days=30) <= daily.index[-1]
    # the next cutoff would not have a full horizon
    assert cuts[-1] + pd.Timedelta(days=14 + 30) > daily.index[-1]


def test_cutoff_not_in_index_raises(daily):
    with pytest.raises(ValueError):
        rolling_cutoffs(daily.index, "2019-01-01", 7, 7)


def test_split_is_strictly_ordered(daily):
    cut = pd.Timestamp("2020-06-15")
    train, test = split(daily, cut, 30)
    assert train.index.max() == cut
    assert test.index.min() == cut + pd.Timedelta(days=1)
    assert len(test) == 30
    assert train.index.intersection(test.index).empty


class SpyModel:
    """Records what it sees and checks that the target never appears in the future frame."""

    name = "spy"

    def __init__(self):
        self.seen = []

    def forecast(self, train, future, levels):
        assert "y" not in future.columns
        assert train.index.max() < future.index.min()
        self.seen.append((train.index.max(), future.index.min(), future.index.max()))
        # constant forecast equal to the last training value (cannot use any future target)
        return pd.DataFrame({"mean": train["y"].iloc[-1]}, index=future.index)


def test_backtest_never_exposes_future_target(daily):
    spy = SpyModel()
    cuts = rolling_cutoffs(daily.index, "2020-03-01", 30, 14)
    bt = run_backtest(daily, "y", [spy], cuts, 14, future_cols=["x"], n_jobs=1)
    assert len(spy.seen) == len(cuts)
    for (train_end, f0, _), c in zip(spy.seen, cuts, strict=True):
        assert train_end == c and f0 == c + pd.Timedelta(days=1)
    # the returned "y" is the realised target at each forecast date
    assert np.allclose(bt["y"].to_numpy(), daily.loc[bt["ds"], "y"].to_numpy())
    assert bt.groupby("cutoff")["step"].max().eq(14).all()


def test_future_target_perturbation_does_not_change_forecasts(daily):
    """Changing target values after the cutoff must not change the forecast made at the cutoff."""
    spy = SpyModel()
    cut = pd.DatetimeIndex([pd.Timestamp("2020-05-01")])
    a = run_backtest(daily, "y", [spy], cut, 20, future_cols=["x"])
    d2 = daily.copy()
    d2.loc[d2.index > cut[0], "y"] += 1000
    b = run_backtest(d2, "y", [spy], cut, 20, future_cols=["x"])
    assert np.allclose(a["mean"], b["mean"])
