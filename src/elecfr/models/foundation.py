"""Zero-shot time-series foundation models: Chronos-Bolt (Amazon) and TimesFM 2.5 (Google).

Both are used without any fine-tuning. For efficiency, all backtest origins are forecast in one
batch: the context of origin c is the target series up to c only (truncated to ``max_context``
points), so the batch is equivalent to running the models origin by origin.

Outputs follow the backtest schema: ``mean`` is the median forecast, ``q10``..``q90`` are the nine
deciles produced by both models, and ``lo-80`` / ``hi-80`` are the 0.1 / 0.9 deciles. Neither model
outputs 0.025 / 0.975 quantiles, so 95 % intervals only exist after conformal recalibration.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch

DECILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
QCOLS = [f"q{int(round(q * 100))}" for q in DECILES]


class FoundationModel:
    """Base class: ``predict(contexts, horizon) -> array (n, horizon, 9)`` of deciles."""

    name: str
    max_context: int = 2048

    def predict(self, contexts: list[np.ndarray], horizon: int) -> np.ndarray: ...


class ChronosBolt(FoundationModel):
    def __init__(self, size: str = "small", max_context: int = 2048, batch_size: int = 64):
        from chronos import BaseChronosPipeline

        self.name = f"Chronos-Bolt {size}"
        self.max_context, self.batch_size = max_context, batch_size
        self.pipe = BaseChronosPipeline.from_pretrained(
            f"amazon/chronos-bolt-{size}", device_map="cpu", dtype=torch.float32
        )

    def predict(self, contexts, horizon):
        out = []
        for i in range(0, len(contexts), self.batch_size):
            ctx = [torch.tensor(c, dtype=torch.float32) for c in contexts[i : i + self.batch_size]]
            q, _ = self.pipe.predict_quantiles(ctx, prediction_length=horizon, quantile_levels=DECILES)
            out.append(q.numpy())
        return np.concatenate(out)


class TimesFM(FoundationModel):
    def __init__(self, max_context: int = 2048, max_horizon: int = 128):
        import timesfm

        self.name = "TimesFM 2.5"
        self.max_context = max_context
        self.m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
        self.m.compile(
            timesfm.ForecastConfig(
                max_context=max_context,
                max_horizon=max_horizon,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )

    def predict(self, contexts, horizon):
        _, q = self.m.forecast(horizon=horizon, inputs=list(contexts))
        return np.asarray(q)[:, :, 1:]  # column 0 is the mean, 1..9 the deciles


def batch_backtest(
    model: FoundationModel,
    df: pd.DataFrame,
    target: str,
    cutoffs: Sequence[pd.Timestamp],
    horizon: int,
    season: int,
    fit_col: str | None = None,
    multiplier_col: str | None = None,
) -> pd.DataFrame:
    """Backtest table for a foundation model. ``fit_col`` is the series given as context (default:
    target); ``multiplier_col`` converts it back to the target (e.g. energy per day * n_days)."""
    from ..evaluation.metrics import seasonal_naive_scale
    from ..evaluation.splits import split

    fit_col = fit_col or target
    contexts, tests, scales = [], [], []
    for c in cutoffs:
        train, test = split(df, c, horizon)
        contexts.append(train[fit_col].dropna().to_numpy(dtype=float)[-model.max_context :])
        tests.append(test)
        scales.append(seasonal_naive_scale(train[target].dropna().to_numpy(), season))
    q = model.predict(contexts, horizon)  # (n, horizon, 9)
    parts = []
    for c, test, sc, qi in zip(cutoffs, tests, scales, q, strict=True):
        mult = test[multiplier_col].to_numpy()[:, None] if multiplier_col else 1.0
        qi = np.sort(qi, axis=1) * mult  # guard against quantile crossing
        part = pd.DataFrame(qi, columns=QCOLS, index=test.index)
        part.insert(0, "mean", part["q50"])
        part.insert(0, "y", test[target].to_numpy())
        part.insert(0, "step", np.arange(1, len(test) + 1))
        part.insert(0, "cutoff", c)
        part.insert(0, "model", model.name)
        part["lo-80"], part["hi-80"] = part["q10"], part["q90"]
        part["scale"] = sc
        parts.append(part)
    res = pd.concat(parts)
    res.index.name = "ds"
    return res.reset_index()
