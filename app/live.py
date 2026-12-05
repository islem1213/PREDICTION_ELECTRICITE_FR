"""Live forecast of the day: latest data from the ODRÉ real-time feed + zero-shot Chronos-Bolt with
conformal (CQR) intervals calibrated on the most recent backtest origins.

Everything is cached per calendar day, so the API and the model are hit at most once a day per
(model, horizon).
"""

from __future__ import annotations

import io
import json
import logging
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ASSETS = Path(__file__).parent / "assets"
META = json.loads((ASSETS / "meta.json").read_text(encoding="utf-8"))
TZ = "Europe/Paris"
DECILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MAX_CONTEXT = 2048
MIN_QUARTER_HOURS = 88  # of 96 (92 / 100 on DST days)
log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def history() -> pd.Series:
    h = pd.read_parquet(ASSETS / "history_daily.parquet")
    return h.set_index("date")["load_mw"].astype(float)


def fetch_realtime(since: pd.Timestamp, timeout: int = 30) -> pd.Series:
    """Daily mean load (MW) of complete local days from ``eco2mix-national-tr`` (15-min values)."""
    url = f"{META['api_base']}/{META['realtime_dataset']}/exports/parquet"
    params = {
        "select": "date_heure,consommation",
        "where": f"date_heure >= date'{since:%Y-%m-%d}' AND consommation IS NOT NULL",
    }
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    raw = pd.read_parquet(io.BytesIO(r.content))
    s = raw.set_index("date_heure")["consommation"].astype(float).sort_index()
    day = s.index.tz_convert(TZ).tz_localize(None).normalize()
    g = s.groupby(day)
    daily = g.mean()[g.size() >= MIN_QUARTER_HOURS]
    today = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize()
    return daily[daily.index < today]


@lru_cache(maxsize=2)
def series_for(day: str) -> tuple[pd.Series, str]:
    """History + real-time tail. ``day`` is only a cache key (one refresh per calendar day)."""
    hist = history()
    try:
        rt = fetch_realtime(hist.index.max())
        rt = rt[rt.index > hist.index.max()]
        s = pd.concat([hist, rt])
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"))
        gaps = int(s.isna().sum())
        s = s.interpolate(limit=3, limit_area="inside")
        if s.isna().any():
            raise ValueError(f"{gaps} missing days in the real-time feed")
        note = (
            f"Data: definitive / consolidated eCO2mix up to {hist.index.max():%Y-%m-%d}, then real-time "
            f"feed up to {s.index.max():%Y-%m-%d} (last complete day)."
        )
        if gaps:
            note += f" {gaps} missing day(s) interpolated."
        return s, note
    except Exception as exc:  # network or API failure: fall back to the bundled history
        log.warning("real-time fetch failed: %s", exc)
        return hist, (
            f"The ODRÉ real-time feed could not be reached ({type(exc).__name__}); "
            f"forecast made from the bundled data, which end on {hist.index.max():%Y-%m-%d}."
        )


@lru_cache(maxsize=2)
def pipeline(model: str):
    import torch
    from chronos import BaseChronosPipeline

    repo = {
        "Chronos-Bolt small": "amazon/chronos-bolt-small",
        "Chronos-Bolt base": "amazon/chronos-bolt-base",
    }
    return BaseChronosPipeline.from_pretrained(repo[model], device_map="cpu", dtype=torch.float32)


def conformal_bands(q: np.ndarray, model: str) -> dict[str, np.ndarray]:
    """CQR on the 10-90 % band: [q10 - a_L, q90 + a_L] with a_L the calibrated adjustment of the
    step bucket (it can be negative: the native band is then narrowed)."""
    cal = META["live_calibration"][model]
    steps = np.arange(1, q.shape[0] + 1)
    bucket = np.searchsorted(np.asarray(cal["step_edges"]), steps, side="left")
    out = {}
    for lv in (80, 95):
        adj = np.asarray(cal[f"q{lv}"])[bucket]
        out[f"lo-{lv}"] = q[:, 0] - adj
        out[f"hi-{lv}"] = q[:, -1] + adj
    return out


@lru_cache(maxsize=16)
def live_forecast(model: str, horizon: int, day: str) -> tuple[pd.DataFrame, pd.Series, str]:
    import torch

    s, note = series_for(day)
    ctx = torch.tensor(s.to_numpy()[-MAX_CONTEXT:], dtype=torch.float32)
    q, _ = pipeline(model).predict_quantiles([ctx], prediction_length=horizon, quantile_levels=DECILES)
    q = np.sort(q[0].numpy(), axis=1)
    idx = pd.date_range(s.index.max() + pd.Timedelta(days=1), periods=horizon, freq="D")
    fc = pd.DataFrame(
        {"median": q[:, 4], "q10": q[:, 0], "q90": q[:, -1], **conformal_bands(q, model)}, index=idx
    )
    return fc, s, note


def today_key() -> str:
    return date.today().isoformat()
