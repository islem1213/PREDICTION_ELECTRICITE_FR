"""Build the static site published on Hugging Face Spaces (app/site/).

Usage: python app/build_site.py [--skip-live]

Writes app/site/data/*.json from the committed app assets (backtest results, metrics) and runs the
live forecast of the day (Chronos-Bolt small and base, horizons 7 / 30 / 90 days, conformal intervals)
with ``live.py``. It only needs the packages of app/requirements.txt, so the daily GitHub Actions job
does not install the full research environment. Nothing is refitted: the backtest is precomputed.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import live  # noqa: E402

A = live.ASSETS
SITE = Path(__file__).parent / "site"
DATA = SITE / "data"
LIVE_MODELS = ["Chronos-Bolt small", "Chronos-Bolt base"]
LIVE_HORIZONS = [7, 30, 90]
LIVE_HISTORY_DAYS = 365
BANDS = ["mean", "lo-80", "hi-80", "lo-95", "hi-95"]


def _num(v, digits: int = 0):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return round(float(v), digits) if digits else int(round(float(v)))


def _write(name: str, obj) -> None:
    path = DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")


def _records(df: pd.DataFrame) -> list[dict]:
    out = []
    for rec in df.to_dict("records"):
        out.append({k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in rec.items()})
    return out


def history() -> None:
    d = pd.read_parquet(A / "history_daily.parquet")
    m = pd.read_parquet(A / "history_monthly.parquet")
    _write(
        "history.json",
        {
            "daily": {
                "start": f"{d['date'].min():%Y-%m-%d}",
                "values": [_num(v) for v in d["load_mw"]],
            },
            "monthly": {
                "start": f"{m['date'].min():%Y-%m-%d}",
                "values": [_num(v) for v in m["energy_gwh"]],
            },
        },
    )
    assert d["date"].diff().dropna().eq(pd.Timedelta(days=1)).all(), "daily history has gaps"


def backtest() -> dict:
    index = {}
    for freq in ("daily", "monthly"):
        bt = pd.read_parquet(A / f"backtest_{freq}.parquet").sort_values(
            ["model", "interval", "cutoff", "step"]
        )
        models = []
        for model, g in bt.groupby("model", sort=True):
            out = {}
            for interval, gi in g.groupby("interval"):
                kind = "native" if interval == "native" else "conformal"
                per = {}
                for cutoff, gc in gi.groupby("cutoff"):
                    per[f"{cutoff:%Y-%m-%d}"] = [[_num(v) for v in gc[c]] for c in BANDS]
                out[kind] = {"label": interval, "by_cutoff": per}
            _write(f"backtest/{freq}/{slug(model)}.json", out)
            native_has_intervals = bool(g.loc[g["interval"] == "native", "lo-80"].notna().any())
            models.append({"name": model, "slug": slug(model), "native_intervals": native_has_intervals})
        index[freq] = {
            "models": models,
            "cutoffs": sorted(f"{c:%Y-%m-%d}" for c in bt["cutoff"].unique()),
            "horizon": int(bt["step"].max()),
        }
    _write("backtest/index.json", index)
    return index


def metrics() -> None:
    out = {}
    for freq in ("daily", "monthly"):
        out[freq] = {
            name: _records(pd.read_csv(A / f"{name}_{freq}.csv")) for name in ("metrics", "prob", "dm")
        }
    out["aggregation_monthly"] = _records(pd.read_csv(A / "aggregation_monthly.csv"))
    _write("metrics.json", out)


def live_forecasts() -> dict:
    day = live.today_key()
    s, note = live.series_for(day)
    fcs = {}
    for model in LIVE_MODELS:
        fcs[model] = {}
        for h in LIVE_HORIZONS:
            fc, _, _ = live.live_forecast(model, h, day)
            fcs[model][str(h)] = {
                "start": f"{fc.index[0]:%Y-%m-%d}",
                **{c: [_num(v) for v in fc[c]] for c in ("median", "lo-80", "hi-80", "lo-95", "hi-95")},
            }
    hist = s.iloc[-LIVE_HISTORY_DAYS:]
    cal = {
        m: {k: live.META["live_calibration"][m][k] for k in ("targets_from", "targets_to")}
        for m in LIVE_MODELS
    }
    obj = {
        "computed_at_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M"),
        "last_observed_day": f"{s.index.max():%Y-%m-%d}",
        "note": note,
        "calibration": cal,
        "history": {"start": f"{hist.index.min():%Y-%m-%d}", "values": [_num(v) for v in hist]},
        "forecasts": fcs,
    }
    _write("live.json", obj)
    return obj


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--skip-live", action="store_true", help="keep the existing live.json")
    args = p.parse_args()
    if DATA.exists():
        keep = DATA / "live.json"
        saved = keep.read_bytes() if args.skip_live and keep.exists() else None
        shutil.rmtree(DATA)
        if saved is not None:
            DATA.mkdir(parents=True)
            keep.write_bytes(saved)
    history()
    index = backtest()
    metrics()
    _write(
        "meta.json",
        {
            "built_from_commit": live.META["built_from_commit"],
            "history_end": live.META["history_end"],
            "consumption_dataset": live.META["consumption_dataset"],
            "realtime_dataset": live.META["realtime_dataset"],
        },
    )
    if not args.skip_live:
        obj = live_forecasts()
        print(f"live forecast: last observed day {obj['last_observed_day']}; {obj['note']}")
    size = sum(f.stat().st_size for f in DATA.rglob("*") if f.is_file())
    n_models = {f: len(v["models"]) for f, v in index.items()}
    print(f"site data: {size / 1e6:.1f} MB in {DATA}; models {n_models}")


if __name__ == "__main__":
    main()
