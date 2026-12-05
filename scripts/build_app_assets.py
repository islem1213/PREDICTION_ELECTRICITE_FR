"""Build the static assets of the Gradio app (app/assets/) from data/processed and results/.

Usage: uv run python scripts/build_app_assets.py

The app never refits a model: it reads these files, and only runs the live forecast of the day with a
foundation model. For that live forecast, the CQR adjustments are computed here from the most recent
backtest origins of the same model (calibration targets all precede the live forecast origin).
"""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pandas as pd

from elecfr.config import RESULTS_DIR, ROOT, load_config
from elecfr.conformal import conformal_quantile
from elecfr.data.build import load_daily, load_monthly

OUT = ROOT / "app" / "assets"
LIVE_MODELS = ["Chronos-Bolt small", "Chronos-Bolt base"]
KEEP = ["model", "interval", "cutoff", "ds", "step", "y", "mean", "lo-80", "hi-80", "lo-95", "hi-95"]


def _f32(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.select_dtypes("float64").columns:
        df[c] = df[c].astype("float32")
    return df


def live_calibration(cfg: dict) -> dict:
    """CQR adjustments per step bucket for the live models, from the last ``window_days`` of
    backtest targets (same settings as the backtest conformal intervals)."""
    c = cfg["conformal"]["daily"]
    bt = pd.read_parquet(RESULTS_DIR / "backtest" / "daily_foundation.parquet")
    end = bt["ds"].max()
    bt = bt[bt["ds"] > end - pd.Timedelta(days=c["window_days"])]
    edges = c["step_edges"]
    out = {}
    for m in LIVE_MODELS:
        g = bt[bt["model"] == m]
        score = np.maximum(g["lo-80"] - g["y"], g["y"] - g["hi-80"]).to_numpy()
        bucket = np.searchsorted(np.asarray(edges), g["step"].to_numpy(), side="left")
        out[m] = {
            "step_edges": edges,
            "q80": [conformal_quantile(score[bucket == b], 0.80) for b in range(len(edges))],
            "q95": [conformal_quantile(score[bucket == b], 0.95) for b in range(len(edges))],
            "n_scores": [int((bucket == b).sum()) for b in range(len(edges))],
            "targets_from": str((end - pd.Timedelta(days=c["window_days"] - 1)).date()),
            "targets_to": str(end.date()),
        }
    return out


def main() -> None:
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)

    d = load_daily()[["load_mw"]].reset_index()
    d.to_parquet(OUT / "history_daily.parquet", index=False)
    m = load_monthly()[["energy_gwh", "n_days"]].reset_index()
    m.to_parquet(OUT / "history_monthly.parquet", index=False)

    for freq in ("daily", "monthly"):
        f = pd.read_parquet(RESULTS_DIR / f"forecasts_{freq}.parquet")
        f = f[f["regime"] != "realised"][KEEP]  # the app shows ex ante forecasts only
        _f32(f).to_parquet(OUT / f"backtest_{freq}.parquet", index=False)
        for name in ("metrics", "prob", "dm"):
            pd.read_csv(RESULTS_DIR / f"{name}_{freq}.csv").to_csv(OUT / f"{name}_{freq}.csv", index=False)
    pd.read_csv(RESULTS_DIR / "aggregation_monthly.csv").to_csv(OUT / "aggregation_monthly.csv", index=False)

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    meta = {
        "built_from_commit": commit,
        "history_end": str(d["date"].max().date()),
        "consumption_dataset": cfg["data"]["consumption_dataset"],
        "realtime_dataset": "eco2mix-national-tr",
        "api_base": cfg["data"]["api_base"],
        "levels": cfg["backtest"]["levels"],
        "live_calibration": live_calibration(cfg),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for p in sorted(OUT.iterdir()):
        print(f"{p.name:32s} {p.stat().st_size / 1e6:7.2f} MB")
    print(json.dumps(meta["live_calibration"], indent=1))


if __name__ == "__main__":
    main()
