"""Evaluate the backtests: conformal intervals, point and probabilistic metrics, Diebold-Mariano tests,
sub-period analysis and sequential aggregation of experts.

Usage: uv run python scripts/evaluate.py      (after scripts/run_backtest.py)

Reads results/backtest/{daily,monthly}_*.parquet and writes to results/:
  metrics_<f>.csv              point metrics (all origins) + native interval metrics
  prob_<f>.csv                 native vs conformal intervals on the common conformal evaluation set
  metrics_<f>_by_period.csv    point metrics by sub-period
  prob_<f>_by_period.csv       interval metrics by sub-period (conformal evaluation set)
  dm_<f>.csv                   DM tests: foundation models vs best ex ante classical model
  forecasts_<f>.parquet        forecasts with native and conformal intervals (used by the app)
  aggregation_monthly.csv      one-month-ahead aggregation of the ex ante experts
  aggregation_weights.csv      final weights of the aggregation rules
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from elecfr import aggregation as ag
from elecfr.config import RESULTS_DIR, load_config
from elecfr.conformal import sequential_conformal
from elecfr.evaluation import metrics as M
from elecfr.evaluation.report import assign_period, dm_pairs, summarize

FOUNDATION = {"Chronos-Bolt small", "Chronos-Bolt base", "TimesFM 2.5"}
KEEP = ["model", "regime", "cutoff", "ds", "step", "y", "mean", "lo-80", "hi-80", "lo-95", "hi-95", "scale"]


def load(freq: str) -> pd.DataFrame:
    files = sorted((RESULTS_DIR / "backtest").glob(f"{freq}_*.parquet"))
    bt = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    for c in KEEP:
        if c not in bt:
            bt[c] = np.nan
    bt = bt[KEEP]
    bt["foundation"] = bt["model"].isin(FOUNDATION)
    bt["ex_ante"] = bt["regime"] != "realised"
    print(f"{freq}: {bt['model'].nunique()} models from {[f.stem for f in files]}")
    return bt


def with_conformal(bt: pd.DataFrame, ccfg: dict, levels) -> pd.DataFrame:
    """Native intervals (when the model has them) + conformal ones: CQR on top of native intervals,
    absolute-residual split conformal for point-only models."""
    parts = []
    for _, g in bt.groupby("model", sort=False):
        native = g["lo-80"].notna().all()
        kw = dict(
            levels=levels,
            step_edges=ccfg["step_edges"],
            window_days=ccfg["window_days"],
            min_scores=ccfg["min_scores"],
        )
        if native:
            parts.append(g.assign(interval="native"))
            base95 = 95 if g["lo-95"].notna().all() else 80
            conf = sequential_conformal(g, method="cqr", base_levels={80: 80, 95: base95}, **kw)
            parts.append(conf.assign(interval="conformal (CQR)"))
        else:
            conf = sequential_conformal(g, method="abs", **kw)
            parts.append(conf.assign(interval="conformal (abs)"))
    out = pd.concat(parts, ignore_index=True)
    return out.drop(columns=[c for c in out.columns if c.startswith("n_cal")])


def best_classical(summ: pd.DataFrame, H: int, metric: str, models) -> str:
    s = summ[(summ.horizon == H) & summ.model.isin(models)]
    return s.sort_values(metric).iloc[0]["model"]


def evaluate(freq: str, cfg: dict) -> None:
    bcfg = cfg["backtest"][freq]
    levels, horizons = cfg["backtest"]["levels"], bcfg["report_horizons"]
    step = bcfg["step_days"] if freq == "daily" else bcfg["step_months"]
    bt = load(freq)
    meta = bt.drop_duplicates("model").set_index("model")[["foundation", "ex_ante"]]
    classical_ex_ante = meta.index[(~meta.foundation) & meta.ex_ante].tolist()

    # --- point metrics, all origins
    point = summarize(bt, horizons, levels).sort_values(["horizon", "MAE"])
    point = point.merge(meta, left_on="model", right_index=True)
    point.to_csv(RESULTS_DIR / f"metrics_{freq}.csv", index=False)
    per = bt.assign(period=assign_period(bt["ds"], cfg["periods"]))
    summarize(per, horizons, levels, by=["period"]).to_csv(
        RESULTS_DIR / f"metrics_{freq}_by_period.csv", index=False
    )

    # --- conformal intervals, evaluated on the origins where every model has them
    t0 = time.time()
    iv = with_conformal(bt, cfg["conformal"][freq], levels)
    conf = iv[iv["interval"] != "native"]
    ok = conf.groupby("cutoff")[["lo-80", "lo-95"]].apply(lambda d: d.notna().all().all())
    eval_cuts = ok.index[ok.to_numpy()]
    ev = iv[iv["cutoff"].isin(eval_cuts)]
    print(
        f"  conformal: {time.time() - t0:.0f}s, evaluation origins {eval_cuts.min():%Y-%m-%d} -> "
        f"{eval_cuts.max():%Y-%m-%d} ({len(eval_cuts)})"
    )
    prob = summarize(ev, horizons, levels, by=["interval"]).merge(meta, left_on="model", right_index=True)
    prob.to_csv(RESULTS_DIR / f"prob_{freq}.csv", index=False)
    evp = ev.assign(period=assign_period(ev["ds"], cfg["periods"]))
    summarize(evp, horizons, levels, by=["interval", "period"]).to_csv(
        RESULTS_DIR / f"prob_{freq}_by_period.csv", index=False
    )
    store = iv.copy()
    for c in ["y", "mean", "lo-80", "hi-80", "lo-95", "hi-95", "scale"]:
        store[c] = store[c].astype("float32")
    store.to_parquet(RESULTS_DIR / f"forecasts_{freq}.parquet", index=False)

    # --- Diebold-Mariano: each foundation model vs the best ex ante classical model
    found = sorted(meta.index[meta.foundation])
    dms = []
    for H in horizons:
        ref = best_classical(point, H, "MAE", classical_ex_ante)
        dms.append(dm_pairs(bt, [(m, ref) for m in found], H, step, loss="se"))
        cprob = prob[prob["interval"] != "native"]
        ref_q = best_classical(cprob, H, "QL", classical_ex_ante)
        evc = ev[ev["interval"] != "native"]
        dms.append(dm_pairs(evc, [(m, ref_q) for m in found], H, step, loss="ql"))
    dm = pd.concat(dms, ignore_index=True)
    dm.to_csv(RESULTS_DIR / f"dm_{freq}.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
        print(point.drop(columns=["n", "foundation", "ex_ante"]).to_string(index=False))
        cols = ["horizon", "model", "interval", "cov80", "cov95", "width80", "width95", "winkler95", "QL"]
        print(prob.sort_values(["horizon", "QL"])[cols].to_string(index=False))
        print(dm.to_string(index=False))


def aggregation_monthly(cfg: dict) -> None:
    """One-month-ahead sequential aggregation of the ex ante monthly experts, with and without the
    foundation models (forecasts in TWh so that the learning-rate grid is scale-free)."""
    bt = load("monthly")
    s1 = bt[(bt["step"] == 1) & bt["ex_ante"]]
    F_all = s1.pivot(index="ds", columns="model", values="mean").sort_index() / 1000
    y = s1.groupby("ds")["y"].first().loc[F_all.index].to_numpy() / 1000
    acfg = cfg["aggregation"]
    eta = list(np.logspace(**acfg["eta_grid"]))
    lam = list(np.logspace(**acfg["ridge_grid"]))
    rows, weights = [], []
    for pool, F in (
        ("all ex ante experts", F_all),
        ("without foundation models", F_all[[c for c in F_all if c not in FOUNDATION]]),
    ):
        X = F.to_numpy()
        methods = {"Uniform average": ag.uniform(X, y)}
        for name, algo, grid in (("EWA", ag.ewa, eta), ("EG", ag.eg, eta), ("Ridge", ag.ridge, lam)):
            yh, P, *_ = ag.online_calibration(algo, X, y, grid)
            methods[name] = (yh, P)
        methods["ML-Poly"] = ag.ml_poly(X, y)
        best_pred, best_i = ag.oracle_best_expert(X, y)
        methods[f"Oracle: best expert by RMSE ({F.columns[best_i]})"] = (best_pred, None)
        conv_pred, _ = ag.oracle_convex(X, y)
        methods["Oracle: best convex combination"] = (conv_pred, None)
        for name, (yh, P) in methods.items():
            rows.append(
                {
                    "pool": pool,
                    "method": name,
                    "n_experts": X.shape[1],
                    "n_months": len(y),
                    "MAE (GWh)": M.mae(y, yh) * 1000,
                    "RMSE (GWh)": M.rmse(y, yh) * 1000,
                    "sMAPE (%)": M.smape(y, yh),
                }
            )
            if P is not None and name != "Uniform average":
                weights.append(
                    pd.DataFrame(
                        {
                            "pool": pool,
                            "method": name,
                            "expert": F.columns,
                            "final_weight": P[-1],
                            "mean_weight": P.mean(0),
                        }
                    )
                )
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "aggregation_monthly.csv", index=False)
    pd.concat(weights).to_csv(RESULTS_DIR / "aggregation_weights.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 2):
        print(res.to_string(index=False))


def main() -> None:
    cfg = load_config()
    for freq in ("monthly", "daily"):
        evaluate(freq, cfg)
    aggregation_monthly(cfg)


if __name__ == "__main__":
    main()
