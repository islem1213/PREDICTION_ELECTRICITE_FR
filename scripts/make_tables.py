"""Render the README result tables from results/*.csv (no hand-copied numbers).

Usage: uv run python scripts/make_tables.py   -> writes results/tables.md and fills the README
between the RESULTS markers.
"""

from __future__ import annotations

import pandas as pd

from elecfr.config import RESULTS_DIR

PERIOD_ORDER = ["pre_covid", "covid", "pre_crisis", "energy_crisis", "post_crisis"]
BEGIN, END = "<!-- RESULTS:BEGIN -->", "<!-- RESULTS:END -->"


def _fmt(df: pd.DataFrame, cols: dict[str, str], digits: dict[str, int]) -> str:
    out = df[list(cols)].rename(columns=cols).copy()
    for c, d in digits.items():
        if c in cols:
            out[cols[c]] = out[cols[c]].map(lambda v, d=d: "" if pd.isna(v) else f"{v:,.{d}f}")
    return out.to_markdown(index=False)


def _label(df: pd.DataFrame) -> pd.Series:
    tag = df["foundation"].map({True: " (FM)", False: ""})
    return df["model"] + tag


POINT_COLS = {"label": "Model", "MAE": "MAE", "RMSE": "RMSE", "MASE": "MASE", "sMAPE": "sMAPE (%)"}
POINT_DIG = {"MAE": 0, "RMSE": 0, "MASE": 3, "sMAPE": 2}
PROB_COLS = {
    "label": "Model",
    "interval": "Intervals",
    "cov80": "Cov. 80",
    "cov95": "Cov. 95",
    "width95": "Width 95",
    "winkler95": "Winkler 95",
    "QL": "QL",
}
PROB_DIG = {"cov80": 3, "cov95": 3, "width95": 0, "winkler95": 0, "QL": 1}


def point_tables(freq: str, horizons, unit: str, step_word: str) -> list[str]:
    m = pd.read_csv(RESULTS_DIR / f"metrics_{freq}.csv")
    m["label"] = _label(m)
    out = []
    cols = {k: (f"{v} ({unit})" if k in ("MAE", "RMSE") else v) for k, v in POINT_COLS.items()}
    for H in horizons:
        out.append(f"\n#### Point forecasts, {step_word} 1..{H}\n")
        out.append(_fmt(m[m.horizon == H].sort_values("MAE"), cols, POINT_DIG))
    return out


def prob_tables(freq: str, horizons, step_word: str) -> list[str]:
    p = pd.read_csv(RESULTS_DIR / f"prob_{freq}.csv")
    p = p[p["ex_ante"]]
    p["label"] = _label(p)
    out = []
    for H in horizons:
        s = p[p.horizon == H].sort_values(["QL", "cov80"], na_position="last")
        n = int(s["n_origins"].max())
        out.append(
            f"\n#### Intervals, {step_word} 1..{H} "
            f"({n} origins with a conformal calibration set; ex ante models)\n"
        )
        out.append(_fmt(s, PROB_COLS, PROB_DIG))
    return out


def dm_table(freq: str) -> list[str]:
    dm = pd.read_csv(RESULTS_DIR / f"dm_{freq}.csv")
    dm["loss"] = dm["loss"].map({"se": "squared error", "ql": "quantile loss (conformal)"})
    cols = {
        "horizon": "H",
        "loss": "Loss",
        "model": "Foundation model",
        "reference": "Best ex ante classical",
        "dm_stat": "DM",
        "p_value": "p-value",
        "n_origins": "Origins",
    }
    return [
        "\n#### Diebold-Mariano: foundation models vs the best ex ante classical model\n",
        "DM < 0 means the foundation model has the lower loss.\n",
        _fmt(dm, cols, {"dm_stat": 2, "p_value": 3}),
    ]


def period_table(freq: str, H: int) -> list[str]:
    p = pd.read_csv(RESULTS_DIR / f"metrics_{freq}_by_period.csv")
    p = p[(p.horizon == H) & p.period.isin(PERIOD_ORDER)]
    t = p.pivot(index="model", columns="period", values="sMAPE")[PERIOD_ORDER].sort_values("pre_covid")
    return [
        f"\n#### sMAPE (%) by sub-period, steps 1..{H}\n",
        t.round(2).reset_index().to_markdown(index=False),
    ]


def aggregation_table() -> list[str]:
    a = pd.read_csv(RESULTS_DIR / "aggregation_monthly.csv")
    n = int(a["n_months"].iloc[0])
    cols = {
        "pool": "Experts",
        "method": "Method",
        "MAE (GWh)": "MAE (GWh)",
        "RMSE (GWh)": "RMSE (GWh)",
        "sMAPE (%)": "sMAPE (%)",
    }
    return [
        f"\n### Sequential aggregation of ex ante monthly experts (one month ahead, {n} months)\n",
        _fmt(a, cols, {"MAE (GWh)": 0, "RMSE (GWh)": 0, "sMAPE (%)": 2}),
    ]


def main() -> None:
    parts = ["### Daily (target: daily mean load, MW; 194 origins, one every 14 days, from 2019-01-06)"]
    parts += point_tables("daily", [7, 30, 90], "MW", "days")
    parts += prob_tables("daily", [7, 90], "days")
    parts += dm_table("daily")
    parts += period_table("daily", 30)
    parts += ["\n### Monthly (target: monthly energy, GWh; 81 origins, cutoffs 2018-12 to 2025-08)"]
    parts += point_tables("monthly", [1, 12], "GWh", "months")
    parts += prob_tables("monthly", [1, 12], "months")
    parts += dm_table("monthly")
    parts += period_table("monthly", 12)
    parts += aggregation_table()
    text = "\n".join(parts) + "\n"
    (RESULTS_DIR / "tables.md").write_text(text, encoding="utf-8")
    readme = RESULTS_DIR.parent / "README.md"
    content = readme.read_text(encoding="utf-8")
    if BEGIN in content and END in content:
        head, rest = content.split(BEGIN, 1)
        _, tail = rest.split(END, 1)
        readme.write_text(f"{head}{BEGIN}\n\n{text}\n{END}{tail}", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
