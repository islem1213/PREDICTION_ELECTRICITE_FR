"""Render the result tables used in the README from results/*.csv (no hand-copied numbers).

Usage: uv run python scripts/make_tables.py   -> writes results/tables.md
"""

from __future__ import annotations

import pandas as pd

from elecfr.config import RESULTS_DIR

PERIOD_ORDER = ["pre_covid", "covid", "pre_crisis", "energy_crisis", "post_crisis"]


def _fmt(df: pd.DataFrame, cols: dict[str, str], digits: dict[str, int]) -> str:
    out = df[list(cols)].rename(columns=cols).copy()
    for c, d in digits.items():
        out[cols[c]] = out[cols[c]].map(lambda v, d=d: "" if pd.isna(v) else f"{v:,.{d}f}")
    return out.to_markdown(index=False)


def daily_tables() -> str:
    m = pd.read_csv(RESULTS_DIR / "metrics_daily.csv")
    parts = ["## Daily backtest (target: daily mean load, MW)\n"]
    n = int(m["n_origins"].iloc[0])
    parts.append(f"{n} origins, one every 14 days, first forecast day 2019-01-07. Metrics over steps 1..H.\n")
    cols = {
        "model": "Model",
        "MAE": "MAE (MW)",
        "RMSE": "RMSE (MW)",
        "MASE": "MASE",
        "sMAPE": "sMAPE (%)",
        "cov80": "Cov. 80%",
        "cov95": "Cov. 95%",
        "winkler95": "Winkler 95",
    }
    dig = {"MAE": 0, "RMSE": 0, "MASE": 3, "sMAPE": 2, "cov80": 3, "cov95": 3, "winkler95": 0}
    for H in sorted(m["horizon"].unique()):
        parts.append(f"\n### Horizon {H} days\n")
        parts.append(_fmt(m[m.horizon == H].sort_values("MAE"), cols, dig))
    dm = pd.read_csv(RESULTS_DIR / "dm_daily.csv")
    parts.append("\n\n### Diebold-Mariano (squared loss) against the best model per horizon\n")
    parts.append(
        _fmt(
            dm,
            {
                "horizon": "H",
                "reference": "Reference",
                "model": "Model",
                "dm_stat": "DM",
                "p_value": "p-value",
            },
            {"dm_stat": 2, "p_value": 4},
        )
    )
    return "\n".join(parts)


def monthly_tables() -> str:
    m = pd.read_csv(RESULTS_DIR / "metrics_monthly.csv")
    parts = ["## Monthly backtest (target: monthly energy, GWh)\n"]
    n = int(m["n_origins"].iloc[0])
    parts.append(
        f"{n} origins (cutoffs 2018-12 to 2025-08), 12-month horizon. Thermosensitive experts are "
        "evaluated with realised weather (conditional) and with climatological normals (ex ante).\n"
    )
    cols = {
        "model": "Model",
        "MAE": "MAE (GWh)",
        "RMSE": "RMSE (GWh)",
        "MASE": "MASE",
        "sMAPE": "sMAPE (%)",
        "cov80": "Cov. 80%",
        "cov95": "Cov. 95%",
    }
    dig = {"MAE": 0, "RMSE": 0, "MASE": 3, "sMAPE": 2, "cov80": 3, "cov95": 3}
    for H in (1, 12):
        parts.append(f"\n### Steps 1..{H}\n")
        parts.append(_fmt(m[m.horizon == H].sort_values("MAE"), cols, dig))
    return "\n".join(parts)


def period_tables() -> str:
    parts = ["## By period (sMAPE %, daily horizon 30 days / monthly steps 1..12)\n"]
    for name, H in (("daily", 30), ("monthly", 12)):
        p = pd.read_csv(RESULTS_DIR / f"metrics_{name}_by_period.csv")
        p = p[(p.horizon == H) & p.period.isin(PERIOD_ORDER)]
        t = p.pivot(index="model", columns="period", values="sMAPE")[PERIOD_ORDER].sort_values("pre_covid")
        parts.append(f"\n### {name.capitalize()}\n")
        parts.append(t.round(2).reset_index().to_markdown(index=False))
    return "\n".join(parts)


BEGIN, END = "<!-- RESULTS:BEGIN -->", "<!-- RESULTS:END -->"


def main() -> None:
    text = "\n\n".join([daily_tables(), monthly_tables(), period_tables()]) + "\n"
    (RESULTS_DIR / "tables.md").write_text(text, encoding="utf-8")
    readme = RESULTS_DIR.parent / "README.md"
    content = readme.read_text(encoding="utf-8")
    if BEGIN in content and END in content:
        head, rest = content.split(BEGIN, 1)
        _, tail = rest.split(END, 1)
        # demote headings by one level to nest them under the README's "Results" section
        body = "\n".join("#" + ln if ln.startswith("#") else ln for ln in text.splitlines())
        readme.write_text(f"{head}{BEGIN}\n\n{body}\n{END}{tail}", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
