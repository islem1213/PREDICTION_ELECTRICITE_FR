"""Gradio app: French electricity consumption, probabilistic forecasts and backtest results.

Tabs: live forecast of the day (Chronos-Bolt + conformal intervals), backtest explorer (every model,
native or conformal intervals), metric tables, methodology. Backtest results are precomputed
(assets/); only the live forecast runs a model, lazily and cached per day.
"""

from __future__ import annotations

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

import live

A = live.ASSETS
GITHUB = "https://github.com/islem1213/PREDICTION_ELECTRICITE_FR"
UNIT = {"daily": "MW (daily mean)", "monthly": "GWh (monthly energy)"}
HORIZONS = {"daily": [7, 30, 90], "monthly": [1, 3, 12]}

BT = {f: pd.read_parquet(A / f"backtest_{f}.parquet") for f in ("daily", "monthly")}
HIST = {
    "daily": pd.read_parquet(A / "history_daily.parquet").set_index("date")["load_mw"],
    "monthly": pd.read_parquet(A / "history_monthly.parquet").set_index("date")["energy_gwh"],
}
METRICS = {f: pd.read_csv(A / f"metrics_{f}.csv") for f in ("daily", "monthly")}
PROB = {f: pd.read_csv(A / f"prob_{f}.csv") for f in ("daily", "monthly")}
DM = {f: pd.read_csv(A / f"dm_{f}.csv") for f in ("daily", "monthly")}
MODELS = {f: sorted(BT[f]["model"].unique()) for f in BT}
CUTOFFS = {f: sorted(BT[f]["cutoff"].dt.strftime("%Y-%m-%d").unique()) for f in BT}
DEFAULT_MODEL = {"daily": "Chronos-Bolt base", "monthly": "TimesFM 2.5"}

BLUE, BLUE80, BLUE95, GREY = "#1f5fa8", "rgba(31,95,168,0.35)", "rgba(31,95,168,0.15)", "#333333"


# ----------------------------------------------------------------------------- plotting
def _band(fig, x, lo, hi, color, name):
    fig.add_trace(
        go.Scatter(
            x=list(x) + list(x[::-1]),
            y=list(hi) + list(lo[::-1]),
            fill="toself",
            fillcolor=color,
            line=dict(width=0),
            hoverinfo="skip",
            name=name,
        )
    )


def forecast_figure(
    hist: pd.Series, fc: pd.DataFrame, mid: str, unit: str, title: str, actual: pd.Series | None = None
) -> go.Figure:
    fig = go.Figure()
    for lv, color in ((95, BLUE95), (80, BLUE80)):
        if f"lo-{lv}" in fc and fc[f"lo-{lv}"].notna().all():
            _band(
                fig, fc.index, fc[f"lo-{lv}"].to_numpy(), fc[f"hi-{lv}"].to_numpy(), color, f"{lv} % interval"
            )
    fig.add_trace(
        go.Scatter(x=hist.index, y=hist, mode="lines", line=dict(color=GREY, width=1.4), name="Observed")
    )
    if actual is not None:
        fig.add_trace(
            go.Scatter(
                x=actual.index,
                y=actual,
                mode="lines+markers",
                marker=dict(size=4),
                line=dict(color=GREY, width=1.4, dash="dot"),
                name="Observed (after origin)",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=fc.index, y=fc[mid], mode="lines", line=dict(color=BLUE, width=2), name="Forecast (median)"
        )
    )
    fig.update_layout(
        title=title,
        yaxis_title=unit,
        template="plotly_white",
        height=480,
        margin=dict(l=60, r=20, t=60, b=40),
        legend=dict(orientation="h", y=-0.15),
        hovermode="x unified",
    )
    return fig


# ----------------------------------------------------------------------------- tab: live
def run_live(model: str, horizon: int):
    try:
        fc, s, note = live.live_forecast(model, int(horizon), live.today_key())
    except Exception as exc:  # surface the error in the UI instead of failing silently
        return go.Figure(), f"The live forecast failed: {type(exc).__name__}: {exc}", None
    hist = s.iloc[-180:]
    title = f"{model}, zero-shot, {int(horizon)} days from {fc.index[0]:%Y-%m-%d}"
    fig = forecast_figure(hist, fc, "median", UNIT["daily"], title)
    table = fc[["median", "lo-80", "hi-80", "lo-95", "hi-95"]].round(0).reset_index(names="date")
    table["date"] = table["date"].dt.strftime("%Y-%m-%d")
    cal = live.META["live_calibration"][model]
    note += (
        f" Intervals: CQR on the model's 10-90 % band, calibrated on backtest targets from "
        f"{cal['targets_from']} to {cal['targets_to']}."
    )
    return fig, note, table


# ----------------------------------------------------------------------------- tab: backtest
def explorer(freq: str, model: str, interval: str, cutoff: str, horizon: int):
    bt = BT[freq]
    g = bt[(bt["model"] == model) & (bt["cutoff"] == pd.Timestamp(cutoff))]
    kind = "native" if interval == "Native" else "conformal"
    sub = g[g["interval"] == "native"] if kind == "native" else g[g["interval"] != "native"]
    msg = ""
    if sub.empty:
        sub = g[g["interval"] != "native"]
        msg = f"{model} has no native intervals; conformal intervals are shown. "
    sub = sub[sub["step"] <= int(horizon)].set_index("ds").sort_index()
    if sub.empty or sub["lo-80"].isna().all():
        msg += "No interval for this origin (the conformal calibration set is still too small). "
    cut = pd.Timestamp(cutoff)
    span = pd.Timedelta(days=180) if freq == "daily" else pd.DateOffset(years=4)
    hist = HIST[freq].loc[cut - span : cut]
    actual = sub["y"]
    title = f"{model}, origin {cutoff}, {kind} intervals"
    fig = forecast_figure(hist, sub, "mean", UNIT[freq], title, actual=actual)
    err = (sub["mean"] - sub["y"]).abs()
    stats = {"MAE": err.mean(), "sMAPE (%)": (200 * err / (sub["y"].abs() + sub["mean"].abs())).mean()}
    for lv in (80, 95):
        if sub[f"lo-{lv}"].notna().all():
            stats[f"Coverage {lv} %"] = ((sub["y"] >= sub[f"lo-{lv}"]) & (sub["y"] <= sub[f"hi-{lv}"])).mean()
    summary = msg + " | ".join(
        f"{k}: {v:,.3g}" if "Coverage" in k else f"{k}: {v:,.1f}" for k, v in stats.items()
    )
    return fig, summary


def update_freq(freq: str):
    model = DEFAULT_MODEL[freq] if DEFAULT_MODEL[freq] in MODELS[freq] else MODELS[freq][0]
    hmax = 90 if freq == "daily" else 12
    return (
        gr.update(choices=MODELS[freq], value=model),
        gr.update(choices=CUTOFFS[freq], value=CUTOFFS[freq][-1]),
        gr.update(maximum=hmax, value=hmax),
    )


# ----------------------------------------------------------------------------- tab: metrics
def metric_tables(freq: str, horizon: int):
    h = int(horizon)
    p = METRICS[freq]
    p = p[p["horizon"] == h].copy()
    p["model"] = p["model"] + p["foundation"].map({True: " (FM)", False: ""})
    point = p[["model", "MAE", "RMSE", "MASE", "sMAPE"]].sort_values("MAE").round(3)
    q = PROB[freq]
    q = q[(q["horizon"] == h) & q["ex_ante"]].copy()
    q["model"] = q["model"] + q["foundation"].map({True: " (FM)", False: ""})
    prob = q[["model", "interval", "cov80", "cov95", "width95", "winkler95", "QL"]]
    prob = prob.sort_values(["QL", "cov80"], na_position="last").round(3)
    dm = DM[freq]
    dm = dm[dm["horizon"] == h][["loss", "model", "reference", "dm_stat", "p_value", "n_origins"]].round(3)
    return point, prob, dm


def update_metric_horizons(freq: str):
    return gr.update(choices=HORIZONS[freq], value=HORIZONS[freq][-1])


METHODOLOGY = f"""
### Question
Does a time-series foundation model used zero-shot (Chronos-Bolt, TimesFM 2.5) forecast French
electricity consumption better than tuned statistical models, for the point forecast and for its
uncertainty? Does conformal prediction improve the calibration of the intervals?

### Data
RTE eCO2mix national consumption from the ODRÉ open data portal (`eco2mix-national-cons-def`,
30-min values, 2012 onwards; `eco2mix-national-tr` for the live tab) and daily regional temperatures
(`temperature-quotidienne-regionale`, from 2016). Licence Ouverte v2.0.

### Protocol
- Rolling-origin backtest with an expanding window: 194 daily origins (one every 14 days from
  January 2019, horizon 90 days) and 81 monthly origins (horizon 12 months).
- No leakage: models only see data up to the origin; future inputs are calendar variables, or
  temperatures from a climatology computed on past data (the "normal weather" regime).
- Conformal intervals: split conformal on absolute errors for point models, conformalized quantile
  regression (CQR) for models with native intervals or quantiles. The calibration set at each origin
  only contains errors already observed at that origin.
- Metrics: MAE, RMSE, MASE, sMAPE; coverage, width and Winkler score of 80 % / 95 % intervals; an
  interval quantile loss (QL, mean pinball loss over 5 quantiles). Diebold-Mariano tests compare
  each foundation model with the best ex ante classical model.

### Live tab
Chronos-Bolt forecasts from the latest complete day of the real-time feed (not yet consolidated
data). Its 80 % / 95 % intervals are CQR adjustments of the model's 10-90 % band, calibrated on the
last two years of backtest errors of the same model. Nothing is refitted in the app.

Code, full results and limitations: [{GITHUB}]({GITHUB}).
"""


# ----------------------------------------------------------------------------- layout
with gr.Blocks(title="French electricity consumption: probabilistic forecasts") as demo:
    gr.Markdown(
        "# French electricity consumption: probabilistic forecasts\n"
        "Zero-shot foundation models vs statistical models, with conformal prediction intervals. "
        f"[Code and results]({GITHUB})"
    )
    with gr.Tab("Forecast of the day"):
        with gr.Row():
            live_model = gr.Dropdown(
                ["Chronos-Bolt small", "Chronos-Bolt base"], value="Chronos-Bolt small", label="Model"
            )
            live_h = gr.Radio([7, 30, 90], value=30, label="Horizon (days)")
            live_btn = gr.Button("Forecast", variant="primary")
        live_note = gr.Markdown()
        live_plot = gr.Plot()
        live_table = gr.Dataframe(label="Forecast (MW, daily mean)", interactive=False)
        live_btn.click(run_live, [live_model, live_h], [live_plot, live_note, live_table])

    with gr.Tab("Backtest explorer"):
        with gr.Row():
            freq = gr.Radio(["daily", "monthly"], value="daily", label="Series")
            model = gr.Dropdown(MODELS["daily"], value=DEFAULT_MODEL["daily"], label="Model")
            interval = gr.Radio(["Conformal", "Native"], value="Conformal", label="Intervals")
        with gr.Row():
            cutoff = gr.Dropdown(CUTOFFS["daily"], value=CUTOFFS["daily"][-1], label="Forecast origin")
            horizon = gr.Slider(1, 90, value=90, step=1, label="Horizon")
        bt_summary = gr.Markdown()
        bt_plot = gr.Plot()
        inputs = [freq, model, interval, cutoff, horizon]
        freq.change(update_freq, freq, [model, cutoff, horizon]).then(explorer, inputs, [bt_plot, bt_summary])
        for comp in (model, interval, cutoff, horizon):
            comp.change(explorer, inputs, [bt_plot, bt_summary])

    with gr.Tab("Metrics"):
        with gr.Row():
            m_freq = gr.Radio(["daily", "monthly"], value="daily", label="Series")
            m_h = gr.Dropdown(HORIZONS["daily"], value=90, label="Horizon (steps 1..H)")
        gr.Markdown(
            "**Point forecasts** (all origins; models with realised weather are an upper bound, "
            "not ex ante forecasts). (FM) = foundation model."
        )
        t_point = gr.Dataframe(interactive=False)
        gr.Markdown(
            "**Intervals** (ex ante models, origins with a conformal calibration set). "
            "QL: interval quantile loss, lower is better."
        )
        t_prob = gr.Dataframe(interactive=False)
        gr.Markdown(
            "**Diebold-Mariano tests**: foundation model vs best ex ante classical model "
            "(statistic < 0: the foundation model has the lower loss)."
        )
        t_dm = gr.Dataframe(interactive=False)
        m_freq.change(update_metric_horizons, m_freq, m_h)
        m_h.change(metric_tables, [m_freq, m_h], [t_point, t_prob, t_dm])

    with gr.Tab("Methodology"):
        gr.Markdown(METHODOLOGY)

    demo.load(explorer, inputs, [bt_plot, bt_summary])
    demo.load(metric_tables, [m_freq, m_h], [t_point, t_prob, t_dm])


if __name__ == "__main__":
    demo.launch()
