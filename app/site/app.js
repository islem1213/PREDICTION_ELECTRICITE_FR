// Static front-end: reads data/*.json (built by app/build_site.py) and draws Plotly charts.
"use strict";

const UNIT = { daily: "MW (daily mean)", monthly: "GWh (monthly energy)" };
const DEFAULT_MODEL = { daily: "Chronos-Bolt base", monthly: "TimesFM 2.5" };
const BLUE = "#1f5fa8", BLUE80 = "rgba(31,95,168,0.35)", BLUE95 = "rgba(31,95,168,0.15)", GREY = "#333333";
const PLOT_CONFIG = { responsive: true, displaylogo: false };

const $ = (id) => document.getElementById(id);
const radio = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
const cache = {};

async function getJSON(path) {
  if (!cache[path]) {
    cache[path] = fetch(path).then((r) => {
      if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
      return r.json();
    });
  }
  return cache[path];
}

// ---------------------------------------------------------------- dates (UTC, ISO yyyy-mm-dd)
function parseISO(s) { const [y, m, d] = s.split("-").map(Number); return new Date(Date.UTC(y, m - 1, d)); }
function iso(d) { return d.toISOString().slice(0, 10); }
function addDays(s, n) { const d = parseISO(s); d.setUTCDate(d.getUTCDate() + n); return iso(d); }
function addMonths(s, n) { const d = parseISO(s); d.setUTCMonth(d.getUTCMonth() + n); return iso(d); }
function shift(freq, s, n) { return freq === "daily" ? addDays(s, n) : addMonths(s, n); }
function dates(freq, start, n) { return Array.from({ length: n }, (_, i) => shift(freq, start, i)); }

// ---------------------------------------------------------------- formatting
function fmt(v, digits) {
  if (v === null || v === undefined || Number.isNaN(v)) return "";
  if (typeof v !== "number") return String(v);
  return v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

function table(el, rows, cols) {
  if (!rows.length) { el.innerHTML = "<p class='note'>No rows.</p>"; return; }
  const head = cols.map((c) => `<th class="${c.text ? "text" : ""}">${c.label}</th>`).join("");
  const body = rows.map((r) => "<tr>" + cols.map((c) => {
    const v = c.get ? c.get(r) : r[c.key];
    return `<td class="${c.text ? "text" : ""}">${c.text ? (v ?? "") : fmt(v, c.digits ?? 0)}</td>`;
  }).join("") + "</tr>").join("");
  el.innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

// ---------------------------------------------------------------- plotting
function band(x, lo, hi, color, name) {
  return {
    x: x.concat([...x].reverse()), y: hi.concat([...lo].reverse()), fill: "toself", fillcolor: color,
    line: { width: 0 }, hoverinfo: "skip", name, type: "scatter", mode: "lines",
  };
}

function forecastPlot(el, { hist, fc, unit, title, actual }) {
  const traces = [];
  for (const [lv, color] of [[95, BLUE95], [80, BLUE80]]) {
    const lo = fc[`lo-${lv}`], hi = fc[`hi-${lv}`];
    if (lo && lo.every((v) => v !== null)) traces.push(band(fc.x, lo, hi, color, `${lv} % interval`));
  }
  traces.push({ x: hist.x, y: hist.y, type: "scatter", mode: "lines", line: { color: GREY, width: 1.4 }, name: "Observed" });
  if (actual) {
    traces.push({
      x: actual.x, y: actual.y, type: "scatter", mode: "lines+markers", marker: { size: 4 },
      line: { color: GREY, width: 1.4, dash: "dot" }, name: "Observed (after origin)",
    });
  }
  traces.push({ x: fc.x, y: fc.mid, type: "scatter", mode: "lines", line: { color: BLUE, width: 2 }, name: "Forecast (median)" });
  Plotly.react(el, traces, {
    title: { text: title, font: { size: 15 } },
    yaxis: { title: { text: unit }, gridcolor: "#eceff3", zeroline: false },
    xaxis: { gridcolor: "#eceff3" },
    margin: { l: 70, r: 20, t: 50, b: 40 },
    legend: { orientation: "h", y: -0.15 }, hovermode: "x unified",
    paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff",
  }, PLOT_CONFIG);
}

// ---------------------------------------------------------------- tab: forecast of the day
async function renderLive() {
  const live = await getJSON("data/live.json");
  const model = $("live-model").value, h = radio("live-h");
  const f = live.forecasts[model][h];
  const hist = live.history.values.slice(-180);
  const histX = dates("daily", live.history.start, live.history.values.length).slice(-180);
  const x = dates("daily", f.start, f.median.length);
  forecastPlot($("live-plot"), {
    hist: { x: histX, y: hist },
    fc: { x, mid: f.median, "lo-80": f["lo-80"], "hi-80": f["hi-80"], "lo-95": f["lo-95"], "hi-95": f["hi-95"] },
    unit: UNIT.daily, title: `${model}, zero-shot, ${h} days from ${f.start}`,
  });
  const cal = live.calibration[model];
  $("live-note").textContent = `${live.note} Computed on ${live.computed_at_utc} UTC. Intervals: CQR on the ` +
    `model's 10-90 % band, calibrated on backtest targets from ${cal.targets_from} to ${cal.targets_to}.`;
  const rows = x.map((d, i) => ({ date: d, median: f.median[i], lo80: f["lo-80"][i], hi80: f["hi-80"][i], lo95: f["lo-95"][i], hi95: f["hi-95"][i] }));
  table($("live-table"), rows, [
    { key: "date", label: "Date", text: true }, { key: "median", label: "Median" },
    { key: "lo80", label: "Low 80" }, { key: "hi80", label: "High 80" },
    { key: "lo95", label: "Low 95" }, { key: "hi95", label: "High 95" },
  ]);
}

// ---------------------------------------------------------------- tab: backtest explorer
let BT_INDEX = null;

function historyLookup(hist, freq) {
  const m = new Map();
  hist.values.forEach((v, i) => m.set(shift(freq, hist.start, i), v));
  return m;
}

async function setupBacktestFreq() {
  const freq = radio("bt-freq"), idx = BT_INDEX[freq];
  const sel = $("bt-model");
  sel.innerHTML = idx.models.map((m) => `<option value="${m.slug}">${m.name}</option>`).join("");
  const def = idx.models.find((m) => m.name === DEFAULT_MODEL[freq]) || idx.models[0];
  sel.value = def.slug;
  const cut = $("bt-cutoff");
  cut.innerHTML = idx.cutoffs.map((c) => `<option>${c}</option>`).join("");
  cut.value = idx.cutoffs[idx.cutoffs.length - 1];
  const r = $("bt-h");
  r.max = idx.horizon; r.value = idx.horizon; $("bt-h-out").textContent = idx.horizon;
}

async function renderBacktest() {
  const freq = radio("bt-freq"), idx = BT_INDEX[freq];
  const meta = idx.models.find((m) => m.slug === $("bt-model").value);
  const cutoff = $("bt-cutoff").value, h = Number($("bt-h").value);
  $("bt-summary").textContent = "Loading…";
  const [data, hist] = await Promise.all([getJSON(`data/backtest/${freq}/${meta.slug}.json`), getJSON("data/history.json")]);
  let kind = radio("bt-int"), msg = "";
  if (kind === "native" && !meta.native_intervals) {
    kind = "conformal";
    msg = `${meta.name} has no native intervals; conformal intervals are shown. `;
  }
  const arr = data[kind].by_cutoff[cutoff];
  const [mean, lo80, hi80, lo95, hi95] = arr.map((a) => a.slice(0, h));
  const x = mean.map((_, i) => shift(freq, cutoff, i + 1));
  const hs = hist[freq], lookup = historyLookup(hs, freq);
  const span = freq === "daily" ? 180 : 48;
  const histX = [], histY = [];
  for (let i = span; i >= 0; i--) {
    const d = shift(freq, cutoff, -i);
    if (lookup.has(d)) { histX.push(d); histY.push(lookup.get(d)); }
  }
  const y = x.map((d) => lookup.get(d) ?? null);
  if (lo80.every((v) => v === null)) msg += "No interval for this origin (the conformal calibration set is still too small). ";
  const label = kind === "native" ? "native" : data.conformal.label;
  forecastPlot($("bt-plot"), {
    hist: { x: histX, y: histY },
    fc: { x, mid: mean, "lo-80": lo80, "hi-80": hi80, "lo-95": lo95, "hi-95": hi95 },
    actual: { x, y }, unit: UNIT[freq], title: `${meta.name}, origin ${cutoff}, ${label} intervals`,
  });
  const ok = y.map((v, i) => v !== null && mean[i] !== null);
  const n = ok.filter(Boolean).length;
  const err = y.map((v, i) => (ok[i] ? Math.abs(mean[i] - v) : null));
  const mae = err.reduce((s, e) => s + (e ?? 0), 0) / n;
  const smape = err.reduce((s, e, i) => s + (e === null ? 0 : (200 * e) / (Math.abs(y[i]) + Math.abs(mean[i]))), 0) / n;
  const parts = [`MAE: ${fmt(mae, 1)}`, `sMAPE (%): ${fmt(smape, 2)}`];
  for (const [lv, lo, hi] of [[80, lo80, hi80], [95, lo95, hi95]]) {
    if (lo.every((v) => v !== null)) {
      const cov = y.filter((v, i) => ok[i] && v >= lo[i] && v <= hi[i]).length / n;
      parts.push(`Coverage ${lv} %: ${fmt(cov, 3)}`);
    }
  }
  $("bt-summary").textContent = msg + parts.join(" | ") + ` (${n} ${freq === "daily" ? "days" : "months"}; values rounded to the unit)`;
}

// ---------------------------------------------------------------- tab: metrics
const fm = (r) => r.model + (r.foundation ? " (FM)" : "");

async function setupMetricHorizons() {
  const M = await getJSON("data/metrics.json"), freq = radio("m-freq");
  const hs = [...new Set(M[freq].metrics.map((r) => r.horizon))].sort((a, b) => a - b);
  $("m-h").innerHTML = hs.map((h) => `<option>${h}</option>`).join("");
  $("m-h").value = hs[hs.length - 1];
}

async function renderMetrics() {
  const M = await getJSON("data/metrics.json"), freq = radio("m-freq"), h = Number($("m-h").value);
  const unit = freq === "daily" ? "MW" : "GWh";
  const point = M[freq].metrics.filter((r) => r.horizon === h).sort((a, b) => a.MAE - b.MAE);
  table($("m-point"), point, [
    { label: "Model", get: fm, text: true }, { key: "MAE", label: `MAE (${unit})` },
    { key: "RMSE", label: `RMSE (${unit})` }, { key: "MASE", label: "MASE", digits: 3 },
    { key: "sMAPE", label: "sMAPE (%)", digits: 2 },
  ]);
  const prob = M[freq].prob.filter((r) => r.horizon === h && r.ex_ante)
    .sort((a, b) => (a.QL ?? Infinity) - (b.QL ?? Infinity) || (a.cov80 ?? 0) - (b.cov80 ?? 0));
  table($("m-prob"), prob, [
    { label: "Model", get: fm, text: true }, { key: "interval", label: "Intervals", text: true },
    { key: "cov80", label: "Cov. 80", digits: 3 }, { key: "cov95", label: "Cov. 95", digits: 3 },
    { key: "width95", label: "Width 95" }, { key: "winkler95", label: "Winkler 95" },
    { key: "QL", label: "QL", digits: 1 }, { key: "n_origins", label: "Origins" },
  ]);
  const lossName = { se: "squared error", ql: "quantile loss (conformal)" };
  const dm = M[freq].dm.filter((r) => r.horizon === h);
  table($("m-dm"), dm, [
    { label: "Loss", get: (r) => lossName[r.loss] ?? r.loss, text: true },
    { key: "model", label: "Foundation model", text: true },
    { key: "reference", label: "Best ex ante classical", text: true },
    { key: "dm_stat", label: "DM", digits: 2 }, { key: "p_value", label: "p-value", digits: 3 },
    { key: "n_origins", label: "Origins" },
  ]);
  if (!dm.length) $("m-dm").innerHTML = `<p class="note">No Diebold-Mariano test at this horizon.</p>`;
}

// ---------------------------------------------------------------- wiring
function showError(el, err) { el.textContent = `Could not load the data: ${err.message}`; }

function selectTab(name) {
  document.querySelectorAll("nav button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  document.querySelectorAll("main > section").forEach((s) => { s.hidden = s.id !== `tab-${name}`; });
  window.dispatchEvent(new Event("resize")); // let Plotly resize charts drawn while hidden
}

async function init() {
  document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => selectTab(b.dataset.tab)));

  const live = () => renderLive().catch((e) => showError($("live-note"), e));
  $("live-model").addEventListener("change", live);
  document.querySelectorAll('input[name="live-h"]').forEach((r) => r.addEventListener("change", live));
  live();

  try {
    BT_INDEX = await getJSON("data/backtest/index.json");
    const bt = () => renderBacktest().catch((e) => showError($("bt-summary"), e));
    document.querySelectorAll('input[name="bt-freq"]').forEach((r) => r.addEventListener("change", async () => { await setupBacktestFreq(); bt(); }));
    document.querySelectorAll('input[name="bt-int"]').forEach((r) => r.addEventListener("change", bt));
    $("bt-model").addEventListener("change", bt);
    $("bt-cutoff").addEventListener("change", bt);
    $("bt-h").addEventListener("input", () => { $("bt-h-out").textContent = $("bt-h").value; });
    $("bt-h").addEventListener("change", bt);
    await setupBacktestFreq();
    bt();
  } catch (e) { showError($("bt-summary"), e); }

  try {
    const mt = () => renderMetrics().catch((e) => showError($("m-point"), e));
    document.querySelectorAll('input[name="m-freq"]').forEach((r) => r.addEventListener("change", async () => { await setupMetricHorizons(); mt(); }));
    $("m-h").addEventListener("change", mt);
    await setupMetricHorizons();
    mt();
  } catch (e) { showError($("m-point"), e); }

  getJSON("data/meta.json").then((m) => {
    $("method-build").textContent = `Backtest data built from commit ${m.built_from_commit}; ` +
      `definitive / consolidated data up to ${m.history_end}.`;
  }).catch(() => {});
}

document.addEventListener("DOMContentLoaded", init);
