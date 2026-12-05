"""Protocole d'évaluation : backtest à origine glissante, régimes météo, métriques et tests."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats

WEATHER_COLS = ["temp", "temp_s", "hdd", "cdd", "hdd_j", "cdd_j"]


# ----------------------------------------------------------------- normales climatiques
def monthly_normals(df: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Normales mensuelles des variables météo, calculées sur les années <= origine (pas de fuite)."""
    hist = df.loc[:origin, WEATHER_COLS + ["mois"]]
    return hist.groupby("mois")[WEATHER_COLS].mean()


def apply_normals(rows: pd.DataFrame, normals: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    for c in WEATHER_COLS:
        rows[c] = rows["mois"].map(normals[c]).values
    return rows


def daily_normals(daily: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Copie du journalier où la température est remplacée par la climatologie (jour de l'année) <= origine."""
    hist = daily.loc[:origin + pd.offsets.MonthEnd(0)]
    doy = lambda idx: np.minimum(idx.dayofyear, 365)
    clim_t = hist.groupby(doy(hist.index))["Temp"].mean()
    clim_s = hist.groupby(doy(hist.index))["Temp_s"].mean()
    # lissage circulaire (moyenne mobile 15 jours) pour enlever le bruit d'échantillonnage
    smooth = lambda s: pd.concat([s.iloc[-7:], s, s.iloc[:7]]).rolling(15, center=True).mean().iloc[7:-7]
    clim_t, clim_s = smooth(clim_t), smooth(clim_s)
    out = daily.copy()
    out["Temp"] = clim_t.reindex(doy(out.index)).values
    out["Temp_s"] = clim_s.reindex(doy(out.index)).values
    return out


# ----------------------------------------------------------------- backtest
def rolling_backtest(df, daily, make_experts, first_origin, last_origin, max_h=12, verbose=True, daily_store=None):
    """Pour chaque origine T : apprentissage sur [début, T], prévision des mois T+1..T+max_h
    dans deux régimes : météo **réalisée** (prévision conditionnelle) et météo **normale** (ex ante).

    Retourne un DataFrame long : origine, cible, h, expert, regime, prevision, reel.
    """
    from .experts import GAMJournalier
    rows = []
    origins = pd.date_range(first_origin, last_origin, freq="MS")
    t0 = time.time()
    for k, T in enumerate(origins):
        train = df.loc[:T].dropna(subset=["conso"])
        targets = pd.date_range(T + pd.DateOffset(months=1), periods=max_h, freq="MS")
        targets = [t for t in targets if t in df.index and not np.isnan(df.loc[t, "conso"])]
        if not targets:
            continue
        real = df.loc[targets]
        norm = apply_normals(real, monthly_normals(df, T))
        dnorm = daily_normals(daily, T)
        for e in make_experts():
            e.fit(train)
            for regime, X in (("realise", real), ("normale", norm)):
                if not e.uses_weather and regime == "normale":
                    p = rows_cache  # même prévision : le modèle n'utilise pas la météo
                elif isinstance(e, GAMJournalier) and regime == "normale":
                    p = e.predict(real, daily_override=dnorm)
                else:
                    p = e.predict(X)
                rows_cache = p
                if daily_store is not None and isinstance(e, GAMJournalier):
                    t1 = targets[0]
                    src = daily if regime == "realise" else dnorm
                    days = src.loc[t1: t1 + pd.offsets.MonthEnd(0)]
                    pdj = e.predict_daily(days, src) * (1 + e.recalage * e.biais)   # unités EDF (MW moyen)
                    daily_store.append(pd.DataFrame({"jour": days.index, "expert": e.name, "regime": regime,
                                                     "prevision": pdj.values / 1000, "ratio": e.ratio}))
                for t, pv in zip(targets, p):
                    h = (t.year - T.year) * 12 + t.month - T.month
                    active = getattr(e, "active", lambda m: True)(t.month)
                    rows.append((T, t, h, e.name, regime, pv if active else np.nan, df.loc[t, "conso"]))
        if verbose and (k % 6 == 0 or k == len(origins) - 1):
            print(f"origine {T:%Y-%m} ({k + 1}/{len(origins)}) — {time.time() - t0:.0f}s")
    return pd.DataFrame(rows, columns=["origine", "cible", "h", "expert", "regime", "prevision", "reel"])


# ----------------------------------------------------------------- métriques
def metrics(y, p, y_naive=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    e = p - y
    out = {"MAPE (%)": np.mean(np.abs(e) / y) * 100, "RMSE (GWh)": np.sqrt(np.mean(e ** 2)),
           "MAE (GWh)": np.mean(np.abs(e)), "Biais (GWh)": np.mean(e), "n": len(y)}
    if y_naive is not None:
        out["MASE"] = np.mean(np.abs(e)) / np.mean(np.abs(np.asarray(y_naive, float)[ok] - y))
    return out


def score_table(bt: pd.DataFrame, regime: str, h: int = 1, naive_name="Naïf saisonnier") -> pd.DataFrame:
    b = bt[(bt.regime == regime) & (bt.h == h)]
    naive = b[b.expert == naive_name].set_index("cible")["prevision"]
    res = {}
    for name, g in b.groupby("expert"):
        g = g.set_index("cible")
        res[name] = metrics(g["reel"], g["prevision"], naive.reindex(g.index))
    return pd.DataFrame(res).T.sort_values("RMSE (GWh)")


def diebold_mariano(e1, e2, h=1, power=2):
    """Test de Diebold-Mariano avec correction de Harvey-Leybourne-Newbold.
    H0 : précision égale. Statistique < 0 => le modèle 1 est meilleur."""
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n = len(d)
    dbar = d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    dm = dbar / np.sqrt(var)
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.cdf(-abs(hln), df=n - 1)
    return hln, p
