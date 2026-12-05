"""Fonctions d'assemblage : agrégation journalière à poids mensuels figés, passage au mensuel."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import aggregation as ag

GRID_ETA = list(np.logspace(-3, 1.5, 19))
GRID_RIDGE = list(np.logspace(-2, 4, 19))
GRID_FS = [(e, a) for e in np.logspace(-3, 1.5, 10) for a in (0.001, 0.01, 0.05, 0.1)]


def daily_pool(ds: pd.DataFrame, daily: pd.DataFrame, regime: str):
    """Matrice des prévisions journalières des experts (GW), cible observée, blocs mensuels, ratio RTE."""
    d = ds[ds.regime == regime]
    F = d.pivot(index="jour", columns="expert", values="prevision").sort_index()
    ratio = d.groupby("jour")["ratio"].median().loc[F.index]
    y = daily.loc[F.index, "Load"].values / 1000
    blocks = F.index.to_period("M").astype(str).values
    return F, y, blocks, ratio


def to_monthly(pred_daily, index, ratio) -> pd.Series:
    """Somme journalière -> GWh mensuels, recalés sur le périmètre RTE."""
    s = pd.Series(np.asarray(pred_daily) * 24 * np.asarray(ratio), index=index)
    return s.groupby(index.to_period("M").to_timestamp()).sum()


def run_methods(F: pd.DataFrame, y, blocks):
    """Toutes les méthodes d'agrégation (calibration en ligne quand il y a un paramètre).
    Retourne {nom: (prévisions journalières, poids)}."""
    X = F.values
    out = {"Moyenne uniforme": ag.uniform(X, y)}
    for name, algo, grid in (("EWA", ag.ewa, GRID_ETA), ("EG", ag.eg, GRID_ETA), ("Ridge", ag.ridge, GRID_RIDGE)):
        yh, P, *_ = ag.online_calibration(algo, X, y, grid, blocks=blocks)
        out[name] = (yh, P)
    for name, grad in (("FS-EWA", False), ("FS-EG", True)):
        algo = lambda F_, y_, p, blocks=None, g=grad: ag.fixed_share(F_, y_, p[0], p[1], g, blocks=blocks)
        yh, P, *_ = ag.online_calibration(algo, X, y, GRID_FS, blocks=blocks)
        out[name] = (yh, P)
    out["ML-Poly"] = ag.ml_poly(X, y, blocks=blocks)
    return out
