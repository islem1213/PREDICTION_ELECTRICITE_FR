"""Chargement, correction et enrichissement des données.

Sources
-------
- data/raw/consommation.xls : export RTE eCO2mix mensuel (texte tabulé Latin-1).
- data/external/edf_journalier_2012_2020.csv : consommation journalière France + température
  (jeu de données du challenge de prévision du cours de Y. Goude, fichiers Data0/Data1).
- data/external/edf_journalier_temp_2020_2021.csv : températures journalières 16/04/2020 -> 15/01/2021.
"""
from __future__ import annotations

from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "consommation.xls"
EXT = ROOT / "data" / "external"

# Paramètres de thermosensibilité estimés sur la période de calibration 2012-2015 (notebook 01)
SEUIL_CHAUFFAGE = 14.5   # °C
SEUIL_CLIM = 21.0        # °C
ALPHA_LISSAGE = 0.6      # température lissée journalière (inertie thermique des bâtiments)


# --------------------------------------------------------------------------- RTE mensuel
def load_rte_france(correct_jan2020: bool = True) -> pd.Series:
    """Consommation mensuelle France (GWh), index = début de mois.

    La ligne '2020-01' de l'export est un mois provisoire incomplet ; la ligne '0000-00'
    (consolidée) correspond au vrai janvier 2020 (vérifié contre la source journalière).
    """
    raw = pd.read_csv(RAW, sep="\t", encoding="latin-1")
    fr = raw[raw["Territoire"] == "France"].set_index("Mois")["Consommation totale"]
    if correct_jan2020:
        fr.loc["2020-01"] = fr.loc["0000-00"]
    fr = fr.drop("0000-00")
    fr.index = pd.to_datetime(fr.index, format="%Y-%m")
    return fr.sort_index().astype(float).rename("conso")


def load_rte_raw() -> pd.DataFrame:
    return pd.read_csv(RAW, sep="\t", encoding="latin-1")


# --------------------------------------------------------------------------- journalier
def smooth(temp: pd.Series, alpha: float = ALPHA_LISSAGE) -> pd.Series:
    """Lissage exponentiel s_t = alpha*s_{t-1} + (1-alpha)*T_t."""
    out, s = [], temp.iloc[0]
    for v in temp.values:
        s = alpha * s + (1 - alpha) * v
        out.append(s)
    return pd.Series(out, index=temp.index)


def load_daily() -> pd.DataFrame:
    """Journalier 2012-01-01 -> 2021-01-15 : Load (MW moyen, NaN après 15/04/2020), Temp, Temp_s (lissée)."""
    d0 = pd.read_csv(EXT / "edf_journalier_2012_2020.csv", parse_dates=["Date"])
    d1 = pd.read_csv(EXT / "edf_journalier_temp_2020_2021.csv", parse_dates=["Date"])
    d = pd.concat([d0, d1], ignore_index=True).set_index("Date").sort_index()
    d = d[["Load", "Temp", "WeekDays", "BH", "Summer_break", "Christmas_break", "toy"]].copy()
    d["Temp_s"] = smooth(d["Temp"])
    return add_calendar_daily(d)


def add_calendar_daily(d: pd.DataFrame) -> pd.DataFrame:
    fr_h = holidays.France(years=range(d.index.year.min(), d.index.year.max() + 2))
    d["ferie"] = [int(x in fr_h) for x in d.index.date]
    d["dow"] = d.index.dayofweek
    d["ouvre"] = ((d["dow"] < 5) & (d["ferie"] == 0)).astype(int)
    d["toy"] = (d.index.dayofyear - 1) / 365.25
    return d


def daily_features(d: pd.DataFrame, th: float = SEUIL_CHAUFFAGE, tc: float = SEUIL_CLIM) -> pd.DataFrame:
    d = d.copy()
    d["hdd"] = np.maximum(0, th - d["Temp_s"])
    d["cdd"] = np.maximum(0, d["Temp_s"] - tc)
    return d


# --------------------------------------------------------------------------- mensuel
def monthly_features(d: pd.DataFrame) -> pd.DataFrame:
    """Agrège le journalier en variables explicatives mensuelles."""
    d = daily_features(d)
    m = d.resample("MS").agg(
        nb_jours=("Temp", "size"), jours_ouvres=("ouvre", "sum"), feries=("ferie", "sum"),
        temp=("Temp", "mean"), temp_s=("Temp_s", "mean"), hdd=("hdd", "sum"), cdd=("cdd", "sum"),
    )
    m["nb_jours"] = m.index.days_in_month          # mois partiels en fin de série
    m["part_ouvres"] = m["jours_ouvres"] / m["nb_jours"]
    m["hdd_j"] = m["hdd"] / m["nb_jours"]
    m["cdd_j"] = m["cdd"] / m["nb_jours"]
    m["mois"] = m.index.month
    m["t"] = (m.index.year - 2012) + (m.index.month - 1) / 12
    m["aout"] = (m["mois"] == 8).astype(int)
    m["noel"] = (m["mois"] == 12).astype(int)
    return m


def build_monthly() -> pd.DataFrame:
    """Table mensuelle : cible RTE (corrigée) + variables explicatives, 2012-01 -> 2021-01."""
    y = load_rte_france()
    m = monthly_features(load_daily())
    df = m.join(y, how="left")
    df["conso_j"] = df["conso"] / df["nb_jours"]
    return df.loc[:"2020-12-01"]          # janvier 2021 incomplet côté température


def extend_calendar(d: pd.DataFrame, end: str) -> pd.DataFrame:
    """Prolonge le journalier jusqu'à `end` avec les seules variables calendaires (température/charge inconnues).
    Aucune période de vacances scolaires d'été/Noël ne tombe entre mi-janvier et fin février : indicatrices à 0."""
    idx = pd.date_range(d.index[-1] + pd.Timedelta(days=1), end, freq="D")
    ext = pd.DataFrame(index=idx, columns=d.columns, dtype=float)
    ext[["Summer_break", "Christmas_break"]] = 0
    ext = add_calendar_daily(ext)
    return pd.concat([d, ext[d.columns]])
