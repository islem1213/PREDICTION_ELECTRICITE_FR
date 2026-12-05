"""Modèles « experts » pour la prévision mensuelle de consommation.

Interface commune : ``expert.fit(train)`` puis ``expert.predict(target)``
- ``train``  : DataFrame mensuel (index = mois) avec la cible ``conso_j`` (GWh/jour) et les variables ;
- ``target`` : lignes à prévoir, avec les variables météo **réalisées** ou **normales** selon le régime ;
- sortie     : prévision de la consommation mensuelle totale (GWh).

On modélise la consommation **par jour** (conso_j) pour neutraliser la longueur des mois.
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pygam import LinearGAM, f, l, s
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .data import smooth

warnings.filterwarnings("ignore")

REG_COLS = ["hdd_j", "cdd_j", "part_ouvres", "t", "aout", "noel"]


class Expert:
    name = "expert"
    uses_weather = True
    def fit(self, train: pd.DataFrame) -> "Expert": ...
    def predict(self, target: pd.DataFrame) -> np.ndarray: ...


# ----------------------------------------------------------------- séries temporelles pures
class SeasonalNaive(Expert):
    """y_j(t) = y_j(t-12) : même mois l'an dernier (par jour)."""
    name, uses_weather = "Naïf saisonnier", False
    def fit(self, train):
        self.last = train["conso_j"]; return self
    def predict(self, target):
        return np.array([self.last.loc[d - pd.DateOffset(years=1)] for d in target.index]) * target["nb_jours"].values


class ETS(Expert):
    """Holt-Winters : tendance amortie additive, saisonnalité multiplicative."""
    name, uses_weather = "ETS (Holt-Winters)", False
    def fit(self, train):
        self.end = train.index[-1]
        self.m = ExponentialSmoothing(train["conso_j"].values, trend="add", damped_trend=True,
                                      seasonal="mul", seasonal_periods=12).fit(optimized=True)
        return self
    def predict(self, target):
        h = [(d.year - self.end.year) * 12 + d.month - self.end.month for d in target.index]
        fc = self.m.forecast(max(h))
        return fc[np.array(h) - 1] * target["nb_jours"].values


class SARIMA(Expert):
    """SARIMA(1,0,0)(0,1,1)_12 sur log(conso_j) : différenciation saisonnière, ordres choisis par AIC
    (à D fixé) sur la période de calibration 2012-2015."""
    name, uses_weather = "SARIMA", False
    def __init__(self, order=(1, 0, 0), seasonal_order=(0, 1, 1, 12), trend="n"):
        self.order, self.sorder, self.trend = order, seasonal_order, trend
    def fit(self, train):
        self.end = train.index[-1]
        self.m = SARIMAX(np.log(train["conso_j"].values), order=self.order, seasonal_order=self.sorder,
                         trend=self.trend).fit(disp=False)
        return self
    def predict(self, target):
        h = [(d.year - self.end.year) * 12 + d.month - self.end.month for d in target.index]
        fc = np.exp(self.m.forecast(max(h)))
        return fc[np.array(h) - 1] * target["nb_jours"].values


# ----------------------------------------------------------------- modèles thermosensibles
class RegDJU(Expert):
    """Régression « signature énergétique » : conso_j = a + b·DJU_chauffage + c·DJU_clim + calendrier + tendance.

    Décompose la consommation en part thermosensible (b·DJU) et non thermosensible.
    """
    name = "Régression DJU"
    def __init__(self, cols=REG_COLS):
        self.cols = cols
    def fit(self, train):
        X = sm.add_constant(train[self.cols], has_constant="add")
        self.m = sm.OLS(train["conso_j"], X).fit(); return self
    def predict(self, target):
        X = sm.add_constant(target[self.cols], has_constant="add")
        return self.m.predict(X).values * target["nb_jours"].values


class RegDJU_ARMA(Expert):
    """Régression DJU avec erreurs AR(1), estimée en deux temps (Cochrane-Orcutt) :
    le résidu mensuel est autocorrélé (usages, activité économique), on le propage :
    prévision(t+h) = régression(t+h) + phi^h * résidu(t)."""
    name = "Régression DJU + AR(1)"
    def __init__(self, cols=REG_COLS):
        self.cols = cols
    def fit(self, train):
        self.end = train.index[-1]
        X = sm.add_constant(train[self.cols], has_constant="add")
        self.m = sm.OLS(train["conso_j"], X).fit()
        r = self.m.resid.values
        self.phi = float(np.dot(r[1:], r[:-1]) / np.dot(r[:-1], r[:-1]))
        self.last = r[-1]
        return self
    def predict(self, target):
        h = np.array([(d.year - self.end.year) * 12 + d.month - self.end.month for d in target.index])
        X = sm.add_constant(target[self.cols], has_constant="add")
        return (self.m.predict(X).values + self.phi ** h * self.last) * target["nb_jours"].values


class GAMMensuel(Expert):
    """GAM : effet non linéaire de la température + saisonnalité résiduelle lisse + tendance."""
    name = "GAM mensuel"
    cols = ["temp_s", "mois", "t", "part_ouvres"]
    def fit(self, train):
        X = train[self.cols].values
        self.m = LinearGAM(s(0, n_splines=8) + s(1, basis="cp", n_splines=6) + l(2) + l(3)).gridsearch(
            X, train["conso_j"].values, lam=np.logspace(-2, 3, 8), progress=False)
        return self
    def predict(self, target):
        return self.m.predict(target[self.cols].values) * target["nb_jours"].values


# ----------------------------------------------------------------- apprentissage automatique
ML_COLS = ["hdd_j", "cdd_j", "temp_s", "part_ouvres", "mois"]

class _Tree(Expert):
    """Arbres de décision sur les variables météo/calendrier.
    NB : on n'ajoute PAS de tendance linéaire : estimée sur 2012-2013 (hivers froids), elle est
    fallacieuse et les arbres ne savent de toute façon pas extrapoler (testé : MAPE 2,9 % -> 1,7 %)."""
    def _xy(self, df):
        return df[ML_COLS].values
    def fit(self, train):
        self.model.fit(self._xy(train), train["conso_j"]); return self
    def predict(self, target):
        return self.model.predict(self._xy(target)) * target["nb_jours"].values


class GBM(_Tree):
    name = "Gradient boosting"
    def __init__(self):
        self.model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=4, min_child_samples=5,
                                       subsample=0.8, subsample_freq=1, verbose=-1, random_state=0)


class RandomForest(_Tree):
    name = "Forêt aléatoire"
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=0)


class Hybride(GBM):
    """Régression DJU (structure physique, extrapole) + boosting sur ses résidus (non-linéarités)."""
    name = "Hybride DJU + boosting"
    def fit(self, train):
        self.lin = RegDJU().fit(train)
        self.model.fit(self._xy(train), train["conso_j"] - self.lin.m.fittedvalues); return self
    def predict(self, target):
        return self.lin.predict(target) + self.model.predict(self._xy(target)) * target["nb_jours"].values


# ----------------------------------------------------------------- modèle journalier agrégé
class GAMJournalier(Expert):
    """Modèle au pas journalier (type EDF R&D) puis somme sur le mois.

    Load_d = s(T lissée) + s(position dans l'année) + jour de semaine + férié + vacances [+ tendance].
    Exploite ~30x plus d'observations que les modèles mensuels.

    Variantes (comme les experts « GAM déclinés » du mémoire Devaine) :
    - alpha       : inertie thermique (lissage exponentiel de la température) ;
    - fenetre     : n'apprend que sur les `fenetre` dernières années (s'adapte aux ruptures) ;
    - tendance    : terme de tendance linéaire ou non ;
    - recalage    : correction par l'erreur relative des 30 derniers jours (persistance du résidu).
    """
    def __init__(self, daily, alpha=0.6, fenetre=None, tendance=True, recalage=0.0, name="GAM journalier agrégé"):
        self.daily, self.alpha, self.fenetre, self.tendance, self.recalage, self.name = (
            daily, alpha, fenetre, tendance, recalage, name)

    def _ts(self, src):
        return smooth(src["Temp"], self.alpha) if self.alpha > 0 else src["Temp"]

    def _X(self, d, src):
        cols = [self._ts(src).loc[d.index], d["toy"], d["dow"], d["ferie"], d["Summer_break"].fillna(0) > 0,
                d["Christmas_break"].fillna(0) > 0]
        if self.tendance:
            cols.append((d.index - pd.Timestamp("2012-01-01")).days / 365.25)
        return np.column_stack(cols)

    def fit(self, train):
        end = train.index[-1] + pd.offsets.MonthEnd(0)
        start = None if self.fenetre is None else end - pd.DateOffset(years=self.fenetre)
        d = self.daily.loc[start:end].dropna(subset=["Load"])
        terms = s(0, n_splines=15) + s(1, basis="cp", n_splines=20) + f(2) + l(3) + l(4) + l(5)
        if self.tendance:
            terms = terms + l(6)
        X = self._X(d, self.daily)
        self.m = LinearGAM(terms).gridsearch(X, d["Load"].values / 1000, lam=np.logspace(-1, 3, 5), progress=False)
        dm = d["Load"].resample("MS").sum() * 24 / 1000
        common = train.index.intersection(dm.index)
        self.ratio = float((train.loc[common, "conso"] / dm.loc[common]).median())
        last = d.iloc[-30:]
        self.biais = float(last["Load"].sum() / (self.m.predict(X[-30:]) * 1000).sum() - 1)
        return self

    def predict_daily(self, days, src=None):
        src = self.daily if src is None else src
        return pd.Series(self.m.predict(self._X(days, src)) * 1000, index=days.index)

    def predict(self, target, daily_override=None):
        src = self.daily if daily_override is None else daily_override
        out = []
        for d in target.index:
            days = src.loc[d: d + pd.offsets.MonthEnd(0)]
            out.append(self.predict_daily(days, src).sum() * 24 / 1000 * self.ratio)
        return np.array(out) * (1 + self.recalage * self.biais)


def gam_variants(daily):
    """Panel d'experts « GAM déclinés selon leurs paramètres » (cf. Devaine §1)."""
    return [GAMJournalier(daily, name="GAM-J base (α=0,6)"),
            GAMJournalier(daily, alpha=0.0, name="GAM-J sans inertie (α=0)"),
            GAMJournalier(daily, alpha=0.85, name="GAM-J forte inertie (α=0,85)"),
            GAMJournalier(daily, fenetre=3, name="GAM-J fenêtre 3 ans"),
            GAMJournalier(daily, tendance=False, name="GAM-J sans tendance"),
            GAMJournalier(daily, recalage=0.7, name="GAM-J recalé")]


# ----------------------------------------------------------------- experts spécialisés (« sleeping experts »)
class Specialiste(RegDJU):
    """Régression DJU apprise uniquement sur une saison et **active** seulement sur cette saison.

    C'est le cadre des experts intermittents (Devaine, Goude & Stoltz) : l'expert « dort » hors saison.
    """
    def __init__(self, mois_actifs, name, cols=("hdd_j", "cdd_j", "part_ouvres", "t")):
        super().__init__(list(cols)); self.mois, self.name = set(mois_actifs), name
    def active(self, m):
        return m in self.mois
    def fit(self, train):
        return super().fit(train[train["mois"].isin(self.mois)])


HIVER = (11, 12, 1, 2, 3)
ETE = (5, 6, 7, 8, 9)


def all_experts(daily):
    return [SeasonalNaive(), ETS(), SARIMA(), RegDJU(), RegDJU_ARMA(), GAMMensuel(), GBM(), RandomForest(), Hybride(),
            *gam_variants(daily),
            Specialiste(HIVER, "Spécialiste hiver"),
            Specialiste(ETE, "Spécialiste été", cols=("cdd_j", "part_ouvres", "t", "aout"))]
