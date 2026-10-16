"""Agrégation séquentielle d'experts (théorie des suites individuelles), cadre « sleeping experts ».

Implémente les algorithmes du mémoire de M. Devaine (dir. Y. Goude & G. Stoltz) :
EWA, EG (exponentielle des gradients), Fixed-Share (FS-EWA / FS-EG), Ridge, plus ML-Poly
(Gaillard, Stoltz & van Erven, 2014). Perte quadratique. Experts inactifs : f_{i,t} = NaN.

À chaque tour t : on reçoit les prévisions f_t des experts actifs E_t, on prédit y_hat = p_t · f_t,
puis on observe y_t et on met à jour les poids. Aucune information future n'est utilisée.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


# ----------------------------------------------------------------- algorithmes de base
def _norm(w, active):
    w = np.where(active, w, 0.0)
    return w / w.sum() if w.sum() > 0 else active / active.sum()


def _new_block(blocks, t):
    return blocks is None or t == 0 or blocks[t] != blocks[t - 1]


def ewa(F, y, eta, blocks=None):
    """EWA intermittent : p_{i,t} ∝ 1{i∈E_t} exp(η R'_{i,t-1}), R' = regret individuel renormalisé.
    `blocks` : identifiant de bloc par tour ; les poids ne sont recalculés qu'au début de chaque bloc
    (ex. poids figés pour tout le mois prévu, comme les poids figés à 12h pour la journée chez Devaine)."""
    n, N = F.shape
    R = np.zeros(N); P = np.zeros((n, N)); yhat = np.zeros(n)
    for t in range(n):
        a = ~np.isnan(F[t]); f = np.nan_to_num(F[t])
        if _new_block(blocks, t):
            w = np.exp(eta * (R - R[a].max()))
        p = _norm(w, a)
        P[t], yhat[t] = p, p @ f
        R += a * ((yhat[t] - y[t]) ** 2 - (f - y[t]) ** 2)
    return yhat, P


def eg(F, y, eta, blocks=None):
    """Exponentielle des gradients : remplace les pertes par les pertes linéarisées ∇ℓ_t · (p_t - δ_i)."""
    n, N = F.shape
    R = np.zeros(N); P = np.zeros((n, N)); yhat = np.zeros(n)
    for t in range(n):
        a = ~np.isnan(F[t]); f = np.nan_to_num(F[t])
        if _new_block(blocks, t):
            w = np.exp(eta * (R - R[a].max()))
        p = _norm(w, a)
        P[t], yhat[t] = p, p @ f
        g = 2 * (yhat[t] - y[t]) * f              # gradient de v -> (v·f - y)^2 en p_t
        R += a * (g @ p - g)
    return yhat, P


def fixed_share(F, y, eta, alpha, gradient=False, blocks=None):
    """Fixed-Share (Herbster & Warmuth) version intermittente (FS-EWA ; FS-EG si gradient=True).
    alpha = taux de « partage » : permet de suivre un meilleur expert qui change dans le temps."""
    n, N = F.shape
    w = np.ones(N) / N; P = np.zeros((n, N)); yhat = np.zeros(n)
    for t in range(n):
        a = ~np.isnan(F[t]); f = np.nan_to_num(F[t])
        if _new_block(blocks, t):
            wb = w.copy()
        p = _norm(wb, a); P[t], yhat[t] = p, p @ f
        if gradient:
            g = 2 * (yhat[t] - y[t]) * f; loss_diff = g @ p - g
        else:
            loss_diff = (yhat[t] - y[t]) ** 2 - (f - y[t]) ** 2
        v = np.where(a, w * np.exp(eta * np.clip(loss_diff, -50 / max(eta, 1e-12), 50 / max(eta, 1e-12))), w)
        v = np.where(a, v / v[a].sum() * w[a].sum(), v)     # les inactifs gardent leur masse
        v = v / v.sum()
        w = alpha / N + (1 - alpha) * v
    return yhat, P


def ridge(F, y, lam, blocks=None):
    """Ridge séquentielle : u_t = argmin λ||u||² + Σ_{s<t} (u·f_s - y_s)², convention f_{i,s}=0 si inactif.
    Poids dans R^N (non contraints) : peut faire mieux que toute combinaison convexe."""
    n, N = F.shape
    A = lam * np.eye(N); b = np.zeros(N); P = np.zeros((n, N)); yhat = np.zeros(n)
    u = np.ones(N) / N
    for t in range(n):
        f = np.nan_to_num(F[t]); a = ~np.isnan(F[t])
        if t == 0:
            u = _norm(np.ones(N), a)
        elif _new_block(blocks, t):
            u = np.linalg.solve(A, b + lam * np.ones(N) / N)    # rétrécissement vers la moyenne uniforme
        P[t], yhat[t] = u, u @ f
        A += np.outer(f, f); b += y[t] * f
    return yhat, P


def ml_poly(F, y, blocks=None):
    """ML-Poly (Gaillard, Stoltz & van Erven 2014) : sans paramètre, taux d'apprentissage par expert.
    p_{i,t} ∝ η_{i,t} (R_{i,t-1})_+ ,  η_{i,t} = 1 / (1 + Σ r_{i,s}²)."""
    n, N = F.shape
    R = np.zeros(N); S = np.zeros(N); P = np.zeros((n, N)); yhat = np.zeros(n)
    for t in range(n):
        a = ~np.isnan(F[t]); f = np.nan_to_num(F[t])
        if _new_block(blocks, t):
            w = (1 / (1 + S)) * np.maximum(R, 0)
        p = _norm(w, a) if (w * a).sum() > 0 else _norm(np.ones(N), a)
        P[t], yhat[t] = p, p @ f
        g = 2 * (yhat[t] - y[t]) * f
        r = a * (g @ p - g)
        R += r; S += r ** 2
    return yhat, P


def uniform(F, y):
    a = ~np.isnan(F)
    P = a / a.sum(1, keepdims=True)
    return np.nansum(F * P, 1), P


# ----------------------------------------------------------------- calibration en ligne (Devaine §4)
def online_calibration(algo, F, y, grid, blocks=None):
    """Fait tourner l'algorithme pour chaque paramètre de la grille en parallèle et utilise, à chaque
    tour, celui qui a la plus petite perte cumulée jusqu'au tour précédent. Aucun réglage a posteriori."""
    runs = [algo(F, y, g, blocks=blocks) for g in grid]
    preds = np.array([r[0] for r in runs])                 # (G, n)
    cum = np.cumsum((preds - y) ** 2, axis=1)
    choice = np.r_[0, np.argmin(cum[:, :-1], axis=0)]
    if blocks is not None:                                  # le choix du paramètre est aussi figé par bloc
        for t in range(1, len(y)):
            if blocks[t] == blocks[t - 1]:
                choice[t] = choice[t - 1]
    yhat = preds[choice, np.arange(len(y))]
    P = np.array([runs[c][1][t] for t, c in enumerate(choice)])
    best_offline = int(np.argmin(cum[:, -1]))
    return yhat, P, np.array(grid, dtype=object)[choice], runs[best_offline], grid[best_offline]


# ----------------------------------------------------------------- oracles (références a posteriori)
def oracle_best_expert(F, y):
    """Meilleur expert toujours actif (choisi a posteriori)."""
    full = ~np.isnan(F).any(0)
    rmse = np.sqrt(np.nanmean((F - y[:, None]) ** 2, 0))
    rmse[~full] = np.inf
    i = int(np.argmin(rmse))
    return F[:, i], i


def oracle_convex(F, y):
    """Meilleure combinaison convexe fixe (renormalisée sur les experts actifs à chaque tour)."""
    N = F.shape[1]; a = ~np.isnan(F); f = np.nan_to_num(F)
    def pred(q):
        w = a * q; return (w * f).sum(1) / w.sum(1)
    obj = lambda q: np.mean((pred(np.abs(q) / np.abs(q).sum()) - y) ** 2)
    best = minimize(obj, np.ones(N) / N, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-6, "fatol": 1e-3})
    q = np.abs(best.x) / np.abs(best.x).sum()
    return pred(q), q


def oracle_linear(F, y):
    """Meilleure combinaison linéaire fixe (moindres carrés, convention f=0 si inactif)."""
    f = np.nan_to_num(F); u, *_ = np.linalg.lstsq(f, y, rcond=None)
    return f @ u, u
