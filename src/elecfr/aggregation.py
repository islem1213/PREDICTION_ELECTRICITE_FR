"""Sequential aggregation of experts (prediction of individual sequences), sleeping-experts setting.

Ported from v0.1 (legacy/src/aggregation.py), algorithms of M. Devaine's thesis work supervised by
Y. Goude and G. Stoltz: EWA, exponentiated gradient (EG), Fixed-Share (FS-EWA / FS-EG), sequential
ridge, and ML-Poly (Gaillard, Stoltz and van Erven, 2014). Square loss. Inactive experts: NaN.

At each round t the experts' forecasts f_t are received, the aggregate y_hat = p_t . f_t is issued,
then y_t is observed and the weights are updated. No future information is used. Tuning parameters
are chosen online (``online_calibration``): at each round, the parameter with the smallest past
cumulative loss is used.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


# ----------------------------------------------------------------- base algorithms
def _norm(w, active):
    w = np.where(active, w, 0.0)
    return w / w.sum() if w.sum() > 0 else active / active.sum()


def _new_block(blocks, t):
    return blocks is None or t == 0 or blocks[t] != blocks[t - 1]


def ewa(F, y, eta, blocks=None):
    """Sleeping-experts EWA: p_{i,t} ∝ 1{i in E_t} exp(eta R'_{i,t-1}), R' = renormalised regret.
    ``blocks``: block id per round; weights are only updated at the start of a block (e.g. weights
    frozen over a forecast month, as weights frozen at noon for the next day in Devaine's work)."""
    n, N = F.shape
    R = np.zeros(N)
    P = np.zeros((n, N))
    yhat = np.zeros(n)
    for t in range(n):
        a = ~np.isnan(F[t])
        f = np.nan_to_num(F[t])
        if _new_block(blocks, t):
            w = np.exp(eta * (R - R[a].max()))
        p = _norm(w, a)
        P[t], yhat[t] = p, p @ f
        R += a * ((yhat[t] - y[t]) ** 2 - (f - y[t]) ** 2)
    return yhat, P


def eg(F, y, eta, blocks=None):
    """Exponentiated gradient: losses replaced by linearised losses grad l_t . (p_t - delta_i)."""
    n, N = F.shape
    R = np.zeros(N)
    P = np.zeros((n, N))
    yhat = np.zeros(n)
    for t in range(n):
        a = ~np.isnan(F[t])
        f = np.nan_to_num(F[t])
        if _new_block(blocks, t):
            w = np.exp(eta * (R - R[a].max()))
        p = _norm(w, a)
        P[t], yhat[t] = p, p @ f
        g = 2 * (yhat[t] - y[t]) * f  # gradient of v -> (v.f - y)^2 at p_t
        R += a * (g @ p - g)
    return yhat, P


def fixed_share(F, y, eta, alpha, gradient=False, blocks=None):
    """Fixed-Share (Herbster and Warmuth), sleeping version (FS-EWA; FS-EG if gradient=True).
    alpha = sharing rate: lets the aggregate track a best expert that changes over time."""
    n, N = F.shape
    w = np.ones(N) / N
    P = np.zeros((n, N))
    yhat = np.zeros(n)
    for t in range(n):
        a = ~np.isnan(F[t])
        f = np.nan_to_num(F[t])
        if _new_block(blocks, t):
            wb = w.copy()
        p = _norm(wb, a)
        P[t], yhat[t] = p, p @ f
        if gradient:
            g = 2 * (yhat[t] - y[t]) * f
            loss_diff = g @ p - g
        else:
            loss_diff = (yhat[t] - y[t]) ** 2 - (f - y[t]) ** 2
        v = np.where(a, w * np.exp(eta * np.clip(loss_diff, -50 / max(eta, 1e-12), 50 / max(eta, 1e-12))), w)
        v = np.where(a, v / v[a].sum() * w[a].sum(), v)  # inactive experts keep their mass
        v = v / v.sum()
        w = alpha / N + (1 - alpha) * v
    return yhat, P


def ridge(F, y, lam, blocks=None):
    """Sequential ridge: u_t = argmin lam ||u||^2 + sum_{s<t} (u.f_s - y_s)^2, with f_{i,s} = 0 if inactive.
    Unconstrained weights in R^N: can beat any convex combination."""
    n, N = F.shape
    A = lam * np.eye(N)
    b = np.zeros(N)
    P = np.zeros((n, N))
    yhat = np.zeros(n)
    u = np.ones(N) / N
    for t in range(n):
        f = np.nan_to_num(F[t])
        a = ~np.isnan(F[t])
        if t == 0:
            u = _norm(np.ones(N), a)
        elif _new_block(blocks, t):
            u = np.linalg.solve(A, b + lam * np.ones(N) / N)  # shrinkage towards the uniform average
        P[t], yhat[t] = u, u @ f
        A += np.outer(f, f)
        b += y[t] * f
    return yhat, P


def ml_poly(F, y, blocks=None):
    """ML-Poly (Gaillard, Stoltz and van Erven, 2014): parameter-free, one learning rate per expert.
    p_{i,t} ∝ eta_{i,t} (R_{i,t-1})_+,  eta_{i,t} = 1 / (1 + sum_s r_{i,s}^2)."""
    n, N = F.shape
    R = np.zeros(N)
    S = np.zeros(N)
    P = np.zeros((n, N))
    yhat = np.zeros(n)
    for t in range(n):
        a = ~np.isnan(F[t])
        f = np.nan_to_num(F[t])
        if _new_block(blocks, t):
            w = (1 / (1 + S)) * np.maximum(R, 0)
        p = _norm(w, a) if (w * a).sum() > 0 else _norm(np.ones(N), a)
        P[t], yhat[t] = p, p @ f
        g = 2 * (yhat[t] - y[t]) * f
        r = a * (g @ p - g)
        R += r
        S += r**2
    return yhat, P


def uniform(F, y):
    a = ~np.isnan(F)
    P = a / a.sum(1, keepdims=True)
    return np.nansum(F * P, 1), P


# ----------------------------------------------------------------- online calibration (Devaine, section 4)
def online_calibration(algo, F, y, grid, blocks=None):
    """Runs the algorithm for every parameter of the grid in parallel and uses, at each round, the one
    with the smallest cumulative loss up to the previous round. No a posteriori tuning."""
    runs = [algo(F, y, g, blocks=blocks) for g in grid]
    preds = np.array([r[0] for r in runs])  # (G, n)
    cum = np.cumsum((preds - y) ** 2, axis=1)
    choice = np.r_[0, np.argmin(cum[:, :-1], axis=0)]
    if blocks is not None:  # the parameter choice is also frozen within a block
        for t in range(1, len(y)):
            if blocks[t] == blocks[t - 1]:
                choice[t] = choice[t - 1]
    yhat = preds[choice, np.arange(len(y))]
    P = np.array([runs[c][1][t] for t, c in enumerate(choice)])
    best_offline = int(np.argmin(cum[:, -1]))
    return yhat, P, np.array(grid, dtype=object)[choice], runs[best_offline], grid[best_offline]


# ----------------------------------------------------------------- oracles (a posteriori references)
def oracle_best_expert(F, y):
    """Best always-active expert (chosen a posteriori)."""
    full = ~np.isnan(F).any(0)
    rmse = np.sqrt(np.nanmean((F - y[:, None]) ** 2, 0))
    rmse[~full] = np.inf
    i = int(np.argmin(rmse))
    return F[:, i], i


def oracle_convex(F, y):
    """Best fixed convex combination (renormalised over the active experts at each round)."""
    N = F.shape[1]
    a = ~np.isnan(F)
    f = np.nan_to_num(F)

    def pred(q):
        w = a * q
        return (w * f).sum(1) / w.sum(1)

    obj = lambda q: np.mean((pred(np.abs(q) / np.abs(q).sum()) - y) ** 2)
    best = minimize(
        obj, np.ones(N) / N, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-6, "fatol": 1e-3}
    )
    q = np.abs(best.x) / np.abs(best.x).sum()
    return pred(q), q


def oracle_linear(F, y):
    """Best fixed linear combination (least squares, f = 0 if inactive)."""
    f = np.nan_to_num(F)
    u, *_ = np.linalg.lstsq(f, y, rcond=None)
    return f @ u, u
