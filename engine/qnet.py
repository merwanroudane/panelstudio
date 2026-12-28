"""Networks and conditional volatility in panel quantile models.

Developed by Dr Merwan Roudane. Formulas follow the papers named in each function.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from .base import CHI2, ModelError, syminv
from .feqr import QFit, dband, kernel, meat, qdiag
from .ipm import plain, rho
from .lin import absorb, gmean
from .nbx import jit


# -------------------------------------------------------------------- networks
def rowstd(W):
    W = np.array(W, float)
    np.fill_diagonal(W, 0)
    if (W < 0).any() or not np.isfinite(W).all():
        raise ModelError("The weights must be zero or positive.")
    s = W.sum(1, keepdims=True)
    return np.divide(W, s, where=s > 0, out=np.zeros_like(W))


def weights(Y, how="knn", k=4, group=None, coord=None):
    """Networks built from the panel (T x N): equal weights, same group, nearest neighbours by the correlation of the outcome or by unit characteristics."""
    N = Y.shape[1]
    if how == "equal":
        W = np.ones((N, N))
    elif how == "group":
        W = (np.asarray(group)[:, None] == np.asarray(group)[None]) * 1.
    else:
        if how == "knn":
            D = -np.nan_to_num(np.ma.corrcoef(np.ma.masked_invalid(Y), rowvar=False).filled(-1), nan=-1)
        else:
            c = (coord - coord.mean(0)) / np.maximum(coord.std(0), 1e-12)
            D = np.sqrt(((c[:, None] - c[None]) ** 2).sum(2))
        np.fill_diagonal(D, np.inf)
        W = np.zeros((N, N))
        o = np.argsort(D, 1)[:, :max(1, min(k, N - 1))]
        W[np.arange(N)[:, None], o] = 1
    return rowstd(W)


def netqr(S, y, X, xn, W, taus, dyn=True, fe=False, iv="wy23", vce="iid", npt=41, width=4., cb=None):
    """Network quantile autoregression (Zhu, Wang, Wang and Haerdle 2019; nqar) and, with dyn, its version with a spillover inside the period (Xu, Wang, Shin and Zheng 2024; dnqr):
    y on W y(t), W y(t-1), y(t-1) and X. The current spillover is estimated by inverse quantile regression with W^2 y(t-1), W^3 y(t-1) as instruments."""
    if not S.balanced:
        raise ModelError("Network models need a balanced panel without missing values.")
    N, T, k = S.N, S.T, X.shape[1]
    if len(W) != N:
        raise ModelError(f"The network has {len(W)} units and the sample {N}.")
    if not (W > 0).any():
        raise ModelError("The network is empty.")
    Y = y.reshape(N, T)
    g = np.flatnonzero(S.t > 0)
    f = lambda A: A[:, :-1].ravel()
    c = lambda A: A[:, 1:].ravel()
    v, id_, tt = c(Y), S.id[g], S.t[g]
    E = np.column_stack([f(W @ Y), f(Y), X[g]])
    nm = ["Network, lagged", "Own lag"] + list(xn)
    d = c(W @ Y)
    I = {"wy2": [f(W @ W @ Y)], "wy3": [f(W @ W @ W @ Y)]}
    I = np.column_stack(I["wy2"] + I["wy3"] if iv == "wy23" else I[iv])
    if dyn:
        M = absorb(np.column_stack([E, I]), [id_]) if fe else np.column_stack([E, I])
        M = M / np.maximum(np.linalg.norm(M, axis=0), 1e-300)
        if np.linalg.matrix_rank(M, 1e-8) <= E.shape[1]:
            raise ModelError("When all units of a group have equal weights, the neighbours of the neighbours are the same units, and nothing can identify the spillover inside the period. Choose the lagged spillover only, or a network with unequal links.")
    if fe:
        D = absorb(np.column_stack([v, d, E, I]), [id_])
        al = lambda b, G: None
    from .feqr import Draw, _fe
    s = Draw(id_, tt)

    def fit(z, G, q):
        if fe:
            a, b, _, _ = _fe(s, z, G, q)
            return b, z - a[id_] - G @ b, a
        Z = np.column_stack([G, np.ones(len(z))])
        b = plain(z, Z, q)
        return b, z - Z @ b, None
    out, B, Vs = [], [], []
    m = E.shape[1]
    if dyn:
        R = np.column_stack([E, np.ones(len(E))]) if not fe else absorb(E, [id_])
        P = lambda A: A - R @ np.linalg.lstsq(R, A, rcond=None)[0]
        Iw, dw = P(absorb(I, [id_]) if fe else I), P(absorb(d, [id_]) if fe else d)
        J = Iw.T @ Iw
        F1 = (lambda h: (h @ h / I.shape[1]) / (((dw - h) @ (dw - h)) / (len(d) - m - 1 - I.shape[1])))(Iw @ np.linalg.lstsq(Iw, dw, rcond=None)[0])
    for iq, q in enumerate(taus):
        o = dict(tau=q)
        if dyn:
            G = np.column_stack([E, I])
            crit = lambda a: (lambda c: float(c @ J @ c))(fit(v - a * d, G, q)[0][m:m + I.shape[1]])
            b0, e0, _ = fit(v, np.column_stack([d, E]), q)
            sd = max(e0.std() / (np.sqrt(len(d)) * dw.std()), 1e-6)
            grid = np.clip(b0[0] + np.linspace(-width, width, npt) * sd * 3, -.995, .995)
            grid = np.unique(np.r_[grid, np.linspace(-.9, .95, 20)])
            L = np.array([crit(a) for a in grid])
            i = int(L.argmin())
            a = minimize_scalar(crit, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]), method="bounded", options=dict(xatol=1e-5)).x
            a = a if crit(a) < L[i] else grid[i]
            b, e, al = fit(v - a * d, E, q)
            be = np.r_[a, b]
            X1 = np.column_stack([d, E] + ([] if fe else [np.ones(len(v))]))
            Phi = Iw @ np.linalg.lstsq(Iw, dw, rcond=None)[0]                     # first stage fit as the single instrument
            Z1 = np.column_stack([Phi, E] + ([] if fe else [np.ones(len(v))]))
            o.update(grid=grid, crit=L, F=F1)
        else:
            be, e, al = fit(v, E, q)
            X1 = Z1 = np.column_stack([E] + ([] if fe else [np.ones(len(v))]))
        h = dband(e, q)
        w = kernel(e / h) / h
        if fe:
            sw = np.maximum(np.bincount(id_, w, N), 1e-12)
            cen = lambda A: A - (np.array([np.bincount(id_, A[:, j] * w, N) for j in range(A.shape[1])]).T / sw[:, None])[id_]
            X1, Z1 = cen(X1), cen(Z1)
        H = np.linalg.pinv((Z1 * w[:, None]).T @ X1)
        if vce == "iid":
            V = q * (1 - q) * H @ Z1.T @ Z1 @ H.T
        else:
            U = Z1 * (q - (e < 0))[:, None] @ H.T
            V = meat(U, U, id_, tt, vce)
        B.append(be), Vs.append(V)
        g1, g2, g3 = (be[0], be[1], be[2]) if dyn else (0., be[0], be[1])
        A = np.linalg.solve(np.eye(N) - g1 * W, g2 * W + g3 * np.eye(N))
        o.update(e=e, alpha=al, A=A, G0=np.linalg.inv(np.eye(N) - g1 * W), radius=float(np.abs(np.linalg.eigvals(A)).max()), R1=1 - rho(e, q).sum() / rho(v - np.quantile(v, q), q).sum())
        out.append(o)
        if cb:
            cb((iq + 1) / len(taus))
    nm = (["Network, current"] if dyn else []) + nm + ([] if fe else ["Constant"])
    F = qdiag(nm, taus, np.array(B), Vs, S, "Dynamic network quantile regression" if dyn else "Network quantile autoregression")
    F.n, F.R1 = len(v), np.array([o["R1"] for o in out])
    return F, out


def netirf(o, j, H, size=1.):
    """Response of every unit to a shock to unit j: the shock spreads inside the period, then with the lags."""
    v = o["G0"][:, j] * size
    P = [v]
    for _ in range(H):
        v = o["A"] @ v
        P.append(v)
    return np.array(P)


# ------------------------------------------------------------- quantile GARCH
@jit
def _state(a, b):
    """h_t = |y_{t-1}| + b h_{t-1} and its derivative in b."""
    T = len(a)
    h, g = np.zeros(T), np.zeros(T)
    for t in range(1, T):
        h[t] = a[t - 1] + b * h[t - 1]
        g[t] = h[t - 1] + b * g[t - 1]
    return h, g


def selfweights(Y):
    """Weights that bound the influence of large past returns (He and Yi 2021)."""
    T, N = Y.shape
    c = np.quantile(Y, .95, axis=0)
    c = np.where(c > 0, c, np.quantile(np.abs(Y), .95, axis=0))
    A = np.where(np.abs(Y) < c, 1., np.abs(Y) / c)
    M = min(T - 1, 450)
    k = np.exp(-np.log(np.arange(1, M + 1)) ** 2)
    tail = np.r_[np.cumsum(k[::-1])[::-1], 0]
    W = np.empty((T, N))
    for s in range(T):
        m = min(s, M)
        W[s] = (k[:m] @ A[s - m:s][::-1] if m else 0) + (tail[s] if s <= M else 0)
    return W ** -3


def _segment(v, delta):
    """Binary segmentation of sorted values with the CUSUM statistic: last positions of the segments."""
    def f(i, j):
        n = j - i
        if n < 2:
            return [j]
        x = v[i:j]
        c = np.cumsum(x)[:-1]
        m = np.arange(1, n)
        D = np.sqrt(m * (n - m) / n) * np.abs(c / m - (x.sum() - c) / (n - m))
        h = int(D.argmax())
        return [j] if D[h] <= delta else f(i, i + h + 1) + f(i + h + 1, j)
    return f(0, len(v))


def _labels(v, delta):
    o = np.argsort(v, kind="stable")
    c = _segment(v[o], delta)
    g, a = np.empty(len(v), int), 0
    for k, e in enumerate(c):
        g[o[a:e]] = k
        a = e
    return g


def qgarch(Y, tau, group=(True, True, True), dmax=2., ncand=8, cb=None):
    """Panel quantile GARCH with unknown groups of units for each coefficient (Zhu, Li, Zhang and Li 2026; xtpanelgarch qgarch): Q = w + a sum b^(j-1) |y(t-j)|.
    Self-weighted quantile regression unit by unit, segmentation of the sorted estimates with a threshold chosen by the criterion of the paper, pooled estimation under the groups."""
    if not np.isfinite(Y).all():
        raise ModelError("This model needs a balanced panel without missing values.")
    T, N = Y.shape
    if T < 100:
        raise ModelError("Quantile GARCH needs at least 100 periods.")
    if abs(tau - .5) < .05:
        raise ModelError("Use a quantile in the tails: around the median the scale is not identified.")
    W, A = selfweights(Y), np.abs(Y)
    sc = A.mean()
    grid = np.r_[.02, np.linspace(.1, .9, 9), .95, .98]
    P = np.empty((N, 3))

    def lin(b, i, q):
        h, _ = _state(A[:, i], b)
        Z = np.column_stack([np.full(T, sc), h])
        c = plain(Y[:, i] * W[:, i], Z * W[:, i][:, None], q)
        return (W[:, i] * (lambda e: e * (q - (e <= 0)))(Y[:, i] - Z @ c)).sum(), c
    for i in range(N):
        L = [lin(b, i, tau)[0] for b in grid]
        j = int(np.argmin(L))
        r = minimize_scalar(lambda b: lin(b, i, tau)[0], bounds=(grid[max(j - 1, 0)] if j else .001, grid[min(j + 1, len(grid) - 1)] if j < len(grid) - 1 else .999), method="bounded", options=dict(xatol=1e-4))
        b = r.x if r.fun < L[j] else grid[j]
        c = lin(b, i, tau)[1]
        P[i] = c[0] * sc, c[1], b
        if cb:
            cb(.4 * (i + 1) / N)

    def loss(P, q=tau):
        return sum((W[:, i] * (lambda e: e * (q - (e <= 0)))(Y[:, i] - P[i, 0] - P[i, 1] * _state(A[:, i], P[i, 2])[0])).sum() for i in range(N))
    yv, wv, ii = Y.T.ravel(), W.T.ravel(), np.repeat(np.arange(N), T)

    def linear(LAB, b, q, fix=None):
        """Best intercepts and slopes under the groups, for given persistence. fix: (0 or 1, values) keeps one of them at the unit values."""
        h = np.concatenate([_state(A[:, i], b[i])[0] for i in range(N)])
        G0, G1 = LAB[:, 0].max() + 1, LAB[:, 1].max() + 1
        D0, D1 = np.eye(G0)[LAB[ii, 0]] * sc, np.eye(G1)[LAB[ii, 1]] * h[:, None]
        z = yv.copy()
        D = []
        if fix and fix[0] == 0:
            z = z - fix[1][ii]
        else:
            D.append(D0)
        if fix and fix[0] == 1:
            z = z - fix[1][ii] * h
        else:
            D.append(D1)
        D = np.hstack(D)
        c = plain(z * wv, D * wv[:, None], q)
        e = z - D @ c
        return (wv * e * (q - (e <= 0))).sum(), c

    def bgroup(LAB, a0, q, b0, joint, sweeps=3):
        """Persistence of the groups by coordinate search; joint: intercepts and slopes are estimated again at each point."""
        G = LAB[:, 2].max() + 1
        th = np.array([b0[LAB[:, 2] == g].mean() for g in range(G)])

        def f(th):
            b = th[LAB[:, 2]]
            return linear(LAB, b, q)[0] if joint else loss(np.column_stack([a0, b]), q)
        v = f(th)
        for s in range(sweeps if G > 1 else 1):
            v0 = v
            for g in range(G):
                def h(x):
                    t = th.copy()
                    t[g] = x
                    return f(t)
                lo, hi = (.001, .999) if s == 0 and joint else (max(th[g] - .1, .001), min(th[g] + .1, .999))
                r = minimize_scalar(h, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-3 if s == 0 else 1e-5))
                if r.fun < v:
                    th[g], v = r.x, r.fun
            if v0 - v < 1e-7 * v0:
                break
        return th, v
    LAB = np.tile(np.arange(N)[:, None], (1, 3))
    dl, tabs = [np.nan] * 3, []
    for l in range(3):
        o = np.argsort(np.argsort(P[:, l], kind="stable"))
        LAB[:, l] = o
        if not group[l]:
            continue
        seen, best = {}, None
        for d in np.r_[np.linspace(0, dmax, ncand * 4)[1:], np.quantile(np.diff(np.sort(P[:, l])), [.5, .8, .95]) * 2]:
            g = _labels(P[:, l], d)
            key = tuple(g)
            if key in seen:
                continue
            Lb = np.tile(np.arange(N)[:, None], (1, 3))
            Lb[:, l] = g
            if l < 2:
                Lb[:, 1 - l] = 0
                v = linear(Lb, P[:, 2], tau, (1 - l, P[:, 1 - l]))[0]
            else:
                v = bgroup(Lb, P[:, :2], tau, P[:, 2], False, 1)[1]
            seen[key] = v + (g.max() + 1) * np.log(N)
            tabs.append([l, d, g.max() + 1, seen[key]])
            if best is None or seen[key] < best[0]:
                best = (seen[key], g, d)
        LAB[:, l], dl[l] = best[1], best[2]
        if cb:
            cb(.4 + .15 * (l + 1))
    g = LAB.max(0) + 1
    if g.sum() > 150:
        raise ModelError("Too many separate coefficients for the pooled step. Group more of them, or use fewer units.")

    def pooled(q, b0):
        th, v = bgroup(LAB, None, q, b0, True)
        c = linear(LAB, th[LAB[:, 2]], q)[1]
        return np.r_[c[:g[0]] * sc, c[g[0]:], th], v
    th, v = pooled(tau, P[:, 2])
    ex = lambda th: np.column_stack([th[:g[0]][LAB[:, 0]], th[g[0]:g[0] + g[1]][LAB[:, 1]], th[g[0] + g[1]:][LAB[:, 2]]])
    PH = ex(th)
    Q = lambda PH: np.column_stack([PH[i, 0] + PH[i, 1] * _state(A[:, i], PH[i, 2])[0] for i in range(N)])
    from .feqr import bwh
    n = N * T
    l = bwh(n, tau)
    l = tau / 2 if tau - l <= 0 else (1 - tau) / 2 if tau + l >= 1 else l
    F = 2 * l / np.maximum(np.abs(Q(ex(pooled(tau + l, PH[:, 2])[0])) - Q(ex(pooled(tau - l, PH[:, 2])[0]))), 1e-10)
    if cb:
        cb(.97)
    O0, O1 = np.zeros((g.sum(),) * 2), np.zeros((g.sum(),) * 2)
    for i in range(N):
        h, dh = _state(A[:, i], PH[i, 2])
        D = np.zeros((T, g.sum()))
        D[:, LAB[i, 0]], D[:, g[0] + LAB[i, 1]], D[:, g[0] + g[1] + LAB[i, 2]] = 1, h, PH[i, 1] * dh
        O0 += (D * (W[:, i] ** 2)[:, None]).T @ D
        O1 += (D * (F[:, i] * W[:, i])[:, None]).T @ D
    H = np.linalg.pinv(O1)
    V = tau * (1 - tau) * H @ O0 @ H
    q = Q(PH)
    return dict(th=th, V=V, g=g, lab=LAB, delta=dl, P0=P, P=PH, Q=q, W=W, loss=v, hit=(Y < q), tau=tau, bic=tabs, names=[f"{n}, group {j + 1}" for n, m in zip(("ω", "α", "β"), g) for j in range(m)])


def backtest(hit, tau, Q, Y):
    """Coverage and independence of the violations, unit by unit and for the panel (Kupiec 1995; Christoffersen 1998; Engle and Manganelli 2004)."""
    T, N = hit.shape
    p = tau if tau < .5 else 1 - tau
    H = hit if tau < .5 else ~hit
    H = H[1:]
    n = len(H)
    lg = lambda a, b: a * np.log(b) if a > 0 else 0.
    R = []
    for i in range(N):
        h = H[:, i].astype(float)
        x = h.sum()
        r = x / n
        uc = -2 * (lg(x, p) + lg(n - x, 1 - p) - lg(x, r) - lg(n - x, 1 - r))
        a, b = h[:-1], h[1:]
        n11, n10, n01, n00 = (a * b).sum(), (a * (1 - b)).sum(), ((1 - a) * b).sum(), ((1 - a) * (1 - b)).sum()
        p1, p0, pp = n11 / max(n11 + n10, 1), n01 / max(n01 + n00, 1), (n11 + n01) / len(b)
        ind = -2 * (lg(n11 + n01, pp) + lg(n10 + n00, 1 - pp) - lg(n11, p1) - lg(n10, 1 - p1) - lg(n01, p0) - lg(n00, 1 - p0))
        L = 4
        z = h - p
        D = np.column_stack([np.ones(n - L)] + [z[L - j:n - j] for j in range(1, L + 1)] + [Q[1 + L:, i]])
        s = np.maximum(np.abs(D).max(0), 1e-300)
        D = D / s
        c = np.linalg.lstsq(D, z[L:], rcond=None)[0]
        dq = c @ (D.T @ D) @ c / (p * (1 - p))
        k = np.linalg.matrix_rank(D)
        R.append([r, uc, CHI2.sf(uc, 1), max(ind, 0), CHI2.sf(max(ind, 0), 1), uc + max(ind, 0), CHI2.sf(uc + max(ind, 0), 2), dq, CHI2.sf(dq, k)])
    x, m = H.sum(), H.size
    r = x / m
    uc = -2 * (lg(x, p) + lg(m - x, 1 - p) - lg(x, r) - lg(m - x, 1 - r))
    return np.array(R), dict(rate=r, uc=uc, p=CHI2.sf(uc, 1), nominal=p)
