"""Tests used after dynamic panel models: structural break at a known or unknown date, neglected nonlinearity, dependence.

Developed by Dr Merwan Roudane.
"""
import numpy as np
from scipy import stats
from .base import ModelError
from .dyn import Panel, lagc, ginv


def breaktest(df, y, p=1, x=(), kind="both", tau=None, trim=.15, reps=499, seed=1, maxlag=None):
    """De Wachter and Tzavalis (2012): loss of fit of the Arellano-Bond moments against a break in slopes and unit effects, or unit effects only."""
    P = Panel(df, [y] + list(x))
    Y = P[y]
    D = lambda a: a - lagc(a)
    W = [D(lagc(Y, l)) for l in range(1, p + 1)] + [D(P[v]) for v in x]
    ok = np.isfinite(D(Y))
    for a in W:
        ok &= np.isfinite(a)
    A, G, g, per = [], [], [], []
    for t in range(P.T):
        if ok[:, t].sum() < 5:
            continue
        o = ok[:, t]
        dy = np.where(o, D(Y)[:, t], 0)
        w = np.where(o[:, None], np.column_stack([a[:, t] for a in W]), 0)
        for z in [Y[:, s] for s in range(max(0, t - 1 - (maxlag or P.T)), t - 1)] + [D(P[v])[:, t] for v in x]:
            z = np.where(o & np.isfinite(z), z, 0)
            if np.abs(z).sum() == 0:
                continue
            g.append(z * dy), G.append(z[:, None] * w), per.append(t), A.append(z)
    if not g:
        raise ModelError("The panel is too short for this test.")
    g, G, per = np.array(g).T, np.stack(G, 1), np.array(per)
    u = np.abs(g).sum(1) > 0
    g, G, A = g[u], G[u], np.array(A).T[u]
    N, m = g.shape
    k = G.shape[2]
    if m >= N:
        raise ModelError(f"There are {m} moments and {N} units. Limit the instrument lags.")
    H = (A.T @ A) * np.where(per[:, None] == per, 2., np.where(np.abs(per[:, None] - per) == 1, -1., 0.))     # weights for uncorrelated errors in levels
    gb, Gb = g.sum(0), G.sum(0)

    def fit(Wt, G1, g1):
        M = np.linalg.pinv(G1.T @ Wt @ G1, hermitian=True)
        return M @ G1.T @ Wt @ g1
    b1 = fit(ginv(H)[0], Gb, gb)
    e = g - G @ b1
    S = e.T @ e
    Wt, rk = ginv(S)
    b = fit(Wt, Gb, gb)
    r = gb - Gb @ b
    Q2 = float(r @ Wt @ r)
    ts = np.unique(per)
    C = np.linalg.cholesky(S + 1e-12 * np.trace(S) / m * np.eye(m))

    def proj(Wt, G1, z):
        M = np.linalg.pinv(G1.T @ Wt @ G1, hermitian=True)
        q = z - G1 @ (M @ (G1.T @ (Wt @ z)))
        return np.einsum("i...,i...->...", q, Wt @ q)
    R = np.random.default_rng(seed)
    Z = C @ R.normal(size=(m, reps))
    Q0 = proj(Wt, Gb, Z)
    out = []
    a, c = ts.min() + max(1, int(np.ceil(trim * len(ts)))), ts.max() - max(0 if kind == "effect" else 1, int(np.ceil(trim * len(ts))) - 1)
    cand = [t for t in ts if a <= t <= c] if tau is None else [int(tau - P.t0)]
    for t in cand:
        o = per != t                               # the change at the break date contains the jump in the unit effect
        G1 = Gb[o]
        if kind == "both":
            G1 = np.column_stack([G1, Gb[o][:, :k] * (per[o] > t)[:, None]])
        q = np.linalg.matrix_rank(G1)
        if o.sum() <= q or t not in ts:
            continue
        W1, r1 = ginv(S[np.ix_(o, o)])
        b2 = fit(W1, G1, gb[o])
        v = gb[o] - G1 @ b2
        d = Q2 - float(v @ W1 @ v)
        f = int((~o).sum()) + q - k
        out.append((int(P.ts[t]), d, f, float(stats.chi2.sf(max(d, 0), f)), stats.chi2.cdf(np.maximum(Q0 - proj(W1, G1, Z[o]), 0), f)))
    if not out:
        raise ModelError("No date is admissible. Reduce the trimming or choose another date.")
    j = int(np.argmin([v[3] for v in out]))
    sup = np.max([v[4] for v in out], 0)
    return dict(rows=[v[:4] for v in out], J=(Q2, rk - k, float(stats.chi2.sf(Q2, rk - k))), date=out[j][0], stat=out[j][1], df=out[j][2], p=out[j][3] if tau is not None else float((1 + (sup >= 1 - out[j][3]).sum()) / (reps + 1)), b=b, moments=m, units=N)


def spectral(E, effects="two", lags=0, pbar=4, grid=31):
    """Generalised spectral test of the conditional mean of the errors (Lee 2014). E: N x T residuals with NaN."""
    U = np.where(np.isfinite(E), E, np.nan)
    U = U[:, np.isfinite(U).any(0)]
    U = U[np.isfinite(U).sum(1) >= 3]
    if len(U) < 2:
        raise ModelError("There are too few residuals.")
    r, c, m = np.nanmean(U, 1)[:, None], np.nanmean(U, 0)[None], np.nanmean(U)
    U = U - {"two": r + c - m, "id": r, "time": c, "none": 0.}[effects]
    N, T = U.shape
    v = np.linspace(-3, 3, grid)
    w = stats.norm.pdf(v) * (v[1] - v[0])
    w[0] /= 2
    w[-1] /= 2
    bart = lambda x: max(0., 1 - abs(x))
    pre = []
    nu = de = 0.
    Tm = 0
    for u in U:
        g = np.isfinite(u)
        a = u[g]
        Tm = max(Tm, len(a))
        ph = np.exp(1j * np.outer(a, v)).mean(0)
        s2 = (a ** 2).mean()
        Gi = (w * (1 - np.abs(ph) ** 2)).sum()
        L = {}
        for j in range(1, T):
            o = np.where(g[j:] & g[:-j])[0]
            if len(o) < 2:
                continue
            x, y = u[o], u[o + j]                  # earlier and later
            X = np.exp(1j * np.outer(x, v))
            q = (y @ X - y.sum() * ph) / len(o)
            I = (w * np.abs(q) ** 2).sum()
            k2 = bart(j / pbar) ** 2
            nu += len(o) * k2 * j * j * I
            de += len(o) * k2 * (y @ x / len(o)) * Gi
            L[j] = (x, y, X, I)
        pre.append((a, ph, s2, Gi, L))
    p0 = lags or ((3 * nu / de) ** (1 / 3) * Tm ** (1 / 3) if nu > 0 and de > 0 else pbar)
    p0 = float(np.clip(p0, 1, Tm - 1))
    J = min(int(np.floor(p0 - 1e-9)), T - 1)
    num = C0 = D0 = Cr = Dr = 0.
    for a, ph, s2, Gi, L in pre:
        k2 = np.array([bart(j / p0) ** 2 for j in range(1, J + 1)])
        C0 += s2 * Gi * k2.sum()
        S0 = np.exp(1j * (v[:, None] + v)[None] * a[:, None, None]).mean(0) - np.outer(ph, ph)
        D0 += 2 * s2 ** 2 * (w @ np.abs(S0) ** 2 @ w) * (k2 ** 2).sum()
        for j in range(1, J + 1):
            if j not in L:
                continue
            x, y, X, I = L[j]
            k = bart(j / p0) ** 2
            num += k * len(x) * I
            q = X - ph
            Cr += k * (y ** 2 @ (np.abs(q) ** 2 @ w)) / len(x)
            Dr += 2 * k ** 2 * (w @ np.abs((q * (y ** 2)[:, None]).T @ q / len(x)) ** 2 @ w)
    z = lambda n, d: float(n / np.sqrt(d)) if d > 0 else np.nan
    a, b = z(num - Cr, Dr), z(num - C0, D0)
    return dict(robust=(a, float(stats.norm.sf(a))), iid=(b, float(stats.norm.sf(b))), lag=p0, N=N, T=T)


def ranks(E):
    """Friedman and Frees statistics on residual ranks, balanced block of periods."""
    U = E[:, np.isfinite(E).mean(0) > .5]
    U = U[np.isfinite(U).all(1)]
    N, T = U.shape
    if N < 3 or T < 4:
        return None
    R = np.corrcoef(np.apply_along_axis(stats.rankdata, 1, U))
    r = R[np.triu_indices(N, 1)]
    F = (T - 1) * ((N - 1) * r.mean() + 1)
    q = N * ((r ** 2).mean() - 1 / (T - 1))
    v = 32 / 25 * (T + 2) ** 2 / ((T - 1) ** 3 * (T + 1) ** 2) + 4 / 5 * (5 * T + 6) ** 2 * (T - 3) / (T * (T - 1) ** 2 * (T + 1) ** 2)
    return [("Friedman", F, f"χ²({T - 1})", float(stats.chi2.sf(F, T - 1))), ("Frees", q / np.sqrt(v), "N(0,1), one-sided", float(stats.norm.sf(q / np.sqrt(v))))]
