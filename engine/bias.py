"""Bias-corrected long-run estimators for heterogeneous dynamic panels.

Developed by Dr Merwan Roudane. Conventions of xtbchpanel and xtlongestim.
"""
import numpy as np
from scipy import stats
from .base import Fit, ModelError, cube, csmean, diff, lag, mg, syminv

GEN = {"mg": "Mean Group (MG)", "hpjmg": "Half-panel jackknife MG", "bc1": "MG-BC1 (analytical)", "bc2": "MG-BC2 (wild bootstrap)", "bc3": "MG-BC3 (short-run jackknife)", "tmg": "Trimmed Mean Group (TMG)", "hpjfe": "Pooled half-panel jackknife FE"}
LONG = {"mg": "Mean Group (MG)", "nbc": "Naive correction (NBC)", "dbc1": "Direct correction 1 (DBC1)", "dbc2": "Direct correction 2 (DBC2)", "bsbc": "Bootstrap of the long run (BSBC)", "bcmg": "Bias-corrected short-run MG", "ebayes": "Empirical Bayes", "hbayes": "Hierarchical Bayes", "pols": "Pooled OLS"}
SHORT = ["pols", "mg", "bcmg", "ebayes", "hbayes"]


def theta(B, p, kx, q1):
    """Long-run effects from coefficient vectors stored in the last axis."""
    d = 1 - B[..., :p].sum(-1)
    with np.errstate(all="ignore"):
        return np.stack([B[..., p + k * q1:p + (k + 1) * q1].sum(-1) / d for k in range(kx)], -1)


def deviation(a, m):
    """Annualised deviation from the average of the previous m periods."""
    return 2 / (m + 1) * np.abs(a - sum(lag(a, j) for j in range(1, m + 1)) / m)


def _ols(Z, y):
    f = Fit(y, Z)
    return f.b, f.XXi, f.s2, f.u


def _batch(Z0, Ys, Ls, p):
    """OLS for many replications at once: lagged y (R x T x p) with the common exogenous block Z0 (T x m)."""
    R, T = Ys.shape
    Z = np.concatenate([Ls, np.broadcast_to(Z0, (R,) + Z0.shape)], 2)
    s = np.sqrt((Z ** 2).sum(1))
    s = np.where(s > 0, s, 1)
    Z = Z / s[:, None]
    G, g = np.einsum("rti,rtj->rij", Z, Z), np.einsum("rti,rt->ri", Z, Ys)
    try:
        b = np.linalg.solve(G, g[..., None])[..., 0]
    except np.linalg.LinAlgError:
        b = np.einsum("rij,rj->ri", np.linalg.pinv(G), g)
    return b / s


def _simulate(b, p, Z, fixed, E):
    """Recursive samples y* (R x T) with observed initial values, and their lags."""
    R, T = E.shape
    Y = np.empty((R, T))
    L = np.empty((R, T, p))
    for t in range(T):
        for j in range(p):
            L[:, t, j] = Y[:, t - j - 1] if t - j - 1 >= 0 else Z[t, j]
        Y[:, t] = fixed[t] + E[:, t] + L[:, t] @ b[:p]
    return Y, L


def kiviet_phillips(Z, b, s2):
    """Corrected OLS of Kiviet and Phillips (1993) for one lagged dependent variable."""
    T, k = Z.shape
    lam = b[0]
    if abs(lam) >= 1:
        return b
    d = np.arange(T)[:, None] - np.arange(T)
    with np.errstate(all="ignore"):
        C = np.where(d >= 1, lam ** (np.maximum(d, 1) - 1.), 0.)
    F = lam ** np.arange(T)
    X = Z[:, 1:]
    Zb = np.column_stack([Z[0, 0] * F + C @ (X @ b[1:]), X])
    D = Zb.T @ Zb
    D[0, 0] += s2 * (C ** 2).sum()
    Di = syminv(D)
    M = Zb.T @ C @ Zb @ Di
    e = np.eye(k)[0]
    return b + s2 * Di @ (M @ e + np.trace(M) * e + 2 * s2 * Di[0, 0] * np.trace(C @ C.T @ C) * e)


def general(df, y, xs, p=1, q=1, d=False, cce=False, world=None, mavars=(), m=None, methods=tuple(GEN), reps=199, seed=12345, rho=.1, alpha=1 / 3, group=None, cb=None):
    """Bias-corrected mean group family for one window m (None = no deviation transform)."""
    A, ids, t = cube(df, [y] + list(xs) + ([world] if world else []))
    T, N = A[y].shape
    f = diff if d else (lambda a: a)
    Y = f(A[y])
    C = [lag(Y, l) for l in range(1, p + 1)]
    names = [f"L{l}.{y}" if l > 1 else f"L.{y}" for l in range(1, p + 1)]
    for v in xs:
        a = f(deviation(A[v], m) if m and v in mavars else A[v])
        C += [lag(a, l) for l in range(q + 1)]
        names += [v if l == 0 else f"L.{v}" if l == 1 else f"L{l}.{v}" for l in range(q + 1)]
    q1, kx = q + 1, len(xs)
    if cce or world:
        C.append(lag(A[world] if world else csmean(Y)))
        names.append("L." + (world or f"mean {y}"))
    C.append(np.ones((T, N)))
    X = np.stack(C, 2)
    ok = np.isfinite(Y) & np.isfinite(X).all(2)
    k = X.shape[2]
    rng = np.random.default_rng(seed)
    use = [i for i in range(N) if ok[:, i].sum() >= k + 2 and (group is None or ids[i] in group)]
    if len(use) < 2:
        raise ModelError(f"Each unit needs at least {k + 2} usable periods for these lags; the median unit has {int(np.median(ok.sum(0)))}. Use fewer lags or a shorter window.")
    B, TH, HP, B3, K1, B2, DET, SE = [], [], [], [], [], [], [], []
    nohalf = 0
    for c, i in enumerate(use):
        o = ok[:, i]
        yi, Z = Y[o, i], X[o, i]
        n = len(yi)
        b, XXi, s2, u = _ols(Z, yi)
        B.append(b)
        TH.append(theta(b, p, kx, q1))
        sg, ld = np.linalg.slogdet(Z.T @ Z)
        DET.append(ld if sg > 0 else -np.inf)
        J = _jac_theta(b, p, kx, q1)
        SE.append(np.sqrt(np.maximum(np.diag(J @ XXi @ J.T) * s2, 0)))
        h = n // 2
        if h >= k + 1 and n - h >= k + 1:
            b1, b2 = _ols(Z[:h], yi[:h])[0], _ols(Z[h:], yi[h:])[0]
            HP.append(2 * TH[-1] - .5 * (theta(b1, p, kx, q1) + theta(b2, p, kx, q1)))
            B3.append(theta(2 * b - .5 * (b1 + b2), p, kx, q1))
        else:
            nohalf += 1
            HP.append(TH[-1])
            B3.append(TH[-1])
        if "bc1" in methods:
            K1.append(theta(kiviet_phillips(Z, b, s2) if p == 1 else b, p, kx, q1))
        if "bc2" in methods:
            z = rng.normal(size=(reps, n))
            w = np.empty_like(z)
            w[:, 0] = z[:, 0]
            for s in range(1, n):
                w[:, s] = rho * w[:, s - 1] + np.sqrt(1 - rho ** 2) * z[:, s]
            Ys, L = _simulate(b, p, Z, Z[:, p:] @ b[p:], w * (u - u.mean()))
            bs = _batch(Z[:, p:], Ys, L, p)
            g = np.isfinite(bs).all(1) & (np.abs(bs[:, :p].sum(1)) < .999)
            B2.append(2 * b - bs[g].mean(0) if g.any() else b)
        if cb:
            cb((c + 1) / len(use))
    B, TH = np.array(B), np.array(TH)
    n = len(use)
    R = {}
    row = lambda M: (M.mean(0), np.sqrt(M.var(0, ddof=1) / n))
    if "mg" in methods:
        R["mg"] = row(TH)
    if "hpjmg" in methods:
        R["hpjmg"] = row(np.array(HP))
    if "bc1" in methods:
        R["bc1"] = row(np.array(K1))
    if "bc2" in methods:
        a, V = mg(np.array(B2))
        J = _jac_theta(a, p, kx, q1)
        R["bc2"] = theta(a, p, kx, q1), np.sqrt(np.diag(J @ V @ J.T))
    if "bc3" in methods:
        R["bc3"] = row(np.array(B3))
    tr = np.zeros(n)
    TT = None
    if "tmg" in methods:
        g = np.array(DET)
        r = np.exp(g - g.max())
        a = r.mean() * n ** -alpha
        tr = np.where(r <= a, r / a - 1, 0)
        TT = (1 + tr)[:, None] * TH
        e = TT.mean(0) / (1 + tr.mean())
        R["tmg"] = e, np.sqrt(((TT - e) ** 2).sum(0) / n ** 2)
    phi = np.nan
    if "hpjfe" in methods:
        e, s, phi = _hpjfe([(Y[ok[:, i], i], X[ok[:, i], i][:, :p + kx * q1]) for i in use], p, kx, q1)
        R["hpjfe"] = e, s
    warn = []
    if nohalf and {"hpjmg", "bc3", "hpjfe"} & set(methods):
        warn.append(f"{nohalf} unit(s) are too short for two half samples ({k + 1} periods each), so their jackknife value is the uncorrected one.")
    if "bc1" in methods and p > 1:
        warn.append("BC1 is defined for one lag of the dependent variable. With more lags its value is the uncorrected mean group estimate.")
    if len(use) < N and group is None:
        warn.append(f"{N - len(use)} unit(s) have too few periods and were left out.")
    return dict(est=R, names=names, xs=list(xs), ids=ids[use], th=TH, hp=np.array(HP), tmg=TT, trim=tr, seth=np.array(SE), Bi=B, n=int(ok[:, use].sum()), N=n, phi=phi, warn=warn, lam=B[:, :p].sum(1))


def _jac_theta(b, p, kx, q1):
    d, th = 1 - b[:p].sum(), theta(b, p, kx, q1)
    J = np.zeros((kx, len(b)))
    J[:, :p] = (th / d)[:, None]
    for k in range(kx):
        J[k, p + k * q1:p + (k + 1) * q1] = 1 / d
    return J


def _hpjfe(S, p, kx, q1):
    k = S[0][1].shape[1]
    F, H, D = [], [[], []], []
    for y, X in S:
        n = len(y)
        h, m = n // 2, X.mean(0)
        F.append((y - y.mean(), X - m))
        if h < 1:
            continue
        for a, s in enumerate((slice(0, h), slice(h, n))):
            H[a].append((y[s] - y[s].mean(), X[s] - X[s].mean(0)))
            D.append(X[s] - (2 * m - X[s].mean(0)))
    f = lambda L: _ols(np.vstack([a[1] for a in L]), np.concatenate([a[0] for a in L]))[0]
    b = 2 * f(F) - .5 * (f(H[0]) + f(H[1]))
    y, X, D = np.concatenate([a[0] for a in F]), np.vstack([a[1] for a in F]), np.vstack(D)
    n = len(y)
    u = y - X @ b
    Q = syminv(X.T @ X / n)
    V = Q @ ((D * u[:, None]).T @ (D * u[:, None]) / n) @ Q / n
    J = _jac_theta(b, p, kx, q1)
    return theta(b, p, kx, q1), np.sqrt(np.diag(J @ V @ J.T)), b[:p].sum()


def longestim(df, y, xs, methods=tuple(LONG), reps=400, seed=12345, parametric=False, burn=1000, draws=2000, rho=2., const=True, cb=None):
    """Pesaran and Zhao (1999) corrections and Hsiao, Pesaran and Tahmiscioglu (1999) estimators for y on its first lag and x."""
    A, ids, t = cube(df, [y] + list(xs))
    T, N = A[y].shape
    Y = A[y]
    X = np.stack([lag(Y)] + [A[v] for v in xs] + ([np.ones((T, N))] if const else []), 2)
    ok = np.isfinite(Y) & np.isfinite(X).all(2)
    k, kx = X.shape[2], len(xs)
    use = np.flatnonzero(ok.sum(0) >= k + 2)
    if len(use) < 2:
        raise ModelError(f"Each unit needs at least {k + 2} usable periods.")
    rng = np.random.default_rng(seed)
    S = [(X[ok[:, i], i], Y[ok[:, i], i]) for i in use]
    n = len(S)
    B, V, s2, U = [], [], [], []
    for Z, yi in S:
        b, XXi, s, u = _ols(Z, yi)
        B.append(b), V.append(XXi * s), s2.append(s), U.append(u)
    B, V, s2 = np.array(B), np.array(V), np.array(s2)
    th = lambda b: b[..., 1:1 + kx] / (1 - b[..., :1])
    mse = lambda M: np.sqrt(M.var(0, ddof=1) / n)
    TH = th(B)
    LR, SR, k1 = {}, {}, kx + 1
    if "mg" in methods:
        LR["mg"], SR["mg"] = (TH.mean(0), mse(TH)), (B[:, :k1].mean(0), mse(B[:, :k1]))
    chain = None
    if {"nbc", "dbc1", "dbc2", "bsbc", "bcmg"} & set(methods):
        bias, acc = np.zeros((n, k)), np.zeros((reps, kx))
        for i, (Z, yi) in enumerate(S):
            m = len(yi)
            E = rng.normal(0, np.sqrt(s2[i]), (reps, m)) if parametric else (U[i] - U[i].mean())[rng.integers(0, m, (reps, m))]
            Ys, L = _simulate(B[i], 1, Z, Z[:, 1:] @ B[i, 1:], E)
            bs = _batch(Z[:, 1:], Ys, L, 1)
            bias[i] = bs.mean(0) - B[i]
            acc += th(bs) / n
            if cb:
                cb(.6 * (i + 1) / n)
        bc = B - bias
        if "nbc" in methods:
            LR["nbc"] = th(bc).mean(0), mse(th(bc))
        lam, bl, vl = B[:, :1], bias[:, :1], V[:, 0, 0][:, None]
        num, cv = bias[:, 1:k1] + TH * bl, V[:, 0, 1:k1]
        for nm, den in (("dbc1", 1 - lam - bl), ("dbc2", 1 - lam)):
            if nm in methods:
                M = TH - (den * num + cv + TH * vl) / den ** 2
                LR[nm] = M.mean(0), mse(M)
        if "bsbc" in methods:
            LR["bsbc"] = 2 * TH.mean(0) - acc.mean(0), mse(TH)
        if "bcmg" in methods:
            a = bc.mean(0)
            LR["bcmg"], SR["bcmg"] = (th(a), mse(TH)), (a[:k1], mse(bc[:, :k1]))

    def delta(b, W):
        J = np.zeros((kx, k))
        J[:, 0] = b[1:k1] / (1 - b[0]) ** 2
        J[np.arange(kx), np.arange(1, k1)] = 1 / (1 - b[0])
        return th(b), np.sqrt(np.maximum(np.diag(J @ W @ J.T), 0))
    if {"ebayes", "hbayes"} & set(methods):
        d = B - B.mean(0)
        Sb = d.T @ d / (n - 1)
        D = Sb - V.mean(0)
        if np.linalg.eigvalsh(D)[0] <= 0:
            D = Sb
        W = np.array([syminv(v + D) for v in V])
        Ve = syminv(W.sum(0))
        b = Ve @ np.einsum("nij,nj->i", W, B)
        if "ebayes" in methods:
            LR["ebayes"], SR["ebayes"] = delta(b, Ve), (b[:k1], np.sqrt(np.diag(Ve))[:k1])
        if "hbayes" in methods:
            ZZ, Zy = np.array([z.T @ z for z, _ in S]), np.array([z.T @ v for z, v in S])
            yy, Ti = np.array([v @ v for _, v in S]), np.array([len(v) for _, v in S])
            Di, s, tb = syminv(D), s2.copy(), B.mean(0)
            keep = np.empty((draws, k))
            for it in range(burn + draws):
                Ai = np.linalg.inv(ZZ / s[:, None, None] + Di)
                m = np.einsum("nij,nj->ni", Ai, Zy / s[:, None] + Di @ tb)
                H = m + np.einsum("nij,nj->ni", np.linalg.cholesky((Ai + Ai.transpose(0, 2, 1)) / 2), rng.normal(size=(n, k)))
                tb = H.mean(0) + np.linalg.cholesky(syminv(Di * n)) @ rng.normal(size=k)
                e = H - tb
                Di = np.atleast_2d(stats.wishart.rvs(int(rho) + n, syminv(e.T @ e + rho * D), random_state=rng))
                ss = np.maximum(yy - 2 * (H * Zy).sum(1) + np.einsum("ni,nij,nj->n", H, ZZ, H), 1e-300) / 2
                s = 1 / rng.gamma(Ti / 2, 1 / ss)
                if it >= burn:
                    keep[it - burn] = tb
                if cb and it % 200 == 0:
                    cb(.6 + .4 * it / (burn + draws))
            L = th(keep)
            LR["hbayes"], SR["hbayes"] = (L.mean(0), L.std(0, ddof=1)), (keep[:, :k1].mean(0), keep[:, :k1].std(0, ddof=1))
            chain = dict(b=keep[:, :k1], lr=L)
    if "pols" in methods:
        b, XXi, s, _ = _ols(np.vstack([z for z, _ in S]), np.concatenate([v for _, v in S]))
        LR["pols"], SR["pols"] = delta(b, XXi * s), (b[:k1], np.sqrt(np.diag(XXi) * s)[:k1])
    J = np.stack([[delta(b, v)[1] for b, v in zip(B, V)]])[0]
    warn = [f"{N - n} unit(s) have too few periods and were left out."] if n < N else []
    return dict(LR=LR, SR=SR, xs=list(xs), names=[f"L.{y}"] + list(xs), ids=ids[use], th=TH, seth=J, Bi=B[:, :k1], N=n, n=int(ok[:, use].sum()), chain=chain, warn=warn)
