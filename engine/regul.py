"""Penalised panel regression: ridge, lasso, elastic net, post-double-selection.

Developed by Dr Merwan Roudane.
"""
import numpy as np
from scipy import stats
from .base import ModelError, syminv
from .lin import Res, absorb, gmean, gsum, crude, wabsorb
from .static import components, theta, Sub, fit_r2


def transform(S, y, X, model="fe", w=None):
    """Remove the effects: within, two-way within, quasi-demeaning, unit means, differences or nothing. Returns y, X, groups of rows, lost degrees of freedom."""
    if model in ("fe", "two"):
        g = [S.id] + ([S.t] if model == "two" else [])
        M = np.column_stack([y, X])
        M = absorb(M, g) if w is None else wabsorb(M, g, w)
        return M[:, 0], M[:, 1:], S.id, S.N + (S.T - 1 if model == "two" else 0)
    if model == "re":
        th = theta(S, *components(S, y, X))[S.id]
        c = np.ones(S.n) * (1 - th)
        P = np.column_stack([y - th * S.mean(y), X - th[:, None] * S.mean(X)])
        P = P - c[:, None] * (c @ P)[None] / (c @ c)
        return P[:, 0], P[:, 1:], S.id, 1
    if model == "be":
        Y, Z = gmean(y, S.id, False), gmean(X, S.id, False)
        return Y - Y.mean(), Z - Z.mean(0), np.arange(S.N), 1
    if model == "fd":
        j = S.lagrow()
        o = j >= 0
        Y, Z = (y - y[j])[o], (X - X[j])[o]
        return Y - Y.mean(), Z - Z.mean(0), np.unique(S.id[o], return_inverse=True)[1], 1
    return y - y.mean(), X - X.mean(0), S.id, 1


RIDGE = {"orr": "Ordinary: k chosen by you", "grr1": "Generalized: k of Hoerl, Kennard and Baldwin", "grr2": "Iterative generalized", "grr3": "Adaptive (Strawderman)", "lw": "Lawless and Wang", "gcv": "Generalized cross-validation", "cv": "Cross-validation over units"}


def ridge(S, y, X, names, model="fe", how="orr", k=.1, w=None, vce="iid", folds=10, seed=1, base="model"):
    """b(k) = (X'X + k D)^-1 X'y. D is the diagonal of X'X after the effects are removed (base = model) or of the raw data in deviations from the overall means (base = raw)."""
    Y, Z, g, lost = transform(S, y, X, model, w)
    if w is not None:
        q = np.sqrt(w / w.mean())
        if model in ("be", "fd", "re"):
            raise ModelError("Weights are available for the pooled and the within ridge estimators.")
        if model == "pool":
            Y, Z = (y - np.average(y, weights=w)), X - np.average(X, axis=0, weights=w)
        Y, Z = Y * q, Z * q[:, None]
    n, p = Z.shape
    d = (Z ** 2).sum(0)
    if (d <= 1e-14 * (X ** 2).sum(0)).any():
        raise ModelError("A regressor does not vary once the effects are removed.")
    G, c = Z.T @ Z, Z.T @ Y
    df = n - p - lost
    if df < 1:
        raise ModelError("There are too few observations.")
    D = d if base == "model" else ((X - X.mean(0)) ** 2).sum(0)
    s0 = np.sqrt(D)
    R = G / np.outer(s0, s0)
    lam, U = np.linalg.eigh(R)
    a = U.T @ (c / s0)
    bols = U @ (a / np.maximum(lam, 1e-14))
    s2 = float(((Y - Z @ (bols / s0)) ** 2).sum()) / df
    path = lambda k: U @ (a / (lam + k)) / s0

    def gcv(k):
        e = Y - Z @ path(k)
        return n * float(e @ e) / (n - lost - (lam / (lam + k)).sum()) ** 2
    grid = np.r_[0, np.logspace(-4, .7, 90)]
    crit = None
    if how == "grr1":
        k = p * s2 / float(bols @ bols)
    elif how == "grr2":
        k = p * s2 / float(bols @ bols)
        for _ in range(500):
            b = path(k) * s0
            o, k = k, p * s2 / float(b @ b)
            if abs(k - o) < 1e-8:
                break
    elif how == "lw":
        k = p * s2 / float((lam * (U.T @ bols) ** 2).sum())
    elif how == "grr3":                            # minimises the estimated risk of the canonical coefficients
        al = a / np.maximum(lam, 1e-14)
        risk = lambda k: float((s2 * lam / (lam + k) ** 2 + k ** 2 * np.maximum(al ** 2 - s2 / lam, 0) / (lam + k) ** 2).sum())
        crit = np.array([risk(v) for v in grid])
        k = grid[int(np.argmin(crit))]
    elif how == "gcv":
        crit = np.array([gcv(v) for v in grid])
        k = grid[int(np.argmin(crit))]
    elif how == "cv":
        f = _folds(g, folds, seed)
        crit = np.zeros(len(grid))
        for h in range(f.max() + 1):
            o = f == h
            Gt, ct = G - Z[o].T @ Z[o], c - Z[o].T @ Y[o]
            l, V = np.linalg.eigh(Gt / np.outer(s0, s0))
            q = V.T @ (ct / s0)
            B = (V @ (q[:, None] / (l[:, None] + grid * (n - o.sum()) / n))) / s0[:, None]
            crit += ((Y[o][:, None] - Z[o] @ B) ** 2).sum(0)
        crit /= n
        k = grid[int(np.argmin(crit))]
    A = np.linalg.inv(G + k * np.diag(D))
    b = A @ c
    e = Y - Z @ b
    sig = float(e @ e) / df
    if vce == "iid":
        V, dfr = A @ G @ A * sig, df
    else:
        N = int(g.max()) + 1
        V, dfr = A @ crude(Z * e[:, None], g) @ A * N / (N - 1), N - 1
    r = Res(names, b, V, dfr, n=n, k=float(k), s2=sig, how=how, dropped=[])
    r.ols = bols / s0
    R0 = G / np.sqrt(np.outer(d, d))
    r.vif = np.diag(np.linalg.pinv(R0))
    M = np.linalg.inv(R0 + k * np.diag(D / d))
    r.vifk = np.diag(M @ R0 @ M)
    r.edf = float((lam / (lam + k)).sum())
    r.grid, r.crit = grid, crit
    m = max(1., 2 * k)
    r.kt = np.linspace(0, m, 60)
    r.path = np.array([path(v) * s0 for v in r.kt])
    r.ue = y - X @ b
    r.r2 = fit_r2(S, y, X @ b)
    return r


def _folds(g, K, seed):
    N = int(g.max()) + 1
    K = min(K, N)
    return np.random.default_rng(seed).permutation(np.arange(N) % K)[g]


def cd(G, c, lam, l1, w, b=None, tol=1e-9, maxit=20000):
    """Coordinate descent for .5 b'Gb - c'b + lam (l1 sum w|b| + (1 - l1)/2 sum w b^2)."""
    p = len(c)
    b = np.zeros(p) if b is None else b.copy()
    r = c - G @ b
    D = np.diag(G)
    for _ in range(maxit):
        m = 0.
        for j in range(p):
            if D[j] <= 0:
                continue
            o = b[j]
            z = r[j] + D[j] * o
            v = np.sign(z) * max(abs(z) - lam * l1 * w[j], 0) / (D[j] + lam * (1 - l1) * w[j])
            if v != o:
                r -= G[:, j] * (v - o)
                b[j] = v
                m = max(m, abs(v - o) * np.sqrt(D[j]))
        if m < tol:
            break
    return b


LASSO = {"cv": "Cross-validation over units", "1se": "Cross-validation, one standard error rule", "bic": "BIC", "ebic": "Extended BIC", "aicc": "Corrected AIC", "theory": "Theory-driven, cluster loadings (Belloni et al. 2016)", "fixed": "Fixed penalty"}


def loadings(Z, e, g):
    """Penalty loadings robust to heteroskedasticity and dependence within units."""
    return np.sqrt((gsum(Z * e[:, None], g) ** 2).sum(0) / len(e))


def rigorous(Y, Z, g, c=1.1, gamma=None, iters=15):
    """Lasso with the penalty of Belloni, Chernozhukov, Hansen and Kozbur (2016)."""
    n, p = Z.shape
    N = int(g.max()) + 1
    gamma = .1 / np.log(max(N, 3)) if gamma is None else gamma
    lam = 2 * c * np.sqrt(n) * stats.norm.isf(gamma / (2 * p))
    G, q = Z.T @ Z, Z.T @ Y
    top = np.argsort(-np.abs(q) / np.sqrt(np.diag(G)))[:min(5, p)]
    e = Y - Z[:, top] @ np.linalg.lstsq(Z[:, top], Y, rcond=None)[0]
    b = np.zeros(p)
    for _ in range(iters):
        w = loadings(Z, e, g)
        new = cd(2 * G, 2 * q, lam, 1., w)
        s = new != 0
        u = Y - Z[:, s] @ np.linalg.lstsq(Z[:, s], Y, rcond=None)[0] if s.any() else Y
        done = np.abs(loadings(Z, u, g) - w).max() < 1e-7 * w.max()
        b, e = new, u
        if done:
            break
    return b, lam, w


def lasso(S, y, X, names, model="fe", select="cv", l1=1., lam=None, adaptive=False, folds=10, seed=1, keep=()):
    """Lasso, adaptive lasso and elastic net on the transformed data; least squares on the chosen regressors with clustered errors."""
    Y, Z, g, lost = transform(S, y, X, model)
    n, p = Z.shape
    sd = np.sqrt((Z ** 2).mean(0))
    if (sd <= 1e-9 * np.maximum(X.std(0), 1e-300)).any():
        raise ModelError("A regressor does not vary once the effects are removed: " + ", ".join(names[i] for i in np.where(sd <= 1e-9 * np.maximum(X.std(0), 1e-300))[0]))
    Q = Z / sd
    G, c = Q.T @ Q / n, Q.T @ Y / n
    pen = np.array([0. if v in keep else 1. for v in names])
    if adaptive:
        b0 = np.linalg.lstsq(Q, Y, rcond=None)[0] if p < n / 2 else np.linalg.solve(G + .1 * np.eye(p), c)
        pen = pen / np.maximum(np.abs(b0), 1e-8 * np.abs(b0).max())
    out = {}
    if select == "theory":
        b, lm, w = rigorous(Y, Q, g)
        b = b * 1.
        out |= dict(lam=lm, load=w)
        P = grid = None
    else:
        free = pen == 0
        r0 = c - G[:, free] @ np.linalg.lstsq(G[np.ix_(free, free)], c[free], rcond=None)[0] if free.any() else c
        mx = max(np.max(np.abs(r0[~free]) / pen[~free]) / max(l1, .01), 1e-12) if (~free).any() else 1.
        grid = np.logspace(np.log10(mx), np.log10(mx * 1e-4), 80)
        def run(G, c):
            B, b = [], None
            for v in grid:
                b = cd(G, c, v, l1, pen, b, 1e-8, 3000)
                B.append(b)
            return np.array(B)
        P = run(G, c)
        e = ((Y[:, None] - Q @ P.T) ** 2).sum(0)
        k = (P != 0).sum(1)
        if l1 < 1:
            k = np.array([np.trace(np.linalg.solve(G[np.ix_(s, s)] + v * (1 - l1) * np.diag(pen[s]), G[np.ix_(s, s)])) if (s := b != 0).any() else 0. for b, v in zip(P, grid)])
        kk = k + lost
        ics = dict(bic=n * np.log(e / n) + k * np.log(n), ebic=n * np.log(e / n) + k * np.log(n) + 2 * k * np.log(p), aicc=n * np.log(e / n) + 2 * kk * n / np.maximum(n - kk - 1, 1))
        if select in ("cv", "1se"):
            f = _folds(g, folds, seed)
            F = int(f.max()) + 1
            cv = np.zeros((F, len(grid)))
            for h in range(F):
                o = f == h
                m = n - o.sum()
                cv[h] = ((Y[o][:, None] - Q[o] @ run((G * n - Q[o].T @ Q[o]) / m, (c * n - Q[o].T @ Y[o]) / m).T) ** 2).mean(0)
            cr, ce = cv.mean(0), cv.std(0, ddof=1) / np.sqrt(F)
            i = int(np.argmin(cr))
            if select == "1se":
                i = int(np.where(cr <= cr[i] + ce[i])[0][0])
            out |= dict(crit=cr, critse=ce)
        elif select == "fixed":
            i = None
        else:
            cr = ics[select]
            i = int(np.argmin(cr))
            out |= dict(crit=cr)
        if i is None:
            b, lm = cd(G, c, lam, l1, pen), lam
        else:
            b, lm = P[i], grid[i]
        out |= dict(lam=float(lm), grid=grid, path=P * 1., k=k)
    s = b != 0
    b = b / sd
    r = Res(names, b, np.full((p, p), np.nan), n=n, dropped=[], sel=s, **out)
    if s.any():
        W = Z[:, s]
        A = syminv(W.T @ W)
        d = A @ W.T @ Y
        e = Y - W @ d
        N = int(g.max()) + 1
        r.post = Res([v for v, a in zip(names, s) if a], d, A @ crude(W * e[:, None], g) @ A * N / (N - 1), N - 1, n=n)
        r.ue = y - X[:, s] @ d
        r.r2 = fit_r2(S, y, X[:, s] @ d)
    return r


def pds(S, y, D, C, dn, cn, model="fe", keep=()):
    """Inference on D after double selection of the controls C (Belloni, Chernozhukov and Hansen 2014; 2016 for panels)."""
    M = np.column_stack([D, C])
    Y, Z, g, lost = transform(S, y, M, model)
    m = D.shape[1]
    Dt, Ct = Z[:, :m], Z[:, m:]
    ok = np.sqrt((Ct ** 2).mean(0)) > 1e-9 * np.maximum(C.std(0), 1e-300)
    Ct, cn = Ct[:, ok], [v for v, a in zip(cn, ok) if a]
    if not cn:
        raise ModelError("No control varies once the effects are removed.")
    Q = Ct / np.sqrt((Ct ** 2).mean(0))
    picks = {}
    for nm, v in [("Outcome", Y)] + [(n, Dt[:, i]) for i, n in enumerate(dn)]:
        picks[nm] = rigorous(v, Q, g)[0] != 0
    u = np.any(list(picks.values()), 0) | np.array([v in keep for v in cn])
    W = np.column_stack([Dt, Ct[:, u]])
    A = syminv(W.T @ W)
    b = A @ W.T @ Y
    e = Y - W @ b
    N = int(g.max()) + 1
    V = A @ crude(W * e[:, None], g) @ A * N / (N - 1)
    r = Res(list(dn) + [v for v, a in zip(cn, u) if a], b, V, N - 1, n=len(Y), dropped=[], e=e)
    r.picks, r.controls, r.m = picks, cn, m
    A2 = syminv(Dt.T @ Dt)
    f = np.column_stack([Dt, Ct])
    B = {}
    for nm, W2 in (("No controls", Dt), ("All controls", f)):
        if W2.shape[1] < len(Y) - lost - 5:
            A2 = np.linalg.pinv(W2.T @ W2)
            q = A2 @ W2.T @ Y
            v = A2 @ crude(W2 * (Y - W2 @ q)[:, None], g) @ A2 * N / (N - 1)
            B[nm] = (q[:m], np.sqrt(np.diag(v))[:m])
    r.other = B
    return r
