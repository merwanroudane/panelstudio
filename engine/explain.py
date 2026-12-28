"""What a fitted model says: contributions of the regressors, joint regions, precision."""
from itertools import combinations
from math import factorial
import numpy as np
from scipy import stats
from .base import ModelError
from .lin import absorb


def clean(S, A, m="fe"):
    """Columns after removing the effects of the model."""
    return A - A.mean(0) if m == "pool" else absorb(A, [S.id] + ([S.t] if m == "two" else []))


def importance(S, y, X, m="fe"):
    """Shapley (LMG) shares of the R² left after the effects, first and last contributions, standardised slopes."""
    A = clean(S, np.column_stack([y, X]), m)
    y, X = A[:, 0], A[:, 1:]
    k = X.shape[1]
    ok = np.sqrt((X ** 2).mean(0)) > 1e-9
    if not ok.any():
        raise ModelError("No regressor varies once the effects are removed.")
    if ok.sum() > 12:
        raise ModelError("The decomposition covers up to 12 regressors.")
    J = np.where(ok)[0]
    G, g, yy = X[:, J].T @ X[:, J], X[:, J].T @ y, y @ y
    q = len(J)
    r2 = {(): 0.}
    for s in range(1, q + 1):
        for c in combinations(range(q), s):
            r2[c] = float(g[list(c)] @ np.linalg.lstsq(G[np.ix_(c, c)], g[list(c)], rcond=None)[0] / yy)
    sh = np.full((k, 3), np.nan)
    full = tuple(range(q))
    for a in range(q):
        o = [b for b in range(q) if b != a]
        v = 0.
        for s in range(q):
            w = factorial(s) * factorial(q - s - 1) / factorial(q)
            v += w * sum(r2[tuple(sorted(c + (a,)))] - r2[c] for c in combinations(o, s))
        sh[J[a]] = v, r2[(a,)], r2[full] - r2[tuple(o)]
    b = np.full(k, np.nan)
    b[J] = np.linalg.lstsq(X[:, J], y, rcond=None)[0]
    return dict(share=sh, r2=r2[full], beta=b * X.std(0) / y.std())


def variance(S, y, X, b):
    """Var(y) = parts of the regressors, unit effects and period effects with their covariances, and the error; the slopes b are given."""
    fit = X @ b
    u = y - fit
    D = np.column_stack([np.eye(S.N)[S.id], np.eye(S.T)[S.t][:, 1:]]) if S.N <= 1500 else None
    if D is None:
        ai = np.bincount(S.id, u) / S.Ti
        a, t = ai[S.id], np.zeros(S.n)
    else:
        c = np.linalg.lstsq(D, u, rcond=None)[0]
        a, t = c[:S.N][S.id], np.r_[0., c[S.N:]][S.t]
    e = u - a - t
    P = {"Regressors": fit, "Unit effects": a, "Period effects": t}
    cv = lambda p, q: float(np.mean((p - p.mean()) * (q - q.mean())))
    v = cv(y, y)
    out = [(k, cv(p, p) / v) for k, p in P.items()]
    out += [(f"2 cov({a.lower()}, {b_.lower()})", 2 * cv(P[a], P[b_]) / v) for a, b_ in combinations(P, 2)]
    out += [("Error", cv(e, e) / v)]
    return out, dict(fit=fit, a=a, t=t, e=e, corr=float(np.corrcoef(fit, a)[0, 1]) if fit.std() > 0 and a.std() > 0 else np.nan)


def contributions(S, y, X, b):
    """Change of the mean outcome since the first period, split into the regressors and the rest. Balanced comparison: means of period changes, summed."""
    j = S.lagrow(1)
    g = j >= 0
    if not g.any():
        raise ModelError("No unit is observed in two periods in a row.")
    n = np.bincount(S.t[g], minlength=S.T)
    m = lambda v: np.bincount(S.t[g], v[g] - v[j[g]], minlength=S.T) / np.maximum(n, 1)
    C = np.column_stack([m(X[:, k] * b[k]) for k in range(X.shape[1])])
    dy = m(y)
    return np.cumsum(dy), np.cumsum(C, 0), np.cumsum(dy - C.sum(1))


def ellipse(b, V, level=.95, n=120):
    c = stats.chi2.ppf(level, 2)
    w, Q = np.linalg.eigh(V)
    a = np.linspace(0, 2 * np.pi, n)
    p = Q @ (np.sqrt(np.maximum(w, 0) * c)[:, None] * np.vstack([np.cos(a), np.sin(a)]))
    return b[0] + p[0], b[1] + p[1]


def power(se, df, eff, alpha=.05):
    """Power of the two-sided t test at true effects eff, and the smallest effect found with 80% power."""
    d = df if np.isfinite(df) else 1e6
    c = stats.t.isf(alpha / 2, d)
    f = lambda e: stats.nct.sf(c, d, e / se) + stats.nct.cdf(-c, d, e / se)
    return f(eff), (c + stats.t.ppf(.8, d)) * se


def bins(x, y, q=20):
    """Means of y within quantile groups of x."""
    e = np.unique(np.quantile(x, np.linspace(0, 1, q + 1)))
    g = np.clip(np.searchsorted(e, x, "right") - 1, 0, len(e) - 2)
    n = np.bincount(g, minlength=len(e) - 1)
    k = n > 1
    mx, my = np.bincount(g, x, len(n))[k] / n[k], np.bincount(g, y, len(n))[k] / n[k]
    s = np.sqrt(np.maximum(np.bincount(g, y * y, len(n))[k] / n[k] - my ** 2, 0) / (n[k] - 1))
    return mx, my, s, n[k]


def margins(S, y, X, j, k, z, vce="cluster"):
    """Within model with the product of regressors j and k: marginal effect of j at the values z of k."""
    from . import static as sm
    if j == k:
        Q, nm = np.column_stack([X, X[:, j] ** 2]), "sq"
    else:
        Q, nm = np.column_stack([X, X[:, j] * X[:, k]]), "ia"
    r = sm.within(S, y, Q, [str(i) for i in range(X.shape[1])] + [nm], vce)
    if str(j) not in r.names or nm not in r.names or not np.isfinite(r.b[[r.names.index(str(j)), r.names.index(nm)]]).all():
        raise ModelError("The interaction cannot be estimated with these variables.")
    a, c = r.names.index(str(j)), r.names.index(nm)
    f = 2 if j == k else 1
    me = r.b[a] + f * z * r.b[c]
    se = np.sqrt(np.maximum(r.V[a, a] + (f * z) ** 2 * r.V[c, c] + 2 * f * z * r.V[a, c], 0))
    return me, se, (float(r.b[c]), float(r.se[c]), float(np.asarray(r.p)[c]))
