"""Least squares for panels held as rows: samples, absorbed effects, covariance matrices.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
from scipy import stats
from .base import ModelError, syminv, indep


class Sample:
    """Complete rows sorted by unit and period. id and t are 0, 1, ... codes; ids and ts hold the original codes."""

    def __init__(self, df, cols, singles=True):
        cols = list(dict.fromkeys(cols))
        d = df[["_id", "_t"] + cols].replace([np.inf, -np.inf], np.nan).dropna().sort_values(["_id", "_t"])
        if not singles:
            d = d[d.groupby("_id")._t.transform("size") > 1]
        if len(d) < 5 or d._id.nunique() < 2:
            raise ModelError("There are too few complete observations for this model.")
        self.ids, self.id = np.unique(d._id.to_numpy(), return_inverse=True)
        self.tt = d._t.to_numpy().astype(int)
        self.ts, self.t = np.unique(self.tt, return_inverse=True)
        self.a = {c: d[c].to_numpy(float) for c in cols}
        self.ix = d.index.to_numpy()
        self.n, self.N, self.T = len(d), len(self.ids), len(self.ts)
        self.Ti = np.bincount(self.id)
        self.balanced = bool((self.Ti == self.T).all())

    def y(self, c):
        return self.a[c]

    def X(self, cs):
        return np.column_stack([self.a[c] for c in cs]) if len(cs) else np.empty((self.n, 0))

    def mean(self, a, g=None):
        """Group means spread over the rows."""
        return gmean(a, self.id if g is None else g)

    def lagrow(self, k=1):
        """Row of the same unit k periods earlier, -1 when it is absent."""
        key = self.id.astype(np.int64) * 10 ** 7 + (self.tt - self.tt.min())
        want = key - k
        j = np.searchsorted(key, want)
        j = np.where((j < self.n) & (j >= 0), j, 0)
        ok = (key[j] == want) & ((self.tt - self.tt.min()) >= k if k >= 0 else True)
        return np.where(ok, j, -1)

    def cube(self, a):
        """T x N array with the calendar kept (absent periods are NaN)."""
        T = self.tt.max() - self.tt.min() + 1
        A = np.full((T, self.N), np.nan)
        A[self.tt - self.tt.min(), self.id] = a
        return A


def gsum(a, g, G=None):
    G = G or int(g.max()) + 1
    if a.ndim == 1:
        return np.bincount(g, a, G)
    return np.column_stack([np.bincount(g, a[:, j], G) for j in range(a.shape[1])]) if a.shape[1] else np.empty((G, 0))


def gmean(a, g, spread=True):
    n = np.maximum(np.bincount(g), 1)
    m = gsum(a, g) / (n if a.ndim == 1 else n[:, None])
    return m[g] if spread else m


def absorb(a, groups, tol=1e-10, maxit=5000):
    """Residuals from the absorbed group effects (alternating projections)."""
    if not groups:
        return a
    if len(groups) == 1:
        return a - gmean(a, groups[0])
    r = a.astype(float).copy()
    s = np.maximum(np.abs(r).max(0), 1e-300)
    prev = None
    for it in range(maxit):
        o = r
        for g in groups:
            r = r - gmean(r, g)
        for g in groups[-2::-1]:
            r = r - gmean(r, g)
        d = r - o
        if np.max(np.abs(d).max(0) / s) < tol:
            break
        if it % 3 == 2 and prev is not None:               # Irons-Tuck step
            dd = d - prev
            q = (dd * dd).sum(0)
            c = np.where(q > 0, (d * dd).sum(0) / np.where(q > 0, q, 1), 0)
            r = r - c * d
            prev = None
        else:
            prev = d
    return r


def wabsorb(a, groups, w, tol=1e-10, maxit=5000):
    """Weighted version of absorb."""
    r = a.astype(float).copy()
    W = [np.bincount(g, w) for g in groups]
    s = np.maximum(np.abs(r).max(0), 1e-300)
    for _ in range(maxit if len(groups) > 1 else 1):
        o = r
        for g, v in zip(groups, W):
            r = r - (gsum(r * w[:, None], g) / v[:, None])[g]
        if np.max(np.abs(r - o).max(0) / s) < tol:
            break
    return r


def fedof(groups):
    """Number of independent absorbed effects."""
    if not groups:
        return 0
    d = int(groups[0].max()) + 1
    for g in groups[1:]:
        G = int(g.max()) + 1
        d += G - components(groups[0], g)
    return d


def components(a, b):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    A, B = int(a.max()) + 1, int(b.max()) + 1
    m = coo_matrix((np.ones(len(a)), (a, A + b)), shape=(A + B, A + B))
    return connected_components(m, directed=False)[0]


def nested(g, c):
    """True when every group of g lies inside one cluster of c."""
    return len(np.unique(g.astype(np.int64) * (int(c.max()) + 1) + c)) == int(g.max()) + 1


def code(*g):
    k = np.zeros(len(g[0]), np.int64)
    for a in g:
        k = k * (int(a.max()) + 1) + a
    return np.unique(k, return_inverse=True)[1]


VCE = {"cluster": "Clustered by unit", "iid": "Conventional", "robust": "Heteroskedasticity robust", "time": "Clustered by period", "two": "Two-way clustered (unit and period)",
       "dk": "Driscoll-Kraay", "hc2": "Clustered HC2, adjusted df", "hc3": "Clustered HC3 (jackknife), Hansen df", "nw": "Newey-West within units", "pcse": "Panel-corrected (Beck-Katz)"}
HC = {"HC1": "HC1", "HC0": "HC0", "HC2": "HC2", "HC3": "HC3", "HC4": "HC4"}
KERN = {"bartlett": "Bartlett (Newey-West)", "parzen": "Parzen", "qs": "Quadratic spectral"}


def kern(name, x):
    x = np.abs(x)
    if name == "bartlett":
        return np.maximum(1 - x, 0)
    if name == "parzen":
        return np.where(x <= .5, 1 - 6 * x ** 2 + 6 * x ** 3, np.where(x <= 1, 2 * (1 - x) ** 3, 0))
    z = 6 * np.pi * x / 5
    with np.errstate(all="ignore"):
        return np.where(x < 1e-8, 1., 25 / (12 * np.pi ** 2 * np.where(x == 0, 1, x) ** 2) * (np.sin(z) / np.where(z == 0, 1, z) - np.cos(z)))


def crude(s, g):
    a = gsum(s, g)
    return a.T @ a


def meat_time(s, tt, L, k="bartlett"):
    """HAC sum of the period totals of the scores (Driscoll and Kraay)."""
    H = np.zeros((tt.max() - tt.min() + 1, s.shape[1]))
    np.add.at(H, tt - tt.min(), s)
    M = H.T @ H
    for j in range(1, len(H)):
        w = float(kern(k, j / (L + 1) if k != "qs" else j / max(L, 1e-9))) if L > 0 else 0.
        if w == 0 and k != "qs":
            break
        A = H[j:].T @ H[:-j]
        M += w * (A + A.T)
    return M


class Res:
    """Coefficients with their covariance matrix."""

    def __init__(self, names, b, V, df=np.inf, **k):
        self.names, self.b, self.V, self.df = list(names), np.asarray(b, float), np.asarray(V, float), df
        self.scale = np.ones(len(self.b))
        self.__dict__.update(k)

    @property
    def se(self):
        with np.errstate(invalid="ignore"):
            s = np.sqrt(np.diag(self.V))
        return np.where(s > 0, s, np.nan)

    def tcrit(self, level=95):
        d = np.broadcast_to(np.asarray(self.df, float), self.b.shape)
        return np.array([stats.t.isf((1 - level / 100) / 2, v) if np.isfinite(v) else stats.norm.isf((1 - level / 100) / 2) for v in d]) * self.scale

    @property
    def tstat(self):
        return self.b / self.se

    @property
    def p(self):
        d = np.broadcast_to(np.asarray(self.df, float), self.b.shape)
        t = np.abs(self.tstat) / self.scale
        return np.array([2 * (stats.t.sf(a, v) if np.isfinite(v) else stats.norm.sf(a)) for a, v in zip(t, d)])

    def ci(self, level=95):
        c = self.tcrit(level) * self.se
        return self.b - c, self.b + c

    def wald(self, idx=None):
        """Joint test that the chosen coefficients are zero: statistic, df1, df2, p."""
        idx = [i for i, n in enumerate(self.names) if n != "Constant"] if idx is None else list(idx)
        idx = [i for i in idx if np.isfinite(self.se[i])]
        if not idx:
            return np.nan, 0, np.nan, np.nan
        b, V = self.b[idx], self.V[np.ix_(idx, idx)]
        q = np.linalg.matrix_rank(V, tol=1e-12 * np.abs(V).max()) if len(idx) > 1 else 1
        W = float(b @ np.linalg.pinv(V, hermitian=True, rcond=1e-12) @ b)
        d = float(np.min(self.df))
        if np.isfinite(d):
            return W / q, q, d, float(stats.f.sf(W / q, q, d))
        return W, q, np.inf, float(stats.chi2.sf(W, q))


def vcov(S, X, e, vce="cluster", A=None, groups=(), lags=None, kernel="bartlett", extra=1, small=True, cl=None, hc="HC1"):
    """Covariance of least squares on already transformed X.

    A is (X'X)^-1; groups are the absorbed effects; extra counts the constant. Returns V, degrees of freedom, scale.
    """
    n, k = X.shape
    A = syminv(X.T @ X) if A is None else A
    one = np.ones(k)
    absd = fedof(groups)
    K = k + (absd if groups else extra)
    if vce == "iid":
        d = n - K
        return A * float(e @ e) / d, d, one
    s = X * e[:, None]
    if vce == "robust":
        d = n - K
        if hc != "HC1":
            h = np.minimum(np.einsum("ij,jk,ik->i", X, A, X), .9999)
            p = {"HC0": 0., "HC2": .5, "HC3": 1.}.get(hc, None)
            w = (1 - h) ** -(np.minimum(4, n * h / h.sum()) / 2 if p is None else p)
            s = s * w[:, None]
        return A @ (s.T @ s) @ A * (n / d if small and hc == "HC1" else 1), d, one
    if vce == "nw":                                # Bartlett weights inside each unit
        T = len(np.unique(S.tt))
        L = int(np.floor(T ** .25)) if lags is None else lags
        M = s.T @ s
        for l in range(1, L + 1):
            j = S.lagrow(l)
            o = j >= 0
            G = s[o].T @ s[j[o]]
            M = M + float(kern(kernel, l / (L + 1))) * (G + G.T)
        d = n - K
        return A @ M @ A * (n / d if small else 1), d, one
    if vce == "pcse":                              # contemporaneous covariance between units, periods in common
        E, O = np.zeros((S.T, S.N)), np.zeros((S.T, S.N))
        E[S.t, S.id], O[S.t, S.id] = e, 1
        C = (E.T @ E) / np.maximum(O.T @ O, 1)
        M = np.zeros((k, k))
        for t in range(S.T):
            o = S.t == t
            M += X[o].T @ C[np.ix_(S.id[o], S.id[o])] @ X[o]
        return A @ M @ A, n - K, one
    cid = S.id if cl is None else cl
    if vce == "dk":
        T = len(np.unique(S.tt))
        L = int(np.floor(4 * (T / 100) ** (2 / 9))) if lags is None else lags
        q = 1 if not groups else 1 + max(absd - (int(groups[0].max()) + 1), 0)
        V = A @ meat_time(s, S.tt, L, kernel) @ A
        return V * (T / (T - 1) * (n - 1) / (n - k - q) if small else 1), T - 1, one
    if vce in ("hc2", "hc3"):
        return jack(X, e, A, cid, vce)
    if vce == "time":
        cs = [S.t]
    elif vce == "two":
        cs = [cid, S.t]
    else:
        cs = [cid]
    G = min(int(c.max()) + 1 for c in cs)
    if G < 2:
        raise ModelError("Clustering needs at least two clusters.")
    free = [g for g in groups if not any(nested(g, c) for c in cs)]
    if groups:
        nst = [g for g in groups if any(nested(g, c) for c in cs)]
        q = k + (1 if len(nst) == len(groups) else fedof(nst + free) - fedof(nst) + bool(nst))
    else:
        q = k + extra
    M = sum(crude(s, c) for c in cs)
    if len(cs) == 2:
        M = M - crude(s, code(*cs))
    f = G / (G - 1) * (n - 1) / (n - q) if small else 1
    V = A @ M @ A * f
    if len(cs) == 2:
        w, Q = np.linalg.eigh((V + V.T) / 2)
        if w.min() < 0:
            V = Q @ np.diag(np.maximum(w, 0)) @ Q.T
    return V, G - 1, one


def jack(X, e, A, c, kind):
    """Cluster HC2 and HC3 with the degrees of freedom of Bell and McCaffrey (2002) and Hansen (2025)."""
    G, k = int(c.max()) + 1, X.shape[1]
    o = np.argsort(c, kind="stable")
    X, e, c = X[o], e[o], c[o]
    st = np.r_[0, np.cumsum(np.bincount(c, minlength=G))]
    U = np.zeros((G, k))
    Z = np.zeros_like(X)                          # rows of A_g X_g (X'X)^-1
    for g in range(G):
        x, r = X[st[g]:st[g + 1]], e[st[g]:st[g + 1]]
        w, Q = np.linalg.eigh(x.T @ x)
        # (I - x A x') has a small-rank inverse: work with the thin factor of x
        q, s, vt = np.linalg.svd(x, full_matrices=False)
        B = np.eye(len(s)) - (s[:, None] * vt) @ A @ (s[:, None] * vt).T
        lw, lQ = np.linalg.eigh((B + B.T) / 2)
        f = np.where(lw > 1e-10, np.where(lw > 1e-10, lw, 1) ** (-.5 if kind == "hc2" else -1), 0)
        Bi = (lQ * f) @ lQ.T
        ad = lambda v: v + q @ ((Bi - np.eye(len(s))) @ (q.T @ v))
        Z[st[g]:st[g + 1]] = ad(x @ A)
        U[g] = x.T @ ad(r)
    V = A @ (U.T @ U) @ A
    df, sc = np.zeros(k), np.ones(k)
    for j in range(k):
        z = Z[:, j]
        P = np.zeros((G, k))
        for g in range(G):
            P[g] = X[st[g]:st[g + 1]].T @ z[st[g]:st[g + 1]]
        d = gsum(z * z, c, G)
        M = np.diag(d) - P @ A @ P.T              # covariance of the cluster totals under iid errors
        tr, t2 = np.trace(M), float((M * M).sum())
        df[j] = tr ** 2 / t2
        if kind == "hc3":
            sc[j] = np.sqrt(A[j, j] / tr)
    return V, df, sc


def ols(S, y, X, names, vce="cluster", groups=(), const=True, w=None, **k):
    """Least squares after absorbing groups; the constant is reported from the means."""
    n = len(y)
    if w is not None:                              # weighted least squares, weights scaled to mean one
        w = w / w.mean()
        q = np.sqrt(w)
        if groups:
            M = wabsorb(np.column_stack([y, X]), groups, w)
            Y, Z = M[:, 0] * q, M[:, 1:] * q[:, None]
        else:
            Y, Z = y * q, (np.column_stack([X, np.ones(n)]) if const else X) * q[:, None]
    elif groups:
        Y, Z = absorb(np.column_stack([y, X]), groups)[:, 0], absorb(X, groups)
        sd = np.sqrt((Z ** 2).sum(0)) / np.maximum(np.sqrt(((X - X.mean(0)) ** 2).sum(0)), 1e-300)
        Z = np.where(sd > 1e-7, Z, 0)
    else:
        Y, Z = y, (np.column_stack([X, np.ones(n)]) if const else X)
    kp = indep(Z)
    if not kp:
        raise ModelError("No regressor varies after the effects are removed. Choose variables that change over time inside the units.")
    W = Z[:, kp]
    A = syminv(W.T @ W)
    b = A @ (W.T @ Y)
    e = Y - W @ b
    if n - len(kp) - fedof(groups) < 1:
        raise ModelError("There are more parameters than observations.")
    V, df, sc = vcov(S, W, e, vce, A, list(groups), extra=0 if const and not groups else 1 if groups else 0, **k)
    nm = list(names) + (["Constant"] if const and not groups else [])
    B, VV, SC, D = np.full(len(nm), np.nan), np.full((len(nm),) * 2, np.nan), np.ones(len(nm)), np.full(len(nm), np.nan)
    B[kp], SC[kp], D[kp] = b, sc, df
    VV[np.ix_(kp, kp)] = V
    r = Res(nm, B, VV, np.where(np.isfinite(D), D, 1) if np.ndim(df) else df, e=e, n=n, kp=kp, A=A, W=W, Y=Y)
    r.scale = SC
    r.dropped = [nm[i] for i in range(len(nm)) if i not in kp]
    r.rss = float(e @ e)
    r.dfr = n - len(kp) - fedof(groups)
    r.s2 = r.rss / r.dfr
    return r


def wild(S, X, Y, e, b, A, j, reps=999, seed=1, weights="rademacher", cl=None, cb=None, null=0.):
    """Wild cluster bootstrap-t p-value and interval for coefficient j, with the null imposed (Cameron, Gelbach and Miller 2008)."""
    c = S.id if cl is None else cl
    G = int(c.max()) + 1
    r = np.random.default_rng(seed)
    if weights == "rademacher":
        W = r.choice([-1., 1.], (reps, G)) if G > 11 else np.array([[1 - 2 * ((i >> g) & 1) for g in range(G)] for i in range(2 ** G)], float)
    else:                                          # Webb six points
        W = r.choice(np.array([-np.sqrt(1.5), -1, -np.sqrt(.5), np.sqrt(.5), 1, np.sqrt(1.5)]), (reps, G))
        W = np.sign(W) * np.sqrt(np.abs(W))
    a = A[j]
    k = X.shape[1]
    XX = np.stack([X[c == g].T @ X[c == g] for g in range(G)])
    oth = [i for i in range(k) if i != j]
    def stat(b0, W, own=False):
        y = Y - X[:, j] * b0
        d = np.zeros(k)
        if oth:
            Xo = X[:, oth]
            d[oth] = np.linalg.lstsq(Xo, y, rcond=None)[0]
        d[j] = b0
        u = Y - X @ d
        s = gsum(X * u[:, None], c, G)             # G x k
        B = W @ s @ A                              # deviations b* - d
        num = B[:, j]
        q = (s @ a)[None] * W - np.einsum("rk,gk->rg", B, np.einsum("gkl,l->gk", XX, a))
        return num / np.sqrt((q ** 2).sum(1))
    def pv(b0):
        t = stat(b0, W)
        t0 = stat(b0, np.ones((1, G)))[0]
        return float(np.mean(np.abs(t) >= np.abs(t0) - 1e-12)), t0
    p, t0 = pv(null)
    se = np.sqrt(float((((gsum(X * e[:, None], c, G)) @ a) ** 2).sum()))
    def edge(sg):
        lo, hi = 0., 2.
        while pv(b[j] + sg * hi * se)[0] > .05 and hi < 60:
            lo, hi = hi, hi * 1.6
        if hi >= 60:
            return np.nan
        for _ in range(18):
            m = (lo + hi) / 2
            if pv(b[j] + sg * m * se)[0] > .05:
                lo = m
            else:
                hi = m
        return b[j] + sg * (lo + hi) / 2 * se
    return dict(p=p, t=t0, lo=edge(-1), hi=edge(1))
