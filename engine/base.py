"""Shared numerics: panel arrays, least squares, tests, factors.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
Arrays are T x N (periods x units), NaN where unobserved.
"""
import numpy as np
from scipy import stats

NORM, CHI2 = stats.norm, stats.chi2


class ModelError(ValueError):
    """A message meant for the researcher."""


# ------------------------------------------------------------------ data
def cube(df, cols):
    """dict name -> T x N array, unit codes, period codes."""
    cols = list(dict.fromkeys(cols))
    d = df[["_id", "_t"] + cols]
    ids = np.sort(d._id.unique())
    t0, t1 = int(d._t.min()), int(d._t.max())
    i, t = np.searchsorted(ids, d._id.to_numpy()), d._t.to_numpy() - t0
    out = {}
    for c in cols:
        a = np.full((t1 - t0 + 1, len(ids)), np.nan)
        a[t, i] = d[c].to_numpy(float)
        out[c] = a
    return out, ids, np.arange(t0, t1 + 1)


def lag(a, k=1):
    if k == 0:
        return a
    b = np.full_like(a, np.nan)
    if k > 0:
        b[k:] = a[:-k]
    else:
        b[:k] = a[-k:]
    return b


def diff(a, k=1):
    return a - lag(a, k)


def stack(L, T, N):
    return np.stack(L, 2) if len(L) else np.empty((T, N, 0))


def posneg(x):
    """Partial sums of the positive and the negative changes (missing first change counted as zero)."""
    d = np.nan_to_num(diff(x))
    p, n = np.cumsum(np.maximum(d, 0), 0), np.cumsum(np.minimum(d, 0), 0)
    m = np.isnan(x)
    return np.where(m, np.nan, p), np.where(m, np.nan, n)


def csmean(a, ok=None):
    """Cross-section average spread over the units; T x N."""
    b = a if ok is None else np.where(ok, a, np.nan)
    n = np.isfinite(b).sum(1)
    m = np.where(n > 0, np.nansum(b, 1) / np.maximum(n, 1), np.nan)
    return np.repeat(m[:, None], a.shape[1], 1)


def fourier(T, N, k):
    """sin and cos(2 pi k t / T), t = 1..T."""
    a = 2 * np.pi * k * np.arange(1, T + 1) / T
    return np.repeat(np.sin(a)[:, None], N, 1), np.repeat(np.cos(a)[:, None], N, 1)


# --------------------------------------------------------- linear algebra
def syminv(A):
    A = (A + A.T) / 2
    d = np.sqrt(np.abs(np.diag(A)))
    d = np.where(d > 0, d, 1)
    B = A / np.outer(d, d)
    try:
        if np.linalg.cond(B) < 1e13:
            R = np.linalg.inv(B)
        else:
            R = np.linalg.pinv(B, 1e-11, hermitian=True)
    except np.linalg.LinAlgError:
        R = np.linalg.pinv(B)
    R = R / np.outer(d, d)
    return (R + R.T) / 2


def indep(X, tol=1e-9):
    """Columns kept by a left-to-right collinearity check."""
    k = X.shape[1]
    s = np.sqrt((X ** 2).sum(0))
    keep, Q = [], np.empty((len(X), 0))
    for j in range(k):
        if s[j] == 0 or len(keep) == len(X):
            continue
        v = X[:, j] / s[j]
        for _ in range(2):
            v = v - Q @ (Q.T @ v)
        n = np.sqrt(v @ v)
        if n > tol:
            keep.append(j)
            Q = np.column_stack([Q, v / n])
    return keep


class Fit:
    """Least squares with collinear columns set to zero."""

    def __init__(self, y, X, need=1):
        n, k = X.shape
        self.n, self.k = n, k
        if n < need + 1:
            raise ModelError("too few observations")
        s = np.sqrt((X ** 2).sum(0))
        s = np.where(s > 0, s, 1)
        Z = X / s
        G = Z.T @ Z
        ok = np.linalg.cond(G) < 1e13 if k and (X != 0).any(0).all() else k == 0
        kp = list(range(k)) if ok else indep(X)
        self.keep = kp
        self.b, self.XXi = np.zeros(k), np.zeros((k, k))
        if kp:
            q, r = np.linalg.qr(Z[:, kp])
            bb = np.linalg.solve(r, q.T @ y)
            ri = np.linalg.inv(r)
            self.b[kp] = bb / s[kp]
            self.XXi[np.ix_(kp, kp)] = (ri @ ri.T) / np.outer(s[kp], s[kp])
        self.u = y - X @ self.b
        self.rss = float(self.u @ self.u)
        self.rank = len(kp)
        self.df = n - self.rank
        self.s2 = self.rss / self.df if self.df > 0 else np.nan
        self.V = self.s2 * self.XXi
        self.tss = float(((y - y.mean()) ** 2).sum())
        self.ll = -.5 * n * (np.log(2 * np.pi * max(self.rss, 1e-300) / n) + 1)

    def se(self):
        return np.sqrt(np.diag(self.V))


def out(A, W):
    """Residuals of A after projection on W."""
    if W is None or W.shape[1] == 0:
        return A
    return A - W @ np.linalg.lstsq(W, A, rcond=1e-10)[0]


def mg(B):
    """Mean over units and its nonparametric covariance (Pesaran and Smith 1995)."""
    B = np.atleast_2d(B)
    n = len(B)
    m = B.mean(0)
    D = B - m
    return m, D.T @ D / (n * (n - 1)) if n > 1 else np.full((B.shape[1],) * 2, np.nan)


def robust_mg(B, c=1.345):
    """Outlier-robust mean of each column (Huber weights, as rreg starts) with its standard error."""
    m, s = [], []
    for v in np.atleast_2d(B).T:
        v = v[np.isfinite(v)]
        mu = np.median(v)
        for _ in range(60):
            sc = np.median(np.abs(v - np.median(v))) / .6745 or 1.
            u = np.abs(v - mu) / sc
            w = np.where(u <= c, 1, c / np.maximum(u, 1e-12))
            new = (w * v).sum() / w.sum()
            if abs(new - mu) < 1e-10 * (1 + abs(mu)):
                break
            mu = new
        r = np.clip((v - mu) / sc, -c, c)
        a = (np.abs((v - mu) / sc) <= c).mean()
        n = len(v)
        m.append(mu)
        s.append(np.sqrt((r ** 2).sum() / (n - 1)) * sc / max(a, .05) / np.sqrt(n))
    return np.array(m), np.array(s)


def wald(R, b, V, c=0.):
    R = np.atleast_2d(R)
    d = R @ b - c
    Q = R @ V @ R.T
    if not np.isfinite(Q).all() or not np.isfinite(d).all():
        return np.array([np.nan, len(R), np.nan])
    e = np.linalg.eigvalsh((Q + Q.T) / 2)
    df = int((e > 1e-12 * max(e.max(), 1e-300)).sum())
    w = float(d @ syminv(Q) @ d)
    return np.array([w, df, CHI2.sf(w, df) if df else np.nan])


def pval(z):
    return 2 * NORM.sf(np.abs(z))


def halflife(phi):
    """Periods needed to close half of a gap when the adjustment coefficient is phi."""
    a = np.asarray(phi, float)
    with np.errstate(all="ignore"):
        r = np.log(2) / -np.log(np.abs(1 + a))
        return np.where((a < 0) & (a > -2), np.where(np.abs(1 + a) < 1e-12, 0., r), np.nan)


def holm(p, how="holm"):
    p = np.asarray(p, float)
    m = len(p)
    if how == "bonferroni":
        return np.minimum(p * m, 1)
    if how == "sidak":
        return 1 - (1 - p) ** m
    if how == "none":
        return p
    o = np.argsort(p)
    a = np.empty(m)
    a[o] = np.minimum(np.maximum.accumulate(p[o] * (m - np.arange(m))), 1)
    return a


def fisher(P):
    """Fisher-type combinations (Maddala and Wu 1999; Choi 2001): P, Z, L*, Pm with p-values."""
    P = np.asarray(P, float)
    P = np.clip(P[np.isfinite(P)], 1e-300, 1 - 1e-16)
    n = len(P)
    if n < 2:
        return np.full(8, np.nan)
    a = -2 * np.log(P).sum()
    z = NORM.ppf(P).sum() / np.sqrt(n)
    l = np.log(P / (1 - P)).sum()
    k = np.sqrt(3 * (5 * n + 4) / (np.pi ** 2 * n * (5 * n + 2)))
    pm = (a - 2 * n) / (2 * np.sqrt(n))
    return np.array([a, CHI2.sf(a, 2 * n), z, NORM.cdf(z), k * l, stats.t.cdf(k * l, 5 * n + 4), pm, NORM.sf(pm)])


# ------------------------------------------------ cross-section dependence
def pairs(E, mn=3):
    """Pairwise correlations over common periods, and the number of periods."""
    M = np.isfinite(E)
    if M.all():
        with np.errstate(all="ignore"):
            return np.atleast_2d(np.corrcoef(E.T)), np.full((E.shape[1],) * 2, len(E))
    X, m = np.where(M, E, 0.), M.astype(float)
    n = m.T @ m
    with np.errstate(all="ignore"):
        sx, sxy, sxx = X.T @ m, X.T @ X, (X ** 2).T @ m
        c = (sxy - sx * sx.T / n) / np.sqrt((sxx - sx ** 2 / n) * (sxx.T - sx.T ** 2 / n))
    return np.where(n >= mn, c, np.nan), n


def cd(E, mn=3):
    """Pesaran CD: statistic, p-value, mean correlation, mean absolute correlation."""
    E = E[:, np.isfinite(E).sum(0) >= mn]
    N = E.shape[1]
    if N < 2:
        return np.full(4, np.nan)
    C, n = pairs(E, mn)
    i = np.triu_indices(N, 1)
    c, n = C[i], n[i]
    k = np.isfinite(c)
    if not k.any():
        return np.full(4, np.nan)
    s = np.sqrt(2 / (N * (N - 1))) * (np.sqrt(n[k]) * c[k]).sum()
    return np.array([s, pval(s), c[k].mean(), np.abs(c[k]).mean()])


# ------------------------------------------------- long-run variance, factors
def kw(k, x):
    a = abs(x)
    if k == "parzen":
        return 1 - 6 * a ** 2 + 6 * a ** 3 if a <= .5 else (2 * (1 - a) ** 3 if a <= 1 else 0.)
    if k == "bartlett":
        return max(1 - a, 0.)
    if a < 1e-10:
        return 1.
    z = 6 * np.pi * a / 5
    return 3 / z ** 2 * (np.sin(z) / z - np.cos(z))


def lrvar(u, M, center=False):
    """Bartlett long-run variance of a series with M lags, weights 1 - j/(M+1), divisor T."""
    u = u - u.mean() if center else u
    T = len(u)
    s = u @ u / T
    for j in range(1, min(int(M), T - 1) + 1):
        s += 2 * (1 - j / (M + 1)) * (u[j:] @ u[:-j]) / T
    return s


def pca(X, k):
    """Factors (T x k, F'F/T = I), loadings (k x N), eigenvalues."""
    T = len(X)
    if T <= X.shape[1]:
        ev, V = np.linalg.eigh(X @ X.T)
        ev, V = ev[::-1], V[:, ::-1]
        f = np.sqrt(T) * V[:, :k]
    else:
        ev, V = np.linalg.eigh(X.T @ X)
        ev, V = ev[::-1], V[:, ::-1]
        f = X @ V[:, :k]
        if k:
            f = np.sqrt(T) * f / np.sqrt((f ** 2).sum(0))
    lam = f.T @ X / T
    sg = np.where(lam.sum(1) < 0, -1., 1.)
    return f * sg, lam * sg[:, None], ev


IC_NAMES = ["PCp1", "PCp2", "PCp3", "ICp1", "ICp2", "ICp3"]


def bai_ng(X, kmax):
    T, M = X.shape
    ev = np.maximum(pca(X, 0)[2], 0)
    C2, g = min(M, T), (M + T) / (M * T)
    pen = np.array([g * np.log(M * T / (M + T)), g * np.log(C2), np.log(C2) / C2])
    a = ev.sum()
    s2 = (a - ev[:kmax].sum()) / (M * T)
    R = np.empty((kmax + 1, 6))
    for k in range(kmax + 1):
        V = (a - ev[:k].sum()) / (M * T)
        R[k, :3] = V + k * s2 * pen
        R[k, 3:] = np.log(V) + k * pen
    return R, R.argmin(0)
