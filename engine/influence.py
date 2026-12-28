"""Outlying observations, influential units and estimators that resist them.

Developed by Dr Merwan Roudane.
"""
import numpy as np
from scipy import stats
from .base import ModelError, indep
from .lin import Res, gsum, gmean, absorb, crude, fedof
from .tests import _ls, one


def design(S, y, X, model="fe"):
    """Transformed outcome and regressors, hat values with the absorbed effects, residual degrees of freedom."""
    if model in ("fe", "two"):
        G = [S.id] + ([S.t] if model == "two" else [])
        A = absorb(np.column_stack([y, X]), G)
        a, W = A[:, 0], A[:, 1:]
        add = 1 / S.Ti[S.id] + (1 / np.bincount(S.t)[S.t] - 1 / S.n if model == "two" else 0)
        lost = fedof(G)
    else:
        a, W, add, lost = y, np.column_stack([X, one(S)]), 0., 0
    j = indep(W)
    W = W[:, j]
    P = np.linalg.inv(W.T @ W)
    b = P @ W.T @ a
    e = a - W @ b
    h = np.clip(((W @ P) * W).sum(1) + add, 0, 1 - 1e-9)
    return a, W, P, b, e, h, S.n - W.shape[1] - lost, j


def observations(S, y, X, names, model="fe"):
    """Residual, leverage and deletion measures of every row."""
    a, W, P, b, e, h, df, j = design(S, y, X, model)
    s2 = e @ e / df
    r = e / np.sqrt(s2 * (1 - h))
    si = np.maximum((df * s2 - e * e / (1 - h)) / max(df - 1, 1), 1e-300)
    t = e / np.sqrt(si * (1 - h))
    k = W.shape[1]
    # influence on the slopes: the part of the leverage that comes from the unit and period dummies is left out
    hs = np.einsum("ij,jk,ik->i", W, P, W)
    cook = r * r * hs / (1 - h) / k
    dff = t * np.sqrt(hs / (1 - h))
    dfb = (W @ P) * (e / (1 - h))[:, None] / np.sqrt(si[:, None] * np.diag(P)[None])
    cov = (si / s2) ** k * (1 - h + hs) / (1 - h)
    nm = [names[i] if i < len(names) else "Constant" for i in j]
    n = S.n
    p = np.minimum(1, 2 * stats.t.sf(np.abs(t), max(df - 1, 1)) * n)
    lim = dict(student=2., cook=4 / n, dffits=2 * np.sqrt(k / n), dfbeta=2 / np.sqrt(n), leverage=2 * h.mean(), cov=3 * k / n)
    return dict(e=e, h=h, r=r, t=t, cook=cook, dffits=dff, dfbeta=dfb, names=nm, cov=cov, bonf=p, limits=lim, df=df, s2=s2)


def units(S, y, X, names, model="fe"):
    """Delete one unit at a time."""
    a, W, P, b, e, h, df, j = design(S, y, X, model)
    k = W.shape[1]
    s2 = e @ e / df
    nm = [names[i] if i < len(names) else "Constant" for i in j]
    st = np.r_[0, np.cumsum(S.Ti)]
    B, D, L = np.zeros((S.N, k)), np.zeros(S.N), np.zeros(S.N)
    A = W.T @ W
    M = {}
    for i in range(S.N):
        s = slice(st[i], st[i + 1])
        Wi = W[s]
        try:
            d = np.linalg.solve(A - Wi.T @ Wi, Wi.T @ e[s])
        except np.linalg.LinAlgError:
            d = np.full(k, np.nan)
        B[i] = b - d
        D[i] = d @ A @ d / (s2 * k)
        L[i] = h[s].mean()
    V = P @ crude(W * e[:, None], S.id) @ P * S.N / (S.N - 1)
    rs = e * e / (e @ e)
    return dict(b=b, B=B, names=nm, D=D, lev=L, dfbeta=(b - B) / np.sqrt(np.diag(V)), se=np.sqrt(np.diag(V)), rss=np.bincount(S.id, rs))


def leverage_plot(S, y, X):
    """Mean leverage and mean normalised squared residual of each unit, within transformation with the grand mean added back."""
    Z = np.column_stack([X, one(S)])
    q = lambda a: a - gmean(a, S.id) + a.mean(0)
    a, W = q(y), q(Z)
    P = np.linalg.pinv(W.T @ W, hermitian=True)
    b = P @ W.T @ a
    e = a - W @ b
    h = ((W @ P) * W).sum(1)
    r = e * e / (e @ e)
    m = lambda v: np.bincount(S.id, v) / S.Ti
    n = S.n
    return dict(lev=m(h), res=m(r), hrow=h, rrow=r, clev=2 * Z.shape[1] / n, cres=2 / n)


def joint(S, y, X):
    """Joint and conditional influence of pairs of units (Polselli): C, K, conditional C and M."""
    Z = np.column_stack([X, one(S)])
    q = lambda a: a - gmean(a, S.id) + a.mean(0)
    a, W = q(y), q(Z)
    A = W.T @ W
    P = np.linalg.pinv(A, hermitian=True)
    b = P @ W.T @ a
    e = a - W @ b
    k0 = X.shape[1] + 1
    k0 = X.shape[1]
    s2 = e @ e / (S.n - S.N - k0)
    st = np.r_[0, np.cumsum(S.Ti)]
    N, k = S.N, Z.shape[1]
    if N > 400:
        raise ModelError("Pairs of units are examined with up to 400 units. Restrict the sample.")
    G = np.stack([W[st[i]:st[i + 1]].T @ W[st[i]:st[i + 1]] for i in range(N)])
    g = np.stack([W[st[i]:st[i + 1]].T @ e[st[i]:st[i + 1]] for i in range(N)])
    d1 = np.linalg.solve(A - G, g[..., None])[..., 0]                    # b - b(i)
    c1 = np.einsum("nj,jl,nl->n", d1, A, d1) / (s2 * k0)
    C, cC = np.diag(c1).copy(), np.zeros((N, N))
    for i in range(N):
        D = np.linalg.solve(A - G[i] - G, (g[i] + g)[..., None])[..., 0]    # b - b(ij)
        c = np.einsum("nj,jl,nl->n", D, A, D) / (s2 * k0)
        f = D - d1                                                    # b(j) - b(ij)
        v = np.einsum("nj,njl,nl->n", f, A - G, f) / (s2 * k0)
        o = np.arange(N) != i
        C[i, o], cC[i, o] = c[o], v[o]
    K, M = C / c1[:, None], cC / c1[:, None]
    np.fill_diagonal(K, np.nan)
    np.fill_diagonal(M, np.nan)
    return dict(C=C, K=K, cC=cC, M=M, limC=4 / N, limF=float(stats.f.ppf(.5, k, max(S.n - N - k0, 1))), limK=float(np.nanpercentile(K, 99)), limM=1.)


def vsom(S, y, X, names, model="fe", alpha=.05, reps=1000, seed=1):
    """Variance shift outlier model: rows whose variance is inflated keep a smaller weight."""
    a, W, P, b, e, h, df, j = design(S, y, X, model)
    s2 = e @ e / df
    t2 = e * e / (s2 * (1 - h))
    r = np.random.default_rng(seed)
    G = [S.id] + ([S.t] if model == "two" else []) if model in ("fe", "two") else None
    mx = []
    B = max(1, int(4e6 / S.n))
    left = reps
    while left > 0:
        m = min(B, left)
        z = r.normal(size=(S.n, m))
        z = absorb(z, G) if G else z
        z = z - W @ (P @ (W.T @ z))
        mx.append((z ** 2 / ((z ** 2).sum(0) / df) / (1 - h)[:, None]).max(0))
        left -= m
    cut = float(np.quantile(np.concatenate(mx), 1 - alpha))
    psi = np.zeros(S.n)
    o = (t2 > cut) & (t2 > 1)
    d = df - t2
    psi[o] = np.where(d[o] > 0, df * (t2[o] - 1) / (np.maximum(d[o], 1e-9) * (1 - h[o])), 1e6)
    w = 1 / (1 + psi)
    Pw = np.linalg.inv(W.T @ (W * w[:, None]))
    bw = Pw @ W.T @ (w * a)
    u = a - W @ bw
    s2w = float((w * u * u).sum() / df)
    nm = [names[i] if i < len(names) else "Constant" for i in j]
    return dict(base=Res(nm, b, s2 * P, df, n=S.n, dropped=[]), fit=Res(nm, bw, s2w * Pw, df, n=S.n, dropped=[]), t2=t2, psi=psi, w=w, cut=cut, out=o, e=e, u=u)


def wle(S, y, X, names, model="fe", bw=.5, start=None):
    """Weighted likelihood with Hellinger residual adjustment (Markatou, Basu and Lindsay 1998) on the transformed data."""
    from . import flex, static
    if model == "re":
        r = static.random(S, y, X, names, vce="iid")
        c = 1 - np.sqrt(r.sigma_e ** 2 / (S.Ti * r.sigma_u ** 2 + r.sigma_e ** 2))
        q = lambda z: z - (c[S.id] * gmean(z, S.id).T).T
        a, W = q(y), np.column_stack([q(X), q(np.ones(S.n))])
        nm, lost = list(names) + ["Constant"], 0
    else:
        a, W, P, b, e, h, df, j = design(S, y, X, model)
        nm = [names[i] if i < len(names) else "Constant" for i in j]
        lost = S.n - df - W.shape[1]
    if start is None:                                # least absolute deviations as the starting point
        from .qreg import rq
        b = np.asarray(rq(W, a, .5)).ravel()[:W.shape[1]]
    else:
        b = start
    e = a - W @ b
    s = np.median(np.abs(e - np.median(e))) / .6745
    if s <= 0:
        raise ModelError("More than half of the residuals are zero.")
    for it in range(300):
        e = a - W @ b
        g = np.linspace(e.min() - 3 * s, e.max() + 3 * s, 2048)
        H = bw * s
        f = np.zeros(len(g))
        for z in np.array_split(e, max(1, len(e) // 4000)):
            f += np.exp(-.5 * ((g[:, None] - z) / H) ** 2).sum(1)
        f = np.interp(e, g, f / (len(e) * H * np.sqrt(2 * np.pi)))
        m = stats.norm.pdf(e, 0, np.sqrt(s ** 2 + H ** 2))
        d = f / np.maximum(m, 1e-300)
        w = np.clip((2 * (np.sqrt(d) - 1) + 1) / np.maximum(d, 1e-300), 0, 1)
        P = np.linalg.inv(W.T @ (W * w[:, None]))
        n = P @ W.T @ (w * a)
        done = np.abs(n - b).max() < 1e-9 * (1 + np.abs(b).max())
        b = n
        e = a - W @ b
        s = np.sqrt((w * e * e).sum() / max(w.sum() - W.shape[1] - lost * w.mean(), 1))
        if done:
            break
    V = P @ crude(W * (w * e)[:, None], S.id) @ P * S.N / (S.N - 1)
    r = Res(nm, b, V, S.N - 1, n=S.n, dropped=[], w=w, scale0=s)
    return r


def loss(S, x, base=None, q=-.5, rule="tukey", c=1.5, signed=False):
    """Loss-function rule of Coleman and Bryan for changes of a variable, or for two versions of it."""
    if base is None:
        j = S.lagrow(1)
        B = np.where(j >= 0, x[j], np.nan)
    else:
        B = base
    pos = np.nanmin(x) >= 0 and np.nanmin(B) >= 0
    d = np.abs(x - B)
    with np.errstate(all="ignore"):
        L = d * (np.abs(B) if pos else np.abs(x) + np.abs(B)) ** q
    L = np.where(d == 0, 0, L)
    L = np.where(np.isfinite(L), L, np.nan)
    V = np.sign(x - B) * L if signed else L
    g = V[np.isfinite(V)]
    if len(g) < 5:
        raise ModelError("There are too few changes to judge.")
    a, b = np.percentile(g, [25, 75])
    if rule == "tukey":
        hi, lo = b + c * (b - a), a - c * (b - a) if signed else -np.inf
    else:
        hi, lo = np.quantile(g, c), np.quantile(g, 1 - c) if signed else -np.inf
    return dict(loss=V, hi=float(hi), lo=float(lo), out=(V > hi) | (V < lo), base=B, positive=bool(pos))
