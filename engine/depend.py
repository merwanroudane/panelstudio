"""Cross-section dependence, slope homogeneity, causality and residual diagnostics for panels.

Developed by Dr Merwan Roudane. Conventions of xtcd2, xtcse2, xtcsdq, xthst, xtbhst, xtqsh, xtfdh, xtgrangert, xtpgc, xtpcaus, xtpdcause and xttestpanel.
Arrays: Y (T, N), X (T, N, k); missing values are allowed unless a function says otherwise.
"""
import numpy as np
from .base import CHI2, NORM, ModelError, fisher, lrvar, out, pca, syminv
from .quant import hs, qr, qvar


def ok(Y, X):
    return np.isfinite(Y) & np.isfinite(X).all(2)


def units(Y, X):
    """Complete observations of each unit: list of (rows, y, X)."""
    g = ok(Y, X)
    return [(np.flatnonzero(g[:, i]), Y[g[:, i], i], X[g[:, i], i]) for i in range(Y.shape[1])]


def bal(*A):
    for a in A:
        if not np.isfinite(a).all():
            raise ModelError("This test needs a balanced panel without missing values for the chosen variables.")


def resid(Y, X, model="fe"):
    """Residuals for the diagnostics: pooled, fe, twoway, mg (unit regressions) or cce."""
    g = ok(Y, X)
    T, N, k = X.shape
    E = np.full((T, N), np.nan)
    if model in ("mg", "cce"):
        A = np.column_stack([np.where(g, Y, np.nan)] + [np.where(g, X[:, :, j], np.nan) for j in range(k)]) if model == "cce" else None
        if model == "cce":
            A = np.column_stack([np.nanmean(A[:, j * N:(j + 1) * N], 1) for j in range(k + 1)])
        for i, (r, y, x) in enumerate(units(Y, X)):
            W = np.column_stack([np.ones(len(r)), x] + ([A[r]] if model == "cce" else []))
            if len(r) > W.shape[1]:
                E[r, i] = out(y, W)
        return E
    i, t = np.tile(np.arange(N), (T, 1))[g], np.repeat(np.arange(T), N).reshape(T, N)[g]
    y, x = Y[g], X[g]
    D = [np.ones((len(y), 1))]
    if model != "pooled":
        D = [np.eye(N)[i]] + ([np.eye(T)[t][:, 1:]] if model == "twoway" else [])
    E[g] = out(y, np.column_stack(D + [x]))
    return E


# ------------------------------------------------------------- cross-section dependence
def corr(E):
    """Pairwise correlations over common periods and the numbers of common periods."""
    g = np.isfinite(E)
    Z = np.where(g, E, 0)
    G = g.astype(float)
    n = G.T @ G
    with np.errstate(all="ignore"):
        sx, sxx, sxy = Z.T @ G, (Z ** 2).T @ G, Z.T @ Z
        c = sxy - sx * sx.T / n
        v = sxx - sx ** 2 / n
        R = c / np.sqrt(v * v.T)
    return np.where(n >= 3, R, np.nan), n


def csd(E, r=1, reps=30, seed=1, k=None):
    """Tests of cross-section independence. k: regressors of the unit equations, used for the bias-adjusted LM test."""
    R, n = corr(E)
    T, N = E.shape
    a = np.triu_indices(N, 1)
    rho, t = R[a], n[a]
    g = np.isfinite(rho)
    rho, t = rho[g], t[g]
    P = len(rho)
    two = lambda z: 2 * NORM.sf(abs(z))
    lm = (t * rho ** 2).sum()
    s = (t * rho ** 2 - 1).sum() / np.sqrt(2 * P)
    cd = (np.sqrt(t) * rho).sum() / np.sqrt(P)
    Tm = t.mean()
    rows = [["LM (Breusch and Pagan 1980)", lm, CHI2.sf(lm, P)], ["Scaled LM (Pesaran 2004)", s, two(s)], ["Bias-corrected scaled LM (Baltagi, Feng and Kao 2012)", s - N / (2 * (Tm - 1)), two(s - N / (2 * (Tm - 1)))],
            ["CD (Pesaran 2004, 2015)", cd, two(cd)]]
    rg = np.random.default_rng(seed)
    w = []
    for _ in range(max(reps, 1)):                       # random signs by unit, averaged over draws
        d = rg.choice([-1., 1.], N)
        w.append((np.sqrt(t) * rho * (d[a[0]] * d[a[1]])[g]).sum() / np.sqrt(P))
    w = np.sum(w) / np.sqrt(len(w))
    big = abs(rho) > 2 * np.sqrt(np.log(N) / Tm)
    pw = w + (np.sqrt(t) * abs(rho))[big].sum()
    rows += [["CDw (Juodis and Reese 2022)", w, two(w)], ["CDw+ (with power enhancement)", pw, two(pw)]]
    if np.isfinite(E).all() and r and r < min(N, T) - 2:
        rows.append(["CD* (Pesaran and Xie 2021)", *cdstar(E, r)])
    return dict(rows=rows, R=R, mean=rho.mean(), abs=abs(rho).mean(), n=P)


def cdstar(E, r):
    T, N = E.shape
    Z = (E - E.mean(0)) / E.std(0, ddof=1)
    f = np.linalg.eigh(Z @ Z.T)[1][:, ::-1][:, :r]
    W = np.column_stack([np.ones(T), f])
    b = np.linalg.lstsq(W, Z, rcond=None)[0]
    e = Z - W @ b
    R = np.corrcoef(e.T)
    c = np.sqrt(2 * T / (N * (N - 1))) * R[np.triu_indices(N, 1)].sum()
    b = b[1:]
    g = b / np.sqrt((b ** 2).mean(1, keepdims=True))
    s = np.sqrt((e ** 2).mean(0))
    a = 1 - (g * s).T @ (g / s).mean(1)
    th = (a ** 2).mean()
    z = (c + np.sqrt(T / 2) * (1 - th)) / th
    return z, 2 * NORM.sf(abs(z))


def exponent(E, size=.1, stand=False):
    """Exponent of cross-section dependence (Bailey, Kapetanios and Pesaran 2016) with its standard error."""
    bal(E)
    T, N = E.shape
    x = E - E.mean(0)
    x = x / x.std(0, ddof=1) if stand else x
    e = x - pca(x, 1)[0] @ pca(x, 1)[1]
    xb, eb = x.mean(1), e.mean(1)
    s2 = xb.var(ddof=1)
    if s2 <= 0:
        return dict(a=np.nan, se=np.nan, a1=np.nan, a2=np.nan)
    L = np.log(N)
    a1 = 1 + np.log(s2) / (2 * L)
    a2 = a1 - (N * ((eb - eb.mean()) ** 2).sum() / (T - 1)) / (2 * L * N * s2)
    W = np.column_stack([np.ones(T), xb])
    b = np.linalg.lstsq(W, x, rcond=None)[0]
    s = ((x - W @ b) ** 2).sum(0) / (T - 2)
    tt = abs(b[1] / np.sqrt(s / (xb @ xb)))
    o = np.argsort(-tt)
    keep = np.zeros(N, bool)
    for j, i in enumerate(o):                                # Holm-type sequence of critical values
        if tt[i] < NORM.isf(size / (N - j) / 2):
            break
        keep[i] = True
    c = np.where(keep, x, 0).sum(1) / max(keep.sum(), 1) if keep.any() else None
    th = c.var() if keep.any() else 1
    a3 = a2 - np.log(th) / (2 * L)
    z = xb / xb.std(ddof=1)
    q = (z - z.mean()) ** 2
    q = q - q.mean()
    p = int(np.ceil(T ** (1 / 3)))
    H = np.column_stack([q[p - j:T - j] for j in range(1, p + 1)])
    h = np.linalg.lstsq(H, q[p:], rcond=None)[0]
    u = q[p:] - H @ h
    v = u @ u / (T - p) / (1 - h.sum()) ** 2
    g = z @ x / (z @ z)
    g = g[np.argsort(-abs(g))][:int(np.clip(round(N ** a3), 2, N))]
    se = np.sqrt(v / T + 4 / N * N ** (1 - a3) * ((g - g.mean()) ** 2).sum() / (len(g) - 1)) / (2 * L)
    return dict(a=a3, se=se, a1=a1, a2=a2)


def exponent_res(E, size=.1, tuning=.5):
    """Exponent of cross-section dependence of residuals from the significant pairwise correlations (Bailey, Kapetanios and Pesaran 2019),
    with a standard error that leaves out one unit at a time."""
    R = corr(E)[0]
    T, N = np.isfinite(E).any(1).sum(), E.shape[1]
    if N < 4:
        raise ModelError("The exponent needs at least four units.")

    def a(R):
        n = len(R)
        A = np.abs(np.nan_to_num(R))
        A = np.where(A > NORM.ppf(1 - size / 2 / (n * (n - 1) / 2) ** tuning) / np.sqrt(T), A, 0)
        np.fill_diagonal(A, 1)
        return np.log(A.sum()) / (2 * np.log(n))
    j = np.array([a(np.delete(np.delete(R, i, 0), i, 1)) for i in range(N)])
    return dict(a=a(R), se=np.sqrt((N - 1) / N * ((j - j.mean()) ** 2).sum()))


def csdq(Y, X, taus, kind="fe", h=None):
    """Tests of no cross-section dependence in panel quantile regressions (Demetrescu, Hosseinkouchack and Rodrigues 2023)."""
    bal(Y, X)
    T, N, k = X.shape
    h = .35 * (N * T) ** -.2 if h is None else h
    rows, D = [], None
    for q in taus:
        if kind == "unit":
            U = np.column_stack([Y[:, i] - np.column_stack([np.ones(T), X[:, i]]) @ qr(np.column_stack([np.ones(T), X[:, i]]), Y[:, i], q) for i in range(N)])
        else:
            from .ipm import solve
            D = X.transpose(1, 0, 2).reshape(N * T, k)
            g = np.repeat(np.arange(N), T)
            a, b, _ = solve(Y.T.ravel(), D, g, N, q)
            U = (Y.T.ravel() - D @ b - a[g]).reshape(N, T).T
        V = U - U.mean(0)
        s = np.sqrt((V ** 2).mean(0))
        f = NORM.pdf(U / s / h).mean() / h
        C = (V.T @ V) / T / np.outer(s, s)
        c = C[np.triu_indices(N, 1)]
        a = (T * c ** 2 - 1).sum() / np.sqrt(N * (N - 1))
        w = np.sqrt(N * (N - 1) / T)
        b = a - w / np.sqrt(2) - q * (1 - q) / f ** 2 * w
        rows.append([q, a, NORM.sf(a), b, NORM.sf(b), f])
    A = np.array(rows)
    m = A[:, [1, 3]].mean(0)
    return dict(table=A, joint=[m[0], NORM.sf(m[0]), m[1], NORM.sf(m[1])], h=h)


# ------------------------------------------------------------------- slope homogeneity
def delta(Y, X, csa=None, lags=0, hac=False, kernel="bartlett", bw=None, white=False, boot=0, block=None, seed=1, cb=None, part=(), ar=False):
    """Delta and adjusted Delta tests (Pesaran and Yamagata 2008), HAC version (Blomquist and Westerlund 2013), cross-section averages partialled out, and
    block bootstrap (Blomquist and Westerlund 2016). csa: (T, m) averages. part: columns of X whose slopes may differ and are not tested.
    ar: degrees of freedom of the autoregressive version."""
    part = [j for j in range(X.shape[2]) if j in part]
    keep = [j for j in range(X.shape[2]) if j not in part]
    if not keep:
        raise ModelError("Leave at least one regressor in the test.")
    T, N, k = *Y.shape, len(keep)
    U = units(Y, X)
    A = None
    if csa is not None:
        A = np.column_stack([np.vstack([np.full((j, csa.shape[1]), np.nan), csa[:T - j]]) for j in range(lags + 1)])
    S = []
    for r, y, x in U:
        Z = np.ones((len(r), 1))
        if A is not None:
            g = np.isfinite(A[r]).all(1)
            y, x, Z = y[g], x[g], np.column_stack([Z[g], A[r][g]])
        x, Z = x[:, keep], np.column_stack([Z, x[:, part]])
        if len(y) <= Z.shape[1] + k + 1:
            raise ModelError("Too few periods for this test. Use fewer regressors, averages or lags.")
        S.append((out(y, Z), out(x, Z), Z))
    K1 = 0 if ar else S[0][2].shape[1]
    Tb = np.mean([len(s[0]) for s in S])
    G = np.array([x.T @ x for _, x, _ in S])

    def stats(ys):
        g = np.array([x.T @ y for y, (_, x, _) in zip(ys, S)])
        bf = np.linalg.solve(G.sum(0), g.sum(0))
        bi = np.array([np.linalg.solve(a, c) for a, c in zip(G, g)])
        s2 = np.array([((y - x @ bf) ** 2).sum() / (len(y) - K1) for y, (_, x, _) in zip(ys, S)])
        bw_ = np.linalg.solve((G / s2[:, None, None]).sum(0), (g / s2[:, None]).sum(0))
        d = bi - bw_
        Q = np.einsum("nj,njl,nl->", d, G / s2[:, None, None], d)
        return Q, bi, bw_, bf
    f = lambda Q, v: np.sqrt(N) * (Q / N - k) / np.sqrt(v)
    va = 2 * k * (Tb - k - K1 - 1) / (Tb - K1 + 1)
    Q, bi, bwf, bf = stats([s[0] for s in S])
    if hac:
        H, h_, L = np.zeros((k, k)), np.zeros(k), []
        for (y, x, _) in S:
            u = x * (y - x @ bf)[:, None]
            n = len(y)
            I = np.eye(k)
            if white:
                a = np.linalg.lstsq(u[:-1], u[1:], rcond=None)[0].T
                q, s, w = np.linalg.svd(a)
                a = q @ np.diag(np.minimum(s, .97)) @ w
                u = u[1:] - u[:-1] @ a.T
                I = np.linalg.inv(np.eye(k) - a)
            M = hacbw(u, kernel) if bw is None else bw
            V = I @ lr(u, M, kernel) @ I.T
            C = x.T @ x / n
            B = C @ syminv(V) @ C
            L.append((B, n, M))
            H += n * B
            h_ += C @ syminv(V) @ (x.T @ y)
        b = np.linalg.solve(H, h_)
        Qh = sum(n * (a - b) @ B @ (a - b) for a, (B, n, _) in zip(bi, L))
        z = [f(Qh, 2 * k), f(Qh, va)]
        return dict(rows=[["Delta (HAC)", z[0], 2 * NORM.sf(abs(z[0]))], ["Adjusted Delta (HAC)", z[1], 2 * NORM.sf(abs(z[1]))]], bi=bi, b=b, bw=np.mean([l[2] for l in L]))
    z = [f(Q, 2 * k), f(Q, va)]
    o = dict(rows=[["Delta", z[0], 2 * NORM.sf(abs(z[0]))], ["Adjusted Delta", z[1], 2 * NORM.sf(abs(z[1]))]], bi=bi, b=bwf, Swamy=[Q, k * (N - 1), CHI2.sf(Q, k * (N - 1))])
    if boot:
        n = len(S[0][0])
        if len({len(s[0]) for s in S}) > 1:
            raise ModelError("The block bootstrap needs a balanced panel.")
        M = max(int(2 * n ** (1 / 3)), 1) if not block else block
        E = np.array([y - x @ b for (y, x, _), b in zip(S, bi)])
        rg = np.random.default_rng(seed)
        D = np.empty(boot)
        for r in range(boot):
            ix = np.concatenate([np.arange(j, j + M) for j in rg.integers(0, n - M + 1, n // M + 1)])[:n]
            D[r] = f(stats([x @ bwf + out(e[ix], Z) for e, (_, x, Z) in zip(E, S)])[0], 2 * k)
            if cb:
                cb((r + 1) / boot)
        p = (D >= z[0]).mean()
        o["rows"] = [r + [p] for r in o["rows"]]
        o.update(dist=D, block=M)
    return o


def lr(u, M, kernel="bartlett"):
    n = len(u)
    V = u.T @ u / n
    for j in range(1, int(n - 1 if kernel == "qs" else min(M, n - 1)) + 1):
        if kernel == "qs":
            a = 6 * np.pi * j / max(M, 1e-8) / 5
            w = 3 / a ** 2 * (np.sin(a) / a - np.cos(a))
        else:
            w = 1 - j / (M + 1) if kernel == "bartlett" else 1
        g = u[j:].T @ u[:-j] / n
        V = V + w * (g + g.T)
    return V


def hacbw(u, kernel):
    n = len(u)
    if kernel == "truncated":
        return int(4 * (n / 100) ** .2)
    if kernel == "qs":
        a = b = 0
        for z in u.T:
            r = z[:-1] @ z[1:] / (z[:-1] @ z[:-1])
            s = ((z[1:] - r * z[:-1]) ** 2).mean()
            a, b = a + (2 * r * s / (1 - r) ** 4) ** 2, b + (s / (1 - r) ** 2) ** 2
        return 1.3221 * (a / b * n) ** .2
    m = int(4 * (n / 100) ** (2 / 9))                      # Newey and West (1994), sum of the moment conditions
    w = u.sum(1)
    c = [w @ w / n] + [w[j:] @ w[:-j] / n for j in range(1, m + 1)]
    s0, s1 = c[0] + 2 * sum(c[1:]), 2 * sum(j * c[j] for j in range(1, m + 1))
    return min(int(1.1447 * ((s1 / s0) ** 2 * n) ** (1 / 3)), m)


def qslope(Y, X, taus, hac=0, mean=False):
    """Slope homogeneity in quantile regressions (Galvao, Juhl, Montes-Rojas and Olmo 2017): Swamy-type S and D statistics."""
    N, k = X.shape[1:]
    U = [(y, np.column_stack([np.ones(len(y)), x])) for _, y, x in units(Y, X)]
    R = []
    for q in [*taus, None] if mean else taus:                           # None: least squares, the test at the mean
        B, W = [], []
        for y, x in U:
            n = len(y)
            if n < 2 * (k + 2):
                raise ModelError("Too few periods for unit quantile regressions.")
            if q is None:
                G = np.linalg.pinv(x.T @ x)
                b = G @ x.T @ y
                u = y - x @ b
                V = G @ lr(x * u[:, None], hac) @ G * n if hac else G * (u @ u) / (n - k - 1)
                B.append(b[1:]), W.append(np.linalg.pinv(V[1:, 1:], hermitian=True))
                continue
            b = qr(x, y, q)
            if hac:
                u = y - x @ b
                h = min(hs(n, q), .98 * q, .98 * (1 - q))
                z = (NORM.ppf(q + h) - NORM.ppf(q - h)) * min(u.std(ddof=1), np.subtract(*np.percentile(u, [75, 25])) / 1.34)
                H = np.linalg.pinv((x * (NORM.pdf(u / z) / z)[:, None]).T @ x)
                V = H @ lr(x * (q - (u < 0))[:, None], hac) @ H * n
            else:
                V = qvar(x, y, b, q)
            V = V[1:, 1:]
            B.append(b[1:]), W.append(np.linalg.pinv(V, hermitian=True))
        B, W = np.array(B), np.array(W)
        Vm = np.linalg.pinv(W.sum(0), hermitian=True)
        b = Vm @ np.einsum("njl,nl->j", W, B)
        d = B - b
        S = np.einsum("nj,njl,nl->", d, W, d)
        D = np.sqrt(N) * (S / N - k) / np.sqrt(2 * k)
        sj = np.array([((d[:, j] ** 2) / np.array([np.linalg.pinv(w)[j, j] for w in W])).sum() for j in range(k)])
        R.append(dict(tau=q, S=S, pS=CHI2.sf(S, k * (N - 1)), D=D, pD=2 * NORM.sf(abs(D)), b=b, se=np.sqrt(np.diag(Vm)), Bi=B, Sj=sj, pSj=CHI2.sf(sj, N - 1)))
    return R


# --------------------------------------------------------------------------- causality
def _lags(z, p):
    """Rows p.. of the lags 1..p of a series, one column a lag."""
    return np.column_stack([z[p - j:len(z) - j] for j in range(1, p + 1)])


def four(T, k):
    t = np.arange(1, T + 1)
    return np.column_stack([np.sin(2 * np.pi * k * t / T), np.cos(2 * np.pi * k * t / T)]) if k else np.empty((T, 0))


def _wald(y, W, j, df=True):
    """Wald statistic of the exclusion of columns j; also the sum of their coefficients."""
    Q = np.linalg.pinv(W.T @ W, hermitian=True)
    b = Q @ W.T @ y
    e = y - W @ b
    n = len(y) - W.shape[1] if df else len(y)
    V = Q[np.ix_(j, j)] * (e @ e / n)
    return float(b[j] @ np.linalg.solve(V, b[j])), b[j].sum()


def zbars(W, K, T):
    """Z-bar and Z-tilde of Dumitrescu and Hurlin (2012). T: periods used in the unit equations."""
    N = len(W)
    w = W.mean()
    a = np.sqrt(N / (2 * K)) * (w - K)
    b = np.sqrt(N / (2 * K) * (T - 2 * K - 5) / (T - K - 3)) * ((T - 2 * K - 3) / (T - 2 * K - 1) * w - K) if T > 2 * K + 5 else np.nan
    return w, a, b


def dh(y, x, K=1, k=0, crit=None, boot=0, seed=1, cb=None):
    """Dumitrescu and Hurlin (2012) test that x does not cause y. y, x: (T, N). k: Fourier frequency (0 none). crit: AIC, BIC or HQIC over lags 1..K."""
    T, N = y.shape
    F = four(T, k)
    S = []
    for i in range(N):
        g = np.flatnonzero(np.isfinite(y[:, i]) & np.isfinite(x[:, i]))
        if len(g) == 0 or g[-1] - g[0] + 1 != len(g):
            raise ModelError("Causality tests need unit series without gaps.")
        S.append((y[g, i], x[g, i], F[g]))

    def des(s, p, m=None):
        a, b, f = s
        m = p if m is None else m
        W = np.column_stack([_lags(b, p), np.ones(len(a) - p), _lags(a, p), f[p:]])
        return a[m:], W[m - p:]
    if crit:
        ic = []
        for p in range(1, K + 1):
            v = 0
            for s in S:
                a, W = des(s, p, K)
                e = out(a, W)
                n = len(a)
                v += np.log(e @ e / n) + W.shape[1] * {"AIC": 2, "BIC": np.log(n), "HQIC": 2 * np.log(np.log(n))}[crit] / n
            ic.append(v)
        K = int(np.argmin(ic)) + 1
    if min(len(s[0]) for s in S) <= 3 * K + 2 + F.shape[1]:
        raise ModelError("Too few periods for this lag length.")
    D = [des(s, K) for s in S]
    R = np.array([_wald(a, W, np.arange(K)) for a, W in D])
    Tm = np.mean([len(a) for a, _ in D])
    w, z, zt = zbars(R[:, 0], K, Tm)
    o = dict(W=w, z=z, p=2 * NORM.sf(abs(z)), zt=zt, pt=2 * NORM.sf(abs(zt)), K=K, k=k, units=R, up=CHI2.sf(R[:, 0], K))
    if boot:
        if len({len(a) for a, _ in D}) > 1:
            raise ModelError("The bootstrap needs a balanced panel.")
        n = len(D[0][0])
        P = [(W[:, K:] @ np.linalg.lstsq(W[:, K:], a, rcond=None)[0], out(a, W[:, K:])) for a, W in D]
        Ws = np.array([W for _, W in D])
        Q = np.linalg.pinv(np.swapaxes(Ws, 1, 2) @ Ws)
        Vi = np.linalg.inv(Q[:, :K, :K])
        # recursive resampling under the null with common dates
        co = [np.linalg.lstsq(W[:, K:], a, rcond=None)[0] for a, W in D]
        rg = np.random.default_rng(seed)
        B = np.empty(boot)
        E = np.array([e - e.mean() for _, e in P])
        for b in range(boot):
            ix = rg.integers(0, n, n)
            wb = np.empty(N)
            for i in range(N):
                a, W = D[i]
                c = co[i]
                e = E[i][ix]
                h = list(S[i][0][:K])
                d = c[0] + W[:, 2 * K + 1:] @ c[K + 1:]
                for t in range(n):
                    h.append(d[t] + sum(c[j] * h[-j] for j in range(1, K + 1)) + e[t])
                h = np.array(h)
                Wn = W.copy()
                Wn[:, K + 1:2 * K + 1] = _lags(h, K)
                wb[i] = _wald(h[K:], Wn, np.arange(K))[0]
            B[b] = zbars(wb, K, Tm)[1]
            if cb:
                cb((b + 1) / boot)
        o.update(pb=(abs(B) >= abs(z)).mean(), dist=B, cv=np.quantile(abs(B), [.9, .95, .99]))
    return o


def kselect(y, x, K=1, kmax=3, frac=False):
    """Fourier frequency with the smallest pooled sum of squared residuals: rows (k, SSR)."""
    T, N = y.shape
    R = []
    for k in np.arange(.1, kmax + 1e-9, .1) if frac else range(1, int(kmax) + 1):
        F = four(T, k)
        A, B = [], []
        for i in range(N):
            W = np.column_stack([_lags(y[:, i], K), _lags(x[:, i], K), F[K:]])
            g = np.isfinite(W).all(1) & np.isfinite(y[K:, i])
            A.append(y[K:, i][g]), B.append(W[g])
        a, W = np.concatenate(A), np.vstack(B)
        e = out(a, np.column_stack([np.ones(len(a)), W]))
        R.append([k, e @ e])
    return np.array(R)


def jks(y, X, K=1, select=False, het=True, dfc=True):
    """Half-panel jackknife Wald test (Juodis, Karavias and Sarafidis 2021). X: (T, N, k)."""
    bal(y, X)
    T, N, k = X.shape

    def parts(p):
        L = []
        for i in range(N):
            L.append((y[p:, i], np.column_stack([_lags(X[:, i, j], p) for j in range(k)]), np.column_stack([np.ones(T - p), _lags(y[:, i], p)])))
        return L

    def fit(L, s):
        A, b, r = 0, 0, 0
        for a, x, z in L:
            Mx, My = out(x[s], z[s]), out(a[s], z[s])
            A, b = A + Mx.T @ Mx, b + Mx.T @ My
            c = np.linalg.lstsq(Mx, My, rcond=None)[0]
            r += ((My - Mx @ c) ** 2).sum()
        return np.linalg.solve(A, b), A, r
    ic = None
    if select:
        ic = []
        for p in range(1, K + 1):
            n = N * (T - 1 - 2 * p)
            ic.append([p, n * np.log(fit(parts(p), slice(None))[2] / n) + p * np.log(n)])
        ic = np.array(ic)
        K = int(ic[ic[:, 1].argmin(), 0])
    L = parts(K)
    n = T - K
    m = T // 2 - K                                        # each half keeps its own initial observations
    if m <= 1 + K + K * k:
        raise ModelError("Too few periods for the half-panel jackknife with these lags.")
    b, A, _ = fit(L, slice(None))
    bj = 2 * b - (fit(L, slice(0, m))[0] + fit(L, slice(T // 2, None))[0]) / 2
    J, s = 0, 0
    for a, x, z in L:
        e = out(a - x @ b, z)
        g = out(x, z).T @ e
        J, s = J + np.outer(g, g), s + e @ e
    Q = np.linalg.inv(A)
    d = N * T - N * (1 + K) - K * k if dfc else N * T
    V = Q @ J @ Q * (N * T / d) if het else Q * s / d
    W = bj @ np.linalg.solve(V, bj)
    R = np.kron(np.eye(k), np.ones(K))
    return dict(W=W, df=K * k, p=CHI2.sf(W, K * k), b=bj, se=np.sqrt(np.diag(V)), V=V, sum=R @ bj, sumse=np.sqrt(np.diag(R @ V @ R.T)), K=K, ic=ic)


def _ty(Z, e, c, p, dm, det, F):
    """Lag-augmented design of one unit: dependent variable, regressors with the tested lags first."""
    q = p + dm
    n = len(Z) - q
    A = [Z[q - j:len(Z) - j, c][:, None] for j in range(1, p + 1)] + [Z[q - j:len(Z) - j, c][:, None] for j in range(p + 1, q + 1)]
    A += [np.delete(Z[q - j:len(Z) - j], c, 1) for j in range(1, q + 1)]
    return Z[q:, e], np.column_stack(A + [np.ones(n)] + ([np.arange(n)] if det else []) + [F[q:]])


def ty(Z, e, c, pmax=3, dmax=1, crit="BIC", k=0, det=False, boot=0, sync=True, seed=1, cb=None):
    """Lag-augmented (Toda-Yamamoto) causality in each unit combined by the Fisher statistic (Emirmahmutoglu and Kose 2011), from c to e.

    Z: (T, N, m). k: 0, a Fourier frequency, or 'auto' to choose 1..3 in each unit (Yilanci and Gorus 2020). sync: resample the same dates in all units."""
    bal(Z)
    T, N, m = Z.shape
    D, inf = [], []
    for i in range(N):
        best = None
        for f in (range(1, 4) if k == "auto" else [k]):
            F = four(T, f)
            for p in range(1, pmax + 1):
                if k == "auto":
                    y, W = _ty(Z[:, i], e, c, p, dmax, det, F)
                    s = pmax - p
                    u = out(y[s:], W[s:])
                    n = len(u)
                    v = np.log(u @ u / n) + W.shape[1] * (np.log(n) if crit == "BIC" else 2) / n
                else:
                    zi = Z[:, i]
                    A = np.column_stack([zi[pmax - j:T - j] for j in range(1, p + 1)] + [np.ones(T - pmax)] + ([np.arange(T - pmax)] if det else []) + [F[pmax:]])
                    u = out(zi[pmax:], A)
                    n = len(u)
                    v = np.linalg.slogdet(u.T @ u / n)[1] + m * m * p * (np.log(n) if crit == "BIC" else 2) / n
                if best is None or v < best[0]:
                    best = v, p, f
        _, p, f = best
        y, W = _ty(Z[:, i], e, c, p, dmax, det, four(T, f))
        if len(y) <= W.shape[1] + 2:
            raise ModelError("Too few periods for these lags. Choose a smaller maximum lag.")
        D.append((y, W, p))
        w, s = _wald(y, W, np.arange(p))
        inf.append([p, f, w, CHI2.sf(w, p), s])
    I = np.array(inf)
    st = fisher(I[:, 3])
    o = dict(F=st[0], p=st[1], Pm=st[6], pm=st[7], units=I, stats=st)
    if boot:
        rg = np.random.default_rng(seed)
        H, B, U = [], np.empty(boot), np.zeros(N)
        for y, W, p in D:
            W0 = W[:, p:]
            b = np.linalg.lstsq(W0, y, rcond=None)[0]
            u = y - W0 @ b
            u = (u - u.mean()) * np.sqrt(len(y) / max(len(y) - W0.shape[1], 1))
            Q = np.linalg.pinv(W.T @ W, hermitian=True)
            H.append((W0 @ b, u, W, Q @ W.T, np.linalg.inv(Q[:p, :p]), p))
        for r in range(boot):
            ord_ = rg.integers(0, T, T)
            pv = np.empty(N)
            for i, (f, u, W, P, Vi, p) in enumerate(H):
                n = len(u)
                a = f + u[(ord_ if sync else rg.integers(0, T, T))[-n:] % n]
                b = P @ a
                s = a - W @ b
                w = b[:p] @ Vi @ b[:p] / (s @ s / (n - W.shape[1]))
                pv[i] = CHI2.sf(w, p)
                U[i] += w >= I[i, 2]
            B[r] = -2 * np.log(np.maximum(pv, 1e-300)).sum()
            if cb:
                cb((r + 1) / boot)
        o.update(pb=(B >= st[0]).mean(), cv=np.quantile(B, [.9, .95, .99]), dist=B, ub=U / boot)
    return o


def konya(y, x, pmax=3, crit="BIC", boot=499, seed=1, cb=None):
    """SUR Wald tests by unit with bootstrap critical values (Konya 2006) that x does not cause y."""
    bal(y, x)
    T, N = y.shape

    def ols(p, m):
        E, W = [], []
        for i in range(N):
            w = np.column_stack([_lags(x[:, i], p), np.ones(T - p), _lags(y[:, i], p)])[m - p:]
            W.append(w), E.append(out(y[m:, i], w))
        return np.column_stack(E), W
    v = []
    for p in range(1, pmax + 1):
        E = ols(p, pmax)[0]
        n = len(E)
        if n <= N:
            raise ModelError("The SUR test needs more periods than units.")
        v.append(np.linalg.slogdet(E.T @ E / n)[1] + N * (1 + 2 * p) * (np.log(n) if crit == "BIC" else 2) / n)
    p = int(np.argmin(v)) + 1
    _, W = ols(p, p)
    n, k = W[0].shape
    A = np.array(W)
    C = np.einsum("itk,jtl->ijkl", A, A)
    P = [np.linalg.pinv(w) for w in W]

    def wald(Yb):
        E = np.column_stack([Yb[:, i] - W[i] @ (P[i] @ Yb[:, i]) for i in range(N)])
        O = np.linalg.inv(E.T @ E / n)
        V = np.linalg.inv((O[:, :, None, None] * C).transpose(0, 2, 1, 3).reshape(N * k, N * k))
        b = V @ np.einsum("itk,ti->ik", A, Yb @ O).ravel()
        return np.array([b[i * k:i * k + p] @ np.linalg.solve(V[i * k:i * k + p, i * k:i * k + p], b[i * k:i * k + p]) for i in range(N)]), b.reshape(N, k)[:, :p].sum(1)
    w, s = wald(y[p:])
    H = [np.linalg.lstsq(a[:, p:], y[p:, i], rcond=None)[0] for i, a in enumerate(W)]
    F = np.column_stack([W[i][:, p:] @ H[i] for i in range(N)])
    U = y[p:] - F
    U = U - U.mean(0)
    rg = np.random.default_rng(seed)
    B = np.empty((boot, N))
    for r in range(boot):
        B[r] = wald(F + U[rg.integers(0, n, n)])[0]
        if cb:
            cb((r + 1) / boot)
    return dict(W=w, sum=s, cv=np.quantile(B, [.9, .95, .99], axis=0).T, p=(B >= w).mean(0), K=p)


def pqc(y, x, taus, p=1, crit=None, boot=199, seed=1, cb=None):
    """Panel quantile causality with fixed effects: Wald statistic and residual-bootstrap p-value at each quantile, and the sup-Wald statistic."""
    T, N = y.shape

    def stack(q, m):
        A, B, I = [], [], []
        for i in range(N):
            W = np.column_stack([_lags(x[:, i], q), _lags(y[:, i], q)])[m - q:]
            a = y[m:, i]
            g = np.isfinite(W).all(1) & np.isfinite(a)
            A.append(a[g]), B.append(W[g]), I.extend([i] * int(g.sum()))
        return np.concatenate(A), np.column_stack([np.vstack(B), np.eye(N)[I]])
    if crit:
        v = []
        for q in range(1, p + 1):
            a, W = stack(q, p)
            e = out(a, W)
            v.append(np.log(e @ e / len(a)) + W.shape[1] * (np.log(len(a)) if crit == "BIC" else 2) / len(a))
        p = int(np.argmin(v)) + 1
    a, W = stack(p, p)
    n, K = W.shape
    Q = np.linalg.pinv(W.T @ W, hermitian=True)
    from .ipm import solve
    ka = K - N
    gi = W[:, ka:].argmax(1)

    def fit(Z, z, q):
        """Slopes and fitted values with unit effects."""
        al, b, _ = solve(z, Z, gi, N, q)
        return b, Z @ b + al[gi]

    def wald(z, q):
        b, v = fit(W[:, :ka], z, q)
        u = z - v
        h = min(hs(n, q), .98 * q, .98 * (1 - q))
        s = (np.quantile(u, q + h) - np.quantile(u, q - h)) / (2 * h)
        return b[:p] @ np.linalg.solve(Q[:p, :p] * q * (1 - q) * s * s, b[:p]), b[:p].sum(), np.sqrt(max(np.ones(p) @ Q[:p, :p] @ np.ones(p), 0) * q * (1 - q)) * s
    rg = np.random.default_rng(seed)
    R = []
    for j, q in enumerate(taus):
        w, s, se = wald(a, q)
        f = fit(W[:, p:ka], a, q)[1]
        u = a - f
        c = 0
        for r in range(boot):
            c += wald(f + u[rg.integers(0, n, n)], q)[0] >= w
            if cb and r % 10 == 0:
                cb((j + (r + 1) / boot) / len(taus))
        R.append([q, s, se, w, CHI2.sf(w, p), c / boot if boot else np.nan])
    R = np.array(R)
    cv = {1: (13.01, 9.84, 8.19), 2: (16.30, 12.77, 11.05)}.get(p, (19.21, 15.28, 13.49))
    return dict(table=R, sup=R[:, 3].max(), cv=cv, K=p)


def defactor(Z, how="panic", kmax=5, trend=False):
    """Cumulated idiosyncratic components of (T, N, m) data: principal components ('panic') or cross-section averages ('ca')."""
    from .unitroot import nfac
    bal(Z)
    T, N, m = Z.shape
    z = np.diff(Z, axis=0)
    z = z - z.mean(0) if trend else z
    w = z.reshape(T - 1, N * m)
    if how == "ca":
        f = z.mean(1)
        k = m
    else:
        k = nfac(w, min(kmax, min(w.shape) - 1))
        f = pca(w, k)[0] if k else np.empty((T - 1, 0))
    return np.cumsum(out(w, f), 0).reshape(T - 1, N, m), k


# ------------------------------------------------------------------ residual diagnostics
def diag(Y, X, model="fe", lags=2, reps=199, seed=1):
    """Heteroskedasticity, serial correlation, normality, functional form and collinearity of a panel regression."""
    E = resid(Y, X, model)
    g = np.isfinite(E)
    T, N, k = X.shape
    x = X - np.nanmean(np.where(ok(Y, X)[:, :, None], X, np.nan), 0) if model != "pooled" else X
    e, W = E[g], np.column_stack([np.ones(g.sum()), X[g]])
    n = len(e)
    R = []
    v = e ** 2 / (e @ e / n)
    f = v - out(v, W)
    bp = ((f - f.mean()) ** 2).sum() / 2
    r2 = 1 - (out(e ** 2, W) ** 2).sum() / ((e ** 2 - (e ** 2).mean()) ** 2).sum()
    R.append(["Heteroskedasticity", "Breusch-Pagan LM", bp, k, CHI2.sf(bp, k)])
    R.append(["Heteroskedasticity", "Koenker studentised LM", n * r2, k, CHI2.sf(n * r2, k)])
    s2 = np.array([np.nanmean(E[:, i] ** 2) for i in range(N)])
    ti = g.sum(0)
    vi = np.array([((E[g[:, i], i] ** 2 - s2[i]) ** 2).sum() / (ti[i] * (ti[i] - 1)) for i in range(N)])
    s = e @ e / n
    w = ((s2 - s) ** 2 / vi).sum()
    R.append(["Groupwise heteroskedasticity", "Modified Wald (Greene)", w, N, CHI2.sf(w, N)])
    # serial correlation: sums of cross products by unit
    Z = np.where(g, E, 0)
    S = np.array([(Z[j:] * Z[:-j]).sum(0) for j in range(1, lags + 1)])
    d = (np.where(g[1:], Z[:-1], 0) ** 2).sum()
    bl = S[0].sum() ** 2 / (d * s)
    R.append(["Serial correlation", "Baltagi-Li LM", bl, 1, CHI2.sf(bl, 1)])
    w = wooldridge(Y, X)
    z = S[0].sum() ** 2 / (S[0] ** 2).sum()
    R.append(["Serial correlation", "Robust LM (Born-Breitung, Wooldridge)", z, 1, CHI2.sf(z, 1)])
    R.append(["Serial correlation", "Wooldridge first-difference F", w[0], N - 1, w[1]])
    c = S.sum(1) ** 2 / (S ** 2).sum(1)
    R.append([f"Serial correlation up to {lags}", "Robust portmanteau (Chen 2022)", c.sum(), lags, CHI2.sf(c.sum(), lags)])
    u = (e - e.mean()) / e.std()
    jb = n / 6 * ((u ** 3).mean() ** 2 + ((u ** 4).mean() - 3) ** 2 / 4)
    R.append(["Normality", "Jarque-Bera", jb, 2, CHI2.sf(jb, 2)])
    b = np.linalg.lstsq(np.column_stack([x[g], np.ones(n)]), (Y - np.nanmean(np.where(g, Y, np.nan), 0) if model != "pooled" else Y)[g], rcond=None)[0]
    h = np.where(g, X @ b[:k], np.nan)
    P = np.stack([h ** 2, h ** 3], 2)
    P = P / np.nanstd(P, (0, 1))
    X2 = np.concatenate([X, P], 2)
    E2 = resid(Y, X2, "pooled" if model == "pooled" else "twoway" if model == "twoway" else "fe")
    E1 = E if model in ("pooled", "fe", "twoway") else resid(Y, X, "fe")
    r1, r2_ = np.nansum(E1 ** 2), np.nansum(E2 ** 2)
    df2 = n - k - 2 - (1 if model == "pooled" else N)
    F = (r1 - r2_) / 2 / (r2_ / df2)
    from scipy.stats import f as Fd
    R.append(["Functional form", "RESET F (squares and cubes)", F, 2, Fd.sf(F, 2, df2)])
    if reps and n <= 2500:
        j, pj = kernel_form(e, X[g], reps, seed)
        R.append(["Functional form", "Lin-Li-Sun kernel test (bootstrap)", j, np.nan, pj])
    C = np.atleast_2d(np.corrcoef(x[g].T))
    return dict(rows=R, vif=np.diag(np.linalg.pinv(C)), E=E, rho=S[0].sum() / (e @ e))


def wooldridge(Y, X):
    """F test of no first-order serial correlation from first differences, with unit-clustered covariance."""
    g = ok(Y, X)
    N = Y.shape[1]
    dY, dX = np.diff(Y, axis=0), np.diff(X, axis=0)
    h = g[1:] & g[:-1]
    b = np.linalg.lstsq(dX[h], dY[h], rcond=None)[0]
    e = np.where(h, dY - np.where(h[:, :, None], dX, 0) @ b, np.nan)
    a, c = e[1:], e[:-1]
    m = np.isfinite(a) & np.isfinite(c)
    a, c = np.where(m, a, 0), np.where(m, c, 0)
    q = (c * c).sum()
    r = (a * c).sum() / q
    s = ((a - r * c) * c).sum(0)
    n = m.sum()
    V = (s @ s) / q ** 2 * N / (N - 1) * (n - 1) / (n - 1)
    F = (r + .5) ** 2 / V
    from scipy.stats import f as Fd
    return F, Fd.sf(F, 1, N - 1), r


def kernel_form(e, X, reps, seed):
    n, p = X.shape
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    h = n ** (-1 / (4 + p))
    a = (Z ** 2).sum(1)
    K = np.exp(-.5 * np.maximum(a[:, None] + a - 2 * Z @ Z.T, 0) / h ** 2)
    np.fill_diagonal(K, 0)
    K2 = K ** 2
    v = np.sqrt(2 * (e ** 2) @ K2 @ (e ** 2))                       # sign changes leave the variance unchanged
    j = e @ K @ e / v
    B = e * np.random.default_rng(seed).choice([-1., 1.], (reps, n))
    return j, (1 + (((B @ K) * B).sum(1) / v >= j).sum()) / (reps + 1)


def unitdiag(E, lags=2):
    """Residual diagnostics by unit: Durbin-Watson, Ljung-Box, ARCH(1) and Jarque-Bera with p-values."""
    R = []
    for u in E.T:
        u = u[np.isfinite(u)]
        n = len(u)
        if n < lags + 5:
            R.append([np.nan] * 7)
            continue
        u = u - u.mean()
        s = u @ u
        r = np.array([u[j:] @ u[:-j] / s for j in range(1, lags + 1)])
        q = n * (n + 2) * (r ** 2 / (n - np.arange(1, lags + 1))).sum()
        w = u ** 2
        e = out(w[1:], np.column_stack([np.ones(n - 1), w[:-1]]))
        a = (n - 1) * (1 - e @ e / ((w[1:] - w[1:].mean()) ** 2).sum())
        z = u / u.std()
        j = n / 6 * ((z ** 3).mean() ** 2 + ((z ** 4).mean() - 3) ** 2 / 4)
        R.append([(np.diff(u) ** 2).sum() / s, q, CHI2.sf(q, lags), a, CHI2.sf(a, 1), j, CHI2.sf(j, 2)])
    return np.array(R)


def breaks(Y, X, trim=.15, model="constant"):
    """Largest Wald statistic of one level break in each unit equation: statistic, position, with the 10, 5 and 1 per cent values 7.12, 8.68, 12.16."""
    R = []
    for r, y, x in units(Y, X):
        n = len(y)
        W = np.column_stack([np.ones(n), x] + ([np.arange(n)] if model == "trend" else []))
        s0 = (out(y, W) ** 2).sum()
        b = [(None, -1)]
        for t in range(max(int(trim * n), 2), min(int((1 - trim) * n), n - 2) + 1):
            s1 = (out(y, np.column_stack([W, np.arange(n) >= t])) ** 2).sum()
            f = (s0 - s1) / (s1 / (n - W.shape[1] - 1))
            if f > b[0][1]:
                b = [(r[t], f)]
        R.append([b[0][1], b[0][0]])
    return np.array(R, float)


def stability(E):
    """CUSUM and CUSUM of squares of the residuals of each unit (Ploberger and Kramer 1992): sup of a Brownian bridge.
    E: T x N, NaN where missing. Returns the statistics and p-values (N x 4) and the two paths (T x N)."""
    T, N = E.shape
    out, P, Q = np.full((N, 4), np.nan), np.full((T, N), np.nan), np.full((T, N), np.nan)
    j = np.arange(1, 101)
    pv = lambda x: 1. if x < .3 else float(np.clip(2 * np.sum((-1.) ** (j + 1) * np.exp(-2 * j ** 2 * x ** 2)), 0, 1))
    for i in range(N):
        g = np.isfinite(E[:, i])
        n = g.sum()
        if n < 10:
            continue
        e = E[g, i] - E[g, i].mean()
        w = e ** 2 - (e ** 2).mean()
        for a, H, c in ((e, P, 0), (w, Q, 2)):
            sd = a.std()
            if sd > 0:
                b = np.cumsum(a) / (sd * np.sqrt(n))
                H[g, i] = b
                out[i, c] = abs(b).max()
                out[i, c + 1] = pv(out[i, c])
    return out, P, Q
