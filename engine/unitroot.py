"""Panel unit-root and stationarity tests.

Developed by Dr Merwan Roudane. Conventions of xtunitroot, xtcips, xtcipsm, xtpqroot, xtpanic, xtfpanic, xtpkpss, xturcoint and xtmixedroot.
"""
import json
import pathlib
import numpy as np
from statsmodels.tsa.adfvalues import mackinnonp
from .nbx import jit
from .qreg import rq
from .base import CHI2, NORM, ModelError, fisher, lrvar, out, pca

TAB = json.loads((pathlib.Path(__file__).parent / "tables.json").read_text())
GT = np.array([10, 15, 20, 30, 50, 70, 100, 200.])
DET = {"n": "No constant", "c": "Constant", "t": "Constant and trend"}


def det(d, t):
    t = np.asarray(t, float)
    return np.column_stack(([np.ones(len(t))] if d != "n" else []) + ([t] if d == "t" else [])) if d != "n" else np.empty((len(t), 0))


def balanced(Y, what="This test"):
    r = np.isfinite(Y).any(1)
    Y = Y[r]
    if not np.isfinite(Y).all():
        raise ModelError(f"{what} needs a balanced panel without missing values for the chosen variable.")
    return Y


def series(Y):
    """List of unit series without missing edges; gaps are not allowed."""
    o = []
    for i in range(Y.shape[1]):
        j = np.flatnonzero(np.isfinite(Y[:, i]))
        if len(j) == 0:
            continue
        if j[-1] - j[0] + 1 != len(j):
            raise ModelError(f"Unit number {i + 1} has gaps in this variable.")
        o.append(Y[j[0]:j[-1] + 1, i])
    return o


def _ols(y, X):
    Q = np.linalg.pinv(X.T @ X, hermitian=True)
    b = Q @ X.T @ y
    e = y - X @ b
    n, k = X.shape
    return b, e, np.sqrt(np.maximum(np.diag(Q) * (e @ e) / max(n - k, 1), 0)), e @ e


def pick(rows, crit):
    """Position of the chosen lag. rows: (ssr, n, k, t of the last lag) for p = 0, 1, ..."""
    if crit == "fixed":
        return len(rows) - 1
    if crit == "tstat":
        for p in range(len(rows) - 1, 0, -1):
            if abs(rows[p][3]) > 1.645:
                return p
        return 0
    f = lambda a: a[1] * np.log(a[0] / a[1]) + a[2] * (np.log(a[1]) if crit == "BIC" else 2)
    return int(np.argmin([f(a) / a[1] for a in rows]))


def adfreg(y, d="c", pmax=1, crit="fixed", common=True):
    """ADF regression: t statistic, lag, residuals, n, coefficient. The lag is chosen on a common sample when crit is not fixed."""
    T = len(y)
    dy = np.diff(y)
    P = [pmax] if crit == "fixed" else range(pmax + 1)
    F = []

    def reg(p, s):
        X = np.column_stack([y[s:-1]] + [dy[s - j:-j] for j in range(1, p + 1)] + [det(d, np.arange(s + 1, T))])
        if len(X) <= X.shape[1] + 1:
            raise ModelError("The series are too short for this number of lags.")
        b, e, se, ssr = _ols(dy[s:], X)
        return b[0] / se[0], p, e, len(X), b[0], (ssr, len(X), X.shape[1], b[p] / se[p] if p else 0.), dy[s:] - 0
    if crit == "fixed":
        return reg(pmax, pmax)
    F = [reg(p, pmax if common else p) for p in P]
    p = pick([f[5] for f in F], crit)
    return reg(p, p)


def adfp(t, d):
    return float(mackinnonp(t, regression={"n": "n", "c": "c", "t": "ct"}[d], N=1))


# --------------------------------------------------------- first generation
def ips(Y, d="c", pmax=1, crit="fixed"):
    S = series(Y)
    E, V = np.array(TAB["ips"]["E" + d]), np.array(TAB["ips"]["V" + d])
    g = np.array([10, 15, 20, 25, 30, 40, 50, 60, 70, 100.])
    t, L, m, v = [], [], [], []
    for y in S:
        a = adfreg(y, d, pmax, crit)
        T = len(y)
        r = min(a[1], 8)
        k = E[r] > -50
        if T < g[k][0]:
            raise ModelError(f"The IPS moments are not available for {T} periods with {a[1]} lag(s).")
        t.append(a[0]), L.append(a[1]), m.append(np.interp(T, g[k], E[r][k])), v.append(np.interp(T, g[k], V[r][k]))
    z = np.sqrt(len(S)) * (np.mean(t) - np.mean(m)) / np.sqrt(np.mean(v))
    return dict(stat=z, p=NORM.cdf(z), tbar=np.mean(t), t=np.array(t), lags=np.array(L), pi=np.array([adfp(a, d) for a in t]))


def llc(Y, d="c", pmax=1, crit="fixed", M=None):
    S = series(balanced(Y, "The Levin-Lin-Chu test"))
    N, T = len(S), len(S[0])
    M = int(3.21 * T ** (1 / 3)) if M is None else M
    e, v, r, L = [], [], [], []
    for y in S:
        p = adfreg(y, d, pmax, crit)[1]
        dy = np.diff(y)
        W = np.column_stack([dy[p - j:len(dy) - j] for j in range(1, p + 1)] + [det(d, np.arange(p + 1, T))])
        a, b = out(dy[p:], W), out(y[p:-1], W)
        c = a @ b / (b @ b)
        s = np.sqrt((a - c * b) @ (a - c * b) / (T - p - 1))
        e.append(a / s), v.append(b / s), L.append(p)
        u = out(dy, det(d, np.arange(T - 1)))
        r.append(np.sqrt(lrvar(u, M)) / s)
    E, V = np.concatenate(e), np.concatenate(v)
    Tt = T - np.mean(L) - 1
    de = E @ V / (V @ V)
    s2 = (E - de * V) @ (E - de * V) / len(E)
    se = np.sqrt(s2 / (V @ V))
    t = de / se
    A = np.array(TAB["llc"][d])
    A[-1, 0] = 1e9
    mu, sg = (np.interp(Tt, A[:-1, 0], A[:-1, j]) if Tt <= 250 else A[-1, j] for j in (1, 2))
    z = (t - N * Tt * np.mean(r) / s2 * se * mu) / sg
    return dict(stat=z, p=NORM.cdf(z), t=t, delta=de, lags=np.array(L), M=M)


def breitung(Y, d="c", p=0):
    Y = balanced(Y, "The Breitung test")
    T, N = Y.shape
    num = den = 0.
    for i in range(N):
        y = Y[:, i]
        dy = np.diff(y)
        lg = lambda a, j: a[p - j:len(a) - j]
        Z = np.column_stack([lg(dy, j) for j in range(1, p + 1)]) if p else np.empty((T - 1 - p, 0))
        if d != "t":
            u, v = dy[p:], y[p:-1] - (y[p] if d == "c" else 0)
            u, v = (out(u, Z), out(v, Z)) if p else (u, v)
            s = u @ u / (T - p - 2)
        else:
            b = np.linalg.lstsq(np.column_stack([Z, np.ones(T - 1 - p)]), dy[p:], rcond=None)[0][:p]
            u = dy[p:] - Z @ b
            w = y[p:] - sum(b[j - 1] * y[p - j:T - j] for j in range(1, p + 1))
            n = len(u)
            m = u.mean()
            s = ((u - m) @ u) / (n - 1)
            f = np.array([(u[j] - u[j + 1:].mean()) * np.sqrt((n - 1 - j) / (n - j)) for j in range(n - 1)])
            v = (w[:n] - w[0] - np.arange(n) * m)[:n - 1]
            u = f
        num += u @ v / s
        den += v @ v / s
    z = num / np.sqrt(den)
    return dict(stat=z, p=NORM.cdf(z))


def ht(Y, d="c", alt=False):
    """alt: the moments use the number of regression periods, T - 1."""
    Y = balanced(Y, "The Harris-Tzavalis test")
    T, N = Y.shape[0] - 1, Y.shape[1]
    a, b = Y[1:], Y[:-1]
    D = det(d, np.arange(T))
    a, b = out(a, D), out(b, D)
    r = (a * b).sum() / (b * b).sum()
    T += not alt
    m, v = {"n": (0, 2 / (T * (T - 1))), "c": (-3 / (T + 1), 3 * (17 * T ** 2 - 20 * T + 17) / (5 * (T - 1) * (T + 1) ** 3)), "t": (-15 / (2 * (T + 2)), 15 * (193 * T ** 2 - 728 * T + 1147) / (112 * (T + 2) ** 3 * (T - 2)))}[d]
    z = np.sqrt(N) * (r - 1 - m) / np.sqrt(v)
    return dict(stat=z, p=NORM.cdf(z), rho=r)


def hadri(Y, d="c", robust=False, M=None):
    Y = balanced(Y, "The Hadri test")
    T, N = Y.shape
    d = "c" if d == "n" else d
    e = out(Y, det(d, np.arange(T)))
    S = (np.cumsum(e, 0) ** 2).sum(0) / T ** 2
    if M:
        s2 = np.array([lrvar(e[:, i], M) for i in range(N)])
        L = S / s2
    elif robust:
        L = S / ((e ** 2).sum(0) / (T - 1 - (d == "t")))
    else:
        L = S / ((e ** 2).sum() / (N * (T - 1 - (d == "t"))))
    m, v = (1 / 6, 1 / 45) if d == "c" else (1 / 15, 11 / 6300)
    z = np.sqrt(N) * (L.mean() - m) / np.sqrt(v)
    return dict(stat=z, p=NORM.sf(z), LM=L.mean(), li=L)


def ppt(y, d="c", M=None):
    """Phillips-Perron Z(t)."""
    T = len(y) - 1
    M = int(4 * (T / 100) ** (2 / 9)) if M is None else M
    X = np.column_stack([y[:-1], det(d, np.arange(T))])
    b, e, se, ssr = _ols(y[1:], X)
    g0, l2 = ssr / T, lrvar(e, M)
    s = np.sqrt(ssr / (T - X.shape[1]))
    return (b[0] - 1) / se[0] * np.sqrt(g0 / l2) - T * se[0] * (l2 - g0) / (2 * np.sqrt(l2) * s)


def fisher_test(Y, d="c", pmax=1, crit="fixed", kind="adf"):
    S = series(Y)
    t = np.array([adfreg(y, d, pmax, crit)[0] if kind == "adf" else ppt(y, d) for y in S])
    P = np.array([adfp(a, d) for a in t])
    f = fisher(np.clip(P, 1e-12, 1 - 1e-12))
    return dict(P=f[:2], Z=f[2:4], L=f[4:6], Pm=f[6:8], t=t, pi=P)


# -------------------------------------------------------- second generation
def cipscv(N, T, d):
    f = lambda A: _bil(np.array(A), T, N)
    return {a: f(TAB["cips"][d][k]) for a, k in ((.10, "10"), (.05, "5"), (.01, "1"))}


def _bil(A, r, c, gr=GT, gc=GT):
    B = [np.interp(np.clip(c, gc[0], gc[-1]), gc, a) for a in A]
    return float(np.interp(np.clip(r, gr[0], gr[-1]), gr, B))


def _cadf(y, m, d, p):
    """Regressors of the cross-sectionally augmented regression, the lagged level first."""
    dy, dm = np.diff(y), np.diff(m)
    X = np.column_stack([y[p:-1], m[p:-1], dm[p:]] + [dy[p - j:len(dy) - j] for j in range(1, p + 1)] + [dm[p - j:len(dm) - j] for j in range(1, p + 1)] + [det(d, np.arange(p + 1, len(y)))])
    return dy[p:], X


def cips(Y, d="c", pmax=1, crit="fixed"):
    """CADF by unit, CIPS and its truncated version; modified CIPS (Westerlund and Hosseinkouchack 2016)."""
    m = np.nanmean(Y, 1)
    k1, k2 = {"n": (6.12, 4.16), "c": (6.19, 2.61), "t": (6.42, 1.70)}[d]
    R = []
    U = np.full(Y.shape, np.nan)
    for i in range(Y.shape[1]):
        j = np.flatnonzero(np.isfinite(Y[:, i]))
        if len(j) == 0 or j[-1] - j[0] + 1 != len(j):
            raise ModelError("The CIPS test needs unit series without gaps.")
        y, f = Y[j, i], m[j]
        P = []
        for p in ([pmax] if crit == "fixed" else range(pmax + 1)):
            a, X = _cadf(y, f, d, p)
            if len(a) <= X.shape[1] + 1:
                raise ModelError("The series are too short for this number of lags.")
            b, e, se, ssr = _ols(a, X)
            P.append((ssr, len(a), X.shape[1], b[2 + p] / se[2 + p] if p else 0, b[0] / se[0], p, e, a, X))
        r = P[pick([q[:4] for q in P], crit)]
        n = r[1]
        rs = _ols(r[7], r[8][:, 1:])[3]
        lm = n * (1 - r[0] / rs)
        R.append([r[4], lm, lm - r[4] ** 2, r[5]])
        U[j[-n:], i] = r[6]
    R = np.array(R)
    N, T = Y.shape[1], np.isfinite(Y).sum(0).mean()
    o = dict(t=R[:, 0], cips=R[:, 0].mean(), tcips=R[:, 0].clip(-k1, k2).mean(), lags=R[:, 3].astype(int), cv=cipscv(N, T, d), U=U)
    if d != "n":
        q = 2 if d == "c" else 3
        z = np.sqrt(N) * (R[:, 2].mean() - q) / np.sqrt(2 * q)
        o |= dict(mcadf=R[:, 2], mcips=z, pm=NORM.cdf(z), pi=CHI2.sf(np.abs(R[:, 2]), q))
    return o


def cipsp(o, d):
    """Label for the p-value range of a CIPS statistic."""
    s = o["cips"]
    return "< 0.01" if s < o["cv"][.01] else "< 0.05" if s < o["cv"][.05] else "< 0.10" if s < o["cv"][.10] else "> 0.10"


@jit
def _qcips(Y, A, taus, lo, hi, p, k1, k2):
    """Quantile CADF t statistics and roots of every unit (N x number of quantiles)."""
    T, N = Y.shape
    n, r = T - p - 1, A.shape[1]
    K = 3 + 2 * p + r
    S, R = np.empty((N, len(taus))), np.empty((N, len(taus)))
    m = np.empty(T)
    for t in range(T):
        m[t] = Y[t].mean()
    X, a = np.empty((n, K)), np.empty(n)
    for i in range(N):
        for t in range(n):
            u = t + p
            a[t] = Y[u + 1, i] - Y[u, i]
            X[t, 0], X[t, 1], X[t, 2] = Y[u, i], m[u], m[u + 1] - m[u]
            for j in range(1, p + 1):
                X[t, 2 + j] = Y[u + 1 - j, i] - Y[u - j, i]
                X[t, 2 + p + j] = m[u + 1 - j] - m[u - j]
            for j in range(r):
                X[t, 3 + 2 * p + j] = A[t, j]
        sc = np.empty(K)
        for j in range(K):
            sc[j] = max(np.sqrt((X[:, j] ** 2).mean()), 1e-300)
        Z = X / sc
        sy = max(a.std(), 1e-12)
        W = np.ascontiguousarray(Z[:, 1:])
        G = W.T @ W
        for j in range(K - 1):
            G[j, j] += 1e-12 * n
        x0 = np.ascontiguousarray(Z[:, 0])
        v = x0 - W @ np.linalg.solve(G, W.T @ x0)
        vv = np.sqrt((v * v).sum())
        for q in range(len(taus)):
            b = rq(Z, a / sy, taus[q])
            e = a / sy - Z @ b
            f = max((hi[q] - lo[q]) / max(np.quantile(e, hi[q]) - np.quantile(e, lo[q]), 1e-10), 1e-10)
            S[i, q] = min(max(f / np.sqrt(taus[q] * (1 - taus[q])) * vv * b[0], -k1), k2)
            R[i, q] = 1 + b[0] * sy / sc[0]
    return S, R


def qcips(Y, taus, d="c", p=1, reps=200, seed=1, cb=None):
    """Quantile CIPS (Yang, Wei and Cai 2022): t statistics of quantile CADF regressions, simulated p-values under a common factor and unit roots."""
    from .quant import hs
    Y = balanced(Y, "The quantile CIPS test")
    T, N = Y.shape
    k1, k2 = 6.19, 2.61

    A = det(d, np.arange(p + 1, T)).astype(float)
    ts = np.asarray(taus, float)
    # interval of the density estimate; near 0 and 1 it moves inwards and keeps its width, otherwise the zero residuals fill it
    hh = np.minimum(np.array([max(hs(T - p - 1, t), 5 / (T - p - 1)) for t in ts]), .45)
    lo = np.clip(ts - hh, .01, .99 - 2 * hh)
    hi = lo + 2 * hh
    if T - p - 1 < 2 * (3 + 2 * p + A.shape[1]):
        raise ModelError("Too few periods for the quantile CIPS test with these lags.")

    def run(Y):
        return _qcips(np.ascontiguousarray(Y), np.ascontiguousarray(A), ts, lo, hi, p, k1, k2)
    S, R = run(Y)
    s = S.mean(0)
    r = np.random.default_rng(seed)
    C, D = np.zeros(len(taus)), []
    # residual scale and factor share are irrelevant for the pivotal statistic; a single common factor is used
    for k in range(reps):
        f = r.normal(size=(T, 1))
        Z = np.cumsum(f @ r.uniform(.5, 1.5, (1, N)) + r.normal(size=(T, N)), 0)
        D.append(run(Z)[0])
        if cb:
            cb((k + 1) / reps)
    D = np.array(D)
    M = D.mean(1)
    pv = (M <= s).mean(0)
    pi = np.array([[(D[:, :, q] <= S[i, q]).mean() for q in range(len(taus))] for i in range(N)])
    return dict(taus=np.array(taus), stat=s, p=pv, cv=np.quantile(M, [.01, .05, .1], 0).T, S=S, rho=R, pi=pi)


# ------------------------------------------------------ factor-based tests
def nfac(X, kmax, crit="IC2"):
    """Number of factors, at least one (the convention of the PANIC packages)."""
    T, N = X.shape
    kmax = min(kmax, min(N, T) - 1)
    ev = np.maximum(pca(X, 0)[2], 0)
    V = np.array([(ev.sum() - ev[:k].sum()) / (N * T) for k in range(1, kmax + 1)])
    k = np.arange(1, kmax + 1)
    g = (N + T) / (N * T) * np.log(min(N, T))
    return int(np.argmin(np.log(V) + k * g if crit == "IC2" else V + k * V[-1] * g) + 1)


def adfncp(s, T):
    q = np.array(TAB["adfnc"]) @ np.array([1, 1 / T, 1 / T ** 2])
    if s < q[0]:
        return .0001
    if s > q[-1]:
        return .9999
    return TAB["adfncp"][int(np.argmin(np.abs(q - s)))]


def panic(Y, d="c", kmax=5, crit="IC2", pmax=4, lag="BIC", r=None):
    """PANIC (Bai and Ng 2004, 2010; Westerlund and Larsson 2009; Reese and Westerlund 2016)."""
    Y = balanced(Y, "PANIC")
    X = np.diff(Y, axis=0)
    T, N = Y.shape
    X = X - X.mean(0) if d == "t" else X
    k = nfac(X, kmax, crit) if r is None else r
    F, L = pca(X, k)[:2]
    E = X - F @ L if k else X
    e = np.cumsum(E, 0)
    R = [adfreg(e[:, i], "n", pmax, lag) for i in range(N)]
    t = np.array([a[0] for a in R])
    pv = np.array([adfncp(a, T - 1) for a in t])
    P = -2 * np.log(pv).sum()
    o = dict(k=k, t=t, lags=np.array([a[1] for a in R]), pi=pv, P=[P, CHI2.sf(P, 2 * N)], Pm=[(P - 2 * N) / np.sqrt(4 * N), NORM.sf((P - 2 * N) / np.sqrt(4 * N))])
    # factors: ADF for one, listed separately for more
    f = np.cumsum(F, 0) if k else np.empty((T - 1, 0))
    dt = "t" if d == "t" else "c"
    o["F"] = f
    o["ft"] = [[(a := adfreg(f[:, j], dt, pmax, lag))[0], adfp(a[0], dt)] for j in range(k)]
    o["pool"] = _papb(e, d)
    C = X.mean(1, keepdims=True)
    o["cca"] = _papb(np.cumsum(X - C @ (C.T @ X) / (C.T @ C), 0), d)
    return o


def _papb(e0, d):
    """Pa, Pb and PMSB of Bai and Ng (2010)."""
    a, b = e0[:-1], e0[1:]
    v = b - a * (a * b).sum() / (a * a).sum()
    T, N = v.shape
    r = (v[1:] * v[:-1]).sum(0) / (v[:-1] ** 2).sum(0)
    s = ((v[1:] - r * v[:-1]) ** 2).sum(0) / (T - 1)
    al = (4 * r ** 2 * s ** 2 / ((1 - r) ** 6 * (1 + r) ** 2)).sum() / (s ** 2 / (1 - r) ** 4).sum()
    K = min(int(np.ceil(1.1447 * (al * T) ** (1 / 3))), T - 2)
    s2 = (v ** 2).mean(0)
    l2 = sum((1 - j / (K + 1)) * (v[:-j] * v[j:]).sum(0) / T for j in range(1, K + 1))
    w2 = s2 + 2 * l2
    om, sg, ph, la = w2.mean(), s2.mean(), (w2 ** 2).mean(), l2.mean()
    t0, t1 = (a * b).sum(), (a * a).sum()
    q = np.sqrt(N) * T
    if d != "t":
        r1 = (t0 - N * T * la) / t1
        x = [q * (r1 - 1) / np.sqrt(2 * ph / om ** 2), q * (r1 - 1) * np.sqrt(t1 / (N * T ** 2) * om / ph), np.sqrt(N) * ((b * b).sum() / (N * T ** 2) - om / 2) / np.sqrt(ph / 3)]
    else:
        r1 = t0 / t1 + 3 / T * sg / om
        x = [q * (r1 - 1) / np.sqrt(36 / 5 * ph * sg ** 2 / om ** 4), q * (r1 - 1) * np.sqrt(t1 / (N * T ** 2) * (5 / 6 * om ** 3 / (ph * sg ** 2))), np.sqrt(N) * ((b * b).sum() / (N * T ** 2) - om / 6) / np.sqrt(ph / 45)]
    return [[a, NORM.cdf(a)] for a in x]


def moonperron(Y, d="c", k=1):
    """Moon and Perron (2004) t*_a and t*_b."""
    Y = balanced(Y, "The Moon-Perron test")
    T1, N = Y.shape
    Z = out(Y, det("t", np.arange(T1))) if d == "t" else Y
    a, b = Z[1:], Z[:-1]
    T = T1 - 1
    r = (a * b).sum() / (b * b).sum()
    H = a - r * b
    if k:
        F, L = pca(H, k)[:2]
        B = L.T
        Q = np.eye(N) - B @ np.linalg.pinv(B)
        a, b = a @ Q, b @ Q
    e = a - r * b
    s = (e ** 2).sum(0) / T
    w = np.array([_awlr(e[:, i]) for i in range(N)])
    om, ph = w.mean(), (w ** 2).mean()
    la = .5 * (om - s.mean())
    t0, t1 = (a * b).sum(), (b * b).sum()
    q = np.sqrt(N) * T
    if d != "t":
        rs = (t0 - N * T * la) / t1
        x = [q * (rs - 1) / np.sqrt(2 * ph / om ** 2), q * (rs - 1) * np.sqrt(t1 / (N * T ** 2)) * np.sqrt(om / ph)]
    else:
        rs = (t0 + .5 * N * T * s.mean()) / t1
        x = [q * (rs - 1) / np.sqrt(15 / 4 * ph / om ** 2), q * (rs - 1) * np.sqrt(t1 / (N * T ** 2)) * np.sqrt(4 * om / ph)]
    return dict(rho=rs, k=k, ta=[x[0], NORM.cdf(x[0])], tb=[x[1], NORM.cdf(x[1])])


def _awlr(x):
    """Prewhitened quadratic spectral long-run variance."""
    t = len(x)
    a = x[1:] @ x[:-1] / (x[:-1] @ x[:-1])
    a = np.clip(a, -.97, .97)
    u = x[1:] - a * x[:-1]
    w = u @ u / t
    b = u[1:] @ u[:-1] / (u[:-1] @ u[:-1])
    e = u[1:] - b * u[:-1]
    s4 = (e @ e / t) ** 2
    L = 1.3221 * (4 * b * b * s4 / (1 - b) ** 8 / (s4 / (1 - b) ** 4)) ** .2 * t ** .2
    if L > 1e-8:
        j = np.arange(1, t - 1)
        z = 6 * np.pi * j / L / 5
        k = 25 / (12 * (np.pi * j / L) ** 2) * (np.sin(z) / z - np.cos(z))
        w += 2 * sum(c * (u[i:] @ u[:-i]) / t for i, c in zip(j, k))
    return max(w, 1e-12) / (1 - a) ** 2


def fpanic(Y, m=1, kmax=5, crit="IC2", pmax=4, lag="tstat"):
    """PANIC with cumulative Fourier frequencies 1..m (Nazlioglu, Payne, Lee, Rayos-Velazquez and Karul 2021)."""
    Y = balanced(Y, "The Fourier PANIC test")
    T, N = Y.shape
    t = np.arange(1, T + 1)
    dy = np.diff(Y, axis=0)
    Z = np.diff(np.column_stack([t] + [np.cos(2 * np.pi * k * t / T) for k in range(1, m + 1)] + [np.sin(2 * np.pi * k * t / T) for k in range(1, m + 1)]), axis=0)
    rr = out(dy, Z)
    k = nfac(rr, kmax, crit)
    F, L = pca(rr, k)[:2]
    W = rr - F @ L
    g = np.r_[.0001, .0002, .0005, np.arange(1, 10) / 1000, .005 * np.arange(2, 199), np.arange(991, 1000) / 1000, .9995, .9998, .9999]
    A = np.array(TAB["fpanic"][str(m)])
    O = []
    for i in range(N):
        s = np.cumsum(W[:, i])
        ds, s1 = np.r_[0, np.diff(s)], np.r_[0, s[:-1]]
        P = []
        for p in range(pmax + 1):
            X = np.column_stack([s1, Z, F] + [np.r_[np.zeros(j), ds[:-j]] for j in range(1, p + 1)])[p:]
            b, e, se, ssr = _ols(dy[p:, i], X)
            P.append((ssr, len(X), X.shape[1], b[-1] / se[-1] if p else 0, b[0] / se[0]))
        p = pick(P, lag)
        x, it, pt = P[p][4], 1 / (T - 1), p / (T - 1)
        cv = A @ np.array([1, it, it ** 2, pt, pt ** 2])
        if x < cv.min():
            pv = .0001
        elif x > cv.max():
            pv = .9999
        else:
            j = np.flatnonzero(cv <= x).max()
            a, b = max(j - 10, 0), min(j + 12, len(cv))
            c = np.polyfit(cv[a:b] - x, NORM.ppf(g[a:b]), 3)
            pv = float(np.clip(NORM.cdf(c[-1]), .0001, .9999))
        O.append([x, p, pv])
    O = np.array(O)
    P = -2 * np.log(O[:, 2]).sum()
    z = (P - 2 * N) / np.sqrt(4 * N)
    fit = Y[0] + np.vstack([np.zeros(N), np.cumsum(dy - rr, 0)])
    return dict(k=k, m=m, t=O[:, 0], lags=O[:, 1].astype(int), pi=O[:, 2], P=[P, CHI2.sf(P, 2 * N)], Pm=[z, NORM.sf(z)], fit=fit, Y=Y)


# ------------------------------------------------- breaks and stationarity
def pkpss(Y, model="constbreak", mmax=5, trim=.1, M=None):
    """Panel stationarity test with several breaks per unit (Carrion-i-Silvestre, del Barrio-Castro and Lopez-Bazo 2005)."""
    Y = balanced(Y, "The panel KPSS test")
    T, N = Y.shape
    M = int(4 * (T / 100) ** (2 / 9)) if M is None else M
    tr = model in ("trend", "trendbreak")
    h = max(2 + tr, int(round(trim * T)))
    t = np.arange(1, T + 1.)
    A, B = (1 / 15, 11 / 6300) if tr else (1 / 6, 1 / 45)

    def D(bk):
        c = [np.ones(T)] + ([t] if tr else [])
        for b in bk:
            c.append((t > b) * 1.)
            if tr:
                c.append(np.where(t > b, t - b, 0))
        return np.column_stack(c)
    R, brk, fit = [], [], np.empty((T, N))
    brks = model in ("constbreak", "trendbreak")
    if brks:
        # SSR of every admissible segment, then dynamic programming (Bai and Perron 2003); both models break fully
        seg = np.full((T, T + 1, N), np.inf)
        for a in range(T):
            for b in range(a + h, T + 1):
                e = out(Y[a:b], np.column_stack([np.ones(b - a)] + ([t[a:b] - t[a]] if tr else [])))
                seg[a, b] = (e ** 2).sum(0)
    for i in range(N):
        y = Y[:, i]
        bk = []
        if brks:
            S = seg[:, :, i]
            C, K = [S[0]], []
            best = None
            for m in range(mmax + 1):
                if m:
                    Q = (C[-1][:T, None] + S).T
                    K.append(Q.argmin(1))
                    C.append(Q.min(1))
                r = C[-1][T]
                if not np.isfinite(r):
                    break
                q = (m + 1) * (1 + tr) + m
                v = np.log(r / (T - q)) + q * .299 * np.log(T) ** 2.1 / T          # LWZ criterion
                if best is None or v < best[0]:
                    e, w = T, []
                    for j in range(m - 1, -1, -1):
                        e = K[j][e]
                        w.append(int(e))
                    best = v, w[::-1]
            bk = best[1]
        X = D(bk)
        e = out(y, X)
        fit[:, i] = y - e
        s = lrvar(e, M)
        n = (np.cumsum(e) ** 2).sum() / T ** 2
        l = np.diff(np.r_[0, np.array(bk) / T, 1])
        R.append([n / s, n, s, A * (l ** 2).sum(), B * (l ** 4).sum()])
        brk.append(bk)
    R = np.array(R)
    m, v = R[:, 3].mean(), R[:, 4].mean()
    zh = np.sqrt(N) * (R[:, 1].mean() / R[:, 2].mean() - m) / np.sqrt(v)
    ze = np.sqrt(N) * (R[:, 0].mean() - m) / np.sqrt(v)
    return dict(hom=[zh, NORM.sf(zh)], het=[ze, NORM.sf(ze)], k=R[:, 0], breaks=brk, M=M, fit=fit, Y=Y)


def lm(Y, model="level", nb=0, pmax=4, crit="tstat", trim=.1):
    """Panel LM test with 0, 1 or 2 breaks per unit (Im, Lee and Tieslau 2005; Lee and Tieslau 2019)."""
    Y = balanced(Y, "The panel LM test")
    T, N = Y.shape
    pmax = min(pmax, 8)
    if T < pmax + 12:
        raise ModelError(f"The panel LM test needs at least {pmax + 12} periods with {pmax} lags.")
    t = np.arange(1, T + 1.)
    dY = np.diff(Y, axis=0)
    a0, a1 = int(round(trim * T)), int(round((1 - trim) * T))
    a0 = pmax + 3 if a0 < pmax + 2 else a0
    gap = 3 if model == "trend" else 2
    grid = [()] if nb == 0 else [(b,) for b in range(a0, a1 + 1)] if nb == 1 else [(b, c) for b in range(a0, a1 + 1) for c in range(b + gap, a1 + 1)]
    best = [None] * N
    for bk in grid:
        c = [t]
        for b in bk:
            c.append((t > b) * 1.)
            if model == "trend":
                c.append(np.where(t > b, t - b, 0))
        Z = np.column_stack(c)
        dZ = np.diff(Z, axis=0)
        B = np.linalg.pinv(dZ) @ dY
        S = Y - (Y[0] - Z[0] @ B) - Z @ B
        if model == "trend" and nb:
            e = np.r_[0, bk, T]
            for a, b in zip(e[:-1], e[1:]):
                S[a:b] /= (b - a) / T
        dS, S1 = np.diff(S, axis=0), S[:-1]
        for i in range(N):
            P = []
            for p in range(pmax + 1):
                n = T - 1 - p
                X = np.column_stack([S1[p:, i], dZ[p:]] + [dS[p - j:T - 1 - j, i] for j in range(1, p + 1)])
                k = X.shape[1]
                G = X.T @ X
                try:
                    Q = np.linalg.inv(G)
                except np.linalg.LinAlgError:
                    Q = np.linalg.pinv(G)
                v = dY[p:, i]
                g = Q @ (X.T @ v)
                s = v @ v - g @ (X.T @ v)
                sg = max(s, 1e-300) / (n - k)
                P.append((s, n, k, g[-1] / np.sqrt(abs(Q[-1, -1]) * sg) if p else 0, g[0] / np.sqrt(abs(Q[0, 0]) * sg)))
            p = pick(P, crit)
            if best[i] is None or P[p][4] < best[i][0]:
                best[i] = (P[p][4], p, bk)
    s = np.array([b[0] for b in best])
    L = np.array([b[1] for b in best])
    if model != "trend" or nb == 0:
        A = np.array(TAB["ilt"])
    else:
        A = np.array(TAB["ltt"])[:4] if nb == 1 else np.array(TAB["ltt"])[4:]
    M = np.array([[np.interp(T, A[:, 0], A[:, 1 + 2 * l + q]) for q in (0, 1)] for l in L]).mean(0)
    z = np.sqrt(N) * (s.mean() - M[0]) / np.sqrt(M[1])
    return dict(stat=z, p=NORM.cdf(z), lmbar=s.mean(), t=s, lags=L, breaks=[b[2] for b in best])


def fixedT(Y, d="c"):
    """Fixed-T tests with exact moments (Hadri and Larsson 2005; Carrion-i-Silvestre and Hadri 2010)."""
    Y = balanced(Y, "The fixed-T tests")
    T, N = Y.shape
    if d == "t":
        a, b, c, e = (T + 2) / (15 * T), (T + 2) * (13 * T ** 2 + 23) / (2100 * T ** 3), (T + 1) / (6 * T), (T ** 2 + 1) / (20 * T ** 2)
    else:
        a, b, c, e = (T + 1) / (6 * T), (T ** 2 + 1) / (20 * T ** 2), (T + 1) / (2 * T), (T + 1) * (7 * T ** 2 + 7 * T + 4) / (12 * (2 + T) * T ** 2)
    u = out(Y, det("t" if d == "t" else "c", np.arange(T)))
    f = lambda x: (np.cumsum(x, 0) ** 2).sum(0) / (T * (x ** 2).sum(0))
    l1, l2 = f(u), f(np.diff(u, axis=0))
    z1, z2 = np.sqrt(N) * (l1.mean() - a) / np.sqrt(b - a * a), np.sqrt(N) * (l2.mean() - c) / np.sqrt(e - c * c)
    return dict(stationary=[z1, NORM.sf(z1)], unit=[z2, NORM.cdf(z2)], l1=l1, l2=l2)


def mixed(Y, est="A", p=0, pmax=4, q=1, pc=False, M=2, theta0=1., demean=False):
    """Fraction of units with a unit root: Ng (2008), and the bias-adjusted tests of Westerlund (2016)."""
    Y = balanced(Y, "The mixed-panel test")
    T, N = Y.shape
    V = Y.var(1)
    X = Y - Y.mean(1, keepdims=True) if demean else Y
    D = np.diff(X, axis=0)
    s2 = (D ** 2).mean()
    kap = (D ** 4).mean() / s2 ** 2
    lam = np.array([_ols(X[1:, i], np.column_stack([np.ones(T - 1), X[:-1, i]]))[0][0] for i in range(N)])
    th = (V[-1] - V[0]) / T / s2
    ba = th + theta0 / T
    v1 = 2 * (T * T - 1) / T ** 2 + (T - 1) / T ** 2 * (kap - 3)
    v2 = v1 + (T - 1) / T ** 2 * 4 * lam.var() / s2
    w = [[a := np.sqrt(N) * (ba - theta0) / (theta0 * np.sqrt(v) if theta0 == 1 else np.sqrt(theta0 * v)), NORM.cdf(a)] for v in (v1, v2, 2.)]
    o = dict(V=V, star=th, ba=ba, west=w, N=N)
    if T < 25:
        return o
    f = np.full(T, np.nan)
    if est == "B":
        f[1:] = pca(np.diff(Y, axis=0), 1)[0][:, 0] if pc else np.diff(Y, axis=0).mean(1)
    P, G, S = np.empty(N, int), np.empty(N), np.empty(N)

    def ar(y, k, r):
        W = [y[r - j:T - j] for j in range(1, k + 1)] + [np.ones(T - r)]
        if est == "C":
            W.append(np.arange(r, T) + 1.)
        if est == "B":
            W += [f[r - j:T - j] for j in range(q + 1)]
        b, e, _, ssr = _ols(y[r:], np.column_stack(W))
        return b, ssr / (T - r), W
    ex = q + 1 if est == "B" else 0
    for i in range(N):
        y = Y[:, i]
        if p:
            k = p
        else:
            r = max(pmax, ex)
            B = []
            for k in range(1, pmax + 1):
                _, g, W = ar(y, k, r)
                B.append(np.log(g) + len(W) * np.log(T - r) / (T - r))
            k = int(np.argmin(B)) + 1
        r = max(k, ex)
        b, g, _ = ar(y, k, r)
        P[i], S[i] = k, np.sqrt(max(g * (T - r) / T, 1e-12))
        L = np.linalg.eigvals(np.vstack([b[:k], np.eye(k - 1, k)])) if k > 1 else np.array([b[0]])
        L = L[np.argsort(-abs(L))]
        G[i] = max(abs(np.prod(L[0] - L[1:])), 1e-6) if k > 1 else 1.
        lam[i] = abs(L[0])
    Z = Y * (1 if est == "C" else G) / S
    Vs = Z.var(1)
    d = np.diff(Vs)
    if est == "C":
        tt = np.arange(2, T + 1.)
        W = np.column_stack([np.ones(T - 1), 2 * tt - 1])
        A = np.linalg.inv(W.T @ W)
        b = A @ W.T @ d
        u = (d - W @ b)[:, None] * W
        m = u.T @ u
        for j in range(1, M + 1):
            c = u[j:].T @ u[:-j]
            m += (1 - j / (M + 1)) * (c + c.T)
        t, se = b[0], np.sqrt((A @ m @ A)[0, 0])
    else:
        t = d.mean()
        l = lrvar(d - t, M)
        se = np.sqrt((l if l > 0 else (d - t).var()) / (T - 1))
    z = lambda a: (t - a) / se
    k = int(np.clip(np.floor(t * N), 0, N))
    return o | dict(theta=t, se=se, one=[z(1), NORM.cdf(z(1))], zero=[z(.01), NORM.sf(z(.01))], null=[z(theta0), NORM.cdf(z(theta0)) if theta0 == 1 else 2 * NORM.sf(abs(z(theta0)))], n1=k, Vs=Vs, lags=P, root=lam)


def _tri(T):
    return np.tril(np.ones((T, T)), -1)


def _zmat(T, model, kb):
    t = np.arange(1, T + 1.)
    if model in ("c", "t"):
        return det(model, t)
    a = (t <= kb) * 1.
    c = [a, 1 - a]
    return np.column_stack(c + ([t * a, t * (1 - a)] if model == "tb" else []))


def _ktz(Y, model, kb, W=None):
    """Bias-corrected pooled LSDV statistic with missing observations."""
    T, N = Y.shape[0] - 1, Y.shape[1]
    Z, L = _zmat(T, model, kb), _tri(T)
    k = Z.shape[1]
    ok = np.isfinite(Y[1:]) & np.isfinite(Y[:-1])
    A, B = np.where(ok, np.nan_to_num(Y[1:]), 0), np.where(ok, np.nan_to_num(Y[:-1]), 0)
    sx = sy = tm = tl = v0 = v1 = v2 = 0.
    n = 0
    U, ix = np.unique(ok, axis=1, return_inverse=True)
    ix = np.ravel(ix)
    for g in range(U.shape[1]):
        o = U[:, g] * 1.
        D = Z * o[:, None]
        if o.sum() < k + 1 or np.linalg.matrix_rank(D) < k:
            continue
        j = ix == g
        c = j.sum()
        Q = np.eye(T) - D @ np.linalg.pinv(D)
        sx += (B[:, j] * (Q @ B[:, j])).sum()
        sy += (B[:, j] * (Q @ A[:, j])).sum()
        H = np.outer(o, o) * Q
        S = L.T @ H
        R = S @ L
        tm += c * np.trace(S)
        S = (S + S.T) / 2
        tl += c * np.trace(R)
        v0 += c * (S * S.T).sum()
        v1 += c * (S * R.T).sum()
        v2 += c * (R * R.T).sum()
        n += c
    if n == 0 or tl == 0:
        raise ModelError("Not enough observations per unit for this test.")
    b = tm / tl
    V = 2 * (v0 - 2 * b * v1 + b * b * v2) / n / (tl / n) ** 2
    r = sy / sx
    return r, b, (r - b - 1) / np.sqrt(V / n), n


def missing(Y, model="c", fill="gap", brk=None, trim=.15, reps=199, seed=1, cb=None):
    """Fixed-T panel unit-root test with missing values and a common break (Karavias, Tzavalis and Zhang 2022)."""
    Y = Y[np.isfinite(Y).any(1)]
    T = len(Y) - 1
    X = Y.copy()
    if fill == "previous":
        for t in range(1, T + 1):
            X[t] = np.where(np.isfinite(X[t]), X[t], X[t - 1])
    elif fill == "linear":
        for i in range(X.shape[1]):
            j = np.flatnonzero(np.isfinite(X[:, i]))
            if len(j) > 1:
                X[j[0]:j[-1] + 1, i] = np.interp(np.arange(j[0], j[-1] + 1), j, X[j, i])
    nm = int((~np.isfinite(Y)).sum())
    if model in ("c", "t") or brk is not None:
        r = _ktz(X, model, brk)
        return dict(rho=r[0], bias=r[1], stat=r[2], p=NORM.cdf(r[2]), n=r[3], miss=nm, brk=brk)
    g = list(range(max(2 if model == "cb" else 3, int(np.ceil(trim * T))), min(T - (2 if model == "cb" else 3), int(np.floor((1 - trim) * T))) + 1))
    R = [_ktz(X, model, k) for k in g]
    j = int(np.argmin([a[2] for a in R]))
    d = np.diff(Y, axis=0)
    pool = d[np.isfinite(d)]
    rg = np.random.default_rng(seed)
    ok = np.isfinite(Y)
    B = np.empty(reps)
    for b in range(reps):
        o = ok[:, rg.integers(0, Y.shape[1], Y.shape[1])]
        e = rg.choice(pool, d.shape)
        Z = np.zeros(o.shape)
        for t in range(1, T + 1):
            Z[t] = np.where(o[t] & o[t - 1], Z[t - 1] + e[t - 1], 0)
        Z[~o] = np.nan
        B[b] = min(_ktz(Z, model, k)[2] for k in g)
        if cb:
            cb((b + 1) / reps)
    return dict(rho=R[j][0], bias=R[j][1], stat=R[j][2], p=((B <= R[j][2]).sum() + 1) / (reps + 1), n=R[j][3], miss=nm, brk=g[j], path=np.array([[a, b[2]] for a, b in zip(g, R)]), cv=np.quantile(B, [.01, .05, .1]))


ALL = {"LLC": ("Levin, Lin and Chu (2002)", "Unit root"), "IPS": ("Im, Pesaran and Shin (2003)", "Unit root"), "ADF": ("Fisher ADF (Choi 2001)", "Unit root"), "PP": ("Fisher PP (Choi 2001)", "Unit root"), "Breitung": ("Breitung (2000)", "Unit root"),
       "HT": ("Harris and Tzavalis (1999)", "Unit root"), "Hadri": ("Hadri (2000)", "Stationarity"), "CIPS": ("CIPS (Pesaran 2007)", "Unit root"), "CIPSM": ("Modified CIPS (Westerlund and Hosseinkouchack 2016)", "Unit root"), "PANIC": ("PANIC, idiosyncratic part (Bai and Ng 2004)", "Unit root"), "MP": ("Moon and Perron (2004), t*b", "Unit root")}


def one(Y, key, d="c", pmax=1, crit="fixed", kmax=5):
    """Statistic and p-value (text for CIPS) of one test."""
    if key == "LLC":
        r = llc(Y, d, pmax, crit)
    elif key == "IPS":
        r = ips(Y, "c" if d == "n" else d, pmax, crit)
    elif key in ("ADF", "PP"):
        r = fisher_test(Y, d, pmax, crit, key.lower())
        return r["Z"][0], r["Z"][1]
    elif key == "Breitung":
        r = breitung(Y, d, pmax)
    elif key == "HT":
        r = ht(Y, d)
    elif key == "Hadri":
        r = hadri(Y, d, True)
    elif key == "CIPS":
        r = cips(Y, d, pmax, crit)
        return r["cips"], cipsp(r, d)
    elif key == "CIPSM":
        r = cips(Y, "c" if d == "n" else d, pmax, crit)
        return r["mcips"], r["pm"]
    elif key == "PANIC":
        return tuple(panic(Y, d, kmax, "IC2", max(pmax, 1), "BIC" if crit == "fixed" else crit)["Pm"])
    elif key == "MP":
        X = np.diff(balanced(Y), axis=0)
        return tuple(moonperron(Y, d, nfac(X, kmax))["tb"])
    return r["stat"], r["p"]
