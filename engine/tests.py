"""Pre-tests and post-tests of static panel models. Every test is a dict: test, stat, dist, p, h0, note.

Developed by Dr Merwan Roudane.
"""
import numpy as np
from scipy import stats
from .base import ModelError, indep, cd, pairs
from .lin import gsum, gmean, absorb, crude, fedof, ols, vcov
from . import static, depend

chi = lambda x, d: float(stats.chi2.sf(x, d)) if d > 0 and np.isfinite(x) else np.nan
fsf = lambda x, a, b: float(stats.f.sf(x, a, b)) if a > 0 and b > 0 and np.isfinite(x) else np.nan


def row(test, stat, dist, p, h0="", note=""):
    return dict(test=test, stat=float(stat), dist=dist, p=float(p), h0=h0, note=note)


def rchi(test, s, d, h0="", note=""):
    return row(test, s, f"χ²({int(d)})", chi(s, d), h0, note)


def rz(test, s, h0="", one=False, note=""):
    return row(test, s, "N(0,1), one-sided" if one else "N(0,1)", stats.norm.sf(s) if one else 2 * stats.norm.sf(abs(s)), h0, note)


def rf(test, s, a, b, h0="", note=""):
    return row(test, s, f"F({int(a)}, {int(b)})", fsf(s, a, b), h0, note)


def _ls(y, W):
    W = W[:, indep(W)]
    b = np.linalg.lstsq(W, y, rcond=None)[0]
    return y - W @ b, W


def one(S):
    return np.ones((S.n, 1))


def tf(S, y, X, model="fe"):
    """The transformation behind a model: function for any column in levels, transformed constant, lost degrees of freedom, unit and period of the rows."""
    c = one(S)
    if model == "pool":
        return (lambda a: a), c, 0, S.id, S.tt
    if model == "re":
        r = static.random(S, y, X, [str(j) for j in range(X.shape[1])], vce="iid")
        th = r.theta if np.ndim(r.theta) else np.full(S.N, r.theta)
        q = lambda a: a - (th[S.id] * gmean(a, S.id).T).T
        return q, q(c), 0, S.id, S.tt
    if model == "re2":
        t1, t2, t3 = static.random2(S, y, X, [str(j) for j in range(X.shape[1])]).theta
        q = lambda a: a - t1 * gmean(a, S.id) - t2 * gmean(a, S.t) + t3 * a.mean(0)
        return q, q(c), 0, S.id, S.tt
    if model == "fd":
        j = S.lagrow(1)
        g = j >= 0
        return (lambda a: a[g] - a[j[g]]), np.ones((g.sum(), 1)), 0, S.id[g], S.tt[g]
    G = [S.id] + ([S.t] if model == "two" else [])

    def q(a):
        z = absorb(a if a.ndim == 2 else a[:, None], G)
        return z if a.ndim == 2 else z[:, 0]
    return q, None, fedof(G), S.id, S.tt


def resid(S, y, X, model="fe"):
    """Residual and the design in the same transformation, with the number of coefficients that were estimated."""
    q, c, lost, i, t = tf(S, y, X, model)
    e, W = _ls(q(y), q(X) if c is None else np.column_stack([q(X), c]))
    return e, W, i, t, W.shape[1] + lost


def lagpair(e, i, t, k=1):
    """Current and k-th lagged residual of the same unit, with the unit code."""
    key = i.astype(np.int64) * 10 ** 7 + (t - t.min())
    j = np.searchsorted(key, key - k)
    ok = (t - t.min()) >= k
    j = np.minimum(j, len(e) - 1)
    ok &= key[j] == key - k
    return e[ok], e[j[ok]], i[ok], np.where(ok)[0]


# ------------------------------------------------- unit and period effects
def effects_f(S, y, X):
    """F tests for unit effects, period effects and both."""
    r = lambda G: (lambda A: _ls(A[:, 0], A[:, 1:]))(absorb(np.column_stack([y, X]), G)) if G else _ls(y, np.column_stack([X, one(S)]))
    e0, W0 = r([])
    s0, k0 = e0 @ e0, W0.shape[1]
    out = []
    S1 = {}
    for nm, G in (("Unit effects", [S.id]), ("Period effects", [S.t]), ("Unit and period effects", [S.id, S.t])):
        e, W = r(G)
        k = W.shape[1] + fedof(G)
        S1[nm] = (e @ e, k)
        out.append(rf(nm, (s0 - e @ e) / (k - k0) / (e @ e / (S.n - k)), k - k0, S.n - k, "Pooled regression is enough"))
    a, k = S1["Unit and period effects"]
    for nm, o in (("Period effects given unit effects", "Unit effects"), ("Unit effects given period effects", "Period effects")):
        b, j = S1[o]
        out.append(rf(nm, (b - a) / (k - j) / (a / (S.n - k)), k - j, S.n - k, "The added effects are zero"))
    return out


def effects_lm(S, y, X):
    """Lagrange multiplier tests for random effects from the pooled residuals; unbalanced panels allowed."""
    u, W = _ls(y, np.column_stack([X, one(S)]))
    s = u @ u
    n, k = S.n, W.shape[1]
    A = np.linalg.inv(W.T @ W)

    def parts(g):
        c = np.bincount(g).astype(float)
        z = n / np.sqrt(2 * ((c ** 2).sum() - n)) * ((gsum(u, g) ** 2).sum() / s - 1)
        m = gsum(W, g)
        B = A @ (m.T @ m)
        t1 = n - np.trace(B)
        C = (m * c[:, None]).T @ m
        t2 = (c ** 2).sum() - 2 * np.trace(A @ C) + np.trace(B @ B)
        q = n - k
        E = t1 / q
        v = 2 * (q * t2 - t1 ** 2) / (q ** 2 * (q + 2))
        return z, ((gsum(u, g) ** 2).sum() / s - E) / np.sqrt(v), (c ** 2).sum() - n
    z1, s1, M1 = parts(S.id)
    z2, s2, M2 = parts(S.t)
    out = []
    H = "The variance of the unit effects is zero", "The variance of the period effects is zero", "Both variances are zero"
    for nm, z, q, h in (("Unit effects", z1, s1, H[0]), ("Period effects", z2, s2, H[1])):
        out += [rchi(f"{nm}: Breusch-Pagan", z * z, 1, h), rz(f"{nm}: Honda", z, h, True), rz(f"{nm}: standardised LM (Moulton-Randolph)", q, h, True)]
        out.append(row(f"{nm}: one-sided LM", max(z, 0) ** 2, "½χ²(0) + ½χ²(1)", .5 * chi(z * z, 1) if z > 0 else 1., h, "xttest0" if nm[0] == "U" else ""))
    out += [rchi("Both effects: Breusch-Pagan", z1 ** 2 + z2 ** 2, 2, H[2]), rz("Both effects: Honda", (z1 + z2) / np.sqrt(2), H[2], True),
            rz("Both effects: King-Wu", (np.sqrt(M1) * z1 + np.sqrt(M2) * z2) / np.sqrt(M1 + M2), H[2], True)]
    g = max(z1, 0) ** 2 + max(z2, 0) ** 2
    out.append(row("Both effects: Gourieroux-Holly-Monfort", g, "¼χ²(0) + ½χ²(1) + ¼χ²(2)", .5 * chi(g, 1) + .25 * chi(g, 2) if g > 0 else 1., H[2]))
    c = (gsum(u, S.id) ** 2 - gsum(u * u, S.id)) / 2
    out.append(rz("Unit effects: Wooldridge (no distributional assumption)", c.sum() / np.sqrt(c @ c), "No unobserved unit effects"))
    return out


def effects_serial(S, y, X):
    """Random effects against serial correlation: Bera, Sosa-Escudero and Yoon (2001), Sosa-Escudero and Bera (2008)."""
    u, _ = _ls(y, np.column_stack([X, one(S)]))
    s = u @ u
    n, N = S.n, S.N
    M = float((S.Ti.astype(float) ** 2).sum())
    a, b, _, _ = lagpair(u, S.id, S.tt)
    A = 1 - (gsum(u, S.id) ** 2).sum() / s
    B = a @ b / (a @ a)
    m = n - N                                      # pairs of adjacent observations
    d = M - 3 * n + 2 * N
    lm = .5 * n ** 2 * A ** 2 / (M - n)
    lr = n ** 2 * B ** 2 / m
    alm = .5 * n ** 2 * (A + 2 * B) ** 2 / d if d > 0 else np.nan
    q = 2 * m / (M - n)
    alr = n ** 2 * (B + q / 2 * A) ** 2 / (m * (1 - q)) if q < 1 else np.nan
    h = ("No random unit effects", "No first-order serial correlation", "Neither random effects nor serial correlation")
    out = [rchi("Random effects, LM", lm, 1, h[0], "xttest1. Assumes no serial correlation"),
           rchi("Random effects, adjusted LM", alm, 1, h[0], "xttest1. Valid with serial correlation"),
           rz("Random effects, one-sided LM", -np.sqrt(n ** 2 / 2 / (M - n)) * A, h[0], True, "xttest1. Assumes no serial correlation"),
           rz("Random effects, one-sided adjusted LM", -np.sqrt(n ** 2 / 2 / d) * (A + 2 * B) if d > 0 else np.nan, h[0], True, "xttest1. Valid with serial correlation"),
           rchi("Serial correlation, LM", lr, 1, h[1], "xttest1. Assumes no random effects"),
           rchi("Serial correlation, adjusted LM", alr, 1, h[1], "xttest1. Valid with random effects"),
           rchi("Joint LM", lm + alr, 2, h[2], "xttest1")]
    try:
        z = _bl95(S, y, X)
        out.append(rz("Serial correlation under random effects (Baltagi-Li 1995)", z, h[1], note="Maximum likelihood random effects"))
    except (ModelError, np.linalg.LinAlgError):
        pass
    return out


def _bl95(S, y, X):
    r = static.remle(S, y, X, [str(j) for j in range(X.shape[1])])
    se2, su2 = r.sigma_e ** 2, r.sigma_u ** 2
    W = np.column_stack([X, one(S)])
    # generalised least squares at the likelihood variances
    c = 1 - np.sqrt(se2 / (S.Ti * su2 + se2))
    q = lambda a: a - (c[S.id] * gmean(a, S.id).T).T
    b = np.linalg.lstsq(q(W), q(y), rcond=None)[0]
    u = y - W @ b
    I, D = np.zeros((3, 3)), 0.
    st = np.r_[0, np.cumsum(S.Ti)]
    for T in np.unique(S.Ti):
        O = np.linalg.inv(se2 * np.eye(T) + su2)
        G = se2 * (np.eye(T, k=1) + np.eye(T, k=-1))
        P = [O, O @ np.ones((T, T)), O @ G]
        w = np.where(S.Ti == T)[0]
        J = np.array([[.5 * np.trace(a @ b) for a in P] for b in P])
        I += len(w) * J
        U = u[st[w][:, None] + np.arange(T)] @ O
        D += .5 * np.einsum("nt,ts,ns->", U, G, U) - len(w) * .5 * np.trace(P[2])
    return float(D * np.sqrt(np.linalg.inv(I)[2, 2]))


# ------------------------------------------------- poolability
def hsiao(S, y, X, names):
    """Homogeneity of intercepts and slopes across units (Hsiao): F tests and heteroskedasticity-robust Wald tests."""
    k = X.shape[1]
    c = np.bincount(S.id)
    keep = c > k + 1
    g = keep[S.id]
    if keep.sum() < 2:
        raise ModelError("No two units have enough periods for their own regression.")
    i = np.unique(S.id[g], return_inverse=True)[1]
    y, X = y[g], X[g]
    N, n = i.max() + 1, len(y)
    Z = np.column_stack([np.ones(n), X])
    s1 = 0.
    B, V, SS = np.zeros((N, k + 1)), np.zeros((N, k + 1, k + 1)), np.zeros(N)
    for a in range(N):
        m = i == a
        w = Z[m]
        if len(indep(w)) < k + 1:
            raise ModelError("A regressor is constant inside a unit. Unit regressions need variation in every unit.")
        A = np.linalg.inv(w.T @ w)
        B[a] = A @ w.T @ y[m]
        e = y[m] - w @ B[a]
        SS[a] = e @ e
        V[a] = A @ ((w * e[:, None]).T @ (w * e[:, None])) @ A * m.sum() / (m.sum() - k - 1)
        s1 += e @ e
    dm = lambda a: a - gmean(a, i)
    s2 = (_ls(dm(y), dm(X))[0] ** 2).sum()
    s3 = (_ls(y, Z)[0] ** 2).sum()
    d1 = n - N * (k + 1)
    out = [rf("F1: same intercepts and slopes", (s3 - s1) / ((N - 1) * (k + 1)) / (s1 / d1), (N - 1) * (k + 1), d1, "One regression for all units"),
           rf("F2: same slopes", (s2 - s1) / ((N - 1) * k) / (s1 / d1), (N - 1) * k, d1, "Slopes do not differ across units"),
           rf("F3: same intercepts given the same slopes", (s3 - s2) / (N - 1) / (s2 / (n - N - k)), N - 1, n - N - k, "Intercepts do not differ across units")]

    def wald(ix):
        Vi = np.stack([np.linalg.inv(v[np.ix_(ix, ix)]) for v in V])
        b = B[:, ix]
        m = np.linalg.solve(Vi.sum(0), np.einsum("nij,nj->i", Vi, b))
        return float(np.einsum("ni,nij,nj->", b - m, Vi, b - m)), (N - 1) * len(ix)
    a = list(range(k + 1))
    out.append(rchi("Robust Wald: same intercepts and slopes", *wald(a), "One regression for all units", "HC1 in each unit"))
    out.append(rchi("Robust Wald: same slopes", *wald(a[1:]), "Slopes do not differ across units", "HC1 in each unit"))
    A3 = np.column_stack([np.eye(N)[i][:, 1:], Z]) if N <= 400 else None
    if A3 is not None:                             # unit dummies with common slopes, HC1
        G = np.linalg.pinv(A3.T @ A3, hermitian=True)
        b3 = G @ A3.T @ y
        u = A3 * (y - A3 @ b3)[:, None]
        V3 = (G @ (u.T @ u) @ G)[:N - 1, :N - 1] * n / (n - N - k)
        out.append(rchi("Robust Wald: same intercepts given the same slopes", float(b3[:N - 1] @ np.linalg.lstsq(V3, b3[:N - 1], rcond=None)[0]), N - 1, "Intercepts do not differ across units", "HC1"))
    return out, B


def unitreg(S, y, X, names):
    """Regressions unit by unit: coefficients, their spread over units, the part that is sampling noise, and the analysis of covariance behind the F tests."""
    k = X.shape[1]
    keep = np.where(np.bincount(S.id) > k + 1)[0]
    if len(keep) < 2:
        raise ModelError("No two units have enough periods for their own regression.")
    B, E, R2, V, ss, n = [], [], [], [], 0., 0
    Xs, ys, ii = [], [], []
    for a, u in enumerate(keep):
        m = S.id == u
        w, v = np.column_stack([np.ones(m.sum()), X[m]]), y[m]
        if len(indep(w)) < k + 1:
            raise ModelError("A regressor is constant inside a unit. Unit regressions need variation in every unit.")
        A = np.linalg.inv(w.T @ w)
        b = A @ w.T @ v
        e = v - w @ b
        s = e @ e / (m.sum() - k - 1)
        B.append(b), V.append(A * s), E.append(np.sqrt(np.diag(A) * s)), R2.append(1 - e @ e / max(((v - v.mean()) ** 2).sum(), 1e-300))
        ss, n = ss + e @ e, n + m.sum()
        Xs.append(X[m]), ys.append(v), ii.append(np.full(m.sum(), a))
    B, E, V, N = np.array(B), np.array(E), np.array(V), len(keep)
    Xa, ya, i = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ii)
    dm = lambda a: a - gmean(a, i)
    e2, _ = _ls(dm(ya), dm(Xa))
    e3, _ = _ls(ya, np.column_stack([np.ones(n), Xa]))
    anc = [("Own intercept and slopes for each unit", float(ss), int(n - N * (k + 1))), ("Own intercepts, common slopes", float(e2 @ e2), int(n - N - k)), ("One regression for all units", float(e3 @ e3), int(n - k - 1))]
    from scipy.stats import f as F
    d1, d2, d3 = anc[0][2], anc[1][2], anc[2][2]
    crit = [float(F.ppf(.95, d3 - d1, d1)), float(F.ppf(.95, d2 - d1, d1)), float(F.ppf(.95, d3 - d2, d2))]
    bt, wn = B.var(0, ddof=1), (E ** 2).mean(0)
    true = np.maximum(bt - wn, 0)
    ij = np.linalg.inv(V[:, 1:, 1:])
    bw = np.linalg.solve(ij.sum(0), np.einsum("nij,nj->i", ij, B[:, 1:]))
    sw = float(np.einsum("ni,nij,nj->", B[:, 1:] - bw, ij, B[:, 1:] - bw))
    return dict(B=B, se=E, r2=np.array(R2), names=["Constant"] + list(names), units=keep, ancova=anc, crit=crit, between=bt, noise=wn, true=true, swamy=rchi("Swamy: same slopes in all units", sw, k * (N - 1), "Slopes do not differ across units", "Weighted by the unit variances"))


# ------------------------------------------------- heteroskedasticity
def hetero(S, y, X, model="fe", names=()):
    e, W, i, t, K = resid(S, y, X, model)
    n = len(e)
    fit = None
    Z = X if model != "fd" else W[:, :X.shape[1]]
    h0 = "Constant error variance"
    e2, s2 = e * e, e @ e / n
    out = []

    def aux(v, Q, lab, note=""):
        Q1 = np.column_stack([np.ones(n), Q])
        Q1 = Q1[:, indep(Q1)]
        q = Q1.shape[1] - 1
        f = v - _ls(v, Q1)[0]
        r2 = 1 - ((v - f) ** 2).sum() / ((v - v.mean()) ** 2).sum()
        return r2, q
    g = e2 / s2
    f = g - _ls(g, np.column_stack([np.ones(n), Z]))[0]
    r2, k = aux(e2, Z, "")
    out.append(rchi("Breusch-Pagan", ((f - 1) ** 2).sum() / 2, k, h0, "Normal errors"))
    out.append(rchi("Koenker", n * r2, k, h0, "Studentised"))
    if model == "fe":
        r3, k3 = aux(e2, X - gmean(X, S.id), "")
        out.append(rchi("Juhl and Sosa-Escudero, levels", n * r2, k, h0, "xttest4, first line"))
        out.append(rchi("Juhl and Sosa-Escudero, within units", n * r3, k3, h0, "xttest4, second line. Allows variances that differ by unit"))
    out.append(rf("Juhl and Sosa-Escudero, F form" if model in ("fe", "two") else "Studentised F", r2 / k / ((1 - r2) / (n - k - 1)), k, n - k - 1, h0))
    m = Z.shape[1]
    Q = np.column_stack([Z] + [Z[:, a] * Z[:, b] for a in range(m) for b in range(a, m)])
    Q = (Q - Q.mean(0)) / np.maximum(Q.std(0), 1e-300)
    if Q.shape[1] < n / 3:
        r2, k = aux(e2, Q, "")
        out.append(rchi("White", n * r2, k, h0, "Levels, squares and products"))
    if model != "fd":
        A = absorb(np.column_stack([y, X]), [S.id] + ([S.t] if model == "two" else [])) if model in ("fe", "two") else np.column_stack([y, X])
        b = np.linalg.lstsq(A[:, 1:] if model in ("fe", "two") else np.column_stack([A[:, 1:], np.ones(n)]), A[:, 0], rcond=None)[0][:X.shape[1]]
        fit = X @ b
        fit = fit - fit.mean() + y.mean()
        r2, _ = aux(g, fit, "")
        out.append(rchi("Cook-Weisberg on the fitted value", r2 * ((g - g.mean()) ** 2).sum() / 2, 1, h0))
        for lab, v in (("Hall-Pagan: fitted value", fit), ("Hall-Pagan: squared fitted value", fit ** 2), ("Hall-Pagan: log squared fitted value", np.log(np.maximum(fit ** 2, 1e-300)))):
            out.append(rchi(lab, n * aux(e2, v, "")[0], 1, h0))
    a, b1, _, _ = lagpair(e2, i, t)
    if len(a) > 10:
        r = np.corrcoef(a, b1)[0, 1]
        out.append(rchi("ARCH(1) in the panel", len(a) * r * r, 1, "No autoregressive conditional variance"))
    c = np.bincount(i)
    N = len(c)
    si = np.bincount(i, e2) / c
    h1 = "Same variance in every unit"
    g3 = c > 2
    if g3.sum() > 1:
        vi = np.bincount(i, (e2 - si[i]) ** 2) / np.maximum(c * (c - 1.), 1)
        q = g3 & (vi > 1e-12 * s2 ** 2)
        out.append(rchi("Groupwise: modified Wald (Greene)", ((si - s2) ** 2 / np.where(q, vi, 1))[q].sum(), q.sum(), h1, "xttest3. Rejects too often when periods are few"))
    if g3.all():
        out.append(rchi("Groupwise: LM", (c / 2 * (si / s2 - 1) ** 2).sum(), N - 1, h1))
        out.append(rchi("Groupwise: likelihood ratio", n * np.log(s2) - (c * np.log(si)).sum(), N - 1, h1))
        z = np.abs(e - np.array([np.median(e[i == j]) for j in range(N)])[i])
        zi = np.bincount(i, z) / c
        out.append(rf("Groupwise: Levene-Brown-Forsythe", (c * (zi - z.mean()) ** 2).sum() / (N - 1) / (((z - zi[i]) ** 2).sum() / (n - N)), N - 1, n - N, h1, "Robust to non-normal errors"))
    return out


def rehet(S, y, X):
    """Heteroskedasticity of the unit effect and of the remainder, apart and together (Montes-Rojas and Sosa-Escudero 2011)."""
    w, _ = _ls(y, np.column_stack([X, one(S)]))
    m = gmean(w, S.id, False)
    d2 = (w - m[S.id]) ** 2
    A, B = X - gmean(X, S.id), gmean(X, S.id, False)
    ok = S.Ti > 1

    def nr2(v, Z):
        Z = np.column_stack([np.ones(len(v)), Z])
        Z = Z[:, indep(Z)]
        return len(v) * (1 - (_ls(v, Z)[0] ** 2).sum() / ((v - v.mean()) ** 2).sum()), Z.shape[1] - 1
    a, ka = nr2(d2, A)
    b, kb = nr2((m ** 2 - np.bincount(S.id, d2) / np.maximum(S.Ti - 1, 1) / S.Ti)[ok], B[ok])
    return [rchi("Error e: Montes-Rojas and Sosa-Escudero", a, ka, "Constant variance of the error e", "xttest4. The unit effect may have any variance"),
            rchi("Unit effect u: Montes-Rojas and Sosa-Escudero", b, kb, "Constant variance of the unit effect u", "xttest4. The error e may have any variance"),
            rchi("Both parts: Montes-Rojas and Sosa-Escudero", a + b, ka + kb, "Constant variance of both parts", "xttest4")]


def kezdi(S, y, X):
    """Tests of the error structure behind the standard errors of fixed effects (Kezdi 2003): robust variance against three simpler ones."""
    M = absorb(np.column_stack([y, X]), [S.id])
    Z = M[:, 1:]
    Z = Z[:, indep(Z)]
    e = _ls(M[:, 0], Z)[0]
    T, N, K = S.Ti.astype(float), S.N, Z.shape[1]
    s2 = e @ e / (S.n - N)
    r, c = np.tril_indices(K)
    ze = Z * e[:, None]
    P = gsum(ze, S.id)
    G = P[:, r] * P[:, c]                                   # vech of X'ee'X, unit by unit
    D = gsum(ze[:, r] * ze[:, c], S.id)                     # X' diag(e2) X
    F = s2 * gsum(Z[:, r] * Z[:, c], S.id)                  # s2 X'X
    out = []

    def stat(v, W):
        d = v.sum(0) / N
        C = W.T @ W / N
        return float(N * d @ np.linalg.pinv(C, hermitian=True) @ d), int(np.linalg.matrix_rank(C, hermitian=True))
    if (T == T[0]).all() and T[0] <= 200:
        t = int(T[0])
        E = e.reshape(N, t)
        Q = Z.reshape(N, t, K)
        O = E.T @ E / N
        H = np.einsum("nta,ts,nsb->nab", Q, O, Q, optimize=True)[:, r, c]
        out.append(rchi("Kezdi: no heteroskedasticity across units", *stat(H - G, G - H), "Same error covariance in every unit", "xttest4, H1. Allows serial correlation"))
    out.append(rchi("Kezdi: no serial correlation", *stat(D * (T / np.maximum(T - 1, 1))[:, None] - G, G - D), "Errors or regressors are not serially correlated", "xttest4, H2. Allows heteroskedasticity"))
    out.append(rchi("Kezdi: neither of the two", *stat(F - G, G - F), "Constant variance and no serial correlation", "xttest4, H3. If rejected, use clustered errors"))
    return out


# ------------------------------------------------- serial correlation
def serial(S, y, X, model="fe", lags=2):
    e, W, i, t, K = resid(S, y, X, model)
    n = len(e)
    s = e @ e
    c = np.bincount(i)
    N = len(c)
    out = []
    h0 = "No serial correlation"
    a, b, g, _ = lagpair(e, i, t)
    m = a @ b
    out.append(rchi("Baltagi-Li LM", m * m / (b @ b * s / n), 1, h0, "Many periods" if model in ("fe", "two") else ""))
    pi = np.bincount(g, a * b, minlength=N)
    if model in ("fe", "two"):                     # within residuals are correlated by construction
        T = c.astype(float)
        z = np.bincount(g, a * b + b * b / np.maximum(T[g] - 1, 1), minlength=N)
        out.append(rz("Born and Breitung LM (first order)", z.sum() / np.sqrt((z ** 2).sum() - z.sum() ** 2 / N), h0, note="Any number of periods"))
        for p in range(1, lags + 1):
            Q = _qp(e, i, t, y, X, S, p)
            if Q:
                out.append(rchi(f"Born and Breitung Q({p})", Q, p, h0 + f" up to order {p}"))
        q = _hr(e, i)
        if q is not None:
            out.append(rz("Born and Breitung, heteroskedasticity robust", q, h0, note="At least four periods without gaps"))
        q = _inoue(e, i, t, lags)
        if q:
            out.append(rchi("Inoue and Solon LM", q[0], q[1], "No serial correlation of any order considered", "Balanced panel"))
        # Wooldridge's regression of the within residual on its lag
        x = np.column_stack([np.ones(len(a)), b])
        A = np.linalg.inv(x.T @ x)
        r = A @ x.T @ a
        v = a - x @ r
        V = A @ crude(x * v[:, None], g) @ A
        r0 = -np.mean(1 / np.maximum(T[g] - 1, 1))
        out.append(rf("Wooldridge, within residuals", (r[1] - r0) ** 2 / V[1, 1], 1, len(a) - 2, f"Slope equals {r0:.3f}", "Few periods"))
    else:
        out.append(rchi("Robust LM (Wooldridge)", pi.sum() ** 2 / (pi ** 2).sum(), 1, h0))
    Z = np.array([np.bincount(q[2], q[0] * q[1], minlength=N) for q in (lagpair(e, i, t, l) for l in range(1, lags + 1))])
    d = (Z ** 2).sum(1)
    if (d > 0).all():
        out.append(rchi(f"Chen portmanteau ({lags})", (Z.sum(1) ** 2 / d).sum(), lags, h0 + f" up to order {lags}"))
    # Breusch-Godfrey on the transformed data
    L = np.zeros((n, lags))
    for l in range(1, lags + 1):
        q = lagpair(e, i, t, l)
        L[q[3], l - 1] = q[1]
    v, Q = _ls(e, np.column_stack([W, L]))
    r2 = 1 - v @ v / s
    out.append(rchi(f"Breusch-Godfrey ({lags})", n * r2, lags, h0 + f" up to order {lags}"))
    out.append(rf(f"Breusch-Godfrey F ({lags})", r2 / lags / ((1 - r2) / (n - K - lags)), lags, n - K - lags, h0 + f" up to order {lags}"))
    if model != "fd":
        f, _, g, _ , _ = resid(S, y, X, "fd")
        tt = S.tt[S.lagrow(1) >= 0]
        a, b, g, _ = lagpair(f, g, tt)
        if len(a) > 5:
            x = np.column_stack([np.ones(len(a)), b])
            A = np.linalg.inv(x.T @ x)
            r = A @ x.T @ a
            V = A @ crude(x * (a - x @ r)[:, None], g) @ A
            G = len(np.unique(g))
            w = depend.wooldridge(S.cube(y), np.stack([S.cube(x) for x in X.T], -1))
            out.append(rf("Wooldridge (Drukker 2003)", w[0], 1, G - 1, "No first-order serial correlation"))
            out.append(rf("Wooldridge, differences: errors in levels", (r[1] + .5) ** 2 / V[1, 1] * (G - 1) / G, 1, G - 1, "Errors in levels are uncorrelated"))
            out.append(rf("Wooldridge, differences: errors in changes", r[1] ** 2 / V[1, 1] * (G - 1) / G, 1, G - 1, "Errors in changes are uncorrelated"))
    d1 = (lambda q: ((q[0] - q[1]) ** 2).sum())(lagpair(e, i, t)) / s
    st = np.r_[True, i[1:] != i[:-1]]
    en = np.r_[i[1:] != i[:-1], True]
    gap = np.zeros(n, bool)
    gap[lagpair(e, i, t)[3]] = True
    lead = np.zeros(n, bool)
    lead[np.maximum(lagpair(e, i, t)[3] - 1, 0)] = True
    dw = d1 + (e[~gap & ~st] ** 2).sum() / s
    lbi = dw + ((e[~lead & ~en] ** 2).sum() + (e[st] ** 2).sum() + (e[en] ** 2).sum()) / s
    out.append(row("Durbin-Watson (Bhargava, Franzini and Narendranathan)", dw, "about 2 without correlation", np.nan, h0, "Descriptive"))
    out.append(row("Baltagi-Wu locally best invariant", lbi, "about 2 without correlation", np.nan, h0, "Descriptive"))
    return out


def _qp(e, i, t, y, X, S, p):
    """Q(p) of Born and Breitung (2016); u: residual that keeps the unit effect."""
    N = i.max() + 1
    c = np.bincount(i).astype(float)
    Z = np.zeros((len(e), p))
    for k in range(1, p + 1):
        a = lagpair(e, i, t, k)
        Z[a[3], k - 1] = a[1]
        Z[:, k - 1] += np.where(c[i] > k, (c[i] - k) / np.maximum(c[i] ** 2 - c[i], 1), 0) * e
    g = gsum(Z * e[:, None], i, N)
    s = g.sum(0)
    V = g.T @ g - np.outer(s, s) / N
    if np.linalg.matrix_rank(V) < p:
        return None
    return float(s @ np.linalg.solve(V, s))


def _hr(e, i):
    """Forward and backward recursively demeaned residuals (Born and Breitung 2016)."""
    z = []
    st = np.r_[0, np.cumsum(np.bincount(i))]
    for a, b in zip(st[:-1], st[1:]):
        u = e[a:b]
        T = len(u)
        if T < 4:
            continue
        t = np.arange(2, T - 1)                    # zero-based position of the later residual
        cs = np.r_[0, np.cumsum(u)]
        past = u[t - 1] - cs[t] / t                 # backward: lag minus the mean of the past
        fut = u[t] - (cs[T] - cs[t]) / (T - t)      # forward: residual minus the mean of the future
        z.append(past @ fut)
    z = np.array(z)
    return float(z.sum() / np.sqrt(z @ z - z.sum() ** 2 / len(z))) if len(z) > 2 else None


def _inoue(e, i, t, p):
    N = i.max() + 1
    T = np.bincount(i)
    if (T != T[0]).any() or len(np.unique(t)) != T[0]:
        return None
    T = T[0]
    E = e.reshape(N, T)
    a, b = np.triu_indices(T, 1)
    m = (b - a <= p) & ((b < T - 1) if p >= T - 1 else True)
    a, b = a[m], b[m]
    if len(a) >= N:
        return None
    s = E[:, a] * E[:, b] + ((E ** 2).sum(1) / (T - 1) / T)[:, None]
    S = s.T @ s
    if np.linalg.matrix_rank(S) < len(a):
        return None
    g = s.sum(0)
    return float(g @ np.linalg.solve(S, g)), len(a)


# ------------------------------------------------- cross-section dependence
def dependence(S, y, X, model="fe", names=()):
    e, W, i, t, K = resid(S, y, X, model)
    N = i.max() + 1
    T = t.max() - t.min() + 1
    E = np.full((T, N), np.nan)
    E[t - t.min(), i] = e
    R, n = depend.corr(E)
    a, b = np.triu_indices(N, 1)
    r, c = R[a, b], n[a, b].astype(float)
    ok = np.isfinite(r)
    r, c = r[ok], c[ok]
    m = len(r)
    if not m:
        raise ModelError("No pair of units has three periods in common.")
    h0 = "No cross-section dependence"
    out = []
    lm = (c * r * r).sum()
    cds = np.sqrt(1 / m) * (np.sqrt(c) * r).sum()
    out.append(rz("Pesaran CD", cds, "Weak dependence at most"))
    out.append(rchi("Breusch-Pagan LM", lm, m, h0, "xttest2. Few units, many periods"))
    sl = np.sqrt(.5 / m) * (c * r * r - 1).sum()
    out.append(rz("Scaled LM", sl, h0, note="Many periods"))
    bal = np.isfinite(E).all()
    if bal and model in ("fe", "two"):
        out.append(rz("Bias-corrected scaled LM (Baltagi, Feng and Kao)", sl - N / (2 * (T - 1)), h0, note="Balanced panel"))
    q = lagpair(e, i, t)
    r1 = float(np.clip(q[0] @ q[1] / (e @ e), -.99, .99))
    out.append(rz("CD corrected for serial correlation (Baltagi, Kao and Peng)", cds / np.sqrt((1 + r1 ** 2) / (1 - r1 ** 2)), h0))
    if (c > X.shape[1] + 4).all():                 # adjusted LM of Pesaran, Ullah and Yamagata
        k = X.shape[1] + 1
        z = np.where(np.isfinite(E), 1., 0)
        P = {}
        for u in range(N):
            w = np.isfinite(E[:, u])
            x = np.zeros((T, k))
            j = i == u
            x[t[j] - t.min()] = np.column_stack([np.ones(j.sum()), (X if model != "fd" else W[:, :X.shape[1]])[j]])
            M = np.diag(w.astype(float)) - x @ np.linalg.pinv(x.T @ x, hermitian=True) @ x.T
            P[u] = M
        if N <= 80:
            s = 0.
            for (u, v), rr, cc in zip(np.column_stack([a, b])[ok], r, c):
                A = P[u] @ P[v]
                f = cc - k
                t1 = np.trace(A)
                t2 = np.trace(A @ A)
                a2 = 3 * (((f - 8) * (f + 2) + 24) / ((f + 2) * (f - 2) * (f - 4))) ** 2 if f > 4 else np.nan
                a1 = a2 - 1 / (f - 2) ** 2
                v2 = t1 ** 2 * a1 + 2 * t2 * a2
                s += (f * rr * rr - t1 / f) / np.sqrt(v2)
            if np.isfinite(s):
                out.append(rz("Bias-adjusted LM (Pesaran, Ullah and Yamagata)", np.sqrt(1 / m) * s, h0))
    return out, R, E, dict(mean=float(r.mean()), absmean=float(np.abs(r).mean()), pairs=m)


# ------------------------------------------------- distribution and functional form
def normality(e):
    n = len(e)
    u = (e - e.mean()) / e.std()
    sk, ku = (u ** 3).mean(), (u ** 4).mean()
    h0 = "Normal errors"
    out = [rchi("Jarque-Bera", n / 6 * (sk ** 2 + (ku - 3) ** 2 / 4), 2, h0)]
    k2, p = stats.normaltest(e) if n >= 20 else (np.nan, np.nan)
    out.append(row("D'Agostino-Pearson", k2, "χ²(2)", p, h0))
    g = np.abs(u).mean()
    out.append(rz("Geary", (g - .7979) * np.sqrt(n) / .2123, h0, note="Mean absolute deviation"))
    z = np.sort(u)
    F = np.clip(stats.norm.cdf((e[np.argsort(e)] - e.mean()) / e.std(ddof=1)), 1e-15, 1 - 1e-15)
    j = np.arange(1, n + 1)
    A = -n - ((2 * j - 1) * (np.log(F) + np.log(1 - F[::-1]))).mean()
    A1 = A * (1 + .75 / n + 2.25 / n ** 2)
    p = np.exp(1.2937 - 5.709 * A1 + .0186 * A1 ** 2) if A1 >= .6 else np.exp(.9177 - 4.279 * A1 - 1.38 * A1 ** 2) if A1 >= .34 else 1 - np.exp(-8.318 + 42.796 * A1 - 59.938 * A1 ** 2) if A1 >= .2 else 1 - np.exp(-13.436 + 101.14 * A1 - 223.73 * A1 ** 2)
    out.append(row("Anderson-Darling", A1, "Stephens", float(np.clip(p, 0, 1)), h0))
    if 8 <= n <= 5000:
        w, p = stats.shapiro(e)
        out.append(row("Shapiro-Wilk", w, "W", p, h0))
    return out, float(sk), float(ku)


ECN = ["Skewness of the error e", "Excess kurtosis of the error e", "Skewness of the unit effect u", "Excess kurtosis of the unit effect u"]


def ecnorm(S, y, X, coef="ols", reps=499, seed=1, level=95):
    """Skewness, kurtosis and normality of the two parts of y = xb + u + e (Galvao, Montes-Rojas, Sosa-Escudero and Wang 2013; Alejo et al. 2015).

    The unit effect and the remainder are tested apart. Whole units are resampled and the regression is run again in each replication.
    coef: ols, re (random effects, with the estimated variance components held fixed) or fe.
    """
    i, N = S.id, S.N
    T = S.Ti.astype(float)
    g = T >= 3
    if g.sum() < 10:
        raise ModelError("These tests need at least ten units with three or more periods.")
    kp = np.array(indep(np.column_stack([np.ones(S.n), X]))[1:], int) - 1
    X = X[:, kp]
    if coef == "fe":
        A = absorb(np.column_stack([y, X]), [i])
        P, q = A[:, 1:], A[:, 0]
        k_ = indep(P)
        X, P = X[:, k_], P[:, k_]
    else:
        P, q = np.column_stack([X, np.ones(S.n)]), y
        if coef == "re":
            r = static.random(S, y, X, [str(v) for v in range(X.shape[1])])
            th = r.theta[i]
            P, q = P - th[:, None] * gmean(P, i), q - th * gmean(q, i)
    M = np.column_stack([y, X])
    mb = gmean(M, i, False)
    D = M - mb[i]
    a1, a2 = T ** 2 / np.maximum((T - 1) * (T - 2), 1), T / np.maximum(T - 1, 1)
    c1, c2 = 1 - 4 / T + 6 / T ** 2 - 3 / T ** 3, (T - 1) * (6 / T ** 2 - 9 / T ** 3)

    def parts(b):
        f = np.r_[1., -b]
        e, m = D @ f, mb @ f
        e2 = e * e
        return e, m, np.bincount(i, e2, N) / T, np.bincount(i, e2 * e, N) / T, np.bincount(i, e2 * e2, N) / T

    def mom(w, b):
        w = w * g
        k = w.sum()
        q_ = lambda a: float(w @ a) / k
        _, m, p2, p3, p4 = parts(b)
        s2, s3 = q_(p2 * a2), q_(p3 * a1)
        f = (q_(p4) - q_(c2) * s2 ** 2) / q_(c1)
        m = m - q_(m)
        u2 = q_(m ** 2) - q_(1 / T) * s2
        u3 = q_(m ** 3) - q_(1 / T ** 2) * s3
        u4 = q_(m ** 4) - 6 * u2 * q_(1 / T) * s2 - q_((f + 3 * (T - 1) * s2 ** 2) / T ** 3)
        c = np.array([s3, f - 3 * s2 ** 2, u3, u4 - 3 * u2 ** 2])
        v = max(u2, 0)
        with np.errstate(all="ignore"):
            z = np.array([s3 / s2 ** 1.5, f / s2 ** 2 - 3, u3 / v ** 1.5, u4 / v ** 2 - 3]) if v > 0 else np.array([s3 / s2 ** 1.5, f / s2 ** 2 - 3, np.nan, np.nan])
        return c, z, s2, u2

    def beta(w=None):
        W = P if w is None else P * w[i][:, None]
        return np.linalg.lstsq(W.T @ P, W.T @ q, rcond=None)[0][:X.shape[1]]
    b = beta()
    c, z, s2, u2 = mom(np.ones(N), b)
    r = np.random.default_rng(seed)
    B = []
    for _ in range(int(reps)):
        w = np.bincount(r.integers(0, N, N), minlength=N).astype(float)
        a = mom(w, beta(w))
        B.append(np.r_[a[0], a[1]])
    B = np.array(B)
    sc, sz = B[:, :4].std(0, ddof=1), np.nanstd(B[:, 4:], 0, ddof=1)
    rows, joint = [], {}
    for name, k, st in (("coefficient", c, sc), ("standardised", z, sz)):
        t = k / st
        J = [t[0] ** 2 + t[1] ** 2, t[2] ** 2 + t[3] ** 2]
        V = np.cov(B[:, :4].T) if name == "coefficient" else np.cov(B[np.isfinite(B).all(1), 4:].T)
        full = lambda a: float(k[a] @ np.linalg.solve(V[np.ix_(a, a)], k[a])) if np.isfinite(k[a]).all() else np.nan
        joint[name] = dict(t=t, sum=J, full=[full([0, 1]), full([2, 3]), full([0, 1, 2, 3])])
    e, m, *_ = parts(b)
    lo = (100 - level) / 2
    ci = np.nanpercentile(B, [lo, 100 - lo], axis=0)
    # change of each standardised measure when one unit is left out
    inf = None
    if N <= 1500:
        o = np.ones(N)
        inf = np.empty((N, 4))
        for h in range(N):
            o[h] = 0
            inf[h] = z - mom(o, b)[1]
            o[h] = 1
    return dict(c=c, z=z, sc=sc, sz=sz, B=B, ci=ci, joint=joint, s2=s2, u2=u2, e=e, u=m - m.mean(), b=b, g=g, inf=inf, reps=int(reps))


def ecrows(q, how="coefficient"):
    """The tests of ecnorm as rows of a table."""
    J = q["joint"][how]
    t, out = J["t"], []
    P = (("Error e", 0, "errors"), ("Unit effect u", 2, "unit effects"))
    for a, k, w in P:
        if not np.isfinite(t[k:k + 2]).all() or (k and q["u2"] <= 0):
            continue
        out += [rz(f"{a}: symmetry", t[k], "Zero skewness"), rz(f"{a}: normal tails", t[k + 1], "Zero excess kurtosis"),
                rchi(f"{a}: normality", J["sum"][k // 2], 2, f"Normal {w}", "Sum of the two squared statistics"), rchi(f"{a}: normality, correlated moments", J["full"][k // 2], 2, f"Normal {w}", "Uses the bootstrap covariance")]
    if q["u2"] > 0 and np.isfinite(J["full"][2]):
        out.append(rchi("Both parts: normality", J["full"][2], 4, "Normal errors and unit effects", "Uses the bootstrap covariance"))
    return out


def recomp(S, y, X, reps=199, seed=1, coef="fe"):
    """Short form of ecnorm for the summary pages."""
    return ecrows(ecnorm(S, y, X, coef, reps, seed))


def cscore(e, W0, Q, i):
    """Score test that added columns are irrelevant, errors clustered by unit: statistic and degrees of freedom."""
    Q = Q - W0 @ np.linalg.lstsq(W0, Q, rcond=None)[0]
    Q = Q[:, np.sqrt((Q ** 2).sum(0)) > 1e-8 * np.sqrt(len(Q))]
    Q = Q[:, indep(Q)] if Q.shape[1] else Q
    s = gsum(Q * e[:, None], np.unique(i, return_inverse=True)[1])
    r = Q.shape[1]
    if r < 1 or r >= len(s) - 1:
        return None
    m = s.sum(0)
    return float(m @ np.linalg.pinv(s.T @ s, hermitian=True) @ m), r


def _formset(S, y, X, model):
    """Fitted value in levels and a function that tests added columns: F test and test with errors clustered by unit."""
    q, c, lost, i, _ = tf(S, y, X, model)
    v, W0 = q(y), q(X) if c is None else np.column_stack([q(X), c])
    kp = indep(W0)
    b = np.zeros(W0.shape[1])
    b[kp] = np.linalg.lstsq(W0[:, kp], v, rcond=None)[0]
    e = v - W0 @ b
    W0 = W0[:, kp]
    fit = X @ b[:X.shape[1]]
    fit = fit + (b[-1] if c is not None and model != "fd" else y.mean() - fit.mean())
    k = W0.shape[1]

    def add(name, Q, h0="Linear form is adequate", note=""):
        Q = (Q - Q.mean(0)) / np.maximum(Q.std(0), 1e-300)
        W = np.column_stack([W0, q(Q)])
        W = W[:, indep(W)]
        r = W.shape[1] - k
        d = len(v) - lost - W.shape[1]
        if r < 1 or d < 1:
            return []
        u = _ls(v, W)[0]
        w = cscore(e, W0, W[:, k:], i)
        return [rf(name, (e @ e - u @ u) / r / (u @ u / d), r, d, h0, note)] + ([rchi(f"{name}, clustered", *w, h0, "Score test, errors clustered by unit")] if w else [])
    return fit, e, add


def form(S, y, X, model="fe", reps=0, seed=1):
    """RESET, and the kernel test of Lin, Li and Sun with a wild bootstrap."""
    f, e, add = _formset(S, y, X, model)
    f = (f - f.mean()) / f.std()
    out = []
    for q in (2, 3, 4):
        out += add(f"RESET with powers up to {q}", np.column_stack([f ** j for j in range(2, q + 1)]))
    if reps and S.n <= 2500 and model in ("fe", "two", "pool", "re", "re2"):
        j, p = depend.kernel_form(e, X, reps, seed)
        out.append(row("Lin, Li and Sun kernel test", j, "wild bootstrap", p, "Linear form is adequate"))
    return out


def fourier(S, y, X, model="fe"):
    """RESET with a Fourier series of the fitted value (DeBenedictis and Giles 1998) and the functional form test of White, as in resetxt."""
    f, e, add = _formset(S, y, X, model)
    L = np.pi * (2 * f - f.max() - f.min()) / (f.max() - f.min())
    Z = 2 * np.pi * np.sin(f) ** 2 - np.pi
    out = []
    for nm, w, t in (("ResetL", L, "Fitted value mapped linearly to (-π, π)"), ("ResetS", Z, "Fitted value mapped by a sine")):
        for m in (1, 2, 3):
            out += add(f"DeBenedictis-Giles {nm}{m}", np.column_stack([g(j * w) for j in range(1, m + 1) for g in (np.sin, np.cos)]), note=t)
    q = tf(S, y, X, model)[0]
    Q = np.column_stack([X, ((X - X.mean(0)) / np.maximum(X.std(0), 1e-300)) ** 2])
    Q = q(Q) if model == "fd" else Q
    Q = np.column_stack([np.ones(len(e)), Q])
    Q = Q[:, indep(Q)]
    v = e * e
    u = _ls(v, Q)[0]
    out.append(rchi("White functional form", len(v) * (1 - (u ** 2).sum() / ((v - v.mean()) ** 2).sum()), Q.shape[1] - 1, "Squared residuals do not depend on the regressors and their squares"))
    return out


# ------------------------------------------------- poolability
def poolab(S, y, X, names):
    """Can units and periods share one regression? Chow tests, the same tests under random effects (Roy 1957, Zellner 1962, Baltagi 2021),
    slopes of every period, and each unit against all others."""
    n, k = S.n, X.shape[1]
    Z = np.column_stack([X, np.ones(n)])
    Un, Pe, msg = [], [], []
    sse = lambda v, W: float((_ls(v, W)[0] ** 2).sum())

    def groups(v, W, g):
        """Sum of squares of separate regressions, their coefficients and the groups that are large enough."""
        s, K = 0., 0
        for a in np.unique(g):
            m = g == a
            q = indep(W[m])
            K += len(q)
            s += sse(v[m], W[m]) if m.sum() > len(q) else 0.
        return s, K

    def chow(name, v, W, g, h, note="", restricted=None, lost=0):
        s1, K1 = groups(v, W, g)
        s0, K0 = (sse(v, W), len(indep(W))) if restricted is None else restricted
        d1, d2 = K1 - K0, n - K1
        if d1 > 0 and d2 > 0:
            return [rf(name, (s0 - s1) / d1 / (s1 / d2), d1, d2, h, note)]
        msg.append(f"{name}: too few observations for separate regressions.")
        return []
    hu, hp = "The units share one regression", "The periods share one regression"
    r, _ = guardless(lambda: static.random(S, y, X, [str(j) for j in range(k)]))
    if r is not None:
        th = r.theta if np.ndim(r.theta) else np.full(S.N, r.theta)
        q = lambda a: a - (th[S.id] * gmean(a, S.id).T).T
        ys, Zs = q(y), q(Z)
    W = absorb(np.column_stack([y, X]), [S.id])
    Un += chow("Units: same intercepts and slopes (Chow)", y, Z, S.id, hu, "Independent errors. pooltest of plm, pooled model")
    Un += chow("Units: same slopes, own intercepts", y, Z, S.id, "The slopes are the same in all units", "pooltest of plm, fixed effects", (sse(W[:, 0], W[:, 1:]), len(indep(W[:, 1:])) + S.N))
    if r is not None:
        Un += chow("Units: Roy-Zellner, under random effects", ys, Zs, S.id, hu, "Allows a random effect of each unit")
    Pe += chow("Periods: same intercepts and slopes (Chow)", y, Z, S.t, hp, "Independent errors")
    D = absorb(np.column_stack([y, X]), [S.t])
    Pe += chow("Periods: same slopes, own intercepts", y, Z, S.t, "The slopes are the same in all periods", "", (sse(D[:, 0], D[:, 1:]), len(indep(D[:, 1:])) + S.T))
    P = np.eye(S.T)[S.t]
    by = None
    if S.T * k <= 400 and S.T * (k + 1) < n / 2:
        I = np.column_stack([X[:, a:a + 1] * P for a in range(k)])
        if r is not None:
            A = q(np.column_stack([I, P]))
            s1, K1 = sse(ys, A), len(indep(A))
            s0, K0 = sse(ys, Zs), len(indep(Zs))
            if K1 > K0:
                Pe.append(rf("Periods: Roy-Zellner, under random effects", (s0 - s1) / (K1 - K0) / (s1 / (n - K1)), K1 - K0, n - K1, hp, "Allows a random effect of each unit"))
        G = [S.id, S.t]
        A = absorb(np.column_stack([y, X, I]), G)
        v, X0, X1 = A[:, 0], A[:, 1:1 + k], A[:, 1 + k:]
        lost = fedof(G)
        s0, s1, K0, K1 = sse(v, X0), sse(v, X1), len(indep(X0)), len(indep(X1))
        if K1 > K0:
            Pe.append(rf("Periods: same slopes, with unit and period effects", (s0 - s1) / (K1 - K0) / (s1 / (n - lost - K1)), K1 - K0, n - lost - K1, "The slopes are the same in all periods"))
        if K1 == S.T * k:
            C = np.linalg.pinv(X1.T @ X1, hermitian=True)
            b = C @ X1.T @ v
            u = v - X1 @ b
            V = C @ crude(X1 * u[:, None], S.id) @ C * S.N / (S.N - 1)
            by = dict(b=b.reshape(k, S.T), se=np.sqrt(np.diag(V)).reshape(k, S.T), b0=np.linalg.lstsq(X0, v, rcond=None)[0])
        w = cscore(_ls(v, X0)[0], X0[:, indep(X0)], X1, S.id)
        if w:
            Pe.append(rchi("Periods: same slopes, with both effects, clustered", *w, "The slopes are the same in all periods", "Score test, errors clustered by unit"))
    else:
        msg.append("Slopes of every period need fewer periods or more observations.")
    # each unit against all the others, unit effects removed
    v, M = W[:, 0], W[:, 1:]
    ok = len(indep(M)) == k
    each = []
    if ok:
        A, c, yy = M.T @ M, M.T @ v, float(v @ v)
        full = yy - c @ np.linalg.solve(A, c)
        d = n - S.N - 2 * k
        for a in range(S.N):
            m = S.id == a
            if len(indep(M[m])) < k or m.sum() <= k + 1:
                continue
            Aa, ca, ya = M[m].T @ M[m], M[m].T @ v[m], float(v[m] @ v[m])
            ba, br = np.linalg.solve(Aa, ca), np.linalg.lstsq(A - Aa, c - ca, rcond=None)[0]
            s = ya - ca @ ba + (yy - ya) - (c - ca) @ br
            F = (full - s) / k / (s / d)
            each.append((a, F, fsf(F, k, d), ba, br))
    return dict(units=Un, periods=Pe, by=by, each=each, msg=msg, names=list(names))


def guardless(f):
    try:
        return f(), None
    except (ModelError, np.linalg.LinAlgError, ValueError) as e:
        return None, str(e)


# ------------------------------------------------- fixed or random effects
def hausman(S, y, X, names, reps=0, seed=1, cb=None, tune=1.345):
    """Hausman's comparison in its classical, robust, regression, bootstrap and outlier-robust versions."""
    v = [j for j in range(X.shape[1]) if (gmean(X[:, j], S.id) - X[:, j]).std() > 1e-9 * max(X[:, j].std(), 1e-300)]
    if not v:
        raise ModelError("The comparison needs regressors that vary over time.")
    nm = [names[j] for j in v]
    fe = static.within(S, y, X[:, v], nm, vce="iid")
    re = static.random(S, y, X, names, vce="iid")
    ix = [re.names.index(a) for a in nm if a in fe.names and a in re.names]
    iy = [fe.names.index(re.names[a]) for a in ix]
    k = len(ix)
    d = fe.b[iy] - re.b[ix]
    Vf, Vr = fe.V[np.ix_(iy, iy)], re.V[np.ix_(ix, ix)]
    h0 = "Random effects are uncorrelated with the regressors"

    def quad(V):
        w, U = np.linalg.eigh((V + V.T) / 2)
        g = np.abs(w) > 1e-10 * np.abs(w).max()
        return float(((U[:, g].T @ d) ** 2 / w[g]).sum()), int(g.sum()), bool((w[g] < 0).any())
    out = []
    q, r, neg = quad(Vf - Vr)
    out.append(rchi("Hausman", q, r, h0, "hausman. Not usable: the difference of the variances is not positive definite" if neg else "hausman"))
    if neg:
        out[-1]["p"] = np.nan
    # same error variance in both covariance matrices
    sr = re.sigma_ols ** 2 if hasattr(re, "sigma_ols") else None
    c = 1 - np.sqrt(re.sigma_e ** 2 / (S.Ti * re.sigma_u ** 2 + re.sigma_e ** 2))
    qd = lambda a: a - (c[S.id] * gmean(a, S.id).T).T
    ys, Xs, on = qd(y), qd(X), qd(np.ones(S.n))
    W = np.column_stack([Xs, on])
    W = W[:, indep(W)]
    er = _ls(ys, W)[0]
    s2r = er @ er / (S.n - W.shape[1])
    A = absorb(np.column_stack([y, X[:, v]]), [S.id])
    ef = _ls(A[:, 0], A[:, 1:])[0]
    s2f = ef @ ef / (S.n - S.N - len(v))
    Bf = np.linalg.inv(A[:, 1:].T @ A[:, 1:])
    Br = np.linalg.pinv(np.column_stack([Xs, on]).T @ np.column_stack([Xs, on]), hermitian=True)[:-1, :-1][np.ix_(v, v)]
    if len(v) == k:
        for lab, s, nt in (("Hausman, variance from random effects", s2r, "hausman, sigmamore"), ("Hausman, variance from fixed effects", s2f, "hausman, sigmaless")):
            q, r, _ = quad(s * (Bf - Br))
            out.append(rchi(lab, q, r, h0, nt))
    # regression form: within deviations added to the random-effects equation
    D = A[:, 1:]
    Q = np.column_stack([Xs, D, on])
    keep = indep(Q)
    Q = Q[:, keep]
    j = [a for a, b in enumerate(keep) if X.shape[1] <= b < X.shape[1] + D.shape[1]]
    e = _ls(ys, Q)[0]
    P = np.linalg.inv(Q.T @ Q)
    g = P @ Q.T @ ys
    adj = lambda K: S.N / (S.N - 1) * (S.n - 1) / (S.n - K)
    Vc = P @ crude(Q * e[:, None], S.id) @ P * adj(Q.shape[1])
    for lab, V, nt in (("Overidentification test (Sargan-Hansen)", P * (e @ e) / (S.n - Q.shape[1]), "xtoverid; estat mundlak"), ("Mundlak test, clustered by unit", Vc, "xtoverid and estat mundlak after clustered errors")):
        out.append(rchi(lab, g[j] @ np.linalg.solve(V[np.ix_(j, j)], g[j]), len(j), h0, nt))
    mund = dict(names=[nm[keep[a] - X.shape[1]] for a in j], b=-g[j], se=np.sqrt(np.diag(Vc)[j]))
    # the same test when one unit is left out
    infl = None
    if S.N <= 1500 and S.N > Q.shape[1] + 2:
        K = Q.shape[1]
        Gi = np.stack([gsum(Q * Q[:, a:a + 1], S.id) for a in range(K)], 2)
        ci = gsum(Q * ys[:, None], S.id)
        G0, c0, infl = Gi.sum(0), ci.sum(0), np.full(S.N, np.nan)
        for a in range(S.N):
            Pa = np.linalg.pinv(G0 - Gi[a], hermitian=True)
            ba = Pa @ (c0 - ci[a])
            sa = np.delete(ci - Gi @ ba, a, 0)
            Va = Pa @ (sa.T @ sa) @ Pa * (S.N - 1) / (S.N - 2)
            infl[a] = ba[j] @ np.linalg.pinv(Va[np.ix_(j, j)], hermitian=True) @ ba[j]
    # with period effects in both models
    if S.T > 1 and S.T + 2 * X.shape[1] < S.n / 2:
        Pd = np.eye(S.T)[S.t][:, 1:]
        X2 = np.column_stack([X, Pd])
        r2, _ = guardless(lambda: static.random(S, y, X2, [str(a) for a in range(X2.shape[1])]))
        if r2 is not None:
            th = (r2.theta if np.ndim(r2.theta) else np.full(S.N, r2.theta))[S.id]
            q2 = lambda a: a - (th * gmean(a, S.id).T).T
            W2 = np.column_stack([q2(X2), q2(np.ones(S.n)), absorb(Pd, [S.id]), D])
            k2 = indep(W2)
            W2 = W2[:, k2]
            h = [a for a, b in enumerate(k2) if b >= X2.shape[1] + 1 + Pd.shape[1]]
            v2 = q2(y)
            P2 = np.linalg.inv(W2.T @ W2)
            g2 = P2 @ W2.T @ v2
            V2 = P2 @ crude(W2 * (v2 - W2 @ g2)[:, None], S.id) @ P2 * adj(W2.shape[1])
            if h:
                out.append(rchi("Mundlak test with period effects, clustered", g2[h] @ np.linalg.solve(V2[np.ix_(h, h)], g2[h]), len(h), h0, "Two-way models: period effects in both"))
    # Huber weights on the composite residual
    u = y - X @ re.b[:X.shape[1]] if len(re.b) == X.shape[1] + 1 else er
    u = u - np.median(u)
    z = np.abs(u) / max(np.median(np.abs(u)) / .6745, 1e-300)
    w = np.where(z <= tune, 1, tune / np.maximum(z, 1e-300))
    M = np.column_stack([X, gmean(X[:, v], S.id), np.ones(S.n)])
    kk = indep(M)
    M = M[:, kk]
    j = [a for a, b in enumerate(kk) if X.shape[1] <= b < X.shape[1] + len(v)]
    P = np.linalg.inv(M.T @ (M * w[:, None]))
    g = P @ M.T @ (w * y)
    V = P @ crude(M * (w * (y - M @ g))[:, None], S.id) @ P * adj(M.shape[1])
    out.append(rchi("Robust Hausman, outliers downweighted", g[j] @ np.linalg.solve(V[np.ix_(j, j)], g[j]), len(j), h0, f"xttestpanel hausman. {(w < 1).mean():.0%} of rows downweighted"))
    if reps:
        rg = np.random.default_rng(seed)
        st = np.r_[0, np.cumsum(S.Ti)]
        ds = []
        for a in range(reps):
            u = rg.integers(0, S.N, S.N)
            rows = np.concatenate([np.arange(st[b], st[b + 1]) for b in u])
            T = static.Sub.__new__(static.Sub)
            i = np.repeat(np.arange(S.N), S.Ti[u])
            A = absorb(np.column_stack([y[rows], X[rows][:, v]]), [i])
            try:
                bf = np.linalg.lstsq(A[:, 1:], A[:, 0], rcond=None)[0]
                q = lambda z: z - (c[u][i] * gmean(z, i).T).T
                br = np.linalg.lstsq(np.column_stack([q(X[rows]), q(np.ones(len(rows)))]), q(y[rows]), rcond=None)[0]
                ds.append(bf - br[v])
            except np.linalg.LinAlgError:
                pass
            if cb:
                cb((a + 1) / reps)
        V = np.cov(np.array(ds).T).reshape(len(v), len(v))
        if len(v) == k:
            out.append(rchi("Robust Hausman, bootstrap over units", d @ np.linalg.solve(V, d), k, h0, f"rhausman. {len(ds)} draws"))
    return out, dict(names=[re.names[a] for a in ix], fe=fe.b[iy], re=re.b[ix], sefe=np.sqrt(np.diag(Vf)), sere=np.sqrt(np.diag(Vr)), sd=np.sqrt(np.abs(np.diag(Vf - Vr))), mund=mund, infl=infl)


def chamberlain(S, y, X, names):
    """Restrictions of the fixed-effects model on the regressions of every period on all periods' regressors."""
    if not S.balanced:
        raise ModelError("These tests need a balanced panel.")
    N, T, k = S.N, S.T, X.shape[1]
    Y, Z = y.reshape(N, T), X.reshape(N, T * k)
    Z = Z - Z.mean(0)
    if len(indep(Z)) < T * k or N <= T * k + 2:
        raise ModelError(f"The tests need more units than periods times regressors ({T * k}). Use fewer periods or regressors.")
    out = []
    A = absorb(np.column_stack([y, X]), [S.id])
    b = np.linalg.lstsq(A[:, 1:], A[:, 0], rcond=None)[0]
    E = (A[:, 0] - A[:, 1:] @ b).reshape(N, T)
    H = Z @ np.linalg.solve(Z.T @ Z, Z.T @ E)
    R = 1 - ((E - H) ** 2).sum(0) / (E ** 2).sum(0)
    out.append(rchi("Angrist-Newey", (N - T * k) * R.sum(), (T * T - T - 1) * k, "The within model is adequate"))
    Yc = Y - Y.mean(0)
    G = np.linalg.inv(Z.T @ Z)
    P = Yc.T @ Z @ G                               # T x Tk
    U = Yc - Z @ P.T
    # Pi_t = beta' in block t + lambda'
    D = np.zeros((T * T * k, k + T * k))
    for t in range(T):
        for s in range(T):
            for j in range(k):
                r = t * T * k + s * k + j
                D[r, k + s * k + j] = 1
                if s == t:
                    D[r, j] = 1
    p = P.ravel()
    zg = Z @ G
    for lab, rob in (("Chamberlain, homoskedastic", False), ("Chamberlain, robust", True)):
        if rob:
            m = np.einsum("nt,nz->ntz", U, zg).reshape(N, -1)
            V = m.T @ m
            if N <= T * T * k:
                continue
        else:
            V = np.kron(U.T @ U / N, G)
        try:
            W = np.linalg.inv(V)
        except np.linalg.LinAlgError:
            continue
        M = np.linalg.pinv(D.T @ W @ D, hermitian=True)
        th = M @ D.T @ W @ p
        d = p - D @ th
        out.append(rchi(lab, d @ W @ d, T * T * k - k - T * k, "The unit effects model is adequate"))
    return out


# ------------------------------------------------- collinearity
def collinear(S, X, names, model="fe"):
    G = {"fe": [S.id], "two": [S.id, S.t]}.get(model)
    Z = absorb(X, G) if G else X - X.mean(0)
    n, k = Z.shape
    if k < 2:
        raise ModelError("Collinearity needs at least two regressors.")
    sd = Z.std(0)
    if (sd <= 1e-10 * np.maximum(X.std(0), 1e-300)).any():
        raise ModelError("A regressor does not vary over time, so it is lost with the unit effects.")
    C = np.corrcoef(Z.T)
    Ci = np.linalg.pinv(C, hermitian=True)
    vif = np.diag(Ci)
    med = np.median(Z, 0)
    sc = np.median(np.abs(Z - med), 0) / .6745
    sc = np.where(sc > 0, sc, 1)
    d2 = (((Z - med) / sc) ** 2).sum(1)
    cr = stats.chi2.ppf(.975, k)
    w = np.where(d2 <= cr, 1, cr / np.maximum(d2, 1e-300))
    Zc = Z - w @ Z / w.sum()
    Cw = Zc.T @ (Zc * w[:, None])
    s = np.sqrt(np.diag(Cw))
    rv = np.diag(np.linalg.pinv(Cw / np.outer(s, s), hermitian=True))
    raw = np.diag(np.linalg.pinv(np.corrcoef(X.T), hermitian=True)) if (X.std(0) > 0).all() else np.full(k, np.nan)
    # Belsley condition indexes and variance shares, columns scaled to unit length with the intercept
    W = np.column_stack([np.ones(n), X])
    W = W / np.sqrt((W ** 2).sum(0))
    _, sv, Vt = np.linalg.svd(W, full_matrices=False)
    ph = (Vt.T / np.maximum(sv, 1e-300)) ** 2
    share = (ph / ph.sum(1, keepdims=True)).T
    det = max(float(np.linalg.det(C)), 1e-300)
    d = n if not G else n - fedof(G)
    out = [rchi("Farrar-Glauber: joint", -(d - 1 - (2 * k + 5) / 6) * np.log(det), k * (k - 1) / 2, "Regressors are orthogonal"),
           rchi("Haitovsky", -(d - 1 - (2 * k + 5) / 6) * np.log(max(1 - det, 1e-300)), k * (k - 1) / 2, "The correlation matrix is singular")]
    f = [(names[j], (vif[j] - 1) * (d - k) / (k - 1), k - 1, d - k, fsf((vif[j] - 1) * (d - k) / (k - 1), k - 1, d - k)) for j in range(k)]
    pr = -Ci / np.sqrt(np.outer(np.diag(Ci), np.diag(Ci)))
    np.fill_diagonal(pr, 1)
    return dict(rows=out, vif=vif, rvif=rv, raw=raw, corr=C, partial=pr, f=f, cond=sv[0] / sv, share=share, det=det, eig=np.linalg.eigvalsh(C)[::-1], cols=["Constant"] + list(names), within=(Z ** 2).sum(0) / ((X - X.mean(0)) ** 2).sum(0))


def theil(S, y, X, model="fe"):
    """Theil's multicollinearity effect: R² minus the incremental contributions."""
    G = {"fe": [S.id], "two": [S.id, S.t]}.get(model)
    A = absorb(np.column_stack([y, X]), G) if G else np.column_stack([y - y.mean(), X - X.mean(0)])
    r2 = lambda j: 1 - (_ls(A[:, 0], A[:, 1:][:, j])[0] ** 2).sum() / (A[:, 0] ** 2).sum() if len(j) else 0.
    k = X.shape[1]
    a = r2(list(range(k)))
    inc = np.array([a - r2([m for m in range(k) if m != j]) for j in range(k)])
    return a, inc, a - inc.sum()


# ------------------------------------------------- selection criteria
def criteria(ll, k, n, rss):
    """Model selection criteria reported after linear regressions."""
    s = rss / n
    r = {"AIC": -2 * ll + 2 * k, "BIC": -2 * ll + k * np.log(n), "HQIC": -2 * ll + 2 * k * np.log(np.log(n)), "AICc": -2 * ll + 2 * k + 2 * k * (k + 1) / max(n - k - 1, 1)}
    r |= {"Amemiya prediction criterion": s * (n + k) / (n - k), "Akaike final prediction error": s * (1 + 2 * k / (n - k)), "Craven-Wahba GCV": s / (1 - k / n) ** 2, "Shibata": s * (n + 2 * k) / n, "Rice": s / max(1 - 2 * k / n, 1e-9), "Hocking Sp": rss / ((n - k) * (n - k - 1))}
    return r


def balance(Ti, Nt, T):
    """Ahrens and Pincus indices of unbalancedness (one for a balanced panel)."""
    N = len(Ti)
    return N / (Ti.mean() * (1 / Ti).sum()), 1 / (N * ((Ti / Ti.sum()) ** 2).sum())
