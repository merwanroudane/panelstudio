"""Tests before and after a panel quantile regression.

Developed by Dr Merwan Roudane. Formulas follow the papers named in each function.
"""
import numpy as np
from scipy import stats
from . import feqr as fq, qnl
from .base import CHI2, NORM, ModelError, cd, holm, syminv
from .feqr import _fe, const
from .ipm import plain, rho
from .lin import absorb, gmean, gsum


def row(test, stat, dist, p, h0="", note=""):
    return dict(test=test, stat=float(stat), dist=dist, p=float(p), h0=h0, note=note)


# ------------------------------------------------------------------ before the model
def shape(v):
    """Moments, quantile measures of skewness and of the tails, and normality tests of one variable."""
    v = v[np.isfinite(v)]
    n = len(v)
    q = np.quantile(v, [.05, .1, .25, .5, .75, .9, .95])
    o = np.quantile(v, np.arange(1, 8) / 8)
    s, k = stats.skew(v), stats.kurtosis(v, fisher=False)
    jb = n / 6 * (s * s + (k - 3) ** 2 / 4)
    dp = stats.normaltest(v) if n >= 20 and v.std() > 0 else (np.nan, np.nan)
    z = np.sort(v)
    m = NORM.ppf((np.arange(1, n + 1) - .375) / (n + .25))
    w = np.corrcoef(z, m)[0, 1] ** 2
    g = (np.log(1 - w) - (-1.2725 + 1.0521 * (np.log(np.log(n)) - np.log(n)))) / (1.0308 - .26758 * (np.log(np.log(n)) + 2 / np.log(n)))   # Royston (1993)
    return dict(n=n, mean=v.mean(), sd=v.std(ddof=1), q=q, skew=s, kurt=k, bowley=(q[4] + q[2] - 2 * q[3]) / max(q[4] - q[2], 1e-300), moors=((o[6] - o[4]) + (o[2] - o[0])) / max(o[5] - o[1], 1e-300),
                jb=jb, pjb=CHI2.sf(jb, 2), dp=dp[0], pdp=dp[1], sf=w, psf=NORM.sf(g))


def needq(S, y, X, names, taus):
    """Reasons for quantiles: does dispersion move with the regressors (Koenker and Bassett 1982; Machado and Santos Silva 2000), are slopes equal, are errors normal."""
    M = absorb(np.column_stack([y, X]), [S.id])
    Z = M[:, 1:]
    A = syminv(Z.T @ Z)
    b = A @ Z.T @ M[:, 0]
    e = M[:, 0] - Z @ b
    out = []

    def wald(v, W, lab, h0):
        W = absorb(W, [S.id])
        v = absorb(v, [S.id])
        A = np.linalg.pinv(W.T @ W)
        c = A @ W.T @ v
        I = gsum(W * (v - W @ c)[:, None], S.id) @ A
        V = I.T @ I * S.N / (S.N - 1)
        k = np.linalg.matrix_rank(V)
        w = c @ np.linalg.pinv(V) @ c
        out.append(row(lab, w, f"χ²({k})", CHI2.sf(w, k), h0))
        return c, np.sqrt(np.diag(V))
    c, s = wald(np.abs(e), X, "Absolute residuals on the regressors", "Dispersion does not depend on the regressors")
    wald(e ** 2, X, "Squared residuals on the regressors", "Dispersion does not depend on the regressors")
    f = X @ b
    wald(np.abs(e), np.column_stack([f, f ** 2]), "Absolute residuals on fitted values and their squares", "Dispersion does not depend on the fitted value")
    F = fq.dummies(S, y, X, names, taus)
    if len(taus) > 1:
        w, d, p = F.equal(list(range(X.shape[1])))
        out.append(row("Equal slopes at all quantiles, unit effects at each quantile", w, f"χ²({int(d)})", p, "Effects are the same over the distribution"))
        G = fq.mmqr(S, y, X, names, taus)
        w = G.scale[0] @ np.linalg.pinv(G.scaleV) @ G.scale[0]
        out.append(row("Scale function of the quantiles via moments", w, f"χ²({X.shape[1]})", CHI2.sf(w, X.shape[1]), "Effects are the same over the distribution"))
    h = shape(e)
    out.append(row("Jarque-Bera, residuals within units", h["jb"], "χ²(2)", h["pjb"], "Normal errors"))
    out.append(row("Shapiro-Francia, residuals within units", h["sf"], "W'", h["psf"], "Normal errors"))
    return dict(rows=out, e=e, sc=(c, s), F=F, ols=(b, np.sqrt(np.diag((lambda I: I.T @ I * S.N / (S.N - 1))(gsum(Z * e[:, None], S.id) @ A)))), shape=h)


def effects(S, y, X, names, taus):
    """Unit effects at each quantile: do they lower the check loss, are they related to the regressors (quantile version of the Mundlak test), is Canay's common effect tenable."""
    out = []
    C = fq.cre(S, y, X, names, taus, vce="cluster")
    k = X.shape[1]
    mj = [j for j, n in enumerate(C.names) if n not in names and n != "Constant"]
    W = const(X)
    A = []
    for i, t in enumerate(taus):
        w = C.wald([C.pick(i, j) for j in mj]) if mj else (np.nan, 0, np.nan)
        l0 = rho(y - W @ plain(y, W, t), t).sum()
        a, b, _, _ = _fe(S, y, X, t)
        e = y - a[S.id] - X @ b
        l1 = rho(e, t).sum()
        h = fq.dband(e, t)
        s = 1 / max((fq.kernel(e / h) / h).mean(), 1e-12)
        F = 2 * (l0 - l1) / (t * (1 - t) * s)                                      # likelihood ratio type statistic of Koenker and Machado (1999)
        out.append(dict(tau=t, lr=F, df=S.N - 1, p=CHI2.sf(F, S.N - 1), mund=w[0], mdf=w[1], mp=w[2], gain=1 - l1 / l0, bp=C.b[i, :k], bf=b, a=a))
        A.append(a)
    A = np.array(A)
    return dict(rows=out, A=A, corr=np.corrcoef(A) if len(taus) > 1 else None)


def mmtests(S, y, X, names, taus, per=False, reps=199, seed=1, cb=None):
    """Conditions behind the quantiles via moments (mmqrtest): relevance of the scale function, the location-scale form, common or distributional unit effects, Canay's condition, positive scale."""
    F = fq.mmqr(S, y, X, names, taus, per=per)
    k = X.shape[1]
    z = fq.parts(S, y, X, per)
    out = []
    w = F.scale[0] @ np.linalg.pinv(F.scaleV) @ F.scale[0]
    out.append(row("Scale coefficients equal to zero", w, f"χ²({k})", CHI2.sf(w, k), "Same effect at every quantile"))
    ok, U = z["ok"], z["U"]
    g = S.id[ok]

    def aux(v, W, j0, lab, h0):
        """Regression of a function of the standardised residuals on terms that should not matter, unit effects, clustered F."""
        s = fq.Draw(np.unique(g, return_inverse=True)[1], S.t[ok])
        M = absorb(np.column_stack([v[ok], W[ok]]), [s.id])
        Z = M[:, 1:]
        A = np.linalg.pinv(Z.T @ Z)
        c = A @ Z.T @ M[:, 0]
        I = gsum(Z * (M[:, 0] - Z @ c)[:, None], s.id) @ A
        V = (I.T @ I * s.N / (s.N - 1))[j0:, j0:]
        q = np.linalg.matrix_rank(V, tol=1e-12 * max(np.trace(V), 1e-300))
        w = c[j0:] @ np.linalg.pinv(V) @ c[j0:]
        d = s.N - 1
        f = w / max(q, 1) * max(d - q + 1, 1) / d
        return row(lab, f, f"F({q}, {max(d - q + 1, 1)})", stats.f.sf(f, q, max(d - q + 1, 1)), h0)
    Xs = (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)
    Q = np.column_stack([Xs[:, i] * Xs[:, j] for i in range(k) for j in range(i, k)])
    W = np.column_stack([Xs, Q])
    H = "The location-scale form is right"
    r = [aux(U, W, k, "Mean of the standardised residuals on squares and products", H), aux(np.abs(U), W, k, "Absolute standardised residuals on squares and products", H)]
    pc = []
    for t in taus:
        v = t - (U <= np.quantile(U[ok], t, method="inverted_cdf"))
        a = aux(np.where(ok, v, 0), W, 0, f"Quantile scores on the regressors, squares and products, τ = {t:g}", H)
        pc.append(a["p"])
        r.append(a)
    p = min(1, 3 * np.nanmin([r[0]["p"], r[1]["p"], min(1, len(taus) * np.nanmin(pc))]))
    out += r + [row("All of them together, Bonferroni", np.nan, "–", p, H)]
    aR = np.abs(z["R"])
    v = aR - X @ F.scale[0]
    d = F.d
    e = v - gmean(v, S.id)
    s1 = ((gmean(v, S.id) - v.mean()) ** 2).sum() / (S.N - 1)
    s2 = (e ** 2).sum() / (S.n - S.N - k)
    out.append(row("Same unit effect in the scale", s1 / s2, f"F({S.N - 1}, {S.n - S.N - k})", stats.f.sf(s1 / s2, S.N - 1, S.n - S.N - k), "Unit effects only shift the distribution"))
    ca = fq.canay(S, y, X, names, taus, vce="cluster")
    D0 = ca.b[:, :k] - F.b
    rg = np.random.default_rng(seed)
    ru = np.split(np.arange(S.n), np.cumsum(S.Ti)[:-1])
    B = []
    for b in range(reps):
        u = [ru[j] for j in rg.integers(0, S.N, S.N)]
        ix = np.concatenate(u)
        s = fq.Draw(np.repeat(np.arange(S.N), [len(a) for a in u]), S.t[ix])
        try:
            zb = fq.parts(s, y[ix], X[ix])
            bm = zb["b"] + np.array([np.quantile(zb["U"][zb["ok"]], t, method="inverted_cdf") for t in taus])[:, None] * zb["c"]
            u0 = y[ix] - X[ix] @ zb["b"]
            yh = y[ix] - gmean(u0, s.id) + u0.mean()
            W = const(X[ix])
            B.append(np.array([plain(yh, W, t)[:k] for t in taus]) - bm)
        except (np.linalg.LinAlgError, ValueError):
            pass
        if cb:
            cb((b + 1) / reps)
    B = np.array(B)
    pv = []
    for i, t in enumerate(taus):
        V = np.cov(B[:, i].T).reshape(k, k)
        w = D0[i] @ np.linalg.pinv(V) @ D0[i]
        pv.append(CHI2.sf(w, k))
        out.append(row(f"Canay against quantiles via moments, τ = {t:g}", w, f"χ²({k})", pv[-1], "Unit effects only shift the distribution"))
    if len(taus) > 1:
        out.append(row("Canay against quantiles via moments, all quantiles", np.nan, "Bonferroni", min(1, len(taus) * min(pv)), "Unit effects only shift the distribution"))
    return dict(rows=out, F=F, neg=F.neg, sdd=float(np.std(d, ddof=1)), corr=float(np.corrcoef(F.a, d)[0, 1]), U=U[ok], s=z["s"])


# ------------------------------------------------------------------- after the model
def hits(S, u, tau):
    """Quantile scores; the points that the fit passes through count as on the line."""
    e = 1e-7 * max(u.std(), 1e-300)
    return np.where(np.abs(u) <= e, 0., tau - (u < 0))


def post(S, y, X, names, u, tau, eff=True, lags=3, reps=299, seed=1, tt=None):
    """Checks of one quantile fit: coverage, serial correlation and dependence of the scores, functional form, stability over time."""
    psi = hits(S, u, tau)
    out = {}
    on = psi == 0
    neg = (u < 0) & ~on
    m = (~on).sum()
    sh = neg.sum() / m
    out["cover"] = float(sh)
    ui = gsum(neg.astype(float), S.id) / np.maximum(gsum((~on).astype(float), S.id), 1)
    ut = np.bincount(S.t, neg, S.T) / np.maximum(np.bincount(S.t, ~on, S.T), 1)
    nt = np.bincount(S.t, ~on, S.T)
    out["unit"], out["period"] = ui, ut
    R = []
    if not eff:
        w = (S.Ti * (ui - tau) ** 2).sum() / (tau * (1 - tau))
        R.append(row("Share below the fit, unit by unit", w, f"χ²({S.N})", CHI2.sf(w, S.N), "Every unit has the share τ below the fit"))
    w = (nt * (ut - tau) ** 2).sum() / (tau * (1 - tau))
    R.append(row("Share below the fit, period by period", w, f"χ²({S.T - 1})", CHI2.sf(w, S.T - 1), "Every period has the share τ below the fit"))
    p0 = psi - gmean(psi, S.id)
    v = np.maximum(gmean(p0 ** 2, S.id, False), 1e-12)
    L = min(lags, int(np.median(S.Ti)) - 3)
    C = []
    for l in range(1, L + 1):
        j = S.lagrow(l)
        a = j >= 0
        c = np.bincount(S.id[a], p0[a] * p0[j[a]], S.N) / np.maximum(np.bincount(S.id[a], minlength=S.N), 1) / v
        c = c + 1 / S.Ti                                                          # mean of a demeaned series without correlation
        c[np.bincount(S.id[a], minlength=S.N) < 3] = np.nan
        C.append(c)
        z = np.nanmean(c) / (np.nanstd(c, ddof=1) / np.sqrt(np.isfinite(c).sum()))
        R.append(row(f"Serial correlation of the scores, lag {l}", z, "N(0,1)", 2 * NORM.sf(abs(z)), "No serial correlation", f"mean correlation {np.nanmean(c):.3f}"))
    if len(C) > 1:
        D = np.array(C).T
        D = D[np.isfinite(D).all(1)]
        if len(D) > L + 2:
            m_ = D.mean(0)
            w = len(D) * m_ @ np.linalg.pinv(np.cov(D.T)) @ m_
            f = w * (len(D) - L) / (L * (len(D) - 1))
            R.append(row(f"Serial correlation of the scores, lags 1 to {L}", f, f"F({L}, {len(D) - L})", stats.f.sf(f, L, len(D) - L), "No serial correlation"))
    out["ac"] = np.array([np.nanmean(c) for c in C])
    P = np.full((S.T, S.N), np.nan)
    P[S.t, S.id] = p0
    for lab, A in (("Pesaran CD of the scores", P), ("Pesaran CD of the residuals", None)):
        if A is None:
            A = np.full((S.T, S.N), np.nan)
            A[S.t, S.id] = u
        c = cd(A)
        R.append(row(lab, c[0], "N(0,1)", c[1], "No dependence between units", f"mean correlation {c[2]:.3f}"))
    out["scores"] = P
    e = "dummies" if eff else "none"
    f = X @ (_fe(S, y, X, tau)[1] if eff else plain(y, const(X), tau)[:-1])
    f = (f - f.mean()) / max(f.std(), 1e-12)
    G = qnl.tgrid(f, .1, 40)
    T0 = [("Squares of the fitted value (RESET)", qnl.Cols(lambda c: f ** 2, [0]), "The equation is linear"), ("Lack of fit over the fitted value (He and Zhu 2003)", qnl.Cols(lambda c: (f <= c) * 1., G), "The equation is linear")]
    for j, n in enumerate(names):
        x = X[:, j]
        if len(np.unique(x)) > 10:
            T0.append((f"Lack of fit over {n}", qnl.Cols(lambda c, x=x: (x <= c) * 1., qnl.tgrid(x, .1, 40)), "The effect is linear"))
    if S.T >= 10:
        a = max(int(.15 * S.T), 2)
        T0.append(("Break in the slopes at an unknown date (Qu 2008)", qnl.breakcols(S, X, range(a, S.T - a + 1)), "Slopes are stable over time"))
    out["proc"] = {}
    for lab, c, h0 in T0:
        try:
            z = qnl.scoretest(S, y, X, [tau], c, e, reps, seed)
        except (np.linalg.LinAlgError, ValueError, ModelError):
            continue
        R.append(row(lab, z["stat"][0], "sup, multiplier bootstrap" if c.n > 1 else "multiplier bootstrap", z["p"][0], h0))
        if c.n > 1:
            out["proc"][lab] = (np.asarray(c.grid, float), z["path"][0], z["pcv"][0])
    out["rows"] = R
    return out


def shifttests(F, names):
    """Location shift: the same slope at all quantiles. Location-scale: slopes that are linear in one quantile function."""
    out = []
    m = F.m
    if m < 2 or F.V is None:
        return out
    k = len(names)
    try:
        w, d, p = F.equal(list(range(k)))
        out.append(row("All slopes", w, f"χ²({int(d)})", p, "Location shift: equal at all quantiles"))
        for j, n in enumerate(names):
            w, d, p = F.equal([j])
            out.append(row(n, w, f"χ²({int(d)})", p, "Location shift: equal at all quantiles"))
            w, d, p = F.wald([F.pick(0, j) - F.pick(m - 1, j)])
            out.append(row(f"{n}, τ = {F.taus[0]:g} against {F.taus[-1]:g}", w, f"χ²({int(d)})", p, "Equal at the two ends"))
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return out
    return out


def process(F, names, reps=20000, seed=1):
    """Tests over the whole range of quantiles (Chernozhukov, Fernandez-Val and Melly 2013): largest and mean squared t statistic (Kolmogorov-Smirnov, Cramer-von Mises),
    with p-values simulated from the joint covariance of all quantiles."""
    out, m = [], F.m
    if m < 3 or F.V is None or not F.joint:
        return out
    r = np.random.default_rng(seed)
    A = np.eye(m) - 1 / m
    for n in names:
        i = np.arange(m) * F.k + F.names.index(n)
        V, b = F.V[np.ix_(i, i)], F.b[:, F.names.index(n)]
        if not np.isfinite(V).all():
            continue
        w, Q = np.linalg.eigh((V + V.T) / 2)
        Z = r.normal(size=(reps, m)) @ (Q * np.sqrt(np.maximum(w, 0))).T
        for lab, h, M, sg in (("no effect", "The effect is zero at every quantile", np.eye(m), 0), ("constant effect", "The effect equals its mean at every quantile", A, 0),
                              ("never negative", "The effect is zero or positive at every quantile", np.eye(m), -1), ("never positive", "The effect is zero or negative at every quantile", np.eye(m), 1)):
            s = np.sqrt(np.maximum(np.diag(M @ V @ M.T), 0))
            g = s > 1e-9 * max(np.sqrt(np.diag(V)).max(), 1e-300)
            if not g.any():
                continue
            t, T = (M @ b)[g] / s[g], (Z @ M.T)[:, g] / s[g]
            t, T = (np.abs(t), np.abs(T)) if not sg else (np.maximum(sg * t, 0), np.maximum(sg * T, 0))
            ks, cm = t.max(), (t ** 2).mean()
            out.append([n, lab, ks, float((T.max(1) >= ks - 1e-12).mean()), cm, float(((T ** 2).mean(1) >= cm - 1e-12).mean()), h])
    return out


def lsform(F, q, names):
    """Are the slopes b(tau) = a + c q(tau), as in a location-scale model? q: quantiles of the standardised residuals, taken as given."""
    m = F.m
    if m < 3:
        return []
    H = np.column_stack([np.ones(m), q])
    N = np.linalg.svd(H.T)[2][2:]
    out = []
    P = lambda j: [sum(c * F.pick(i, j) for i, c in enumerate(n)) for n in N]
    A = []
    for j, n in enumerate(names):
        A += P(j)
        w, d, p = F.wald(P(j))
        out.append(row(n, w, f"χ²({int(d)})", p, "Slopes follow a location-scale model"))
    if len(names) > 1:
        w, d, p = F.wald(A)
        out.insert(0, row("All slopes", w, f"χ²({int(d)})", p, "Slopes follow a location-scale model"))
    return out


def loo(S, y, X, tau, est="fe", cb=None):
    """Slopes without one unit, for each unit."""
    B = np.empty((S.N, X.shape[1]))
    for i in range(S.N):
        s = fq.sub(S, S.id != i)
        g = S.id != i
        B[i] = _fe(s, y[g], X[g], tau)[1] if est == "fe" else fq.mmqr(s, y[g], X[g], [str(j) for j in range(X.shape[1])], [tau]).b[0] if est == "mm" else plain(y[g], const(X[g]), tau)[:-1]
        if cb:
            cb((i + 1) / S.N)
    return B


def crossing(b, a, X, id_):
    """Share of the rows where a higher quantile lies below a lower one, before the rearrangement of Chernozhukov, Fernandez-Val and Galichon (2010)."""
    Q = X @ np.asarray(b).T + (np.asarray(a).T[id_] if a is not None else 0)
    d = np.diff(Q, axis=1)
    return Q, float((d < -1e-9 * max(np.abs(Q).max(), 1)).any(1).mean())


def dist(taus, q, at=None):
    """Distribution implied by quantiles: density by a smoothed interpolation of the quantile function, moments, tail means."""
    t, q = np.asarray(taus, float), np.sort(np.asarray(q, float))
    g = np.linspace(.005, .995, 199)
    z = NORM.ppf(t)
    s = np.polyfit(z, q, 1)
    Q = np.interp(g, t, q)
    lo, hi = g < t[0], g > t[-1]                                    # tails beyond the estimated quantiles follow the normal shape
    Q[lo] = q[0] + (NORM.ppf(g[lo]) - z[0]) * max((q[1] - q[0]) / (z[1] - z[0]), 1e-12)
    Q[hi] = q[-1] + (NORM.ppf(g[hi]) - z[-1]) * max((q[-1] - q[-2]) / (z[-1] - z[-2]), 1e-12)
    w = 1.06 * min(Q.std(), np.subtract(*np.percentile(Q, [75, 25])) / 1.34 or Q.std()) * len(Q) ** -.2 * 1.6
    x = np.linspace(Q[0] - 2 * w, Q[-1] + 2 * w, 240)
    f = (NORM.pdf((x[:, None] - Q) / max(w, 1e-12)) / max(w, 1e-12)).mean(1)
    es = lambda a: float(Q[g <= a].mean())
    d = dict(x=x, f=f, mean=float(Q.mean()), sd=float(Q.std()), median=float(np.interp(.5, g, Q)), iqr=float(np.interp(.75, g, Q) - np.interp(.25, g, Q)), var5=float(np.interp(.05, g, Q)), es5=es(.05), up95=float(np.interp(.95, g, Q)), long95=float(Q[g >= .95].mean()),
             bowley=float((np.interp(.9, g, Q) + np.interp(.1, g, Q) - 2 * np.interp(.5, g, Q)) / max(np.interp(.9, g, Q) - np.interp(.1, g, Q), 1e-300)))
    if at is not None:
        d["below"] = float(np.interp(at, Q, g, 0, 1))
    return d


# ----------------------------------------------------------- unit roots at quantiles
def tfr(Y, model=2, kmax=2., pmax=3, reps=199, seed=1, cb=None):
    """Panel unit root test with a smooth quantile trend: logistic transition and Fourier terms in quantile regression, t statistics averaged over units, sieve bootstrap that keeps the
    dependence between units (Corakci and Omay 2023; xtpqroot)."""
    if not np.isfinite(Y).all():
        raise ModelError("This test needs a balanced panel without missing values.")
    T, N = Y.shape
    if T < 20:
        raise ModelError("At least 20 periods are needed.")
    t = np.arange(1., T + 1)
    gam, tq, K = np.array([.1, .5, 1, 2, 5, 10, 50]), np.arange(.2, .81, .1), np.arange(.5, kmax + .01, .5)
    D = []
    for g in gam:
        for c in tq:
            F = 1 / (1 + np.exp(-np.clip(g * (t - c * T), -50, 50)))
            Z = [np.ones(T), F] if model == 1 else [np.ones(T), t / T, F] if model == 2 else [np.ones(T), t / T, F, F * t / T]
            Z = np.column_stack(Z)
            if np.linalg.cond(Z) < 1e10:
                D.append((g, c, Z, np.linalg.qr(Z)[0]))
    Qs = np.stack([q for *_, q in D])
    Fk = [np.column_stack([np.sin(2 * np.pi * k * t / T), np.cos(2 * np.pi * k * t / T)]) for k in K]

    def detr(Y):
        R = Y[None] - np.einsum("dtj,djn->dtn", Qs, np.einsum("dtj,tn->djn", Qs, Y))
        j = (R ** 2).sum(1).argmin(0)
        return R[j, :, np.arange(Y.shape[1])].T, j

    def unit(e, p, full=False):
        """t statistic of the lagged level in the regression with Fourier terms; the frequency has the smallest sum of squares."""
        d = np.diff(e)
        L = [d[p - l:len(d) - l] for l in range(1, p + 1)]
        y = d[p:]
        best = None
        for k, F in zip(K, Fk):
            X = np.column_stack([e[p:-1], np.ones(len(y)), F[p + 1:]] + L)
            A = X.T @ X
            try:
                b = np.linalg.solve(A, X.T @ y)
            except np.linalg.LinAlgError:
                continue
            u = y - X @ b
            s = u @ u
            if best is None or s < best[0]:
                best = (s, b, u, A, k, len(y) - X.shape[1])
        s, b, u, A, k, df = best
        return (b[0] / np.sqrt(s / df * np.linalg.inv(A)[0, 0]), k, b, u, np.log(s / len(u)) + (len(b)) * np.log(len(u)) / len(u))
    E, j = detr(Y)
    P, ti, ki, U, dl = [], [], [], [], []
    for i in range(N):
        c = [unit(E[:, i], p) for p in range(pmax + 1)]
        p = int(np.argmin([a[4] for a in c]))
        P.append(p), ti.append(c[p][0]), ki.append(c[p][1])
        d = np.diff(Y[:, i])
        W = np.column_stack([np.ones(len(d) - p)] + [d[p - l:len(d) - l] for l in range(1, p + 1)])
        b = np.linalg.lstsq(W, d[p:], rcond=None)[0]
        r = np.full(T - 1, np.nan)
        r[p:] = d[p:] - W @ b
        U.append(r), dl.append(b)
    U = np.array(U).T
    U = U[np.isfinite(U).all(1)]
    U = U - U.mean(0)
    s = float(np.mean(ti))
    rg = np.random.default_rng(seed)
    B = []
    for b in range(reps):
        e = U[rg.integers(0, len(U), 2 * T)]
        d = np.zeros_like(e)
        for i in range(N):
            c = dl[i]
            p = P[i]
            if p:
                for h in range(p, len(e)):
                    d[h, i] = e[h, i] + sum(c[l] * d[h - l, i] for l in range(1, p + 1))
            else:
                d[:, i] = e[:, i]
        Yb = np.cumsum(d[-T:], 0) + np.arange(T)[:, None] * np.array([c[0] / max(1 - c[1:].sum(), .05) for c in dl]) * (model > 1)
        Eb, _ = detr(Yb)
        B.append([unit(Eb[:, i], P[i])[0] for i in range(N)])
        if cb:
            cb((b + 1) / reps)
    B = np.array(B)
    m = B.mean(1)
    return dict(stat=s, p=float((1 + (m <= s).sum()) / (reps + 1)), cv=np.quantile(m, [.01, .05, .1]), ti=np.array(ti), pi=(1 + (B <= np.array(ti)).sum(0)) / (reps + 1), k=np.array(ki), lags=np.array(P), gamma=np.array([D[a][0] for a in j]), date=np.array([D[a][1] for a in j]), trend=Y - E, model=model)
