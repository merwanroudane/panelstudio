"""Quantile regression with fixed effects: the estimators of qreg, qregfe, xtqreg, mmqreg, xtfeqiv, xttwfeqr, xtpqcs, rqpd, pqrfe and alqrfe.

Developed by Dr Merwan Roudane. Formulas follow the papers named in each function.
"""
import numpy as np
from scipy import stats
from scipy.special import gammaln
from .base import CHI2, NORM, ModelError, indep, syminv
from .ipm import plain, rho, solve
from .lin import absorb, gmean, gsum

VCE = {"cs": "Robust to common shocks", "cluster": "Clustered by unit", "iid": "Independent observations (Kato, Galvao and Montes-Rojas)", "robust": "Heteroskedasticity robust", "two": "Clustered by unit and period",
       "boot": "Bootstrap of units", "wboot": "Random weights by unit", "tboot": "Bootstrap of periods"}
KER = {"gauss": "Gaussian", "epan": "Epanechnikov", "unif": "Uniform"}
BW = {"hs": "Hall-Sheather", "bof": "Bofinger", "cgw": "1.06 s N^(-1/5)"}


class QFit:
    """Coefficients at every quantile, with their joint covariance matrix (quantile by quantile)."""

    def __init__(self, names, taus, b, V=None, **k):
        self.names, self.taus, self.b = list(names), np.asarray(taus, float), np.atleast_2d(np.asarray(b, float))
        self.m, self.k = self.b.shape
        self.V = np.full((self.m * self.k,) * 2, np.nan) if V is None else np.asarray(V, float)
        self.joint, self.alpha, self.U, self.vlab, self.draws = True, None, None, "", None
        self.__dict__.update(k)

    @property
    def se(self):
        with np.errstate(invalid="ignore"):
            s = np.sqrt(np.diag(self.V))
        return np.where(s > 0, s, np.nan).reshape(self.m, self.k)

    @property
    def p(self):
        return 2 * NORM.sf(np.abs(self.b / self.se))

    def pick(self, i, j):
        e = np.zeros(self.m * self.k)
        e[i * self.k + j] = 1
        return e

    def wald(self, R):
        """R b = 0: statistic, degrees of freedom, p-value."""
        R = np.atleast_2d(R)
        W = R @ self.V @ R.T
        if not np.isfinite(W).all():
            return np.nan, len(R), np.nan
        d = R @ self.b.ravel()
        s = np.sqrt(np.maximum(np.diag(W), 1e-300))
        q = np.linalg.matrix_rank(W / np.outer(s, s), tol=1e-9, hermitian=True)
        w = float(d @ syminv(W) @ d)
        return w, int(q), float(CHI2.sf(w, q)) if q else np.nan

    def slopes(self):
        return [j for j, n in enumerate(self.names) if n != "Constant"]

    def equal(self, js, ts=None):
        ts = list(range(self.m) if ts is None else ts)
        return self.wald([self.pick(ts[0], j) - self.pick(i, j) for i in ts[1:] for j in js])

    def symmetric(self, js):
        T = np.round(self.taus, 6)
        md = np.flatnonzero(T == .5)
        P = [(i, int(np.flatnonzero(T == np.round(1 - t, 6))[0])) for i, t in enumerate(T) if t < .5 and (T == np.round(1 - t, 6)).any()]
        if not len(md) or not P:
            return None
        return self.wald([self.pick(i, j) + self.pick(l, j) - 2 * self.pick(md[0], j) for i, l in P for j in js])


# ---------------------------------------------------------------- pieces
def bwh(n, tau, how="hs"):
    z, f = NORM.ppf(tau), NORM.pdf(NORM.ppf(tau))
    h = n ** (-1 / 3) * NORM.ppf(.975) ** (2 / 3) * (1.5 * f * f / (2 * z * z + 1)) ** (1 / 3) if how != "bof" else n ** -.2 * (4.5 * f ** 4 / (2 * z * z + 1) ** 2) ** .2
    return min(h, .98 * tau, .98 * (1 - tau))


def kernel(u, k="gauss"):
    return NORM.pdf(u) if k == "gauss" else (np.abs(u) <= 1) * (.75 * (1 - u * u) if k == "epan" else .5)


def dband(e, tau, how="hs", N=None):
    """Bandwidth of the density of the residuals at zero."""
    n = len(e)
    if how == "cgw":
        return max(.05, 1.06 * e.std(ddof=1) * (N or n) ** -.2)
    h = bwh(n, tau, how)
    s = min(e.std(ddof=1), np.subtract(*np.percentile(e, [75, 25])) / 1.34) or e.std(ddof=1)
    return max((NORM.ppf(tau + h) - NORM.ppf(tau - h)) * s, 1e-10)


def meat(I1, I2, id_, t, vce, lags=0):
    """Covariance of two sets of influence rows. cs: period totals (Chiang, Galvao and Wei 2026), Bartlett lags optional."""
    if vce == "robust":
        return I1.T @ I2
    if vce in ("cluster", "two"):
        a, b = gsum(I1, id_), gsum(I2, id_)
        N = len(a)
        M = a.T @ b * N / (N - 1)
        if vce == "cluster":
            return M
        c, d = gsum(I1, t), gsum(I2, t)
        return M + c.T @ d * len(c) / (len(c) - 1) - I1.T @ I2
    c, d = gsum(I1, t), gsum(I2, t)
    c, d = c - c.mean(0), d - d.mean(0)
    M = c.T @ d
    for l in range(1, min(lags, len(c) - 1) + 1):
        w = 1 - l / (lags + 1)
        M = M + w * (c[l:].T @ d[:-l] + c[:-l].T @ d[l:])
    return M


def sandwich(S, X, E, taus, vce="cluster", eff=True, ker="gauss", bw="hs", lags=0, scale=1.):
    """Joint covariance over quantiles. E: residuals (quantiles x rows). eff: the unit effects are estimated, so the regressors are centred by density weights."""
    n, k = X.shape
    I, O, F, H = [], [], [], []
    for e, q in zip(E, taus):
        h = dband(e, q, bw, S.N) * scale
        f = kernel(e / h, ker) / h
        if eff:
            s = np.bincount(S.id, f, S.N)
            g = gsum(X * f[:, None], S.id, S.N) / np.where(s > 0, s, 1)[:, None]
            g = np.where((s > 1e-12)[:, None], g, gmean(X, S.id, False))
            Z = X - g[S.id]
            F.append(s / S.Ti)
        else:
            Z = X
            F.append(np.array([f.mean()]))
        G = (X * f[:, None]).T @ Z
        G = syminv((G + G.T) / 2)
        O.append(Z), H.append(h)
        I.append((Z * (q - (e < -1e-9 * max(e.std(), 1e-12)))[:, None]) @ G if vce != "iid" else G)
    m = len(taus)
    V = np.empty((m * k, m * k))
    for a in range(m):
        for b in range(m):
            if vce == "iid":
                c = (min(taus[a], taus[b]) - taus[a] * taus[b]) * I[a] @ (O[a].T @ O[b]) @ I[b]
            else:
                c = meat(I[a], I[b], S.id, S.t, vce, lags)
            V[a * k:(a + 1) * k, b * k:(b + 1) * k] = c
    return (V + V.T) / 2, F, H


class Draw:
    """A sample with resampled units or periods; repeated units get a new number."""

    def __init__(self, id_, t):
        self.id = np.unique(id_, return_inverse=True)[1]
        self.t = np.unique(t, return_inverse=True)[1]
        self.n, self.N, self.T, self.Ti = len(id_), int(self.id.max()) + 1, int(self.t.max()) + 1, np.bincount(self.id)


def bootstrap(S, y, X, one, reps, seed, how="boot", cb=None):
    """one(S, y, X, w) -> coefficients (quantiles x k). Resamples units (boot), periods (tboot) or gives exponential weights to the units (wboot)."""
    r = np.random.default_rng(seed)
    D = []
    ru = np.split(np.argsort(S.id, kind="stable"), np.cumsum(S.Ti)[:-1])
    if how == "tboot":
        rt = [np.flatnonzero(S.t == j) for j in range(S.T)]
    for b in range(reps):
        try:
            if how == "wboot":
                w = r.exponential(size=S.N)
                D.append(one(S, y, X, (w / w.mean())[S.id]))
            elif how == "tboot":
                d = [rt[j] for j in r.integers(0, S.T, S.T)]
                ix = np.concatenate(d)
                o = np.argsort(S.id[ix], kind="stable")
                tt = np.repeat(np.arange(S.T), [len(a) for a in d])
                D.append(one(Draw(S.id[ix][o], tt[o]), y[ix][o], X[ix][o], None))
            else:
                d = [ru[j] for j in r.integers(0, S.N, S.N)]
                ix = np.concatenate(d)
                D.append(one(Draw(np.repeat(np.arange(S.N), [len(a) for a in d]), S.t[ix]), y[ix], X[ix], None))
        except (ModelError, np.linalg.LinAlgError, ValueError):
            pass
        if cb:
            cb((b + 1) / reps)
    D = np.array(D)
    D = D[np.isfinite(D).all((1, 2))] if len(D) else D
    if len(D) < 10:
        raise ModelError("Too few bootstrap samples could be estimated. Use another kind of standard errors.")
    return D


def finish(S, y, X, names, taus, b, one, vce, reps=0, seed=1, cb=None, E=None, eff=True, Xv=None, **k):
    """Fit with the chosen covariance matrix."""
    kv = {a: k.pop(a) for a in ("ker", "bw", "lags", "scale") if a in k}
    E = np.array([y - X @ v for v in b]) if E is None else E
    F = QFit(names, taus, b, U=E, n=S.n, N=S.N, vlab=VCE[vce], **k)
    if vce in ("boot", "wboot", "tboot"):
        F.draws = bootstrap(S, y, X, one, reps, seed, vce, cb)
        F.V = np.cov(F.draws.reshape(len(F.draws), -1).T).reshape(F.V.shape)
    else:
        F.V, F.f, F.h = sandwich(S, X if Xv is None else Xv, E, F.taus, vce, eff, **kv)
    null = np.array([rho(y - np.quantile(y, q), q).sum() for q in taus])
    F.loss = np.array([rho(e, q).sum() for e, q in zip(E, taus)])
    F.R1 = 1 - F.loss / null
    if eff:                                        # against the model that keeps only the unit effects
        ne = np.array([rho(y - solve(y, np.empty((len(y), 0)), S.id, S.N, q)[0][S.id], q).sum() for q in taus])
        F.R1w = 1 - F.loss / ne
    return F


def need(S, X, per=False):
    Z = absorb(X, [S.id] + ([S.t] if per else []))
    if len(indep(Z)) < X.shape[1] or (Z.std(0) < 1e-10 * np.maximum(X.std(0), 1e-300)).any():
        raise ModelError("A regressor does not vary inside the units, or it is a combination of the other regressors and the effects. Leave it out.")


def const(X):
    return np.column_stack([X, np.ones(len(X))])


# ---------------------------------------------------- pooled, Canay, Mundlak
def pooled(S, y, X, names, taus, vce="cluster", reps=100, seed=1, cb=None, **k):
    """Quantile regression without effects (qreg)."""
    Z = const(X)

    def one(S, y, Z, w):
        w = np.ones(len(y)) if w is None else w
        return np.array([plain(y * w, Z * w[:, None], q) for q in taus])
    b = one(S, y, Z, None)
    return finish(S, y, Z, names + ["Constant"], taus, b, one, vce, reps, seed, cb, eff=False, label="Pooled", **k)


def canay(S, y, X, names, taus, kind="normal", vce="boot", reps=100, seed=1, cb=None, per=False, **k):
    """Canay (2011): the unit effects of the mean regression are subtracted from the outcome (normal), or enter the quantile regression as a regressor (modified)."""
    need(S, X, per)

    def step(S, y, X, w):
        g = [S.id] + ([S.t] if per else [])
        if w is None:
            M = absorb(np.column_stack([y, X]), g)
            b = np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)[0]
        else:
            from .lin import wabsorb
            M = wabsorb(np.column_stack([y, X]), g, w)
            b = np.linalg.lstsq(M[:, 1:] * np.sqrt(w)[:, None], M[:, 0] * np.sqrt(w), rcond=None)[0]
        u = y - X @ b
        return u - absorb(u, g) - u.mean()

    def one(S, y, X, w):
        a = step(S, y, X, w)
        Z, v = (const(X), y - a) if kind == "normal" else (np.column_stack([X, a, np.ones(len(y))]), y)
        w = np.ones(len(y)) if w is None else w
        return np.array([plain(v * w, Z * w[:, None], q) for q in taus])
    a = step(S, y, X, None)
    b = one(S, y, X, None)
    Z, v, nm = (const(X), y - a, names + ["Constant"]) if kind == "normal" else (np.column_stack([X, a, np.ones(S.n)]), y, names + ["Estimated unit effect", "Constant"])
    E = np.array([v - Z @ c for c in b])
    al = np.tile(gmean(a, S.id, False), (len(taus), 1))
    F = finish(S, y, X, nm, taus, b, one, vce, reps, seed, cb, E=E, eff=False, Xv=Z, label="Canay" if kind == "normal" else "Canay, modified", alpha=al, **k)
    F.R1 = 1 - F.loss / np.array([rho(y - np.quantile(y, q), q).sum() for q in taus])
    return F


def cre(S, y, X, names, taus, kind="mundlak", vce="cluster", reps=100, seed=1, cb=None, **k):
    """Correlated random effects: unit means (Mundlak), one index of the means (compact), or the regressors of every period (Abrevaya and Dahl 2008)."""
    need(S, X)

    def des(S, y, X):
        M = gmean(X, S.id)
        if kind == "mundlak":
            return np.column_stack([X, M, np.ones(len(X))])
        if kind == "compact":
            W = const(np.column_stack([X, M]))
            c = np.linalg.lstsq(W, y, rcond=None)[0][X.shape[1]:-1]
            return np.column_stack([X, M @ c, np.ones(len(X))])
        T, kx = S.T, X.shape[1]
        P = np.zeros((S.N, T * kx))
        for j in range(kx):
            P[S.id, S.t + j * T] = X[:, j]
        return np.column_stack([X, P[S.id], np.ones(len(X))])
    if kind == "dahl":
        if not S.balanced:
            raise ModelError("The Abrevaya and Dahl device needs a balanced panel.")
        if S.T * X.shape[1] > S.N / 2:
            raise ModelError("The Abrevaya and Dahl device is for panels with few periods and many units: it adds the regressors of every period. Use the unit means instead.")
    Z = des(S, y, X)
    nm = names + ([f"Mean of {a}" for a in names] if kind == "mundlak" else ["Index of the unit means"] if kind == "compact" else [f"{a}, period {t + 1}" for a in names for t in range(S.T)]) + ["Constant"]

    def one(S, y, X, w):
        Z = des(S, y, X)
        w = np.ones(len(y)) if w is None else w
        return np.array([plain(y * w, Z * w[:, None], q) for q in taus])
    b = one(S, y, X, None)
    F = finish(S, y, X, nm, taus, b, one, vce, reps, seed, cb, E=np.array([y - Z @ c for c in b]), eff=False, Xv=Z, label={"mundlak": "CRE, unit means", "compact": "CRE, compact", "dahl": "CRE, all periods"}[kind], **k)
    q = X.shape[1]
    F.cre = [F.wald([F.pick(i, j) for j in range(q, len(nm) - 1)]) for i in range(len(taus))]
    F.shown = q
    i0 = np.unique(S.id, return_index=True)[1]
    F.means = np.array([Z[i0, q:-1] @ c[q:-1] for c in b])      # the part of the unit effect that the means explain, quantiles x units
    return F


# --------------------------------------------------------- unit dummies and penalties
def _fe(S, y, X, tau, w=None, cl=None, per=False):
    Z = X
    if per:
        Z = np.column_stack([X, np.eye(S.T)[S.t][:, 1:]])
        cl = None if cl is None else np.r_[cl, np.zeros(S.T - 1)]
    if w is None:
        a, b, d = solve(y, Z, S.id, S.N, tau, cl=cl)
    else:
        a, b, d = solve(y * w, Z * w[:, None], S.id, S.N, tau, ga=w, cl=cl)
    return a, b, d, Z


def dummies(S, y, X, names, taus, vce="cluster", reps=100, seed=1, cb=None, per=False, **k):
    """Fixed effects quantile regression: one intercept for each unit at every quantile (Koenker 2004; Kato, Galvao and Montes-Rojas 2012)."""
    need(S, X, per)
    p = X.shape[1]
    R = [_fe(S, y, X, q, per=per) for q in taus]
    b = np.array([r[1][:p] for r in R])
    E = np.array([y - r[0][S.id] - r[3] @ r[1] for r in R])
    one = lambda S, y, X, w: np.array([_fe(S, y, X, q, w, per=per)[1][:p] for q in taus])
    F = finish(S, y, X, names, taus, b, one, vce, reps, seed, cb, E=E, Xv=absorb(X, [S.t]) if per else None, label="Two-way fixed effects" if per else "Fixed effects", alpha=np.array([r[0] for r in R]), **k)
    if per:
        F.gamma = np.array([np.r_[0, r[1][p:]] for r in R])
    return F


def pfe(S, y, X, taus, lam, wq=None, pen=None, w=None):
    """Koenker (2004): minimise sum_q w_q sum rho_q(y - b0_q - x b_q - a_i) + (lam / 2) sum_i pen_i |a_i|, one effect for each unit over all quantiles."""
    m, (n, k) = len(taus), X.shape
    wq = np.ones(m) / m if wq is None else np.asarray(wq, float)
    pen = np.ones(S.N) if pen is None else pen
    w = np.ones(n) if w is None else w
    K = k + 1
    Z = np.zeros((m * n + S.N, m * K))
    Zi = const(X)
    ga, yy, tq = np.empty(m * n + S.N), np.zeros(m * n + S.N), np.empty(m * n + S.N)
    for j in range(m):
        s = slice(j * n, (j + 1) * n)
        c = wq[j] * w
        Z[s, j * K:(j + 1) * K] = Zi * c[:, None]
        ga[s], yy[s], tq[s] = c, y * c, taus[j]
    ga[m * n:], tq[m * n:] = np.maximum(lam * pen, 1e-7), .5
    a, b, _ = solve(yy, Z, np.r_[np.tile(S.id, m), np.arange(S.N)], S.N, tq, ga=ga)
    return a, b.reshape(m, K)


def koenker(S, y, X, names, taus, lam=1., wq=None, adaptive=False, common=True, vce="wboot", reps=100, seed=1, cb=None, **k):
    """Penalised fixed effects (rqpd). common: the unit effects are the same at every quantile; otherwise each quantile has its own (pqrfe, alqrfe).
    adaptive: weights 1/|a_i| from the unpenalised fit (Danilevicz, Reisen and Bondon)."""
    need(S, X)
    sc = max(np.std(y), 1e-12)

    def one(S, y, X, w, full=False):
        pn = None
        if adaptive:
            a0 = pfe(S, y, X, taus, 1e-6 * S.Ti.mean(), wq, w=w)[0]
            a0 = a0 - np.median(a0)
            pn = 1 / np.maximum(np.abs(a0) / sc, 1e-4)
            pn = pn / np.median(pn)
        if common:
            a, b = pfe(S, y, X, taus, lam, wq, pn, w)
            A = np.tile(a, (len(taus), 1))
        else:
            r = [pfe(S, y, X, [q], lam, [1.], pn, w) for q in taus]
            A, b = np.array([v[0] for v in r]), np.vstack([v[1] for v in r])
        return (A, b) if full else b
    A, b = one(S, y, X, None, True)
    Z = const(X)
    E = np.array([y - A[i][S.id] - Z @ b[i] for i in range(len(taus))])
    if vce not in ("boot", "wboot", "tboot"):
        F = finish(S, y, X, names, taus, b[:, :-1], None, vce, 0, seed, cb, E=E, eff=True, **k)
        m, kx = b.shape[0], X.shape[1]
        V = np.full((m * (kx + 1),) * 2, np.nan)
        ix = np.concatenate([np.arange(kx) + i * (kx + 1) for i in range(m)])
        V[np.ix_(ix, ix)] = F.V
        G = QFit(names + ["Constant"], taus, b, V, U=E, n=S.n, N=S.N, vlab=F.vlab)
        G.loss, G.R1, G.R1w = F.loss, F.R1, F.R1w
        F = G
    else:
        F = finish(S, y, Z, names + ["Constant"], taus, b, lambda S, y, Z, w: one(S, y, Z[:, :-1], w), vce, reps, seed, cb, E=E, **k)
    F.alpha, F.lam = A, lam
    F.active = (np.abs(A) > 1e-6 * sc).sum(1)
    F.label = ("Adaptive penalty" if adaptive else "Penalised effects") + (", common to all quantiles" if common else ", by quantile")
    return F


def lampath(S, y, X, taus, grid, common=True, adaptive=False, cb=None):
    """Coefficients, effects and information criterion along the penalty (Koenker 2004; Lamarche 2010)."""
    B, A, C = [], [], []
    sc = max(np.std(y), 1e-12)
    pn = None
    if adaptive:
        a0 = pfe(S, y, X, taus, 1e-6 * S.Ti.mean())[0]
        pn = 1 / np.maximum(np.abs(a0 - np.median(a0)) / sc, 1e-4)
        pn /= np.median(pn)
    Z = const(X)
    for j, l in enumerate(grid):
        a, b = pfe(S, y, X, taus, l, pen=pn)
        L = np.array([rho(y - a[S.id] - Z @ b[i], q).mean() for i, q in enumerate(taus)])
        df = int((np.abs(a) > 1e-6 * sc).sum()) + b.size / len(taus)
        C.append([l, 2 * S.n * np.log(L.mean()) + np.log(S.n) * df, df, L.mean()])
        B.append(b), A.append(a)
        if cb:
            cb((j + 1) / len(grid))
    return dict(grid=np.asarray(grid), b=np.array(B), a=np.array(A), ic=np.array(C), best=float(grid[int(np.argmin(np.array(C)[:, 1]))]))


# ------------------------------------------------- split panels and modified jackknife
def _half(S):
    """First half of the periods of every unit."""
    st = np.r_[0, np.cumsum(S.Ti)[:-1]]
    pos = np.arange(S.n) - st[S.id]
    return pos < (S.Ti // 2)[S.id]


def sub(S, m):
    return Draw(S.id[m], S.t[m])


def wfe(T, tau):
    """Weights of the induced order statistics in the fixed effects score (Arellano, Higgins and Weidner 2026, Lemma 1)."""
    a = tau * T
    a = round(a) if abs(a - round(a)) < 1e-9 else a
    f = int(np.floor(a))
    w = np.full(T, -tau)
    w[:f] = 1 - tau
    if f < T:
        w[f] = a - f - tau
    return w


def wjk(T, S_, tau):
    lc = lambda n, k: gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    wS, w, wF = wfe(S_, tau), np.empty(T), wfe(T, tau)
    for q in range(1, T + 1):
        k = np.arange(max(1, q - T + S_), min(q, S_) + 1)
        w[q - 1] = T / (T - S_) * (wF[q - 1] - (np.exp(lc(q - 1, k - 1) + lc(T - q, S_ - k) - lc(T, S_)) * wS[k - 1]).sum())
    return w


def m2(w, tau):
    T = len(w)
    return T * ((w[:-1] - w[1:]) * (np.arange(1, T) / T - tau) ** 2).sum()


def wmj(T, S_, tau):
    """Modified jackknife weights and kappa (eq. 16)."""
    F, J = wfe(T, tau), wjk(T, S_, tau)
    a, b = m2(F, tau), m2(J, tau)
    if abs(b - a) > 1e-10:
        kp = (-tau * (1 - tau) - a) / (b - a)
        return F + kp * (J - F), kp
    c = tau * T
    c = round(c) if abs(c - round(c)) < 1e-9 else c
    f = int(np.floor(c))
    fr = c - f
    ab, w = (T * tau * (1 - tau) + (1 - fr) * fr) / 2, F.copy()
    if fr < tau:
        if f >= 1:
            w[f - 1] = 1 - tau + ab
        w[f] = fr - tau - ab
    else:
        w[f] = fr - tau + ab
        if f + 1 < T:
            w[f + 1] = -tau - ab
    return w, np.nan


def smin(tau):
    return int(np.ceil(1 / min(tau, 1 - tau) - 1e-9))


def concom(S, u, Z, tau, kind="mj", size=0):
    """Linear correction term from the regressors ordered by the residuals of their unit."""
    c, bT, skip, C, info = np.zeros(Z.shape[1]), np.zeros(S.N), 0, {}, (np.nan, np.nan)
    st = np.r_[0, np.cumsum(S.Ti)]
    for i, T in enumerate(S.Ti):
        s = size or max(smin(tau), T // 2)
        if s > T - 1 or s < smin(tau) or T < 3:
            skip += 1
            continue
        if (T, s) not in C:
            w, kp = wmj(T, s, tau) if kind == "mj" else (wjk(T, s, tau), np.nan)
            C[T, s] = w - wfe(T, tau)
            info = (s, kp) if np.isnan(info[0]) else info
        d = C[T, s]
        r = slice(st[i], st[i + 1])
        c += Z[r][np.argsort(u[r], kind="stable")].T @ d
        bT[i] = (d ** 2).sum() / T
    return c, bT, skip, info


def mjvar(S, e, X, Z, tau, h, bT):
    """Pieces of the variance (Appendix A.2): density matrices and the inflation of the jackknife."""
    f = kernel(e / h, "epan") / h
    s = np.bincount(S.id, f, S.N)
    lam = np.where((s > 0)[:, None], gsum(Z * f[:, None], S.id, S.N) / np.where(s > 0, s, 1)[:, None], gmean(Z, S.id, False))
    W = Z - lam[S.id]
    H = (Z * f[:, None]).T @ W / S.n
    J = (X * f[:, None]).T @ W / S.n
    g = f / np.where(s > 0, s, 1)[S.id] * (S.Ti * bT)[S.id]
    return (H + H.T) / 2, J, tau * (1 - tau) * W.T @ W / S.n, (W * g[:, None]).T @ W / S.n, s / S.Ti


def _iqr(x):
    s = np.sort(x)
    n = len(s)
    return s[max(1, int(np.ceil(.75 * n))) - 1] - s[max(1, int(np.ceil(.25 * n))) - 1]


def mjack(S, y, X, names, taus, size=0, hscale=1., jk=True, cb=None):
    """Fixed effects, modified jackknife MJ(S), standard jackknife JK(S) and split-panel jackknife with their variances (xtfeqiv)."""
    need(S, X)
    out = {k: ([], []) for k in ("fe", "mj", "jk", "spj")}
    D = []
    m = _half(S)
    for r, q in enumerate(taus):
        a, b, _, _ = _fe(S, y, X, q)
        u = y - X @ b
        e = u - a[S.id]
        c, bm, sk, inf = concom(S, u, X, q, "mj", size)
        cj, bj, _, _ = concom(S, u, X, q, "jk", size)
        mj = _fe(S, y, X, q, cl=c)[1]
        jj = _fe(S, y, X, q, cl=cj)[1] if jk else np.full(X.shape[1], np.nan)
        sp = 2 * b - (_fe(sub(S, m), y[m], X[m], q)[1] + _fe(sub(S, ~m), y[~m], X[~m], q)[1]) / 2
        h = hscale * (_iqr(e) / 1.349 or e.std(ddof=1)) * S.Ti.mean() ** -.125
        H, _, V0, V1, f = mjvar(S, e, X, X, q, h, bm)
        V1j = mjvar(S, e, X, X, q, h, bj)[3]
        Hi = syminv(H)
        for k, v, M in (("fe", b, V0), ("mj", mj, V0 + V1), ("jk", jj, V0 + V1j), ("spj", sp, V0)):
            out[k][0].append(v), out[k][1].append(Hi @ M @ Hi / S.n)
        D.append(dict(tau=q, S=inf[0], Smin=smin(q), kappa=inf[1], bT=bm.mean(), bJ=bj.mean(), skip=sk, h=h, f=f, alpha=a, e=e))
        if cb:
            cb((r + 1) / len(taus))
    return {k: qdiag(names, taus, v[0], v[1], S, {"fe": "Fixed effects", "mj": "Modified jackknife", "jk": "Jackknife", "spj": "Split-panel jackknife"}[k]) for k, v in out.items() if k != "jk" or jk}, D


def qdiag(names, taus, b, Vs, S, label, vlab="Analytical", **k):
    """Quantiles estimated apart: block diagonal covariance, no tests between quantiles."""
    p = len(names)
    V = np.zeros((p * len(taus),) * 2)
    for i, v in enumerate(Vs):
        V[i * p:(i + 1) * p, i * p:(i + 1) * p] = v
    return QFit(names, taus, b, V, joint=False, n=S.n, N=S.N, label=label, vlab=vlab, **k)


def sprofile(S, y, X, tau, hscale=1., cb=None):
    """MJ(S) and JK(S) for every admissible subsample size."""
    T = int(S.Ti.min())
    g = np.unique(np.round(np.linspace(smin(tau), T - 1, min(30, max(T - smin(tau), 1)))).astype(int))
    if T - 1 < smin(tau):
        raise ModelError(f"The shortest unit has {T} periods: the quantile {tau:g} needs more than {smin(tau)}.")
    a, b, _, _ = _fe(S, y, X, tau)
    u, R = y - X @ b, []
    e = u - a[S.id]
    h = hscale * (_iqr(e) / 1.349) * S.Ti.mean() ** -.125
    for j, s in enumerate(g):
        r = [s]
        for k in ("mj", "jk"):
            c, bT, _, _ = concom(S, u, X, tau, k, int(s))
            H, _, V0, V1, _ = mjvar(S, e, X, X, tau, h, bT)
            Hi = syminv(H)
            r += [_fe(S, y, X, tau, cl=c)[1], np.sqrt(np.diag(Hi @ (V0 + V1) @ Hi / S.n)), bT.mean()]
        R.append(r)
        if cb:
            cb((j + 1) / len(g))
    return R


def twoway(S, y, X, names, taus, per=True, hsc=1., gsc=1., splits=5, seed=1, cluster=False, cb=None):
    """Two-way fixed effects quantile regression with the analytical correction and the split-panel jackknife (Chiang, Galvao, Wei and Wu 2026)."""
    if not S.balanced:
        raise ModelError("The bias corrections of the two-way model need a balanced panel without missing values. Choose the model without correction, or balance the panel on the data page.")
    if per and S.N < 6:
        raise ModelError("The two-way model needs at least six units.")
    need(S, X, per)
    N, T, n, p = S.N, S.T, S.n, X.shape[1]
    r, out, D = np.random.default_rng(seed), {k: ([], []) for k in ("fe", "abc", "spj")}, []
    st = S.t
    for iq, q in enumerate(taus):
        v = q * (1 - q)
        a, b, d, Z = _fe(S, y, X, q, per=per)
        e = y - a[S.id] - Z @ b
        qF = d - (1 - q)
        ka, kc = (int(np.clip(np.ceil(c * T), 1, T)) for c in (hsc * T ** -.2, gsc * T ** (-1 / 7)))
        A = np.sort(np.abs(e.reshape(N, T)), 1)
        fix = lambda h: np.maximum(np.where(h > 1e-10 * e.std(), h, np.where(A > 1e-10 * e.std(), A, np.inf).min(1)), 1e-8)
        h, g = fix(A[:, ka - 1]), fix(A[:, kc - 1])
        x = e / h[S.id]
        k0 = np.where(np.abs(x) <= 1, 35 / 32 * (1 - x * x) ** 3, 0)
        s = np.bincount(S.id, k0)
        mu = np.where((s > 0)[:, None], gsum(X * k0[:, None], S.id) / np.where(s > 0, s, 1)[:, None], gmean(X, S.id, False))
        W = X - mu[S.id]
        x = e / g[S.id]
        kd = np.where(np.abs(x) <= 1, -105 / 16 * x * (1 - x * x) ** 2, 0)
        ai = s / (T * h)
        ci = -gsum(W * kd[:, None], S.id) / (T * g * g)[:, None]
        H = (W * (k0 / h[S.id])[:, None]).T @ W / n
        Hi = syminv(H)
        B = -v / 2 * Hi @ (ci / np.maximum(ai, 1e-8)[:, None] ** 2).mean(0)
        C = -v / 2 * Hi @ ci.mean(0) / ai.mean() ** 2 if per else np.zeros(p)
        bf = b[:p]
        Om = v * Hi @ (W.T @ W / n) @ Hi / n
        if cluster:
            si = gsum(W * qF[:, None], S.id)
            Om = Hi @ (si.T @ si) @ Hi / n ** 2

        def part(m):
            z = _fe(sub(S, m), y[m], X[m], q, per=per)
            f = np.zeros(n)
            f[m] = z[2] - (1 - q)
            return z[1][:p], f
        T1 = T // 2
        m = st < T1
        (b1, f1), (b2, f2) = part(m), part(~m)
        bT, qT = T1 / T * b1 + (T - T1) / T * b2, f1 + f2
        bN, qN = np.zeros(p), np.zeros(n)
        if per:
            N1 = N // 2
            for _ in range(splits):
                m = np.isin(S.id, r.permutation(N)[:N1])
                (b1, f1), (b2, f2) = part(m), part(~m)
                bN += (N1 / N * b1 + (N - N1) / N * b2) / splits
                qN += (f1 + f2) / splits
            sp, dv = 3 * bf - bT - bN, 3 * qF - qT - qN
        else:
            sp, dv = 2 * bf - bT, 2 * qF - qT
        I = W * dv[:, None]
        M = I.T @ I if not cluster else (lambda z: z.T @ z)(gsum(I, S.id))
        for k, c, Vv in (("fe", bf, Om), ("abc", bf - B / T - C / N, Om), ("spj", sp, Hi @ M @ Hi / n ** 2)):
            out[k][0].append(c), out[k][1].append(Vv)
        D.append(dict(tau=q, BT=B / T, DN=C / N, alpha=a, gamma=np.r_[0, b[p:]] if per else None, h=h.mean(), g=g.mean(), e=e, amin=ai.min()))
        if cb:
            cb((iq + 1) / len(taus))
    nm = {"fe": "Two-way fixed effects" if per else "Fixed effects", "abc": "Analytical correction", "spj": "Split-panel jackknife"}
    return {k: qdiag(names, taus, v[0], v[1], S, nm[k]) for k, v in out.items()}, D


def smooth(S, y, X, names, taus, hscale=1., vce="iid", spj=False, cb=None, **k):
    """Smoothed fixed effects quantile regression (Galvao and Kato 2016): the indicator is replaced by an integrated fourth order kernel, solved by Newton steps."""
    need(S, X)

    def one(S, y, X, q):
        a, b, _, _ = _fe(S, y, X, q)
        e = y - a[S.id] - X @ b
        s = min(e.std(ddof=1), _iqr(e) / 1.349) or e.std(ddof=1)
        h = hscale * s * 1.5 * S.Ti.mean() ** (-2 / 7)
        obj = lambda a, b: smobj(y - a[S.id] - X @ b, q, h).sum()
        for _ in range(100):
            e = y - a[S.id] - X @ b
            G, K = smk(e / h)
            sc = q - 1 + G                              # derivative of the smoothed loss
            K = np.maximum(K / h, 1e-3 / s)
            D = np.bincount(S.id, K, S.N)
            Xc = X - (gsum(X * K[:, None], S.id, S.N) / D[:, None])[S.id]
            ga = np.bincount(S.id, sc, S.N)
            db = np.linalg.solve((Xc * K[:, None]).T @ X, Xc.T @ sc)
            da = (ga - np.bincount(S.id, K * (X @ db), S.N)) / D
            t, o = 1., obj(a, b)
            while t > 1e-6 and obj(a + t * da, b + t * db) > o + 1e-12 * abs(o):
                t /= 2
            a, b = a + t * da, b + t * db
            if np.abs(t * db).max() < 1e-9 * (1 + np.abs(b).max()):
                break
        return a, b, h
    A, B, H, m = [], [], [], _half(S)
    for i, q in enumerate(taus):
        a, b, h = one(S, y, X, q)
        if spj:
            b = 2 * b - (one(sub(S, m), y[m], X[m], q)[1] + one(sub(S, ~m), y[~m], X[~m], q)[1]) / 2
            a = np.array([np.quantile(v, q) for v in np.split(y - X @ b, np.cumsum(S.Ti)[:-1])])
        A.append(a), B.append(b), H.append(h)
        if cb:
            cb((i + 1) / len(taus))
    E = np.array([y - a[S.id] - X @ b for a, b in zip(A, B)])
    F = finish(S, y, X, names, taus, np.array(B), None, vce, E=E, label="Smoothed" + (", split-panel jackknife" if spj else ""), alpha=np.array(A), **k)
    F.hs = H
    return F


def smk(w):
    """Integrated kernel G (0 to 1) and fourth order kernel K of Horowitz (1998)."""
    i = np.abs(w) < 1
    v = np.where(i, w, 0.)
    G = .5 + 105 / 64 * (v - 5 / 3 * v ** 3 + 7 / 5 * v ** 5 - 3 / 7 * v ** 7)
    return np.where(i, G, (w >= 1) * 1.), np.where(i, 105 / 64 * (1 - 5 * v ** 2 + 7 * v ** 4 - 3 * v ** 6), 0.)


def smobj(e, q, h):
    """Loss whose derivative is q - 1 + G(e / h)."""
    w = e / h
    i = np.abs(w) < 1
    v = np.where(i, w, 0.)
    P = lambda v: .5 * v + 105 / 64 * (v ** 2 / 2 - 5 / 12 * v ** 4 + 7 / 30 * v ** 6 - 3 / 56 * v ** 8)
    I = np.where(i, P(v) - P(-1.), np.where(w >= 1, P(1.) - P(-1.) + w - 1, 0.))
    return (q - 1) * e + h * I


# --------------------------------------------------------------- quantiles via moments
def mmqr(S, y, X, names, taus, vce="cluster", per=False, jack=False):
    """Quantiles via moments (Machado and Santos Silva 2019) with unit, or unit and period effects; split-panel jackknife of every part (Dhaene and Jochmans 2015)."""
    from .flex import mmqr as fit
    need(S, X, per)
    q = np.asarray(taus, float)
    r = fit(S, y, X, names, q, vce, "two" if per else "id")
    p = X.shape[1]
    b = np.array([f.b for f in r["fits"]])
    loc, sca, qv = r["loc"].b.copy(), r["scale"].b.copy(), np.array([f.q for f in r["fits"]])
    # joint covariance over the quantiles, from the influence of location, scale and the quantile of the standardised residuals
    z = parts(S, y, X, per)
    I = np.hstack([z["I0"] + z["qi"](t)[0] * z["I1"] + np.outer(z["qi"](t)[1], sca) for t in q])
    M = meat(I, I, S.id, S.t, "cluster" if vce in ("cluster", "iid") else vce)
    if vce == "iid":
        M = I.T @ I * S.n / max(S.n - S.N - p, 1)
    r["joint"] = M
    L = "MM-QR" + (", two-way" if per else "")
    if jack:
        m = _half(S)
        h = []
        for g in (m, ~m):
            s = sub(S, g)
            h.append(fit(s, y[g], X[g], names, q, "cluster", "two" if per else "id"))
        b = 2 * b - (np.array([f.b for f in h[0]["fits"]]) + np.array([f.b for f in h[1]["fits"]])) / 2
        loc = 2 * loc - (h[0]["loc"].b + h[1]["loc"].b) / 2
        sca = 2 * sca - (h[0]["scale"].b + h[1]["scale"].b) / 2
        qv = 2 * qv - (np.array([f.q for f in h[0]["fits"]]) + np.array([f.q for f in h[1]["fits"]])) / 2
        L += ", jackknife"
    a = gmean(y - X @ loc, S.id, False)
    d = gmean(np.abs(z["R"]) - X @ sca, S.id, False)
    al = gmean(y, S.id, False) - b @ gmean(X, S.id, False).T + qv[:, None] * gmean(np.abs(z["R"]), S.id, False)      # equals a + q d
    vl = {"cluster": VCE["cluster"], "iid": "Standardised errors independent of the regressors"}.get(vce, VCE.get(vce, vce))
    F = QFit(names, q, b, M, label=L, n=S.n, N=S.N, vlab=vl, alpha=al, q=qv, neg=r["neg"], loc=(loc, r["loc"].se), scale=(sca, r["scale"].se), a=a, d=d)
    F.U = np.array([z["R"] - f.q * z["s"] for f in r["fits"]]) if per else np.array([y - X @ c - F.alpha[i][S.id] for i, c in enumerate(b)])
    F.std, F.scaleV = z["R"] / z["s"], r["scale"].V
    F.loss = np.array([rho(u, t).sum() for u, t in zip(F.U, q)])
    F.R1 = 1 - F.loss / np.array([rho(y - np.quantile(y, t), t).sum() for t in q])
    return F


def parts(S, y, X, per=False):
    """Location and scale regressions with the influence of every observation."""
    from .flex import sparsity
    g = [S.id] + ([S.t] if per else [])
    Z = absorb(X, g)
    A = syminv(Z.T @ Z)
    b = A @ Z.T @ absorb(y, g)
    R = absorb(y - X @ b, g)
    aR = np.abs(R)
    c = A @ Z.T @ absorb(aR, g)
    s = aR - absorb(aR - X @ c, g)
    ok = s > 0
    U = np.where(ok, R / np.where(ok, s, 1), np.nan)
    V2 = 2 * R * ((R >= 0) - (R >= 0).mean()) - np.where(ok, s, 0)

    def qi(t):
        k = float(np.quantile(U[ok], t, method="inverted_cdf"))
        w = (t - (U <= k)) * sparsity(U[ok], t) - U - k * V2 / np.where(ok, s, 1)
        return k, np.where(ok, w, 0) / S.n
    return dict(b=b, c=c, R=R, s=s, U=U, ok=ok, Z=Z, A=A, I0=(Z * R[:, None]) @ A, I1=(Z * V2[:, None]) @ A, qi=qi)
