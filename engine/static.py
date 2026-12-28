"""Static panel models: pooled, within, random effects, between, differences, correlated random effects,
time-invariant regressors, feasible GLS, random and varying coefficients, jackknife, interactive effects.

Developed by Dr Merwan Roudane.
"""
import numpy as np
from scipy import stats, optimize
from .base import ModelError, syminv, indep
from .lin import Sample, Res, ols, vcov, absorb, gmean, gsum, fedof, code, crude

RE = {"sa": "Swamy-Arora", "bc": "Baltagi-Chang", "wh": "Wallace-Hussain", "am": "Amemiya", "ner": "Nerlove", "mle": "Maximum likelihood"}


def _names(xs, extra=()):
    return list(xs) + list(extra)


def fe_dummies(S, y, X, effects):
    g = [S.id] if effects == "id" else [S.t] if effects == "time" else [S.id, S.t] if effects == "two" else []
    return g


def fit_r2(S, y, Xb):
    """Within, between and overall R-squared (squared correlations)."""
    def c(a, b):
        return float(np.corrcoef(a, b)[0, 1] ** 2) if a.std() > 1e-12 and b.std() > 1e-12 else np.nan
    return dict(within=c(y - S.mean(y), Xb - S.mean(Xb)), between=c(gmean(y, S.id, False), gmean(Xb, S.id, False)), overall=c(y, Xb))


def pooled(S, y, X, names, vce="cluster", **k):
    r = ols(S, y, X, names, vce, **k)
    xb = X @ np.nan_to_num(r.b[:X.shape[1]])
    r.r2 = fit_r2(S, y, xb)
    r.r2a = 1 - r.rss / float(((y - y.mean()) ** 2).sum())
    r.sigma_e = np.sqrt(r.s2)
    r.u = r.e
    return r


def within(S, y, X, names, vce="cluster", effects="id", groups=None, **k):
    """Fixed effects: one-way, two-way or any set of absorbed groups."""
    g = fe_dummies(S, y, X, effects) if groups is None else groups
    r = ols(S, y, X, names, vce, g, **k)
    b = np.nan_to_num(r.b)
    xb = X @ b
    r.cons = float((y - xb).mean())
    r.r2 = fit_r2(S, y, xb)
    d = absorb(y, g[:1]) if g else y - y.mean()
    r.r2["within"] = 1 - r.rss / float((d ** 2).sum()) if len(g) == 1 else 1 - r.rss / float((r.Y ** 2).sum())
    r.sigma_e = np.sqrt(r.s2)
    r.ue = y - xb                                  # effects + error
    if g and g[0] is S.id:
        r.a = gmean(r.ue, S.id, False)
        r.sigma_u = float(r.a.std(ddof=1))
        r.corr = float(np.corrcoef(S.mean(r.ue), xb)[0, 1]) if xb.std() > 0 else np.nan
        r.rho = r.sigma_u ** 2 / (r.sigma_u ** 2 + r.s2)
    # F test of the absorbed effects under spherical errors
    p = ols(S, y, X, names, "iid")
    q = p.dfr - r.dfr
    if q > 0:
        F = (p.rss - r.rss) / q / r.s2
        r.Feff = (F, q, r.dfr, float(stats.f.sf(F, q, r.dfr)))
    return r


def between(S, y, X, names, vce="iid", wls=False, **k):
    """Regression on the unit means."""
    Y, Z = gmean(y, S.id, False), gmean(X, S.id, False)
    w = np.sqrt(S.Ti / S.Ti.mean()) if wls else np.ones(S.N)
    W = np.column_stack([Z, np.ones(S.N)]) * w[:, None]
    kp = indep(W)
    if S.N <= len(kp):
        raise ModelError("The between estimator needs more units than coefficients.")
    A = syminv(W[:, kp].T @ W[:, kp])
    b = A @ W[:, kp].T @ (Y * w)
    e = Y * w - W[:, kp] @ b
    d = S.N - len(kp)
    s2 = float(e @ e) / d
    V = A * s2
    if vce != "iid":
        q = W[:, kp] * e[:, None]
        V = A @ (q.T @ q) @ A * S.N / d
    nm = list(names) + ["Constant"]
    B, VV = np.full(len(nm), np.nan), np.full((len(nm),) * 2, np.nan)
    B[kp] = b
    VV[np.ix_(kp, kp)] = V
    r = Res(nm, B, VV, d, e=e, n=S.N, s2=s2, dfr=d, rss=float(e @ e))
    r.r2 = fit_r2(S, y, X @ np.nan_to_num(B[:-1]))
    r.r2["between"] = 1 - r.rss / float(((Y * w - (w @ (Y * w)) / (w @ w) * w) ** 2).sum())
    r.sigma_e = np.sqrt(s2)
    return r


def fdiff(S, y, X, names, vce="cluster", const=False, time=False, k=1):
    """First (or k-period) differences."""
    j = S.lagrow(k)
    o = j >= 0
    if o.sum() < X.shape[1] + 3:
        raise ModelError("There are too few consecutive periods to take differences.")
    Q = Sub(S, o)
    D, Y = (X - X[j])[o], (y - y[j])[o]
    if time:
        r = ols(Q, Y, D, names, vce, [Q.t])
    else:
        r = ols(Q, Y, D, names, vce, const=const)
    xb = X @ np.nan_to_num(r.b[:X.shape[1]])
    r.r2, r.sigma_e = fit_r2(S, y, xb), np.sqrt(r.s2)
    r.S = Q
    r.ue = y - xb
    return r


class Sub:
    """Rows of a sample chosen by a mask."""

    def __init__(self, S, o):
        self.ids, self.id = np.unique(S.id[o], return_inverse=True)
        self.ids = S.ids[self.ids]
        self.tt = S.tt[o]
        self.ts, self.t = np.unique(self.tt, return_inverse=True)
        self.n, self.N, self.T = int(o.sum()), len(self.ids), len(self.ts)
        self.Ti = np.bincount(self.id)
        self.balanced = bool((self.Ti == self.T).all())
        self.a = {}
        self.ix = S.ix[o] if hasattr(S, "ix") else None

    lagrow, cube, mean = Sample.lagrow, Sample.cube, Sample.mean


# ----------------------------------------------------------- random effects
def components(S, y, X, how="sa"):
    """Variance components of the one-way model: idiosyncratic, unit."""
    f = ols(S, y, X, range(X.shape[1]), "iid", [S.id])
    se2 = f.s2
    n, N = S.n, S.N
    Tb = N / (1 / S.Ti).sum()
    if how == "sa":
        b = between(S, y, X, list(range(X.shape[1])))
        return se2, max(b.s2 - se2 / Tb, 0.)
    if how == "bc":
        Z = np.column_stack([gmean(X, S.id, False), np.ones(N)])
        Z = Z[:, indep(Z)]
        m = gmean(y, S.id, False)
        u = m - Z @ np.linalg.lstsq(Z, m, rcond=None)[0]
        A = syminv(Z.T @ (Z * S.Ti[:, None]))
        q = float((S.Ti * u * u).sum())
        tr = float(np.trace(A @ (Z.T @ (Z * (S.Ti ** 2)[:, None]))))
        return se2, max((q - (N - Z.shape[1]) * se2) / (n - tr), 0.)
    if how == "wh":
        u = ols(S, y, X, range(X.shape[1]), "iid").e
    elif how == "am":
        u = y - X @ np.nan_to_num(f.b)
        u = u - u.mean()
    elif how == "ner":
        a = gmean(y - X @ np.nan_to_num(f.b), S.id, False)
        return float(f.rss) / n, float(((a - a.mean()) ** 2).sum() / (N - 1))
    ub = gsum(u, S.id)
    q1 = float((u * u).sum() - (ub ** 2 / S.Ti).sum())
    q2 = float((ub ** 2 / S.Ti).sum())
    s1 = q1 / (n - N)
    return s1, max((q2 - N * s1) / n, 0.) if how == "wh" else max((q2 - (N - 1) * s1) / (n - (S.Ti ** 2).sum() / n), 0.)


def theta(S, se2, su2):
    return 1 - np.sqrt(se2 / (S.Ti * su2 + se2))


def random(S, y, X, names, vce="iid", how="sa", comp=None, **k):
    """Random effects by feasible GLS or maximum likelihood."""
    if how == "mle":
        return remle(S, y, X, names)
    se2, su2 = components(S, y, X, how) if comp is None else comp
    r = reglsfit(S, y, X, names, se2, su2, vce, **k)
    r.how = how
    return r


def reglsfit(S, y, X, names, se2, su2, vce="iid", **k):
    th = theta(S, se2, su2)[S.id]
    Z = np.column_stack([X, np.ones(S.n)])
    Zs, ys = Z - th[:, None] * S.mean(Z), y - th * S.mean(y)
    kp = indep(Zs)
    W = Zs[:, kp]
    A = syminv(W.T @ W)
    b = A @ W.T @ ys
    e = ys - W @ b
    if vce == "iid":
        V, d, sc = A * float(e @ e) / (S.n - len(kp)), np.inf, 1.
    else:
        V, d, sc = vcov(S, W, e, vce, A, [], extra=0, **k)
        d = np.inf if vce not in ("hc2", "hc3") else d
    nm = list(names) + ["Constant"]
    B, VV, D, C = np.full(len(nm), np.nan), np.full((len(nm),) * 2, np.nan), np.full(len(nm), np.inf), np.ones(len(nm))
    B[kp], VV[np.ix_(kp, kp)] = b, V
    if np.ndim(d):
        D[kp], C[kp] = d, sc
    r = Res(nm, B, VV, D if np.ndim(d) else d, e=e, n=S.n, W=W, Y=ys, A=A, kp=kp)
    r.scale = C
    r.sigma_u, r.sigma_e, r.theta = np.sqrt(su2), np.sqrt(se2), theta(S, se2, su2)
    r.rho = su2 / (su2 + se2)
    r.dropped = [nm[i] for i in range(len(nm)) if i not in kp]
    xb = Z[:, kp] @ b
    r.ue = y - xb
    r.a = (S.Ti * su2 / (S.Ti * su2 + se2)) * gmean(r.ue, S.id, False)
    r.r2 = fit_r2(S, y, xb)
    return r


def remle(S, y, X, names):
    Z = np.column_stack([X, np.ones(S.n)])
    kp = indep(Z)
    Zk = Z[:, kp]
    zm, ym = S.mean(Zk), S.mean(y)

    def prof(l, full=False):                       # l = log(su2 / se2)
        q = np.exp(l)
        th = (1 - 1 / np.sqrt(1 + S.Ti * q))[S.id]
        W, v = Zk - th[:, None] * zm, y - th * ym
        A = syminv(W.T @ W)
        b = A @ W.T @ v
        e = v - W @ b
        s2 = float(e @ e) / S.n
        ll = -.5 * S.n * (np.log(2 * np.pi * s2) + 1) - .5 * np.log(1 + S.Ti * q).sum()
        return (ll, b, A, s2, e) if full else -ll
    g = np.linspace(-12, 6, 40)
    i = int(np.argmin([prof(a) for a in g]))
    o = optimize.minimize_scalar(prof, bounds=(g[max(i - 1, 0)], g[min(i + 1, 39)]), method="bounded", options=dict(xatol=1e-10))
    ll, b, A, s2, e = prof(o.x, True)
    su2 = s2 * np.exp(o.x)
    r = reglsfit(S, y, X, names, s2, su2)
    B, VV = np.full(len(r.b), np.nan), np.full((len(r.b),) * 2, np.nan)
    def full(v):                                   # log likelihood in (b, log se2, log su2 / se2)
        s_, q = np.exp(v[-2]), np.exp(v[-1])
        th = (1 - 1 / np.sqrt(1 + S.Ti * q))[S.id]
        u = y - Zk @ v[:-2]
        u = u - th * S.mean(u)
        return -.5 * S.n * np.log(2 * np.pi * s_) - .5 * float(u @ u) / s_ - .5 * np.log(1 + S.Ti * q).sum()
    VV[np.ix_(kp, kp)] = A * s2
    if o.x > -11:
        sd = np.r_[np.sqrt(np.diag(A) * s2), .05, .05]
        g = lambda v: np.array([(full(v + h) - full(v - h)) / (2 * h.max()) for h in np.diag(sd * 1e-2)])
        v = np.r_[b, np.log(s2), o.x]
        H = np.array([(g(v + h) - g(v - h)) / (2 * h.max()) for h in np.diag(sd * 1e-2)])
        C = np.linalg.pinv(-(H + H.T) / 2)
        if np.linalg.eigvalsh(C).min() > 0:
            VV[np.ix_(kp, kp)] = C[:-2, :-2]
    B[kp] = b
    r.b, r.V, r.ll, r.how = B, VV, ll, "mle"
    r.sigma_u, r.sigma_e = np.sqrt(su2), np.sqrt(s2)
    ll0 = ols(S, y, X, names, "iid")
    l0 = -.5 * S.n * (np.log(2 * np.pi * ll0.rss / S.n) + 1)
    lr = max(2 * (ll - l0), 0)
    r.lr = (lr, .5 * stats.chi2.sf(lr, 1) if lr > 0 else 1.)
    return r


def random2(S, y, X, names, how="sa"):
    """Two-way random effects for a balanced panel (Swamy-Arora, Wallace-Hussain or Amemiya components)."""
    if not S.balanced:
        raise ModelError("Two-way random effects need a balanced panel. Balance the panel on the data page, or use unit random effects with period dummies.")
    N, T, k = S.N, S.T, X.shape[1]
    mi, mt = lambda a: gmean(a, S.id), lambda a: gmean(a, S.t)
    f = ols(S, y, X, names, "iid", [S.id, S.t])
    if how == "sa":
        s1 = f.s2
        bi = between(S, y, X, names)
        s2 = T * bi.s2
        F = Flip(S)
        bt = between(F, y, X, names)
        s3 = N * bt.s2
    else:
        if how == "am":
            u = y - X @ np.nan_to_num(f.b)
            u = u - u.mean()
        else:
            u = ols(S, y, X, names, "iid").e
        a, c = gmean(u, S.id, False), gmean(u, S.t, False)
        w = u - mi(u) - mt(u)
        s1 = float(w @ w) / ((N - 1) * (T - 1))
        s2 = T * float(a @ a) / (N - 1 if how == "am" else N)
        s3 = N * float(c @ c) / (T - 1 if how == "am" else T)
    su, sl = max((s2 - s1) / T, 0), max((s3 - s1) / N, 0)
    s2, s3 = T * su + s1, N * sl + s1
    s4 = s2 + s3 - s1
    t1, t2 = 1 - np.sqrt(s1 / s2), 1 - np.sqrt(s1 / s3)
    t3 = t1 + t2 + np.sqrt(s1 / s4) - 1
    Z = np.column_stack([X, np.ones(S.n)])
    q = lambda a: a - t1 * mi(a) - t2 * mt(a) + t3 * a.mean(0)
    W, v = q(Z), q(y)
    kp = indep(W)
    A = syminv(W[:, kp].T @ W[:, kp])
    b = A @ W[:, kp].T @ v
    e = v - W[:, kp] @ b
    nm = list(names) + ["Constant"]
    B, VV = np.full(len(nm), np.nan), np.full((len(nm),) * 2, np.nan)
    B[kp], VV[np.ix_(kp, kp)] = b, A * float(e @ e) / (S.n - len(kp))
    r = Res(nm, B, VV, np.inf, e=e, n=S.n, sigma_u=np.sqrt(su), sigma_l=np.sqrt(sl), sigma_e=np.sqrt(s1), theta=np.array([t1, t2, t3]), dropped=[])
    r.r2 = fit_r2(S, y, Z[:, kp] @ b)
    r.ue = y - Z[:, kp] @ b
    r.rho = su / (su + sl + s1)
    return r


class Flip:
    """The panel with units and periods exchanged."""

    def __init__(self, S):
        self.id, self.t, self.n, self.N, self.T = S.t, S.id, S.n, S.T, S.N
        self.Ti = np.bincount(S.t)
        self.mean = lambda a: gmean(a, S.t)


# ------------------------------------------- correlated random effects
def split_vars(S, X):
    """Masks: varies within units; varies between units."""
    w = np.sqrt(((X - S.mean(X)) ** 2).mean(0)) > 1e-9 * np.maximum(X.std(0), 1e-12)
    return w


def cre(S, y, X, names, vce="cluster", hybrid=False, **k):
    """Mundlak device: random effects with the unit means of the time-varying regressors. hybrid: within and between effects."""
    v = split_vars(S, X)
    M = S.mean(X[:, v])
    nv = [n for n, a in zip(names, v) if a]
    if not len(nv):
        raise ModelError("No regressor varies inside the units.")
    Xa = X.copy()
    if hybrid:
        Xa[:, v] = X[:, v] - M
    Z = np.column_stack([Xa, M])
    nm = list(names) + [("Between " if hybrid else "Mean of ") + n for n in nv]
    kp = [i for i in indep(np.column_stack([Z, np.ones(S.n)])) if i < Z.shape[1]]
    # the variance components are those of the random-effects model without the means
    comp = components(S, y, X, k.pop("how", "sa")) if not k.get("own") else None
    k.pop("own", None)
    r = random(S, y, Z[:, kp], [nm[i] for i in kp], vce, comp=comp, **k)
    K = len(names)
    im = [r.names.index(nm[i]) for i in kp if i >= K]
    if hybrid:                                     # H0: within effect = between effect
        iw = [r.names.index(n) for n in nv if "Between " + n in r.names]
        ib = [r.names.index("Between " + n) for n in nv if "Between " + n in r.names]
        R = np.zeros((len(iw), len(r.b)))
        for a, (i, j) in enumerate(zip(iw, ib)):
            R[a, i], R[a, j] = 1, -1
        d, V = R @ r.b, R @ r.V @ R.T
        W = float(d @ np.linalg.pinv(V) @ d)
        r.mundlak = (W, len(iw), float(stats.chi2.sf(W, len(iw))))
        r.each = [(n, r.b[i], r.b[j], float((r.b[i] - r.b[j]) ** 2 / V[a, a]), float(stats.chi2.sf((r.b[i] - r.b[j]) ** 2 / V[a, a], 1))) for a, (n, i, j) in enumerate(zip(nv, iw, ib))]
    else:
        W, q, d, p = r.wald(im)
        W = W * q if np.isfinite(d) else W
        r.mundlak = (W, q, float(stats.chi2.sf(W, q)))
    r.means = im
    return r


def crc(S, y, X, names):
    """Correlated random coefficients: unit slopes projected on the unit means of the regressors (Chamberlain; Wooldridge 2005)."""
    v = split_vars(S, X)
    if not v.any():
        raise ModelError("No regressor varies inside the units.")
    Xv = X[:, v]
    M = gmean(Xv, S.id, False)
    M = (M - (M * S.Ti[:, None]).sum(0) / S.n)[S.id]
    kv = Xv.shape[1]
    I = np.column_stack([Xv[:, i] * M[:, j] for i in range(kv) for j in range(kv)])
    nv = [n for n, a in zip(names, v) if a]
    nm = nv + [f"{a} × mean of {b}" for a in nv for b in nv]
    r = within(S, y, np.column_stack([Xv, I]), nm, "cluster")
    r.het = r.wald(range(kv, len(nm)))
    return r


# --------------------------------------------- time-invariant regressors
def tsls(y, X, Z):
    """2SLS: coefficients, (X'PX)^-1, residuals, projected X."""
    kz = indep(Z)
    P = Z[:, kz] @ np.linalg.lstsq(Z[:, kz], X, rcond=None)[0]
    A = syminv(P.T @ X)
    b = A @ (P.T @ y)
    return b, A, y - X @ b, P


def hausman_taylor(S, y, X1, X2, Z1, Z2, names, how="ht", vce="iid"):
    """Hausman-Taylor (1981), Amemiya-MaCurdy (1986) and Breusch-Mizon-Schmidt (1989).

    X vary over time, Z do not; 1 = exogenous, 2 = correlated with the unit effect.
    """
    k1, k2, g1, g2 = (a.shape[1] for a in (X1, X2, Z1, Z2))
    if k1 < g2:
        raise ModelError(f"The model needs at least as many exogenous time-varying variables ({k1}) as endogenous time-invariant ones ({g2}).")
    if how in ("am", "bms") and not S.balanced:
        raise ModelError("Amemiya-MaCurdy and Breusch-Mizon-Schmidt use the values of every period as instruments, so they need a balanced panel.")
    X = np.column_stack([X1, X2])
    f = ols(S, y, X, range(k1 + k2), "iid", [S.id])
    if not np.isfinite(f.b).all():
        raise ModelError("A variable listed as time-varying does not vary inside the units, or is collinear with the others.")
    se2 = f.rss / (S.n - S.N)
    d = S.mean(y - X @ f.b)
    one = np.ones((S.n, 1))
    Zz = np.column_stack([Z1, Z2, one])
    g, _, _, _ = tsls(d, Zz, np.column_stack([X1, Z1, one]))
    s2 = float(((S.mean(y) - S.mean(X) @ f.b - Zz @ g) ** 2).sum()) / S.n
    Tb = S.N / (1 / S.Ti).sum()
    su2 = max(s2 - se2 / Tb, 0.)
    th = theta(S, se2, su2)[S.id]
    q = lambda a: a - (th if a.ndim == 1 else th[:, None]) * S.mean(a)
    W = np.column_stack([X, Z1, Z2, one])
    def every(A):                                  # the value of each period, repeated over the unit
        return np.column_stack([S.cube(A[:, j])[np.unique(S.tt) - S.tt.min()].T[S.id] for j in range(A.shape[1])]) if A.shape[1] else np.empty((S.n, 0))
    dev = X - S.mean(X)
    if how == "ht":
        IV = [dev, S.mean(X1), Z1, one]
    elif how == "am":
        IV = [dev, every(X1), Z1, one]
    else:
        IV = [dev, every(X1), every(X2 - S.mean(X2)), Z1, one]
    IV = np.column_stack(IV)
    b, A, e, P = tsls(q(y), q(W), IV)
    K = W.shape[1]
    s = float(e @ e) / (S.n - K) if vce == "iid" else None
    if vce == "iid":
        V = A * s
    else:
        V = A @ crude(P * e[:, None], S.id) @ A * S.N / (S.N - 1) * (S.n - 1) / (S.n - K)
    r = Res(list(names) + ["Constant"], b, V, np.inf, e=e, n=S.n, sigma_u=np.sqrt(su2), sigma_e=np.sqrt(se2), rho=su2 / (su2 + se2), dropped=[])
    kz = indep(IV)
    df = len(kz) - K
    if df > 0:
        Zi = IV[:, kz]
        if vce == "iid":
            pe = Zi @ np.linalg.lstsq(Zi, e, rcond=None)[0]
            J = float(e @ pe) / (float(e @ e) / S.n)
        else:
            O = crude(Zi * e[:, None], S.id)
            Oi = np.linalg.pinv(O)
            G = Zi.T @ q(W)
            bb = np.linalg.pinv(G.T @ Oi @ G) @ G.T @ Oi @ (Zi.T @ q(y))
            m = Zi.T @ (q(y) - q(W) @ bb)
            J = float(m @ Oi @ m)
        r.over = (J, df, float(stats.chi2.sf(J, df)))
    r.r2 = fit_r2(S, y, W @ b)
    r.ue = y - W @ b
    r.niv = len(kz)
    return r


def fef(S, y, X, Z, xn, zn, how="fef", IV=None, vce="cluster"):
    """Fixed effects filtered (FEF), FEF-IV (Pesaran and Zhou 2016) and fixed effects vector decomposition (FEVD)."""
    k, m = X.shape[1], Z.shape[1]
    f = within(S, y, X, xn, vce)
    if not np.isfinite(f.b).all():
        raise ModelError("A time-varying regressor does not vary inside the units.")
    if (np.abs(Z - S.mean(Z)).max(0) > 1e-8 * np.maximum(np.abs(Z).max(0), 1e-12)).any():
        raise ModelError("A variable listed as time-invariant changes over time inside some unit.")
    ub = gmean(y - X @ f.b, S.id, False)
    z, xb = gmean(Z, S.id, False), gmean(X, S.id, False)
    zc, xc = z - z.mean(0), xb - xb.mean(0)
    N = S.N
    if len(indep(np.column_stack([np.ones(N), z]))) < m + 1:
        raise ModelError("The time-invariant variables are collinear over the units.")
    if how == "iv":
        r_ = IV - S.mean(IV)
        if (np.abs(r_).max(0) > 1e-8).any():
            IV = S.mean(IV)
        R = gmean(IV, S.id, False)
        if R.shape[1] < m:
            raise ModelError("FEF-IV needs at least one instrument for each time-invariant variable.")
        Rc = R - R.mean(0)
        Qzr, Qrr = zc.T @ Rc / N, Rc.T @ Rc / N
        H = np.linalg.pinv(Qzr @ np.linalg.pinv(Qrr) @ Qzr.T) @ Qzr @ np.linalg.pinv(Qrr)
        g = H @ (Rc.T @ (ub - ub.mean()) / N)
        c = ub - ub.mean() - zc @ g
        Q, Qx = Rc, Rc.T @ xc / N
    else:
        H = np.linalg.pinv(zc.T @ zc / N)
        g = H @ (zc.T @ (ub - ub.mean()) / N)
        c = ub - ub.mean() - zc @ g
        Q, Qx = zc, zc.T @ xc / N
    Vz = (Q * (c ** 2)[:, None]).T @ Q / N
    rob = within(S, y, X, xn, "cluster")
    Vg = H @ (Vz + Qx @ (N * rob.V) @ Qx.T) @ H.T / N
    a = float(ub.mean() - z.mean(0) @ g)
    nm = list(xn) + list(zn) + ["Constant"]
    V = np.zeros((k + m + 1,) * 2)
    V[:k, :k], V[k:k + m, k:k + m] = f.V, Vg
    V[-1, -1] = float(c @ c) / (N - m - 1) / N + z.mean(0) @ Vg @ z.mean(0)
    b = np.r_[f.b, g, a]
    r = Res(nm, b, V, np.inf, n=S.n, sigma_e=f.sigma_e, dropped=[])
    if how == "fevd":                              # third stage: pooled OLS with the unexplained effect
        h = (ub - (a + z @ g))[S.id]
        W = np.column_stack([X, Z, np.ones(S.n), h])
        A = syminv(W.T @ W)
        bb = A @ W.T @ y
        e = y - W @ bb
        r.naive = np.sqrt(np.diag(A) * float(e @ e) / (S.n - W.shape[1]))[:-1]
        r.b = bb[:-1]
        r.h = (bb[-1], np.sqrt(A[-1, -1] * float(e @ e) / (S.n - W.shape[1])))
    r.ue = y - np.column_stack([X, Z, np.ones(S.n)]) @ r.b
    r.r2 = fit_r2(S, y, y - r.ue)
    r.ratio = z.std(0, ddof=1)
    return r


# --------------------------------------------------- feasible GLS, PCSE, AR(1)
def _rhos(S, e, j, panel=False, k=0, how="reg", clip=True):
    o = j >= 0
    a, b = e[o], e[j[o]]
    if how == "dw":
        r = 1 - .5 * np.bincount(S.id[o], (a - b) ** 2, S.N) / np.bincount(S.id, e * e, S.N)
    elif how == "freg":
        r = np.bincount(S.id[o], a * b, S.N) / np.maximum(np.bincount(S.id[o], a * a, S.N), 1e-300)
    else:                                          # regression on the lag
        r = np.bincount(S.id[o], a * b, S.N) / np.maximum(np.bincount(S.id[o], b * b, S.N), 1e-300)
    r = np.clip(r, -1, 1) if clip or panel else r
    if not panel:
        r = np.full(S.N, float(np.clip((r * S.Ti).sum() / S.Ti.sum(), -1, 1)))
    return r


def praiswinsten(S, a, rho, j, drop=False):
    o = j >= 0
    r = rho[S.id]
    w = np.sqrt(np.maximum(1 - r ** 2, 0))
    z = a * (w if a.ndim == 1 else w[:, None])
    r = r[o] if a.ndim == 1 else r[o][:, None]
    z[o] = a[o] - r * a[j[o]]
    return z


def fgls(S, y, X, names, panels="hetero", ar="none", iters=1, method="gls"):
    """Feasible GLS (xtgls) and OLS or Prais-Winsten with panel-corrected standard errors (xtpcse)."""
    Z = np.column_stack([X, np.ones(S.n)])
    kp = indep(Z)
    Z = Z[:, kp]
    nm = [(list(names) + ["Constant"])[i] for i in kp]
    v, W = y, Z
    rho = None
    b = np.linalg.lstsq(Z, y, rcond=None)[0]
    j = S.lagrow()
    if ar != "none":
        rho = _rhos(S, y - Z @ b, j, ar == "psar1", how="reg", clip=method == "pcse")
        v, W = praiswinsten(S, y, rho, j), praiswinsten(S, Z, rho, j)
        b = np.linalg.lstsq(W, v, rcond=None)[0]
    if panels == "corr":
        if not S.balanced:
            raise ModelError("Correlation between the units needs a balanced panel here.")
        if method == "gls" and S.N > S.T:
            raise ModelError("FGLS with correlated units needs at least as many periods as units. Use panel-corrected or Driscoll-Kraay standard errors.")
    N, k = S.N, W.shape[1]
    E = lambda e: np.column_stack([e[S.id == i] for i in range(N)])
    for it in range(max(iters, 1)):
        e = v - W @ b
        if panels == "iid":
            s = np.full(N, float(e @ e) / S.n)
        elif panels == "hetero":
            s = np.bincount(S.id, e * e) / S.Ti
        else:
            Sg = E(e).T @ E(e) / S.T
        if method == "pcse":
            A = syminv(W.T @ W)
            if panels == "corr":
                C = np.stack([W[S.id == i] for i in range(N)])            # N x T x k
                M = np.einsum("itk,ij,jtl->kl", C, Sg, C)
            else:
                M = (W * s[S.id][:, None]).T @ W
            V = A @ M @ A
            break
        if panels == "corr":
            Si = np.linalg.pinv(Sg)
            C = np.stack([W[S.id == i] for i in range(N)])
            A = syminv(np.einsum("itk,ij,jtl->kl", C, Si, C))
            bn = A @ np.einsum("itk,ij,tj->k", C, Si, E(v))
        else:
            w = 1 / s[S.id]
            A = syminv((W * w[:, None]).T @ W)
            bn = A @ (W.T @ (w * v))
        d = np.abs(bn - b).max()
        b, V = bn, A
        if d < 1e-9:
            break
    r = Res(nm, b, V, np.inf, n=S.n, rho_i=rho, dropped=[], e=v - W @ b)
    r.ue = y - Z @ b
    r.r2 = fit_r2(S, y, Z @ b)
    r.sig = np.sqrt(np.bincount(S.id, r.e ** 2) / S.Ti)
    return r


def ar1(S, y, X, names, model="fe", rhotype="dw"):
    """Fixed and random effects with AR(1) errors (Baltagi and Wu 1999), consecutive periods only."""
    j = S.lagrow()
    f = ols(S, y, X, names, "iid", [S.id])
    e = f.e
    o = j >= 0
    k = len(f.kp)
    D = absorb(np.column_stack([y, X[:, f.kp]]), [S.id])
    u, rho = e, 0.
    for _ in range(200):                           # iterated Prais-Winsten on the within data
        a, l, q = u[o], u[j[o]], float(u @ u)
        new = 1 - .5 * float(((a - l) ** 2).sum()) / q if rhotype == "dw" else float(a @ l) / float(l @ l) if rhotype == "regress" else float(a @ l) / q
        new = float(np.clip(new, -.999, .999))
        W = praiswinsten(S, D, np.full(S.N, new), j)
        u = D[:, 0] - D[:, 1:] @ np.linalg.lstsq(W[:, 1:], W[:, 0], rcond=None)[0]
        if abs(new - rho) < 1e-9:
            break
        rho = new
    rho = new
    dw = float(((e[o] - e[j[o]]) ** 2).sum()) / float(e @ e)
    if model == "fe":
        Q = Sub(S, o)
        r = ols(Q, (y[o] - rho * y[j[o]]), X[o] - rho * X[j[o]], names, "iid", [Q.id])
        r.sigma_e = np.sqrt(r.s2)
    else:                                          # Prais-Winsten, then GLS with the transformed intercept
        rh = np.full(S.N, rho)
        Z = np.column_stack([X, np.ones(S.n)])
        ys, Zs = praiswinsten(S, y, rh, j), praiswinsten(S, Z, rh, j)
        g = Zs[:, -1]
        gg = np.bincount(S.id, g * g)
        P = lambda a: (g * (gsum(g * a, S.id) / gg)[S.id]) if a.ndim == 1 else g[:, None] * (gsum(g[:, None] * a, S.id) / gg[:, None])[S.id]
        kz = indep(Zs)
        eo = ys - Zs[:, kz] @ np.linalg.lstsq(Zs[:, kz], ys, rcond=None)[0]
        q = float((gsum(g * eo, S.id) ** 2 / gg).sum())
        se2 = (float(eo @ eo) - q) / (S.n - S.N)
        su2 = max((q - S.N * se2) / gg.sum(), 0.)
        om = np.sqrt(se2 / (se2 + gg * su2))
        th = (1 - om)[S.id]
        v, W = ys - th * P(ys), Zs - th[:, None] * P(Zs)
        W = W[:, kz]
        A = syminv(W.T @ W)
        b = A @ W.T @ v
        e2 = v - W @ b
        nm = [(list(names) + ["Constant"])[i] for i in kz]
        r = Res(nm, b, A * float(e2 @ e2) / (S.n - len(kz)), np.inf, n=S.n, sigma_u=np.sqrt(su2), sigma_e=np.sqrt(se2), dropped=[], e=e2)
    full = X @ np.nan_to_num(r.b[:X.shape[1]]) if len(r.b) >= X.shape[1] else None
    r.rho_ar, r.dw = rho, dw
    r.ue = y - full
    r.r2 = fit_r2(S, y, full)
    return r


# ------------------------------------------------------ varying coefficients
def units(S, y, X, need=1):
    """Unit regressions with a constant: coefficients, covariances, residual variances, units used."""
    k = X.shape[1] + 1
    B, V, s, g = [], [], [], []
    for i in range(S.N):
        o = S.id == i
        Z = np.column_stack([X[o], np.ones(o.sum())])
        if len(Z) < k + need or len(indep(Z)) < k:
            continue
        A = syminv(Z.T @ Z)
        b = A @ Z.T @ y[o]
        e = y[o] - Z @ b
        s2 = float(e @ e) / (len(Z) - k)
        B.append(b), V.append(A * s2), s.append(s2), g.append(i)
    if len(B) < 2:
        raise ModelError(f"The unit regressions need more than {k} periods in at least two units.")
    return np.array(B), np.array(V), np.array(s), np.array(g)


def swamy(S, y, X, names):
    """Swamy (1970) random coefficients, best linear unbiased predictions and the test of equal coefficients; the mean group as a by-product."""
    B, V, s, g = units(S, y, X)
    N, k = B.shape
    Bm = B.mean(0)
    D0 = (B - Bm).T @ (B - Bm) / (N - 1)
    D = D0 - V.mean(0)
    ok = np.linalg.eigvalsh((D + D.T) / 2).min() > 0
    if not ok:
        D = D0
    W = np.array([np.linalg.pinv(D + v) for v in V])
    A = np.linalg.pinv(W.sum(0))
    b = A @ np.einsum("nij,nj->i", W, B)
    Vi = np.array([np.linalg.pinv(v) for v in V])
    bs = np.linalg.pinv(Vi.sum(0)) @ np.einsum("nij,nj->i", Vi, B)
    chi = float(np.einsum("ni,nij,nj->", B - bs, Vi, B - bs))
    df = k * (N - 1)
    Di = np.linalg.pinv(D)
    P = np.array([np.linalg.pinv(Di + Vi[i]) @ (Di @ b + Vi[i] @ B[i]) for i in range(N)])
    VP = np.zeros_like(V)
    for i in range(N):
        J = np.eye(k) - np.linalg.pinv(Di + Vi[i]) @ Di
        VP[i] = A + J @ (V[i] - A) @ J.T
    r = Res(list(names) + ["Constant"], b, A, np.inf, n=int(S.Ti[g].sum()), dropped=[], Vp=VP)
    r.test, r.Bi, r.Vi, r.blup, r.g, r.D, r.pd = (chi, df, float(stats.chi2.sf(chi, df))), B, V, P, g, D, ok
    r.mg = Res(r.names, Bm, D0 / N, np.inf)
    r.ue = y - np.column_stack([X, np.ones(S.n)]) @ b
    r.r2 = fit_r2(S, y, y - r.ue)
    return r


def tvcu(S, y, X, names):
    """Coefficients that vary over units and over periods, all fixed: beta_k + alpha_ki + lambda_kt (Hsiao 2014, eq. 6.3.1)."""
    if not S.balanced:
        raise ModelError("This model needs a balanced panel.")
    Z = np.column_stack([X, np.ones(S.n)])
    N, T, K = S.N, S.T, Z.shape[1]
    p = K * (N + T - 1)
    if p > 1500:
        raise ModelError(f"The model has {p} coefficients. Use fewer units, periods or regressors.")
    if S.n - p < 1:
        raise ModelError(f"The model has {p} coefficients and only {S.n} observations. Use fewer regressors.")
    Hi, Ht = np.vstack([np.eye(N - 1), -np.ones(N - 1)]), np.vstack([np.eye(T - 1), -np.ones(T - 1)])   # sums to zero
    W = np.column_stack([Z] + [Z[:, [q]] * Hi[S.id] for q in range(K)] + [Z[:, [q]] * Ht[S.t] for q in range(K)])
    d = np.sqrt((W ** 2).sum(0))
    W = W / d
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    if s[-1] < 1e-10 * s[0]:
        raise ModelError("The regressors are collinear once their coefficients vary over units and periods.")
    b = Vt.T @ ((U.T @ y) / s) / d
    e = y - W @ (b * d)
    s2 = float(e @ e) / (S.n - p)
    A = (Vt.T / s ** 2) @ Vt / np.outer(d, d)
    a = b[K:K + K * (N - 1)].reshape(K, N - 1)
    l = b[K + K * (N - 1):].reshape(K, T - 1)
    al, la = a @ Hi.T, l @ Ht.T
    sa = np.zeros((K, N))
    sl = np.zeros((K, T))
    for q in range(K):
        i = slice(K + q * (N - 1), K + (q + 1) * (N - 1))
        sa[q] = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Hi, A[i, i], Hi), 0) * s2)
        i = slice(K + K * (N - 1) + q * (T - 1), K + K * (N - 1) + (q + 1) * (T - 1))
        sl[q] = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Ht, A[i, i], Ht), 0) * s2)
    r = Res(list(names) + ["Constant"], b[:K], A[:K, :K] * s2, S.n - p, n=S.n, alpha=al, lam=la, sa=sa, sl=sl, sigma_e=np.sqrt(s2), dropped=[], e=e)
    V = A * s2
    F = lambda i: (lambda q: (q, len(i), S.n - p, float(stats.f.sf(q, len(i), S.n - p))))(float(b[i] @ np.linalg.solve(V[np.ix_(i, i)], b[i])) / len(i))
    ia, il = np.arange(K, K + K * (N - 1)), np.arange(K + K * (N - 1), p)
    sl_a, sl_l = np.arange(K, K + (K - 1) * (N - 1)), np.arange(K + K * (N - 1), K + K * (N - 1) + (K - 1) * (T - 1))
    r.tests = {"All coefficients are equal over the units": F(ia), "All coefficients are constant over time": F(il), "The slopes are equal over the units": F(sl_a), "The slopes are constant over time": F(sl_l)}
    r.r2a = 1 - float(e @ e) / float(((y - y.mean()) ** 2).sum())
    r.ue = y - Z @ b[:K]
    r.r2 = fit_r2(S, y, W @ (b * d))
    return r


def jackknife(S, y, X, names, effects="id", vce="cluster"):
    """Split-panel jackknife of the within estimator (Dhaene and Jochmans 2015); both splits are averaged when T is odd."""
    ok = S.Ti[S.id] >= 4
    Q = Sub(S, ok)
    y, X = y[ok], X[ok]
    r = within(Q, y, X, names, vce, effects)
    pos = np.arange(Q.n) - np.r_[0, np.cumsum(Q.Ti)[:-1]][Q.id]
    T = Q.Ti[Q.id]
    H = []
    for up in ((0, 1) if (Q.Ti % 2).any() else (0,)):
        h = (T + up) // 2
        for part in (pos < h, pos >= h):
            q = Sub(Q, part)
            H.append((within(q, y[part], X[part], names, "iid", effects).b, part.sum()))
    m = sum(b * w for b, w in H) / sum(w for _, w in H)            # halves weighted by their length
    r.fe = Res(names, r.b.copy(), r.V, r.df)
    r.b = 2 * r.b - m
    r.halves = np.array([b for b, _ in H])
    r.bias = r.fe.b - r.b
    r.ue = y - X @ np.nan_to_num(r.b)
    r.S = Q
    r.r2 = fit_r2(Q, y, X @ np.nan_to_num(r.b))
    return r


def ife(S, y, X, names, r=1, effects="id", tol=1e-9, maxit=4000, vce="cluster"):
    """Interactive fixed effects (Bai 2009); absent cells are filled by the EM rule."""
    g = fe_dummies(S, y, X, effects)
    T, N = S.T, S.N
    if r >= min(T, N):
        raise ModelError("There are too many factors for this panel.")
    D = absorb(np.column_stack([y, X]), g) if g else np.column_stack([y, X]) - np.column_stack([y, X]).mean(0)
    Y, Z = D[:, 0], D[:, 1:]
    kp = indep(Z)
    if len(kp) < Z.shape[1]:
        raise ModelError("A regressor does not vary once the effects are removed.")
    iv = np.linalg.pinv(Z)
    full = S.balanced or not g
    y0, X0 = y - (0 if g else y.mean()), X - (0 if g else X.mean(0))
    sweep = lambda v: absorb(v, g) if g else v - v.mean()
    best = None
    for start in range(3):
        rg = np.random.default_rng(start)
        b = iv @ Y if start == 0 else iv @ Y + rg.normal(size=Z.shape[1]) * .5 * np.abs(iv @ Y)
        L = np.zeros((T, N))
        for it in range(maxit):
            U = L.copy()
            if full:
                U[S.t, S.id] = Y - Z @ b
            else:                                  # effects re-estimated over the observed cells at each step
                w = y0 - X0 @ b - L[S.t, S.id]
                U[S.t, S.id] = L[S.t, S.id] + sweep(w)
            if S.N < S.T:
                F = np.linalg.eigh(U.T @ U)[1][:, -r:]
                L = (U @ F) @ F.T
            else:
                F = np.linalg.eigh(U @ U.T)[1][:, -r:]
                L = F @ (F.T @ U)
            bn = iv @ (Y - L[S.t, S.id])           # Z is swept, so the effects drop out
            d = np.abs(bn - b).max() / (1 + np.abs(b).max())
            b = bn
            if d < tol:
                break
        q = float((sweep(y0 - X0 @ b - L[S.t, S.id]) ** 2).sum())
        if best is None or q < best[0] - 1e-9 * best[0]:
            best = (q, b, L, it)
    q, b, L, it = best
    u, s, vt = np.linalg.svd(L, full_matrices=False)
    F, Lm = u[:, :r] * np.sqrt(T), (vt[:r].T * s[:r]) / np.sqrt(T)
    # regressors net of factors and loadings: alternating projections over T x r and N x r coefficients
    W = _defac(S, Z, F, Lm, g)
    A = syminv(W.T @ W)
    e = sweep(y0 - X0 @ b - L[S.t, S.id])
    k = Z.shape[1]
    d = S.n - k - fedof(g) - r * (N + T - r)
    if d < 1:
        raise ModelError("There are too few observations for this number of factors.")
    if vce == "iid":
        V, df = A * float(e @ e) / d, d
    else:
        V, df, _ = vcov(S, W, e, vce, A, [S.id])
    o = Res(names, b, V, df, n=S.n, e=e, F=F, L=Lm, sigma_e=np.sqrt(float(e @ e) / d), iters=it, dropped=[])
    o.ue = y - X @ b
    o.r2 = fit_r2(S, y, X @ b)
    o.rss = q
    return o


def _defac(S, Z, F, L, g, tol=1e-8):
    r = F.shape[1]
    W = Z.copy()
    f, l = F[S.t], L[S.id]
    for it in range(500):
        o = W.copy()
        for grp, h, G in ((S.id, f, S.N), (S.t, l, S.T)):
            M = np.zeros((G, r, r))
            np.add.at(M, grp, h[:, :, None] * h[:, None, :])
            C = np.zeros((G, r, W.shape[1]))
            np.add.at(C, grp, h[:, :, None] * W[:, None, :])
            P = np.linalg.pinv(M, hermitian=True) @ C
            W = W - np.einsum("nr,nrk->nk", h, P[grp])
        if g:
            W = absorb(W, g)
        if np.abs(W - o).max() < tol * np.abs(Z).max():
            break
    return W


def factor_ic(S, y, X, names, rmax=5, effects="id"):
    """Bai and Ng type criteria for the number of factors in the errors."""
    out = []
    for r in range(0, rmax + 1):
        if r == 0:
            q = within(S, y, X, names, "iid", effects).rss if effects != "none" else pooled(S, y, X, names, "iid").rss
        else:
            q = ife(S, y, X, names, r, effects, 1e-6, 800, "iid").rss
        s = np.log(q / S.n)
        N, T, m = S.N, S.T, min(S.N, S.T)
        p = (N + T) / (N * T)
        out.append([r, s + r * p * np.log(1 / p), s + r * p * np.log(m), s + r * np.log(m) / m])
    return np.array(out)


def famamacbeth(S, y, X, names, lags=0):
    """Fama and MacBeth (1973): averages of the period regressions with Newey-West standard errors."""
    B, tt, R2 = [], [], []
    k = X.shape[1]
    for t in range(S.T):
        o = S.t == t
        Z = np.column_stack([X[o], np.ones(o.sum())])
        if o.sum() <= k + 1 or len(indep(Z)) < k + 1:
            continue
        b = np.linalg.lstsq(Z, y[o], rcond=None)[0]
        B.append(b), tt.append(t)
        R2.append(1 - ((y[o] - Z @ b) ** 2).sum() / ((y[o] - y[o].mean()) ** 2).sum())
    if len(B) < 3:
        raise ModelError("The period regressions need more units than coefficients in at least three periods.")
    B = np.array(B)
    T = len(B)
    d = B - B.mean(0)
    M = d.T @ d
    for l in range(1, lags + 1):
        A = d[l:].T @ d[:-l]
        M += (1 - l / (lags + 1)) * (A + A.T)
    V = M / T ** 2 * T / (T - 1)
    r = Res(list(names) + ["Constant"], B.mean(0), V, T - 1, n=S.n, Bt=B, tt=np.array(tt), r2a=float(np.mean(R2)), dropped=[])
    r.ue = y - np.column_stack([X, np.ones(S.n)]) @ r.b
    r.r2 = fit_r2(S, y, y - r.ue)
    return r


# ------------------------------------------------------ weights, general GLS
WEIGHTS = {"yh": "Fitted value", "yh2": "Squared fitted value", "abse": "Absolute residual (fitted on the regressors)", "e2": "Squared residual (fitted on the regressors)", "le2": "Exponential of the fitted log squared residual",
           "x": "Proportional to a variable", "xi": "Inverse of a variable", "x2": "Proportional to its square", "xi2": "Inverse of its square"}


def weights(S, y, X, kind, z=None):
    """Weights 1/variance from a variance function estimated on pooled residuals, or from a chosen variable."""
    if kind in ("x", "xi", "x2", "xi2"):
        if z is None or (z <= 0).any():
            raise ModelError("The weighting variable must be positive in every observation.")
        return {"x": z, "xi": 1 / z, "x2": z ** 2, "xi2": 1 / z ** 2}[kind]
    Z = np.column_stack([X, np.ones(S.n)])
    P = lambda v: Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    f = P(y)
    e = y - f
    v = {"yh": lambda: np.abs(f), "yh2": lambda: np.abs(P(f ** 2)), "abse": lambda: np.abs(P(np.abs(e))) ** 2, "e2": lambda: np.abs(P(e ** 2)), "le2": lambda: np.exp(P(np.log(np.maximum(e ** 2, 1e-300))))}[kind]()
    return 1 / np.maximum(v, 1e-3 * np.median(v))


def _psd(A, n):
    """Pairwise covariances can fail to be positive definite. Small and negative eigenvalues of the correlations are raised to a floor."""
    s = np.sqrt(np.maximum(np.diag(A), 1e-300))
    w, Q = np.linalg.eigh(A / np.outer(s, s))
    f = min(.01, len(A) / n / 10)
    return A if w.min() >= f else (Q * np.maximum(w, f)) @ Q.T * np.outer(s, s)


def ggls(S, y, X, names, model="within", effect="id", period=False, vce="conv"):
    """General feasible GLS (Wooldridge 2010, ch. 10; pggls in plm): one unrestricted error covariance over time, shared by the units.

    model within gives fixed-effects GLS. effect time turns the roles round: period effects and one covariance between the units, for long panels. period adds period dummies.
    """
    by = effect == "id"
    g, o_, G, L = (S.id, S.t, S.N, S.T) if by else (S.t, S.id, S.T, S.N)
    if G <= L:
        raise ModelError("General GLS needs more units than periods, because it estimates a full covariance matrix over time." if by else "This version needs more periods than units, because it estimates a full covariance matrix between the units.")
    r_ = np.lexsort((o_, g))                       # rows by group, then by position
    y0, X0, k0 = y, X, X.shape[1]
    if period and by:
        X = np.column_stack([X, np.eye(S.T)[S.t][:, 1:]])
    nm = list(names) + [f"_d{i}" for i in range(X.shape[1] - k0)]
    if model == "fd":
        j = S.lagrow() if by else None
        if not by:
            raise ModelError("First differences are taken over time. Choose the covariance over time.")
        o = np.where(j >= 0)[0]
        Y, Z, nm = y[o] - y[j[o]], np.column_stack([X[o] - X[j[o]], np.ones(len(o))]), nm + ["Constant"]
        g, o_ = g[o], o_[o]
    else:
        g, o_, y, X = g[r_], o_[r_], y[r_], X[r_]
        if model == "within":
            M = absorb(np.column_stack([y, X]), [g])
            Y, Z = M[:, 0], M[:, 1:]
        else:
            Y, Z, nm = y, np.column_stack([X, np.ones(S.n)]), nm + ["Constant"]
    kp = indep(Z)
    Z, nm = Z[:, kp], [nm[i] for i in kp]
    e = Y - Z @ np.linalg.lstsq(Z, Y, rcond=None)[0]
    E, O = np.zeros((G, L)), np.zeros((G, L))
    E[g, o_], O[g, o_] = e, 1
    cov = lambda E, O: E.T @ E / np.maximum(O.T @ O, 1)
    bal = bool((O.sum(0)[O.sum(0) > 0] == G).all())
    if not bal and model == "within":
        # the covariance of demeaned errors depends on the periods a unit has. Changes between neighbours do not, and
        # least squares weighted by their covariance is the same estimator when the panel is balanced.
        Dm = cov((E[:, 1:] - E[:, :-1]) * O[:, 1:] * O[:, :-1], O[:, 1:] * O[:, :-1])
        F = np.tril(np.ones((L, L)), -1)[:, :L - 1]          # level relative to the first position = sum of changes
        Om = F @ _psd(Dm, G) @ F.T
    else:
        Om = cov(E, O) if bal else _psd(cov(E, O), G)
    k = Z.shape[1]
    A, c, H = np.zeros((k, k)), np.zeros(k), np.zeros((len(Y), k))
    cache = {}
    st = np.r_[0, np.cumsum(np.bincount(g, minlength=G))]
    for i in range(G):
        s = slice(st[i], st[i + 1])
        t = tuple(o_[s])
        if not t:
            continue
        if t not in cache:
            Q = Om[np.ix_(t, t)]
            if not bal and model == "within":      # remove the unit mean, then invert on what is left
                M_ = np.eye(len(t)) - 1 / len(t)
                Q = M_ @ Q @ M_
            cache[t] = np.linalg.pinv(Q, rcond=1e-10, hermitian=True)
        H[s] = cache[t] @ Z[s]
        A += H[s].T @ Z[s]
        c += H[s].T @ Y[s]
    V = syminv(A)
    b = V @ c
    e = Y - Z @ b
    if vce == "cluster":
        V = V @ crude(H * e[:, None], g) @ V * G / (G - 1)
    q = [i for i, a in enumerate(nm) if not a.startswith("_d")]
    keep = np.bincount(o_, minlength=L) > 0
    if not bal and model == "within":
        M_ = np.eye(L) - 1 / L
        Om = M_ @ Om @ M_
    r = Res([nm[i] for i in q], b[q], V[np.ix_(q, q)], np.inf, n=len(Y), dropped=[a for a in names if a not in nm], Om=Om[np.ix_(keep, keep)], tt=(S.ts if by else S.ids)[keep], over="time" if by else "units", e=e)
    B = np.zeros(k0)
    for a, v in zip(nm, b):
        if a in names:
            B[list(names).index(a)] = v
    r.ue = y0 - X0 @ B
    r.r2 = fit_r2(S, y0, X0 @ B)
    return r


def rehet(S, y, X, H, names, hn):
    """Random effects by maximum likelihood with multiplicative heteroskedasticity: Var(e) = exp(h'a)."""
    Z = np.column_stack([X, np.ones(S.n)])
    Z = Z[:, indep(Z)]
    if Z.shape[1] < X.shape[1] + 1:
        raise ModelError("The regressors are collinear.")
    m, sd = H.mean(0), H.std(0)
    if (sd == 0).any():
        raise ModelError("A variable of the variance equation is constant.")
    Q = np.column_stack([(H - m) / sd, np.ones(S.n)])
    k, q = Z.shape[1], Q.shape[1]
    e = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    f = ols(S, y, X, names, "iid", [S.id])
    sz = np.r_[Z.std(0)[:-1], 1.]
    ys = y.std()

    def nll(v, grad=True):
        b, a, su2 = v[:k] * ys / sz, v[k:k + q], np.exp(v[-1])
        s = np.exp(np.clip(Q @ a, -60, 60))
        u = y - Z @ b
        w = 1 / s
        sw, su = np.bincount(S.id, w), np.bincount(S.id, w * u)
        D = 1 + su2 * sw
        ll = -.5 * (S.n * np.log(2 * np.pi) + np.log(s).sum() + np.log(D).sum() + (w * u * u).sum() - (su2 * su ** 2 / D).sum())
        r = w * (u - (su2 * su / D)[S.id])         # inverse covariance times u
        gb = Z.T @ r
        ds = -.5 + .5 * w * (su2 / D)[S.id] + .5 * s * r ** 2
        gs = .5 * ((su / D) ** 2 - sw / D).sum() * su2
        return -ll, -np.r_[gb * ys / sz, Q.T @ ds, gs]
    b0 = np.linalg.lstsq(Z, y, rcond=None)[0]
    v0 = np.r_[b0 * sz / ys, np.zeros(q - 1), np.log(f.s2), np.log(max(e.var() - f.s2, .1 * f.s2))]
    o = optimize.minimize(nll, v0, jac=True, method="BFGS", options=dict(maxiter=2000, gtol=1e-6 * S.n ** .5))
    v = o.x
    Hs = np.array([(nll(v + d)[1] - nll(v - d)[1]) / 2e-4 for d in np.eye(len(v)) * 1e-4])
    C = np.linalg.pinv((Hs + Hs.T) / 2)
    J = np.zeros((len(v), len(v)))                 # back to the units of the data
    J[:k, :k] = np.diag(ys / sz)
    J[k:k + q - 1, k:k + q - 1] = np.diag(1 / sd)
    J[k + q - 1, k:k + q - 1], J[k + q - 1, k + q - 1], J[-1, -1] = -m / sd, 1, 1
    par, V = J @ v, J @ C @ J.T
    r = Res(list(names) + ["Constant"], par[:k], V[:k, :k], np.inf, n=S.n, dropped=[], ll=-o.fun, sigma_u=np.exp(par[-1] / 2))
    r.var = Res(["ln variance: " + a for a in hn] + ["ln variance: Constant"], par[k:k + q], V[k:k + q, k:k + q])
    r.het = r.var.wald(range(q - 1))
    r.ue = y - Z @ par[:k]
    r.r2 = fit_r2(S, y, Z @ par[:k])
    return r
