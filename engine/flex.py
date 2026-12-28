"""Flexible static models: directional asymmetry, coefficients that change over time, indicator saturation,
quantile regression with fixed effects and estimators robust to outliers.

Developed by Dr Merwan Roudane.
"""
import numpy as np
from scipy import stats
from .base import ModelError, syminv, indep
from .lin import Res, Sample, absorb, gsum, gmean, crude, vcov, fedof, ols
from .static import within, fdiff, cre, ggls, pooled, Sub, fit_r2


# ------------------------------------------------------------- asymmetry
def partial(S, x, c=0., conv="shin"):
    """Positive and negative partial sums of the changes of x beyond a dead band c; the period components; the changes."""
    j = S.lagrow()
    o = j >= 0
    d = np.full(S.n, np.nan)
    d[o] = x[o] - x[j[o]]
    p = np.where(o & (d > c), d, 0.)
    m = np.where(o & (d < -c), d, 0.) * (1 if conv == "shin" else -1)
    P, M = np.cumsum(p), np.cumsum(m)
    st = np.r_[0, np.cumsum(S.Ti)[:-1]]
    first = lambda C, a: C - (C[st] - a[st])[S.id]
    return first(P, p), first(M, m), p, m, d


def asym(S, y, A, C, an, cn, model="fe", c=0., conv="shin", vce="cluster", **k):
    """Directional asymmetry with fixed effects (Allison 2019; Thombs, Huang and Fitzgerald 2022; York and Light 2017 in differences)."""
    cols, nm, comp, raw = [], [], [], {}
    for i, v in enumerate(an):
        P, M, p, m, d = partial(S, A[:, i], c, conv)
        cols += [P, M]
        comp += [p, m]
        nm += [v + " increase", v + " decrease"]
        raw[v] = dict(P=P, M=M, d=d)
    X = np.column_stack(cols + [C]) if C.shape[1] else np.column_stack(cols)
    names = nm + list(cn)
    q = len(an)
    for i, v in enumerate(nm):
        if (comp[i] == 0).all():
            raise ModelError(f"There is no {v}. The model cannot separate the two directions.")
    if model in ("fe", "two"):
        r = within(S, y, X, names, vce, "id" if model == "fe" else "two", **k)
    elif model == "cre":
        r = cre(S, y, X, names, vce, **k)
    elif model == "ggls":
        r = ggls(S, y, X, names, "fd")
    else:
        r = fdiff(S, y, X, names, vce, const=model == "fdc", time=model == "fdt", **k)
    sg = -1 if conv == "shin" else 1
    T, R = [], np.zeros((q, len(r.b)))
    for i, v in enumerate(an):
        a, b = r.names.index(nm[2 * i]), r.names.index(nm[2 * i + 1])
        R[i, a], R[i, b] = 1, sg
        d = r.b[a] + sg * r.b[b]
        w = d ** 2 / (R[i] @ np.nan_to_num(r.V) @ R[i])
        T.append((v, r.b[a], r.b[b], d, w, _pf(w, 1, np.min(r.df))))
    V = R @ np.nan_to_num(r.V) @ R.T
    e = R @ np.nan_to_num(r.b)
    W = float(e @ np.linalg.pinv(V) @ e)
    r.sym, r.joint, r.raw = T, (W / q, q, _pf(W, q, np.min(r.df))), raw
    r.symm = within(S, y, np.column_stack([A, C]), list(an) + list(cn), vce, "two" if model == "two" else "id")
    return r


def _pf(W, q, df):
    return float(stats.f.sf(W / q, q, df)) if np.isfinite(df) else float(stats.chi2.sf(W, q))


# ---------------------------------------------- coefficients changing over time
def kernel(u, name="epa"):
    if name == "epa":
        return np.where(np.abs(u) < 1, .75 * (1 - u ** 2), 0)
    if name == "gauss":
        return np.exp(-.5 * u ** 2) / np.sqrt(2 * np.pi)
    return np.where(np.abs(u) < 1, 70 / 81 * (1 - np.abs(u) ** 3) ** 3, 0)


def _tvat(S, y, X, u, h, kern, fe, linear, mask=None, score=False):
    """Local fit at u in [0, 1]. fe removes the unit effects inside the window (local linear dummy variables, Li, Chen and Gao 2011)."""
    s = (S.tt - S.tt.min() + 1) / (S.tt.max() - S.tt.min() + 1)
    w = kernel((s - u) / h, kern)
    if mask is not None:
        w = w * mask
    o = w > 0
    if o.sum() < 5:
        return None
    g = S.id[o]
    w, d = w[o], (s[o] - u) / h
    Z = X[o]
    k = X.shape[1]
    M = np.column_stack([Z] + ([d, Z * d[:, None]] if linear else []) + ([] if fe else [np.ones(o.sum())]))
    if fe:
        sw = np.bincount(g, w, S.N)
        sw = np.where(sw > 0, sw, 1)
        dm = lambda a: a - ((np.bincount(g, w * a, S.N) / sw)[g] if a.ndim == 1 else (np.column_stack([np.bincount(g, w * a[:, j], S.N) for j in range(a.shape[1])]) / sw[:, None])[g])
        Mt, yt = dm(M), dm(y[o])
    else:
        Mt, yt = M, y[o]
    G = (Mt * w[:, None]).T @ Mt
    sd = np.sqrt(np.maximum(np.diag(G), 1e-300))
    if np.linalg.cond(G / np.outer(sd, sd)) > 1e12:
        return None
    A = np.linalg.inv(G)
    b = A @ (Mt * w[:, None]).T @ yt
    if fe:                                         # common trend, with unit effects summing to zero
        r = y[o] - M @ b
        a = np.bincount(g, w * r, S.N) / np.where(np.bincount(g, w, S.N) > 0, np.bincount(g, w, S.N), np.nan)
        f = np.nanmean(a)
    else:
        f = b[-1]
    if not score:
        return b[:k], f
    e = yt - Mt @ b
    q = gsum(Mt * (w * e)[:, None], g, S.N) @ A
    return b[:k], f, q


def timevarying(S, y, X, names, model="fe", h=None, kern="epa", linear=True, grid=None, level=95, reps=0, seed=1, cb=None):
    """y = f(t) + x'b(t) + a_i + e with smooth f and b (Li, Chen and Gao 2011). h is a share of the sample length."""
    fe = model == "fe"
    T = S.tt.max() - S.tt.min() + 1
    if T < 6:
        raise ModelError("Coefficients that change over time need at least six periods.")
    cv = None
    if h is None:                                  # leave-one-unit-out cross-validation, in at most 10 blocks of units
        hs = np.unique(np.round(np.r_[np.linspace(max(3 / T, .1), .6, 9), .8, 1.2], 3))
        f = np.random.default_rng(seed).permutation(np.arange(S.N) % min(10, S.N))[S.id]
        cv = []
        for a, hh in enumerate(hs):
            q = m = 0.
            for b in range(f.max() + 1):
                P = np.full((T, X.shape[1] + 1), np.nan)
                for t in np.unique(S.tt) - S.tt.min():
                    o = _tvat(S, y, X, (t + 1) / T, hh, kern, fe, linear, f != b)
                    if o:
                        P[t] = np.r_[o[0], o[1]]
                v = f == b
                e = y[v] - (X[v] * P[S.tt[v] - S.tt.min(), :-1]).sum(1) - P[S.tt[v] - S.tt.min(), -1]
                g = np.unique(S.id[v], return_inverse=True)[1]
                g2 = np.isfinite(e)
                e = np.where(g2, e, 0)
                if fe:
                    c = np.bincount(g, g2 * 1.)
                    e = np.where(g2, e - (np.bincount(g, e) / np.maximum(c, 1))[g], 0)
                q, m = q + float(e @ e), m + g2.sum()
            cv.append(q / m if m > .98 * S.n else np.inf)
            if cb:
                cb(.7 * (a + 1) / len(hs))
        cv = np.array(cv)
        if not np.isfinite(cv).any():
            raise ModelError("No bandwidth gives a stable local fit. Use fewer regressors.")
        h = float(hs[int(np.argmin(cv))])
        cv = (hs, cv)
    tg = np.unique(S.tt) - S.tt.min() if grid is None else grid
    k = X.shape[1]
    B, F, SE = np.full((len(tg), k), np.nan), np.full(len(tg), np.nan), np.full((len(tg), k), np.nan)
    for i, t in enumerate(tg):
        o = _tvat(S, y, X, (t + 1) / T, h, kern, fe, linear, score=True)
        if o:
            B[i], F[i] = o[0], o[1]
            SE[i] = np.sqrt((o[2][:, :k] ** 2).sum(0) * S.N / (S.N - 1))
        if cb:
            cb(.7 + .3 * (i + 1) / len(tg))
    if np.isnan(B).all():
        raise ModelError("The local regressions are singular at this bandwidth. Choose a larger one.")
    c = within(S, y, X, names, "cluster", "two") if fe else pooled(S, y, X, names)
    # Is the coefficient constant? Interactions with time in a two-way within regression.
    s = (S.tt - S.tt.mean()) / T
    test = []
    for j in range(k):
        Z = np.column_stack([X, X[:, j] * s, X[:, j] * s ** 2])
        try:
            r = within(S, y, Z, list(names) + ["a", "b"], "cluster", "two")
            W = r.wald([k, k + 1])
            test.append((names[j], W[0], W[3]))
        except ModelError:
            test.append((names[j], np.nan, np.nan))
    return dict(t=tg + S.tt.min(), B=B, SE=SE, f=F, h=h, cv=cv, const=c, test=test, names=list(names), z=stats.norm.isf((1 - level / 100) / 2))


# --------------------------------------------------- indicator saturation
GETS = {"fesis": "FESIS: level shifts of single units", "iis": "IIS: outlying observations of single units", "tis": "TIS: trend breaks of single units", "cfesis": "CFESIS: coefficient breaks of single units",
        "jsis": "JSIS: level shifts common to all units", "jiis": "JIIS: outlying periods common to all units", "csis": "CSIS: coefficient breaks common to all units"}


def _candidates(S, X, names, kinds, eff, tlab, ulab, units=None, xsub=None):
    I, lab = [], []
    tm = S.tt - S.tt.min()
    for k in kinds:
        if k in ("jsis", "jiis") and eff in ("two", "time"):
            raise ModelError("Common shifts and common outliers are already absorbed by the period effects. Use unit effects only.")
        if k in ("fesis", "tis") or k == "cfesis":
            for i in range(S.N):
                if units is not None and i not in units:
                    continue
                o = S.id == i
                tt = tm[o]
                for t in tt[2 if k != "fesis" else 1:-1]:
                    a = o & (tm >= t)
                    if k == "fesis":
                        I.append(a * 1.), lab.append((k, i, t, None))
                    elif k == "tis":
                        I.append(a * (tm - t + 1.)), lab.append((k, i, t, None))
                    else:
                        for j in (xsub if xsub is not None else range(X.shape[1])):
                            I.append(a * X[:, j]), lab.append((k, i, t, j))
        elif k == "iis":
            for r in range(S.n):
                if units is None or S.id[r] in units:
                    a = np.zeros(S.n)
                    a[r] = 1
                    I.append(a), lab.append((k, S.id[r], tm[r], None))
        else:
            for t in np.unique(tm)[2 if k == "csis" else 1:-1 if k != "jiis" else None]:
                if k == "jiis":
                    I.append((tm == t) * 1.), lab.append((k, None, t, None))
                elif k == "jsis":
                    I.append((tm >= t) * 1.), lab.append((k, None, t, None))
                else:
                    for j in (xsub if xsub is not None else range(X.shape[1])):
                        I.append((tm >= t) * X[:, j]), lab.append((k, None, t, j))
    return np.column_stack(I) if I else np.empty((S.n, 0)), lab


def _sel(Y, W, k0, cand, crit, lost, own=0):
    """Backward elimination among the columns cand of W; the first k0 columns always stay."""
    act = list(range(k0)) + list(cand)
    act = [act[i] for i in indep(W[:, act], 1e-7)]
    if not all(i in act for i in range(k0)):
        act = list(range(k0)) + [a for a in act if a >= k0]
    n = len(Y)
    while True:
        M = W[:, act]
        A = np.linalg.pinv(M.T @ M, hermitian=True)
        b = A @ (M.T @ Y)
        e = Y - M @ b
        d = n - lost - len(act)
        if d < 2:
            return [], b
        s2 = float(e @ e) / d
        t = np.abs(b) / np.sqrt(np.maximum(np.diag(A) * s2, 1e-300))
        t = np.where(np.diag(A) <= 1e-12, 0, t)
        t[:k0] = np.inf
        i = int(np.argmin(t))
        if t[i] >= crit or len(act) == k0:
            return [a for a in act if a >= k0], b
        act.pop(i)


def _split(Y, W, k, nz, nb, crit, lost, room, n, cb):
    """Selection within blocks of indicators, then over the union of the survivors."""
    keep = set()
    parts = [nz[i::nb] for i in range(nb)] + list(np.array_split(nz, nb))          # interleaved and contiguous blocks
    for a, p in enumerate(parts):
        keep |= set(_sel(Y, W, k, p, crit, lost)[0])
        if cb:
            cb(.8 * (a + 1) / len(parts))
    keep = sorted(keep)
    for _ in range(12):                            # selection over the union, with re-entry of omitted indicators
        while len(keep) > room:
            q = [keep[i::2] for i in range(2)]
            new = sorted(set(sum((_sel(Y, W, k, p, crit, lost)[0] for p in q), [])))
            if len(new) >= len(keep):
                keep = new[:room]
                break
            keep = new
        fin = _sel(Y, W, k, keep, crit, lost)[0]
        act = list(range(k)) + fin
        R = np.linalg.lstsq(W[:, act], np.column_stack([Y, W[:, nz]]), rcond=None)[0]
        E = np.column_stack([Y, W[:, nz]]) - W[:, act] @ R
        e, Z = E[:, 0], E[:, 1:]
        zz = (Z ** 2).sum(0)
        ok = zz > 1e-7 * (W[:, nz] ** 2).sum(0)
        with np.errstate(all="ignore"):
            t = np.where(ok, (Z.T @ e) / np.sqrt(zz * float(e @ e) / (n - lost - len(act) - 1)), 0)
        add = [int(nz[i]) for i in np.argsort(-np.abs(t))[:3] if abs(t[i]) > crit * 1.05]
        nxt = sorted(set(fin) | set(add))
        if not add or nxt == keep:
            break
        keep = nxt
    if cb:
        cb(1.)
    return fin


def gets(S, y, X, names, kinds=("fesis",), effects="two", alpha=.001, tlab=str, ulab=str, units=None, xsub=None, blocks=0, vce="cluster", search="screen", cb=None):
    """Indicator saturation for panels with general-to-specific selection (Pretis and Schwarz 2022)."""
    g = [S.id, S.t] if effects == "two" else [S.id] if effects == "id" else [S.t] if effects == "time" else []
    I, lab = _candidates(S, X, names, kinds, effects, tlab, ulab, units, xsub)
    K = I.shape[1]
    if K == 0:
        raise ModelError("There is no indicator to search over.")
    if K > 6000:
        raise ModelError(f"There are {K:,} candidate indicators. Restrict the units, the regressors or the types to stay below 6,000.")
    M = np.column_stack([y, X, I])
    M = absorb(M, g, 1e-9) if g else M - M.mean(0)
    lost = fedof(g) if g else 1
    Y, W = M[:, 0], M[:, 1:]
    k = X.shape[1]
    nz = np.where((W[:, k:] ** 2).sum(0) > 1e-9 * np.maximum((I ** 2).sum(0), 1e-300))[0] + k
    crit = stats.norm.isf(alpha / 2)
    room = max(int((S.n - lost - k) * .45), 5)
    nb = max(blocks, int(np.ceil(len(nz) / room)), 2)
    if search == "screen":                         # each indicator alone next to the regressors, then joint elimination
        A = W[:, :k]
        q = lambda a: a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
        e, Z = q(Y), q(W[:, nz])
        zz = (Z ** 2).sum(0)
        good = zz > 1e-7 * (W[:, nz] ** 2).sum(0)
        with np.errstate(all="ignore"):
            c = np.where(good, Z.T @ e / zz, 0)
            t = np.where(good, np.abs(c) * np.sqrt(zz) / np.sqrt(np.maximum(e @ e - c ** 2 * zz, 1e-300) / (S.n - lost - k - 1)), 0)
        o = [int(nz[i]) for i in np.argsort(-t) if t[i] > crit][:max(S.n - lost - k - 5, 1)]
        fin = _sel(Y, W, k, sorted(o), crit, lost)[0]
        if cb:
            cb(1.)
    else:
        fin = _split(Y, W, k, nz, nb, crit, lost, room, S.n, cb)
    Kf = [j - k for j in fin]
    txt = {"fesis": "level shift from", "iis": "outlier in", "tis": "trend break from", "cfesis": "coefficient change from", "jsis": "common level shift from", "jiis": "common outlier in", "csis": "common coefficient change from"}
    ln = []
    for j in Kf:
        q, i, t, v = lab[j]
        ln.append((ulab(i) + ": " if i is not None else "") + (names[v] + ", " if v is not None else "") + f"{txt[q]} {tlab(t + S.tt.min())}")
    Z = np.column_stack([X, I[:, Kf]]) if Kf else X
    r = ols(S, y, Z, list(names) + ln, vce, g)
    base = ols(S, y, X, names, vce, g)
    r.found = [lab[j] for j in Kf]
    r.K, r.crit, r.base, r.I, r.kx = K, crit, base, I[:, Kf], k
    r.expected = alpha * K
    r.r2 = fit_r2(S, y, X @ np.nan_to_num(r.b[:k]))
    r.bic = [S.n * np.log(q.rss / S.n) + (len(q.kp) + lost) * np.log(S.n) for q in (base, r)]
    r.ue = y - X @ np.nan_to_num(r.b[:k])
    b = np.nan_to_num(r.b)
    f = y - Z @ b
    r.fit = y - r.e
    r.counter = r.fit - (I[:, Kf] @ b[k:] if Kf else 0)
    return r


# ------------------------------------------------------- quantile regression
def sparsity(u, q):
    """Derivative of the quantile function at q, Hall-Sheather bandwidth."""
    n = len(u)
    x = stats.norm.ppf(q)
    h = n ** (-1 / 3) * stats.norm.ppf(.975) ** (2 / 3) * (1.5 * stats.norm.pdf(x) ** 2 / (2 * x * x + 1)) ** (1 / 3)
    h = min(h, .98 * q, .98 * (1 - q))
    a, b = np.quantile(u, [q - h, q + h], method="inverted_cdf")
    return max(float(b - a) / (2 * h), 1e-12)


def mmqr(S, y, X, names, taus, vce="cluster", effects="id"):
    """Quantiles via moments with fixed effects in location and scale (Machado and Santos Silva 2019)."""
    g = [S.id] + ([S.t] if effects == "two" else [])
    Z = absorb(X, g)
    kp = indep(Z)
    if len(kp) < X.shape[1]:
        raise ModelError("A regressor does not vary once the effects are removed.")
    A = syminv(Z.T @ Z)
    b = A @ Z.T @ absorb(y, g)
    R = absorb(y - X @ b, g)
    aR = np.abs(R)
    c = A @ Z.T @ absorb(aR, g)
    e = absorb(aR - X @ c, g)
    s = aR - e                                     # fitted scale
    neg = float((s <= 0).mean())
    s = np.where(s <= 0, np.nan, s)
    U = R / s
    ok = np.isfinite(U)
    n = S.n
    out = []
    ab = np.nan_to_num(np.abs(aR - e))
    lvl = gmean(aR - X @ c, S.id) + X.mean(0) @ c          # scale at the mean of the regressors
    Px, P1 = (Z * (ab ** 2)[:, None]).T @ Z, Z.T @ ab ** 2

    def iid(k, W):                                 # standardized errors independent of the regressors
        u, v = np.nan_to_num(U), np.nan_to_num(V2 / s)
        m = lambda a, b: float((a * b).mean())
        B, g = A, c / lvl.sum()
        V = B @ (Px * (m(u, u) + 2 * k * m(u, v) + k * k * m(v, v))) @ B
        x = np.outer(B @ P1, g) * (m(u, W) + k * m(v, W))
        return V + x + x.T + np.outer(g, g) * float(W @ W) * float((lvl ** 2).mean())
    P = float((R >= 0).mean())
    V2 = 2 * R * ((R >= 0) - P) - np.nan_to_num(s)
    for q in taus:
        k = float(np.quantile(U[ok], q, method="inverted_cdf"))
        W = (q - (U <= k)) * sparsity(U[ok], q) - U - k * V2 / s
        W = np.where(ok, W, 0)
        I = (Z * (R + k * V2)[:, None]) @ A + np.outer(W / n, c)       # influence of each observation
        if vce == "cluster":
            V = crude(I, S.id) * S.N / (S.N - 1)
        else:
            V = iid(k, W)
        out.append(Res(names, b + k * c, V, np.inf, q=k, tau=q))
    L, D = (Z * R[:, None]) @ A, (Z * V2[:, None]) @ A
    cv = lambda I: crude(I, S.id) * S.N / (S.N - 1) if vce == "cluster" else I.T @ I * n / (n - S.N - X.shape[1])
    return dict(taus=np.asarray(taus), fits=out, loc=Res(names, b, cv(L)), scale=Res(names, c, cv(D)), neg=neg)


def quantfe(S, y, X, names, taus, how="canay", reps=100, seed=1, cb=None):
    """Canay (2011) two-step estimator, or quantile regression with unit dummies and its split-panel jackknife. Standard errors: bootstrap of whole units."""
    from .qreg import rq
    k = X.shape[1]
    if how != "canay" and S.N > 150:
        raise ModelError("Quantile regression with unit dummies is limited to 150 units here. Use the two-step or the quantiles-via-moments estimator.")
    cen = np.median(X, 0)
    sc = np.where(X.std(0) > 0, X.std(0), 1)

    def one(id_, y, X):
        g = np.unique(id_, return_inverse=True)[1]
        if how == "canay":
            M = absorb(np.column_stack([y, X]), [g])
            b = np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)[0]
            a = gmean(y - X @ b, g)
            Z = np.column_stack([np.ones(len(y)), (X - cen) / sc])
            yy = y - a + (y - X @ b).mean()
            return np.array([rq(Z, yy, q)[1:k + 1] / sc for q in taus])
        def dum(m):
            h = np.unique(g[m], return_inverse=True)[1]
            Z = np.column_stack([(X[m] - cen) / sc, np.eye(h.max() + 1)[h]])
            return np.array([rq(Z, y[m], q)[:k] / sc for q in taus])
        full = dum(np.ones(len(y), bool))
        if how == "dummy":
            return full
        T = np.bincount(g)
        pos = np.arange(len(g)) - np.r_[0, np.cumsum(T)[:-1]][g]
        h = (T // 2)[g]
        return 2 * full - (dum(pos < h) + dum(pos >= h)) / 2
    B = one(S.id, y, X)
    r = np.random.default_rng(seed)
    rows = np.split(np.arange(S.n), np.cumsum(S.Ti)[:-1])
    bs = []
    for a in range(reps):
        d = r.integers(0, S.N, S.N)
        ix = np.concatenate([rows[i] for i in d])
        gi = np.repeat(np.arange(S.N), S.Ti[d])
        try:
            bs.append(one(gi, y[ix], X[ix]))
        except (np.linalg.LinAlgError, ModelError, ValueError):
            pass
        if cb:
            cb((a + 1) / reps)
    bs = np.array(bs)
    fits = [Res(names, B[i], np.atleast_2d(np.cov(bs[:, i].T)), np.inf, tau=q) for i, q in enumerate(taus)]
    m = len(taus)
    eq = []
    for j in range(k):                             # equality of the coefficient over the quantiles
        if m < 2:
            break
        D = np.eye(m)[1:] - np.eye(m)[:1]
        d, V = D @ B[:, j], D @ np.atleast_2d(np.cov(bs[:, :, j].T)) @ D.T
        W = float(d @ np.linalg.pinv(V) @ d)
        eq.append((names[j], W, m - 1, float(stats.chi2.sf(W, m - 1))))
    return dict(taus=np.asarray(taus), fits=fits, eq=eq)


# ---------------------------------------------------------- robust regression
def _psi(u, c, kind):
    a = np.abs(u)
    return np.where(a <= c, 1., c / np.maximum(a, 1e-300)) if kind == "huber" else np.where(a < c, (1 - (u / c) ** 2) ** 2, 0.)


def _rho(u, c):
    return np.where(np.abs(u) < c, 1 - (1 - (u / c) ** 2) ** 3, 1.)


HUB = {80: .5294, 85: .7317, 90: .9818, 95: 1.345}
BIS = {80: 3.1369, 85: 3.4437, 90: 3.8827, 95: 4.6851}


def robust(S, y, X, names, trans="median", est="mm", eff=95, starts=200, seed=1):
    """M, S and MM estimation after the unit effects are removed by unit medians, first differences or all pairwise differences (Bramati and Croux 2007; Aquaro and Cizek 2013)."""
    if trans == "median":
        md = lambda a: np.array([np.median(a[S.id == i], 0) for i in range(S.N)])[S.id]
        Y, Z, g = y - md(y), X - md(X), S.id
    elif trans == "fd":
        j = S.lagrow()
        o = j >= 0
        Y, Z, g = (y - y[j])[o], (X - X[j])[o], S.id[o]
    elif trans == "pair":
        if (S.Ti * (S.Ti - 1) // 2).sum() > 400000:
            raise ModelError("There are more than 400,000 pairwise differences. Use unit medians or first differences.")
        st = np.r_[0, np.cumsum(S.Ti)]
        P = [np.array(np.triu_indices(m, 1)) + s for m, s in zip(S.Ti, st)]
        a, b = np.concatenate(P, 1)
        Y, Z, g = y[b] - y[a], X[b] - X[a], S.id[a]
        pw = S.Ti.mean() / S.Ti[g]                 # every unit counts by its periods, not by its pairs
    else:
        Y, Z, g = y, np.column_stack([X, np.ones(S.n)]), S.id
        names = list(names) + ["Constant"]
    n, k = Z.shape
    if len(indep(Z)) < k:
        raise ModelError("A regressor does not vary once the effects are removed.")
    pw = pw / pw.mean() if trans == "pair" else np.ones(n)
    wls = lambda w: np.linalg.lstsq(Z * np.sqrt(w * pw)[:, None], Y * np.sqrt(w * pw), rcond=None)[0]
    mad = lambda e: max(float(np.median(np.abs(e)) if trans in ("fd", "pair") else np.median(np.abs(e - np.median(e)))) / .6744898, 1e-12)
    c0, b0 = 1.547645, .5

    def mscale(e, s):
        for _ in range(60):
            o, s = s, s * np.sqrt((pw * _rho(e / s, c0)).mean() / b0)
            if abs(s / o - 1) < 1e-9:
                break
        return s
    if est == "m":
        b = np.linalg.lstsq(Z, Y, rcond=None)[0]
        for _ in range(60):                        # least absolute deviations as the start
            e = np.abs(Y - Z @ b)
            nb = wls(1 / np.maximum(e, 1e-6 * e.mean()))
            if np.abs(nb - b).max() < 1e-8 * (1 + np.abs(b).max()):
                break
            b = nb
        s = mad(Y - Z @ b)
        kind, c = "huber", HUB[eff]
    else:                                          # fast S-estimator
        r = np.random.default_rng(seed)
        cand = []
        for _ in range(starts):
            ix = r.choice(n, k + (k == 1), replace=False)
            try:
                b = np.linalg.lstsq(Z[ix], Y[ix], rcond=None)[0]
            except np.linalg.LinAlgError:
                continue
            for _ in range(2):
                e = Y - Z @ b
                s = max(np.median(np.abs(e)) / .6745, 1e-12)
                b = wls(_psi(e / s, c0, "bis") + 1e-12)
            cand.append((mscale(Y - Z @ b, max(np.median(np.abs(Y - Z @ b)) / .6745, 1e-12)), b))
        cand.sort(key=lambda v: v[0])
        best = None
        for s, b in cand[:5]:
            for _ in range(300):
                e = Y - Z @ b
                s = mscale(e, s)
                nb = wls(_psi(e / s, c0, "bis"))
                done = np.abs(nb - b).max() < 1e-10 * (1 + np.abs(b).max())
                b = nb
                if done:
                    break
            if best is None or s < best[0]:
                best = (s, b)
        s, b = best
        kind, c = "bis", c0 if est == "s" else BIS[eff]
    if est != "s":
        for _ in range(500):
            e = Y - Z @ b
            nb = wls(_psi(e / s, c, kind))
            done = np.abs(nb - b).max() < 1e-10 * (1 + np.abs(b).max())
            b = nb
            if done:
                break
    e = Y - Z @ b
    u = e / s
    w = _psi(u, c, kind)
    dp = (np.abs(u) <= c) * 1. if kind == "huber" else np.where(np.abs(u) < c, (1 - (u / c) ** 2) * (1 - 5 * (u / c) ** 2), 0)
    A = np.linalg.pinv((Z * (dp * pw)[:, None]).T @ Z)
    V = A @ crude(Z * (w * e * pw)[:, None], g) @ A.T * S.N / (S.N - 1)
    r = Res(names, b, V, np.inf, n=n, dropped=[])
    r.sig, r.w, r.u, r.wi = s, w, u, gmean(w, g, False)
    r.rows = trans in ("median", "none")
    xb = X @ b[:X.shape[1]]
    r.ue, r.r2 = y - xb, fit_r2(S, y, xb)
    return r
