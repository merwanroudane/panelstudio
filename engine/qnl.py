"""Breaks, kinks and thresholds, latent groups, and quantile-on-quantile surfaces in panel quantile regression.

Developed by Dr Merwan Roudane. Formulas follow the papers named in each function.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.optimize import minimize
from . import feqr as fq
from .base import CHI2, NORM, ModelError, syminv
from .feqr import _fe, const, dband, kernel, need
from .ipm import plain, rho, solve
from .lin import absorb, gmean, gsum

EFF = {"dummies": "Unit effects at every quantile", "canay": "Canay two-step", "none": "No effects"}


def base(S, y, X, eff):
    """Outcome after the choice of the effects."""
    if eff == "canay":
        M = absorb(np.column_stack([y, X]), [S.id])
        b = np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)[0]
        u = y - X @ b
        return y - gmean(u, S.id) + u.mean()
    return y


def qfit(S, y, X, tau, eff):
    """(residuals, slopes, unit effects) of one regression; without unit dummies the last slope is the constant."""
    if eff == "dummies":
        a, b, _, _ = _fe(S, y, X, tau)
        return y - a[S.id] - X @ b, b, a
    Z = const(X)
    b = plain(y, Z, tau)
    return y - Z @ b, b, None


def center(S, X, f, eff):
    """Regressors after a density weighted projection on the unit effects (or a constant next to them)."""
    if eff != "dummies":
        return X
    s = np.maximum(np.bincount(S.id, f, S.N), 1e-12)
    return X - (gsum(X * f[:, None], S.id, S.N) / s[:, None])[S.id]


# ------------------------------------------------------------- score processes
def scoretest(S, y, X, taus, cols, eff="dummies", reps=499, seed=1, mult="unit"):
    """Sup of the projected subgradient process under a linear model. cols(j) -> regressors that are added at grid point j (n x q); cols.n: number of points.
    Multiplier bootstrap with one draw for every unit (or every row), shared over quantiles and points (Wan, Zhong, Zhang and Zou 2023; Zhang, Wang and Zhu 2014; Qu 2008)."""
    r = np.random.default_rng(seed)
    n = S.n
    y = base(S, y, X, eff)
    W = X if eff == "dummies" else const(X)
    G = S.N if mult == "unit" else n
    w = r.normal(size=(reps, G)) if mult == "unit" else r.choice([-1., 1.], size=(reps, G))
    g = S.id if mult == "unit" else np.arange(n)
    st, bs = np.empty((len(taus), cols.n)), np.empty((reps, len(taus), cols.n))
    for a, q in enumerate(taus):
        e, _, _ = qfit(S, y, X, q, eff)
        h = dband(e, q)
        f = kernel(e / h) / h
        Wc = center(S, W, f, eff)
        Di = syminv((Wc * f[:, None]).T @ Wc)
        psi = q - (e < -1e-9 * e.std())
        for j in range(cols.n):
            C = cols(j)
            Cc = center(S, C, f, eff)
            P = Cc - Wc @ (Di @ (Wc * f[:, None]).T @ Cc)
            I = P * psi[:, None]
            u = gsum(I, g, G) if mult == "unit" else I
            s = np.sqrt(np.maximum((P ** 2).mean(0) * q * (1 - q), 1e-300))      # studentised, so that points and columns are comparable
            st[a, j] = np.sqrt(((I.sum(0) / np.sqrt(n) / s) ** 2).sum())
            bs[:, a, j] = np.sqrt((((w @ (u - (u.mean(0) if mult == "unit" else 0))) / np.sqrt(n) / s) ** 2).sum(1))
    sup, B = st.max(1), bs.max(2)
    p = (1 + (B >= sup).sum(0)) / (reps + 1)
    A = B.max(1)
    return dict(stat=sup, p=p, cv=np.quantile(B, [.9, .95, .99], axis=0).T, path=st, joint=(float(sup.max()), float((1 + (A >= sup.max()).sum()) / (reps + 1))), arg=st.argmax(1), pcv=np.quantile(bs, .95, axis=0))


class Cols:
    def __init__(self, f, grid):
        self.f, self.grid, self.n = f, grid, len(grid)

    def __call__(self, j):
        c = self.f(self.grid[j])
        return c[:, None] if c.ndim == 1 else c


def kinkcols(q, grid):
    return Cols(lambda c: np.maximum(q - c, 0), grid)


def jumpcols(q, X, grid):
    return Cols(lambda c: X * (q <= c)[:, None], grid)


def breakcols(S, X, dates):
    return Cols(lambda c: X * (S.t < c)[:, None], dates)


def tgrid(q, trim=.1, m=60):
    return np.unique(np.quantile(q, np.linspace(trim, 1 - trim, m)))


# ------------------------------------------------------------------- multi kink
def _K(q, t):
    return np.maximum(q[:, None] - np.atleast_1d(t), 0)


def _reg(S, y, q, Z, t, tau, eff):
    X = np.column_stack([q, _K(q, t)] + ([Z] if Z.shape[1] else [])) if len(np.atleast_1d(t)) else np.column_stack([q, Z])
    e, b, a = qfit(S, y, X, tau, eff)
    return rho(e, tau).sum(), e, b, a, X


def _search(S, y, q, Z, K, tau, eff, trim, m):
    G = tgrid(q, trim, m)
    t = []
    f = lambda v: _reg(S, y, q, Z, np.sort(v), tau, eff)[0]
    gap = (q.max() - q.min()) / 30
    for _ in range(K):
        c = [g for g in G if all(abs(g - s) > gap for s in t)]
        if not c:
            break
        t = sorted(t + [min(c, key=lambda g: f(np.r_[t, g]))])
        if len(t) > 1:
            for i in range(len(t)):
                o = [s for j, s in enumerate(t) if j != i]
                c = [g for g in G if all(abs(g - s) > gap for s in o)]
                t = sorted(o + [min(c, key=lambda g: f(np.r_[o, g]))])
    if t:
        t = np.array(t)
        d = .02 * (q.max() - q.min())
        g = lambda v: np.inf if len(v) > 1 and np.diff(np.sort(v)).min() < gap else f(v)      # two kinks at one place are no kinks
        r = minimize(g, t, method="Nelder-Mead", options=dict(initial_simplex=np.vstack([t, t + d * np.eye(len(t))]), xatol=1e-5 * d, fatol=1e-9, maxiter=120 * len(t)))
        if r.fun < f(t) and r.x.min() > q.min() and r.x.max() < q.max():
            t = np.sort(r.x)
    return np.array(t, float)


def kink(S, y, q, Z, qn, zn, taus, K=None, kmax=3, eff="dummies", trim=.1, m=40, vce="cluster", reps=0, seed=1, cb=None):
    """Multi-kink panel quantile regression (Zhong, Wan and Zhang 2022; Wan, Zhong, Zhang and Zou 2023; xtptqr): Q = a_i + b0 q + sum b_k (q - t_k)+ + z g.
    K None: number of kinks by the Schwarz criterion. reps: bootstrap of units for the kink intervals."""
    need(S, np.column_stack([q, Z]))
    X0 = np.column_stack([q, Z])
    y0 = base(S, y, X0, eff)
    ru = np.split(np.arange(S.n), np.cumsum(S.Ti)[:-1])

    def one(tau):
        r = np.random.default_rng(seed)
        ic = {}
        ts = {}
        for k in (range(kmax + 1) if K is None else [K]):
            ts[k] = _search(S, y0, q, Z, k, tau, eff, trim, m)
            L = _reg(S, y0, q, Z, ts[k], tau, eff)[0]
            ic[k] = np.log(L / S.n) + (2 + Z.shape[1] + 2 * len(ts[k])) * np.log(S.n) / (2 * S.n)
        k = min(ic, key=ic.get)
        t = ts[k]
        k = len(t)
        L, e, b, a, X = _reg(S, y0, q, Z, t, tau, eff)
        G = np.column_stack([X] + ([] if eff == "dummies" else [np.ones(S.n)]) + ([-b[1:1 + k] * (q[:, None] > t)] if k else []))
        V, _, _ = fq.sandwich(S, G, e[None], [tau], vce, eff == "dummies")
        nb = len(b)
        sl = np.array([np.r_[1., np.ones(j), np.zeros(k - j)] for j in range(k + 1)])
        R = np.zeros((k + 1, len(V)))
        R[:, :k + 1] = sl
        d = dict(tau=tau, t=t, b=b, a=a, e=e, V=V, ic=ic, loss=L, names=[qn] + [f"({qn} - kink {j + 1})+" for j in range(k)] + list(zn) + ([] if eff == "dummies" else ["Constant"]),
                 set=np.sqrt(np.diag(V))[nb:], slope=sl @ b[:k + 1], slse=np.sqrt(np.maximum(np.diag(R @ V @ R.T), 0)), q=q)
        L0 = _reg(S, y0, q, Z, [], tau, eff)[0]
        d["R1"] = 1 - L / L0
        if reps and k:
            T = []
            for i in range(reps):
                z = [ru[j] for j in r.integers(0, S.N, S.N)]
                ix = np.concatenate(z)
                s = fq.Draw(np.repeat(np.arange(S.N), [len(u) for u in z]), S.t[ix])
                try:
                    yb = base(s, y[ix], X0[ix], eff)
                    f = lambda v: _reg(s, yb, q[ix], Z[ix], np.sort(v), tau, eff)[0]
                    w = .06 * (q.max() - q.min())
                    c = np.vstack([t + np.r_[np.zeros(j), w, np.zeros(k - j - 1)] for j in range(k)] + [t])
                    o = min((minimize(f, t + u, method="Nelder-Mead", options=dict(initial_simplex=c + u, maxiter=60 * k, xatol=1e-4 * w)) for u in (-w / 2, w / 2)), key=lambda v: v.fun)
                    T.append(np.sort(o.x))
                except (ModelError, np.linalg.LinAlgError, ValueError):
                    pass
            d["boot"] = np.array(T)
        prof = np.linspace(np.quantile(q, trim), np.quantile(q, 1 - trim), 50)
        d["prof"] = (prof, np.array([_reg(S, y0, q, Z, [g], tau, eff)[0] for g in prof]))
        return d
    out = []
    with ThreadPoolExecutor(4) as ex:
        for d in ex.map(one, taus):
            out.append(d)
            if cb:
                cb(len(out) / len(taus))
    return out


def commonkink(S, y, q, Z, taus, eff="dummies", trim=.1, m=40, reps=99, seed=1, cb=None):
    """Is the kink at the same place at all quantiles? Likelihood ratio of Zhang, Xie and Xiao (2025) with exponential weights for the units."""
    X0 = np.column_stack([q, Z])
    y = base(S, y, X0, eff)
    G = tgrid(q, trim, m)

    def M(w):
        o, E = np.empty((len(taus), len(G))), {}
        for j, g in enumerate(G):
            X = np.column_stack([q, _K(q, g), Z])
            for i, t in enumerate(taus):
                if eff == "dummies":
                    a, b, _, _ = _fe(S, y, X, t, w)
                    e = y - a[S.id] - X @ b
                else:
                    W = const(X)
                    e = y - W @ plain(y * w, W * w[:, None], t)
                E[i, j] = e
                o[i, j] = (w * e * (t - (e < 0))).sum()
        return o, E
    A, E = M(np.ones(S.n))
    lr = lambda A: A.sum(0).min() - A.min(1).sum()
    jg, ji = int(A.sum(0).argmin()), A.argmin(1)
    LR, r, D = lr(A), np.random.default_rng(seed), []

    def draw(w):
        f = lambda e, t: (w * e * (t - (e < 0))).sum()
        c = sum(f(E[i, jg], t) - f(E[i, ji[i]], t) for i, t in enumerate(taus))      # centring at the estimates of the sample
        return lr(M(w)[0]) - c
    with ThreadPoolExecutor(4) as ex:                                      # the solver runs outside the interpreter lock
        for b, v in enumerate(ex.map(draw, [r.exponential(size=S.N)[S.id] for _ in range(reps)])):
            D.append(v)
            if cb:
                cb((b + 1) / reps)
    D = np.array(D)
    return dict(stat=float(LR), p=float((1 + (D >= LR).sum()) / (reps + 1)), kink=float(G[jg]), each=G[ji], draws=D, grid=G, loss=A)


# ------------------------------------------------------------------- thresholds
def jump(S, y, q, X, Z, xn, zn, qn, taus, eff="dummies", trim=.1, m=60, vce="cluster", level=95, cb=None):
    """Two-regime panel quantile regression: the slopes of X change when q crosses a threshold found by least check loss (Galvao, Kato, Montes-Rojas and Olmo 2014; Hansen 1999)."""
    X0 = np.column_stack([X, Z])
    y0 = base(S, y, X0, eff)
    G = tgrid(q, trim, m)
    out = []
    for i, t in enumerate(taus):
        f = np.array([rho(qfit(S, y0, np.column_stack([X * (q <= g)[:, None], X * (q > g)[:, None], Z]), t, eff)[0], t).sum() for g in G])
        g = G[f.argmin()]
        W = np.column_stack([X * (q <= g)[:, None], X * (q > g)[:, None], Z])
        e, b, a = qfit(S, y0, W, t, eff)
        V = fq.sandwich(S, W if eff == "dummies" else const(W), e[None], [t], vce, eff == "dummies")[0]
        h = dband(e, t)
        s = max((kernel(e / h) / h).mean(), 1e-12)
        LR = 2 * s * (f - f.min()) / (t * (1 - t))                        # scaled ratio; interval of Hansen (2000) for the threshold
        c = -2 * np.log(1 - np.sqrt(level / 100))
        k = X.shape[1]
        d = b[:k] - b[k:2 * k]
        Vd = V[:k, :k] + V[k:2 * k, k:2 * k] - V[:k, k:2 * k] - V[k:2 * k, :k]
        w = float(d @ syminv(Vd) @ d)
        e0, _, _ = qfit(S, y0, X0, t, eff)
        out.append(dict(tau=t, g=float(g), b=b, V=V, e=e, prof=(G, LR), ci=(float(G[LR <= c].min()), float(G[LR <= c].max())), cv=c, wald=(w, k, float(CHI2.sf(w, k))), share=float((q <= g).mean()),
                        names=[f"{n}, {qn} ≤ γ" for n in xn] + [f"{n}, {qn} > γ" for n in xn] + list(zn) + ([] if eff == "dummies" else ["Constant"]), R1=1 - f.min() / rho(e0, t).sum()))
        if cb:
            cb((i + 1) / len(taus))
    return out


# ---------------------------------------------------------------- latent groups
def groups(S, y, X, names, tau, G=2, starts=10, seed=1, it=60, cb=None):
    """Latent groups of units with their own slopes at a quantile, unit effects removed first by unit regressions (K-means quantile regression of Zhang, Wang and Zhu 2019)."""
    r = np.random.default_rng(seed)
    ru = np.split(np.arange(S.n), np.cumsum(S.Ti)[:-1])
    k = X.shape[1]
    U = np.array([plain(y[u], const(X[u]), tau) if len(u) > k + 2 else np.full(k + 1, np.nan) for u in ru])

    def loss(b):
        a = y - X @ b
        o = np.array([np.quantile(a[u], tau, method="inverted_cdf") for u in ru])
        return np.bincount(S.id, (lambda e: e * (tau - (e < 0)))(a - o[S.id]), S.N)
    best = None
    ok = np.flatnonzero(np.isfinite(U).all(1))
    for s in range(starts):
        B = U[r.choice(ok, G, replace=False), :k]
        g = None
        for _ in range(it):
            L = np.array([loss(b) for b in B])
            n = L.argmin(0)
            for j in range(G):
                if (n == j).sum() < 2:
                    n[np.argsort(-L.min(0))[:2]] = j
            if g is not None and (n == g).all():
                break
            g = n
            for j in range(G):
                m = g[S.id] == j
                try:
                    B[j] = _fe(fq.Draw(S.id[m], S.t[m]), y[m], X[m], tau)[1]
                except (np.linalg.LinAlgError, ValueError):
                    pass
        v = np.array([loss(b) for b in B])[g, np.arange(S.N)].sum()
        if best is None or v < best[0]:
            best = (v, g.copy(), B.copy())
        if cb:
            cb((s + 1) / starts)
    v, g, B = best
    o = np.argsort(B[:, 0])
    g = np.argsort(o)[g]
    B = B[o]
    F = []
    for j in range(G):
        m = g[S.id] == j
        s = fq.Draw(S.id[m], S.t[m])
        F.append(fq.dummies(s, y[m], X[m], names, [tau], "cluster" if s.N > 2 else "robust"))
    return dict(loss=v, g=g, F=F, G=G, ic=np.log(v / S.n) + G * k * np.log(S.n) / S.n * np.log(np.log(S.n)) * 2)


# ---------------------------------------------------------- breaks by shrinkage
def shrink(S, y, X, names, taus, lams=None, kappa=1., rc=.5, vce="cluster", cb=None):
    """Unknown number of breaks in the slopes at each quantile by the adaptive fused lasso (Zhang, Zhu, Feng and He 2022; xtquantilebreak), solved as one linear programme;
    the slopes and standard errors come from the regimes after the selection."""
    if not S.balanced:
        raise ModelError("The search for breaks needs a balanced panel without missing values.")
    N, T, n, k = S.N, S.T, S.n, X.shape[1]
    if N < k + 3:
        raise ModelError("There are too few units for the number of regressors.")
    if k * T > 400:
        raise ModelError("Regressors times periods is above 400. Use fewer regressors or fewer periods.")
    sx, sy = np.maximum(absorb(X, [S.id]).std(0), 1e-12), y.std()
    Xs, ys = X / sx, y / sy
    Z = np.hstack([Xs * (S.t >= s)[:, None] for s in range(T)])                 # columns of theta_s
    ps = min(N, T)
    out = []
    for iq, q in enumerate(taus):
        def fit(l, w):
            P = np.zeros((k * (T - 1), k * T))
            P[:, k:] = np.diag(np.repeat(2 * l * w, k))
            z = np.vstack([Z, P])
            g = np.r_[S.id, np.zeros(len(P), int)]
            return solve(np.r_[ys, np.zeros(len(P))], z, g, N, np.r_[np.full(n, q), np.full(len(P), .5)], ga=np.r_[np.ones(n), np.full(len(P), 1e-9)])[1].reshape(T, k)
        t0 = fit(.02 * np.sqrt(N), np.ones(T - 1))
        nr = np.sqrt((t0[1:] ** 2).sum(1))
        w = 1 / np.maximum(nr, 1e-3) ** kappa
        w = w / np.median(w)
        L = np.exp(np.linspace(np.log(.05), np.log(20), 16)) * np.sqrt(N) if lams is None else np.asarray(lams, float)
        best, tab = None, []
        pen = rc * np.log(ps) / ps
        seen = {}
        for j, l in enumerate(L):
            th = fit(l, w)
            br = tuple(int(s) + 1 for s in np.flatnonzero(np.abs(th[1:]).max(1) > 1e-2 * max(np.abs(np.cumsum(th, 0)).max(), 1e-12)))
            if br not in seen and len(br) < T / 2:
                e = _reg_regimes(S, ys, Xs, br, q)[0]
                seen[br] = np.log(rho(e, q).mean()) + pen * (len(br) + 1)
            tab.append([l, len(br), seen.get(br, np.inf)])
            if cb:
                cb((iq + (j + 1) / len(L)) / len(taus))
        seen.setdefault((), np.log(rho(_reg_regimes(S, ys, Xs, (), q)[0], q).mean()) + pen)
        br = min(seen, key=seen.get)
        # a break that is removed without a higher criterion is dropped
        go = True
        while go and br:
            c = [tuple(b for b in br if b != d) for d in br]
            v = [np.log(rho(_reg_regimes(S, ys, Xs, a, q)[0], q).mean()) + pen * (len(a) + 1) for a in c]
            go = min(v) < seen[br]
            if go:
                b0 = c[int(np.argmin(v))]
                seen[b0] = min(v)
                br = b0
        e, W, _ = _reg_regimes(S, y, X, br, q)
        reg = [(a, b) for a, b in zip((0,) + br, br + (T,))]
        nm = [f"{x}, regime {j + 1}" for j in range(len(reg)) for x in names]
        F = fq.dummies(S, y, W, nm, [q], vce)
        eq = [F.wald([F.pick(0, j * k + a) - F.pick(0, (j + 1) * k + a) for a in range(k)]) for j in range(len(reg) - 1)]
        out.append(dict(tau=q, breaks=br, regimes=reg, F=F, tab=np.array(tab), path=np.cumsum(t0, 0) / sx * sy, b=F.b.reshape(len(reg), k), se=F.se.reshape(len(reg), k), eq=eq, ic=seen))
    return out


def _reg_regimes(S, y, X, br, q):
    c = np.r_[0, br, S.T]
    W = np.hstack([X * ((S.t >= a) & (S.t < b))[:, None] for a, b in zip(c[:-1], c[1:])])
    a, b, _, _ = _fe(S, y, W, q)
    return y - a[S.id] - W @ b, W, b


# --------------------------------------------------------------- quantile on quantile
def ranks(S, x, how="pooled"):
    """Empirical distribution of x with a strict inequality, over the sample or inside each unit."""
    if how == "pooled":
        return np.searchsorted(np.sort(x), x, "left") / len(x)
    o = np.empty(len(x))
    for u in np.split(np.arange(S.n), np.cumsum(S.Ti)[:-1]):
        o[u] = np.searchsorted(np.sort(x[u]), x[u], "left") / len(u)
    return o


def qqr(S, y, x, Z, taus, thetas, h=.05, eff="canay", per=False, xref="pooled", ker="gauss", vce="cluster", cb=None):
    """Panel quantile-on-quantile regression (Sim and Zhou 2015; xtqqr): local linear quantile regression of y on x around the theta quantile of x, with weights on the ranks of x."""
    W0 = np.column_stack([x, Z])
    if eff == "canay":
        g = [S.id] + ([S.t] if per else [])
        M = absorb(np.column_stack([y, W0]), g)
        u = y - W0 @ np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)[0]
        y = y - (u - absorb(u, g) - u.mean())
    F = ranks(S, x, xref)
    B, E, C, R = (np.full((len(taus), len(thetas)), np.nan) for _ in range(4))
    for j, th in enumerate(thetas):
        c = np.quantile(x, th) if xref == "pooled" else np.array([np.quantile(v, th) for v in np.split(x, np.cumsum(S.Ti)[:-1])])[S.id]
        w = kernel((F - th) / h, ker)
        k = w > 1e-8 * w.max()
        w = w[k] / w[k].mean()
        s = fq.Draw(S.id[k], S.t[k])
        D = np.column_stack([(x - c)[k], Z[k]])
        if len(w) < D.shape[1] + 8 or D[:, 0].std() < 1e-12:
            continue
        for i, q in enumerate(taus):
            try:
                if eff == "dummies":
                    a, b, _, _ = _fe(s, y[k], D, q, w)
                    e = y[k] - a[s.id] - D @ b
                    f0 = kernel(e / dband(e, q)) / dband(e, q)
                    X = center(s, D, f0 * w, "dummies")
                    b = np.r_[np.nan, b]
                    off = 1
                else:
                    X = np.column_stack([np.ones(k.sum()), D])
                    b = plain(y[k] * w, X * w[:, None], q)
                    e = y[k] - X @ b
                    off = 0
                hb = dband(e, q)
                f = kernel(e / hb, "unif") / hb * w
                A = np.linalg.pinv((X * f[:, None]).T @ X)
                I = X * (w * (q - (e < 0)))[:, None] @ A
                V = fq.meat(I, I, s.id, s.t, vce)
                B[i, j], E[i, j], C[i, j] = b[1], np.sqrt(V[1 - off, 1 - off]), b[0]
                R[i, j] = 1 - (w * e * (q - (e < 0))).sum() / (lambda v: (w * v * (q - (v < 0))).sum())(y[k] - _wq(y[k], w, q))
            except (np.linalg.LinAlgError, ValueError):
                pass
        if cb:
            cb((j + 1) / len(thetas))
    Fq = fq.pooled(S, y, W0, ["x"] + [str(i) for i in range(Z.shape[1])], taus, "cluster") if eff != "dummies" else fq.dummies(S, y, W0, ["x"] + [str(i) for i in range(Z.shape[1])], taus)
    return dict(b=B, se=E, c=C, r2=R, qr=Fq.b[:, 0], qrse=Fq.se[:, 0], taus=np.asarray(taus), thetas=np.asarray(thetas), avg=np.nanmean(B, 1))


def _wq(y, w, q):
    o = np.argsort(y)
    c = np.cumsum(w[o]) / w.sum()
    return y[o][min(np.searchsorted(c, q), len(y) - 1)]


def qqgroups(S, y, x, Z, taus, G=4, eff="dummies", xref="pooled", vce="cluster", zn=()):
    """Quantile groups of the regressor as dummies in a panel quantile regression, first group as reference."""
    F = ranks(S, x, xref)
    g = np.minimum((F * G).astype(int), G - 1)
    D = np.column_stack([(g == j).astype(float) for j in range(1, G)])
    y = base(S, y, np.column_stack([D, Z]), eff)
    nm = [f"Group {j + 1} of {G}" for j in range(1, G)] + list(zn)
    X = np.column_stack([D, Z])
    return (fq.dummies if eff == "dummies" else fq.pooled)(S, y, X, nm, taus, vce), g


def krls(y, X, lam=None, sig=None):
    """Kernel regularised least squares (Hainmueller and Hazlett 2014): pointwise marginal effects and their averages."""
    n, k = X.shape
    m, s, ym, ys = X.mean(0), X.std(0, ddof=1), y.mean(), y.std(ddof=1)
    if (s < 1e-12).any() or ys < 1e-12:
        raise ModelError("A variable is constant in this part of the sample.")
    Z, v = (X - m) / s, (y - ym) / ys
    sig = sig or k
    K = np.exp(-((Z[:, None] - Z[None]) ** 2).sum(2) / sig)
    d, U = np.linalg.eigh(K)
    d = np.maximum(d, 0)
    a = U.T @ v

    def loo(l):
        g = U / (d + l)
        return (((g @ a) / (g * U).sum(1)) ** 2).sum()
    if lam is None:
        lo, hi = 1e-6, float(n)
        r = (np.sqrt(5) - 1) / 2
        lo, hi = np.log(lo), np.log(hi)
        g = np.linspace(lo, hi, 25)
        f = [loo(np.exp(t)) for t in g]
        i = int(np.argmin(f))
        lo, hi = g[max(i - 1, 0)], g[min(i + 1, 24)]
        for _ in range(30):
            p, q = hi - r * (hi - lo), lo + r * (hi - lo)
            lo, hi = (lo, q) if loo(np.exp(p)) < loo(np.exp(q)) else (p, hi)
        lam = float(np.exp((lo + hi) / 2))
    c = U / (d + lam) @ a
    e = v - K @ c
    s2 = e @ e / n
    H = U / (d + lam) ** 2 @ U.T * s2                         # covariance of c
    D, A, E = np.empty((n, k)), np.empty(k), np.empty(k)
    for j in range(k):
        L = 2 / sig * K * (Z[None, :, j] - Z[:, None, j])
        D[:, j] = L @ c * ys / s[j]                                  # rows: the point where the effect is taken
        g = L.mean(0) * ys / s[j]
        A[j], E[j] = D[:, j].mean(), np.sqrt(max(g @ H @ g, 0))
    return dict(d=D, avg=A, se=E, e=e * ys, r2=1 - e.var() / v.var(), lam=lam)


def qqkrls(S, y, x, Z, taus, thetas, subset="lower", bw=.1, xref="pooled", within=False, per=False, minobs=20, reps=0, seed=1, cb=None):
    """Panel quantile-on-quantile KRLS (Adebayo, Ozkan and Eweade 2024; xtqqkrls): KRLS on the part of the sample at each theta, then the tau quantiles of the pointwise effects."""
    W = np.column_stack([x, Z])
    if within or per:
        g = ([S.id] if within else []) + ([S.t] if per else [])
        M = absorb(np.column_stack([y, W]), g)
        y, W = M[:, 0], M[:, 1:]
    F = ranks(S, x, xref)
    r = np.random.default_rng(seed)
    B, E, P = np.full((len(taus), len(thetas)), np.nan), np.full((len(taus), len(thetas)), np.nan), []
    ub = np.quantile(x, thetas) if xref == "pooled" else None
    for j, th in enumerate(thetas):
        m = (F <= th) if subset == "lower" else np.abs(F - th) <= bw
        if subset == "lower" and ub is not None:
            m = x <= ub[j]
        if m.sum() < minobs:
            P.append(None)
            continue
        try:
            k = krls(y[m], W[m])
        except (ModelError, np.linalg.LinAlgError):
            P.append(None)
            continue
        B[:, j] = np.quantile(k["d"][:, 0], taus)
        P.append(dict(n=int(m.sum()), avg=k["avg"][0], se=k["se"][0], r2=k["r2"], d=k["d"][:, 0]))
        if reps:
            id_ = S.id[m]
            u = np.unique(id_)
            D = []
            for _ in range(reps):
                ix = np.concatenate([np.flatnonzero(id_ == i) for i in r.choice(u, len(u))])
                try:
                    D.append(np.quantile(krls(y[m][ix], W[m][ix], k["lam"])["d"][:, 0], taus))
                except (ModelError, np.linalg.LinAlgError):
                    pass
            if len(D) > 5:
                E[:, j] = np.std(D, 0, ddof=1)
        if cb:
            cb((j + 1) / len(thetas))
    return dict(b=B, se=E, by=P, taus=np.asarray(taus), thetas=np.asarray(thetas))


# ------------------------------------------------------------- treatment effects
def qte(y1, y0, ym, D, taus, how="cic", X=None, reps=200, seed=1, level=95, cb=None):
    """Quantile effects of a treatment on the treated with two or three periods. y1: after; y0: before; ym: one period earlier (panel method).
    cic: changes in changes (Athey and Imbens 2006); qdid; mdid; panel: Callaway and Li (2019); copula: Callaway, Li and Oka (2018). X: covariates for propensity score weights."""
    r = np.random.default_rng(seed)
    D = D.astype(bool)
    n = len(y1)

    def wts(i):
        if X is None:
            return np.ones(len(i))
        Z = np.column_stack([np.ones(len(i)), (X[i] - X.mean(0)) / np.maximum(X.std(0), 1e-12)])
        b, d = np.zeros(Z.shape[1]), D[i].astype(float)
        for _ in range(50):
            p = 1 / (1 + np.exp(-np.clip(Z @ b, -30, 30)))
            s = np.linalg.solve((Z * (p * (1 - p))[:, None]).T @ Z + 1e-8 * np.eye(len(b)), Z.T @ (d - p))
            b += s
            if np.abs(s).max() < 1e-9:
                break
        return np.where(d > 0, 1, np.clip(p / (1 - p), 0, 50))

    def cdf(a, w, x):
        o = np.argsort(a)
        c = np.r_[0, np.cumsum(w[o])] / w.sum()
        return c[np.searchsorted(a[o], x, "right")]

    def qtl(a, w, p):
        o = np.argsort(a)
        c = np.cumsum(w[o]) / w.sum()
        return a[o][np.minimum(np.searchsorted(c, np.asarray(p) - 1e-10), len(a) - 1)]
    T = np.asarray(taus, float)

    def one(i, full=False):
        d, w = D[i], wts(i)
        a, b = y1[i], y0[i]
        t, c, wc = np.ones(d.sum()), ~d, w[~d]
        if how == "cic":
            cf = qtl(a[c], wc, np.clip(cdf(b[c], wc, b[d]), 1e-9, 1))
        elif how == "mdid":
            cf = b[d] + np.average(a[c], weights=wc) - np.average(b[c], weights=wc)
        elif how == "panel":
            z = ym[i]
            dy, dz = a - b, b - z
            cf = qtl(dy[c], wc, np.clip(cdf(dz[d], t, dz[d]), 1e-9, 1)) + qtl(b[d], t, np.clip(cdf(z[d], t, z[d]), 1e-9, 1))
        elif how == "copula":
            dy = a - b
            cf = dy[c] + qtl(b[d], t, np.clip(cdf(b[c], wc, b[c]), 1e-9, 1))
        if how == "qdid":
            q0 = qtl(b[d], t, T) + qtl(a[c], wc, T) - qtl(b[c], wc, T)
            m0 = b[d].mean() + np.average(a[c], weights=wc) - np.average(b[c], weights=wc)
            cf = None
        else:
            v = wc if how == "copula" else np.ones(len(cf))
            q0, m0 = qtl(cf, v, T), np.average(cf, weights=v)
        q1 = qtl(a[d], t, T)
        return (q1 - q0, q1, q0, a[d].mean() - m0, cf) if full else np.r_[q1 - q0, a[d].mean() - m0]
    e, q1, q0, att, cf = one(np.arange(n), True)
    B = []
    i1, i0 = np.flatnonzero(D), np.flatnonzero(~D)
    if len(i1) < 5 or len(i0) < 5:
        raise ModelError("At least five treated and five untreated units are needed.")
    for b in range(reps):
        B.append(one(np.r_[r.choice(i1, len(i1)), r.choice(i0, len(i0))]))
        if cb and b % 10 == 0:
            cb((b + 1) / reps)
    B = np.array(B)
    se = B.std(0, ddof=1)
    s = np.maximum(se[:-1], 1e-12)
    d = B[:, :-1] - e
    c = np.quantile(np.abs(d / s).max(1), level / 100)
    tests = []
    for nme, f, g in (("No effect at any quantile", lambda v: v, np.abs), ("The same effect at every quantile", lambda v: v - v.mean(-1, keepdims=True), np.abs),
                      ("Effect never negative", lambda v: v, lambda v: np.maximum(-v, 0)), ("Effect never positive", lambda v: v, lambda v: np.maximum(v, 0))):
        a, z = f(e[None])[0], f(d)
        sc = np.maximum(z.std(0, ddof=1), 1e-12)
        a, z = g(a / sc), g(z / sc)
        tests.append((nme, float(a.max()), float((1 + (z.max(1) >= a.max()).sum()) / (len(z) + 1)), float((a ** 2).mean()), float((1 + ((z ** 2).mean(1) >= (a ** 2).mean()).sum()) / (len(z) + 1))))
    return dict(e=e, se=se[:-1], c=float(c), q1=q1, q0=q0, att=float(att), attse=float(se[-1]), cf=cf, tests=tests, taus=T, n=(len(i1), len(i0)))
