"""Dynamic panels beyond GMM: bias correction, likelihood, differencing without instruments, factors.

Developed by Dr Merwan Roudane.
"""
import numpy as np
from scipy import stats, optimize
from .base import ModelError, indep, syminv
from .lin import Res, Sample, absorb, gsum, gmean, crude
from .dyn import Panel, lagc, ginv, lagged
from . import regul


class Prep:
    """Rows with y, its lags and the regressors complete; X holds the exogenous regressors (with period effects if wanted)."""

    def __init__(self, df, y, x, p=1, xlags=None, teffects=False, longest=False):
        self.P = P = Panel(df, [y] + list(x))
        self.yn, self.p = y, p
        L = [lagc(P[y], l) for l in range(1, p + 1)]
        X, nm = [], []
        for v in x:
            a, b = (xlags or {}).get(v, (0, 0))
            for l in range(a, b + 1):
                X.append(lagc(P[v], l)), nm.append(lagged(v, l))
        ok = np.isfinite(P[y])
        for a in L + X:
            ok &= np.isfinite(a)
        for i in range(P.N):                       # keep the longest run without gaps
            r = np.where(ok[i])[0]
            if len(r) and (r[-1] - r[0] + 1 != len(r)):
                c = np.split(r, np.where(np.diff(r) > 1)[0] + 1)
                b = max(c, key=len)
                ok[i] = False
                ok[i, b] = True
        ok[ok.sum(1) < 2] = False
        if not ok.any():
            raise ModelError("No unit has two consecutive complete periods.")
        self.ok = ok
        self.id0, self.t = np.where(ok)
        self.id = np.unique(self.id0, return_inverse=True)[1]
        self.N, self.n = self.id.max() + 1, len(self.id)
        self.Ti = np.bincount(self.id)
        self.y = P[y][ok]
        self.L = np.column_stack([a[ok] for a in L])
        self.nk = len(nm)
        if teffects:
            for t in np.unique(self.t)[1:]:
                X.append(np.where(np.arange(P.T)[None] == t, 1., 0.) * np.ones((P.N, 1)))
                nm.append(f"Period {P.ts[t]}")
        self.Xc = X
        self.X = np.column_stack([a[ok] for a in X]) if X else np.empty((self.n, 0))
        self.names = [lagged(y, l) for l in range(1, p + 1)] + nm
        self.W = np.column_stack([self.L, self.X])
        self.k = self.W.shape[1]
        d = self.dm(self.W)
        if len(indep(d)) < self.k:
            raise ModelError("A regressor does not vary over time or is collinear once the unit effects are removed.")
        self.st = np.r_[0, np.cumsum(self.Ti)]

    def dm(self, a):
        return a - gmean(a, self.id)

    def lsdv(self, y=None, W=None):
        W = self.W if W is None else W
        a, b = self.dm(W), self.dm(self.y if y is None else y)
        A = np.linalg.inv(a.T @ a)
        c = A @ (a.T @ b)
        return c, A, b - a @ c

    def res(self, b, V, df=np.inf, **k):
        r = Res(self.names, b, V, df, n=self.n, N=self.N, dropped=[], **k)
        u = self.y - self.W @ b
        r.con = float(u.mean())
        e = np.full(self.ok.shape, np.nan)
        e[self.ok] = u
        r.e, r.prep, r.ylags = e, self, list(range(self.p))
        r.M = None
        return r


def lsdv(Q, vce="cluster"):
    """Least squares with unit dummies."""
    b, A, e = Q.lsdv()
    if vce == "iid":
        V = A * float(e @ e) / (Q.n - Q.N - Q.k)
    else:
        V = A @ crude(Q.dm(Q.W) * e[:, None], Q.id) @ A * Q.N / (Q.N - 1) * (Q.n - 1) / (Q.n - Q.k - 1)
    return Q.res(b, V, np.inf)


# ------------------------------------------------------------- LSDVC
def ah(Q):
    """Anderson and Hsiao (1982): differences, second lag in levels as the instrument."""
    P, y = Q.P, Q.P[Q.yn]
    D = lambda a: a - lagc(a)
    Y, X = D(y), [D(lagc(y))] + [D(a) for a in Q.Xc]
    Z = [lagc(y, 2)] + X[1:]
    o = np.isfinite(Y)
    for a in X + Z:
        o &= np.isfinite(a)
    X, Z = np.column_stack([a[o] for a in X]), np.column_stack([a[o] for a in Z])
    return np.linalg.solve(Z.T @ X, Z.T @ Y[o])


def ahdiff(Q):
    """Anderson and Hsiao (1982) with lagged differences as instruments, standard errors clustered by unit. Rows without the instrument are left out."""
    P, y, p = Q.P, Q.P[Q.yn], Q.p
    D = lambda a: a - lagc(a)
    Y, ex = D(y), [D(a) for a in Q.Xc]
    X, Z = [D(lagc(y, l)) for l in range(1, p + 1)] + ex, [D(lagc(y, l)) for l in range(2, p + 2)] + ex
    o = np.isfinite(Y)
    for a in X + Z:
        o &= np.isfinite(a)
    i = np.unique(np.where(o)[0], return_inverse=True)[1]
    X, Z, Y = np.column_stack([a[o] for a in X]), np.column_stack([a[o] for a in Z]), Y[o]
    kp = indep(Z)
    if len(kp) < Z.shape[1] and any(j < p + Q.nk for j in range(Z.shape[1]) if j not in kp):
        raise ModelError("The instruments are collinear in differences. The panel needs more periods.")
    X, Z = X[:, kp], Z[:, kp]
    A = np.linalg.inv(Z.T @ X)
    b = A @ (Z.T @ Y)
    s = Z * (Y - X @ b)[:, None]
    N = i.max() + 1
    B, V = np.zeros(Q.k), np.zeros((Q.k, Q.k))
    B[kp], V[np.ix_(kp, kp)] = b, A @ crude(s, i) @ A.T
    r = Q.res(B, V, np.inf, lsdv=Q.lsdv()[0])
    r.n, r.N = len(Y), int(N)
    return r


def lsdvc(df, y, x, init="ah", order=3, reps=100, seed=1, xlags=None, teffects=False, cb=None):
    """Corrected dummy-variable estimator (Kiviet 1995, 1999; Bun and Kiviet 2003; Bruno 2005 for unbalanced panels)."""
    from . import dyn
    Q = Prep(df, y, x, 1, xlags, teffects)

    def start(d, Q):
        if init == "ah":
            return ah(Q)
        gm = [dict(var=y, lags=(2, None), model="diff", kind="gmm")]
        B = gm + [dict(var=v, lags=(0, 0), model="diff", kind="iv", diff=True) for v in x]
        if init == "bb":
            B += [dict(var=y, lags=(1, 1), model="level", diff=True, kind="gmm")]
        r = dyn.model(d, y, x, 1, xlags, B, teffects=teffects, steps="one", vce="iid", constant=init == "bb", tinst="diff")
        return np.array([r.b[r.names.index(n)] if n in r.names else 0. for n in Q.names])

    def correct(Q, b0):
        b, _, _ = Q.lsdv()
        g = float(np.clip(b0[0], -.99, .99))
        e = Q.y - Q.W @ b0
        s2 = float((Q.dm(e) ** 2).sum()) / (Q.n - Q.N - Q.k)
        k = Q.k
        tot = {}
        WMW, WPMW, WPPW = np.zeros((k, k)), np.zeros((k, k)), np.zeros((k, k))
        trP = trPtP = trPtPP = trPPPP = 0.
        for i in range(Q.N):
            s = slice(Q.st[i], Q.st[i + 1])
            T = Q.Ti[i]
            if T not in tot:
                L = np.eye(T, k=-1)
                C = L @ np.linalg.inv(np.eye(T) - g * L)
                M = np.eye(T) - 1 / T
                p = M @ C
                pp = p.T @ p
                tot[T] = (C, M, p, np.trace(p), np.trace(pp), np.trace(pp @ p), np.trace(pp @ pp), p @ M, p @ p.T)
            C, M, p, a1, a2, a3, a4, PM, PPt = tot[T]
            W = Q.W[s].copy()
            W[:, 0] -= C @ M @ e[s]
            WMW += W.T @ M @ W
            WPMW += W.T @ PM @ W
            WPPW += W.T @ PPt @ W
            trP, trPtP, trPtPP, trPPPP = trP + a1, trPtP + a2, trPtPP + a3, trPPPP + a4
        E = np.zeros((k, k))
        E[0, 0] = s2 * trPtP
        q = np.linalg.inv(WMW + E)
        q1, q11 = q[:, 0], q[0, 0]
        B1 = s2 * trP * q1
        PM = q @ WPMW
        B2 = -s2 * (PM + (np.trace(PM) + 2 * s2 * q11 * trPtPP) * np.eye(k)) @ q1
        R = q @ WPPW
        B3 = s2 ** 2 * trP * (2 * q11 * R @ q1 + (q1 @ WPPW @ q1 + q11 * np.trace(R) + 2 * trPPPP * q11 ** 2) * q1)
        return b - (B1 + (B2 if order > 1 else 0) + (B3 if order > 2 else 0)), b, s2, (B1, B2, B3)
    b0 = start(df, Q)
    b, bl, s2, B = correct(Q, b0)
    V = np.full((Q.k, Q.k), np.nan)
    bs = []
    if reps:                                       # parametric bootstrap at the corrected estimates (Bruno 2005)
        rng = np.random.default_rng(seed)
        u = Q.y - Q.W @ b
        al = gmean(u, Q.id, False)
        d0 = Q.P
        cols = [v for v in x]
        first = np.array([np.where(Q.ok[i])[0][0] for i in range(d0.N) if Q.ok[i].any()])
        us = np.where(Q.ok.any(1))[0]
        phi = float(np.clip(b[0], -.99, .999))
        det = np.zeros(Q.ok.shape)
        det[Q.ok] = Q.X @ b[1:] if Q.k > 1 else 0
        ID, TT = np.meshgrid(np.arange(d0.N), d0.ts, indexing="ij")
        for a in range(reps):
            Y = np.full(Q.ok.shape, np.nan)
            f = first - 1
            Y[us, f] = d0[y][us, f]
            eps = rng.normal(0, np.sqrt(s2), Q.ok.shape)
            for t in range(d0.T):
                o = Q.ok[us, t]
                Y[us[o], t] = phi * Y[us[o], t - 1] + det[us[o], t] + al[o] + eps[us[o], t]
            import pandas as pd
            m = np.isfinite(Y)
            z = {"_id": ID[m], "_t": TT[m], y: Y[m]}
            for v in cols:
                z[v] = d0[v][m]
            z = pd.DataFrame(z)
            try:
                q = Prep(z, y, x, 1, xlags, teffects)
                if q.names == Q.names:
                    bs.append(correct(q, start(z, q))[0])
            except (ModelError, np.linalg.LinAlgError):
                pass
            if cb:
                cb((a + 1) / reps)
        if len(bs) > 5:
            V = np.cov(np.array(bs).T).reshape(Q.k, Q.k)
    r = Q.res(b, V, lsdv=bl, start=b0, s2=s2, B=B, reps=len(bs))
    r.lsdvse = np.sqrt(np.diag(Q.lsdv()[1]) * s2)
    return r


# ------------------------------------------- analytical bias correction
def _h(phi, T, p):
    """h_l(phi, T): minus the covariance of the l-th lag with the within error, in units of the variance."""
    psi = np.zeros(T)
    psi[0] = 1
    for j in range(1, T):
        psi[j] = sum(phi[l] * psi[j - l - 1] for l in range(min(p, j)))
    return np.array([sum((T - j) * psi[j - l] for j in range(l, T)) for l in range(1, p + 1)]) / T


def biascorrected(Q, vce="cluster"):
    """Bias-corrected method of moments (Breitung, Kripfganz and Hayakawa 2022): the profile score of least squares with unit effects, corrected for its expectation."""
    a, y = Q.dm(Q.W), Q.dm(Q.y)
    p, k, N = Q.p, Q.k, Q.N
    Ts, ti = np.unique(Q.Ti, return_inverse=True)

    def mi(b):
        e = y - a @ b
        s = gsum(a * e[:, None], Q.id, N)
        s2 = np.bincount(Q.id, e * e) / (Q.Ti - 1)
        H = np.array([_h(b[:p], T, p) for T in Ts])[ti]
        s[:, :p] += s2[:, None] * H
        return s
    f = lambda b: mi(b).sum(0)
    b0 = Q.lsdv()[0]
    sc = np.sqrt((a ** 2).sum(0))
    best = None
    for add in (0, .1, .2, .3, .05, .4):
        s = b0.copy()
        s[0] += add
        s[p:] = np.linalg.lstsq(a[:, p:], y - a[:, :p] @ s[:p], rcond=None)[0] if k > p else s[p:]
        o = optimize.root(lambda v: f(v / sc) / sc, s * sc, method="hybr", options=dict(xtol=1e-13))
        if o.success and np.abs(o.fun).max() < 1e-6 * np.sqrt((y ** 2).sum()):
            b = o.x / sc
            J = _jac(f, b)
            if np.linalg.eigvals(-J).real.min() > 0:          # the root where the corrected score slopes down
                best = b, J
                break
    if best is None:
        raise ModelError("The bias-corrected moments have no admissible solution. The series may be too persistent or the panel too short.")
    b, J = best
    G = np.linalg.inv(J)
    m = mi(b)
    e = y - a @ b
    if vce == "iid":
        s2 = float(e @ e) / (Q.n - N)
        S = s2 * a.T @ a
        # variance of the score of the lags, simulated from the moving-average form
        S = _score_iid(Q, b, s2, a) if p else S
        V = G @ S @ G.T
    else:
        V = G @ (m.T @ m) @ G.T
    r = Q.res(b, V, lsdv=b0, s2=float(e @ e) / (Q.n - N))
    r.psi = -m @ G.T
    r.lsdvse = lsdv(Q).se
    return r


def _score_iid(Q, b, s2, a):
    m = Q.dm(Q.W)
    e = Q.dm(Q.y) - m @ b
    return s2 * m.T @ m


def _jac(f, b):
    h = 1e-5 * np.maximum(np.abs(b), .01)
    return np.column_stack([(f(b + np.eye(len(b))[i] * h[i]) - f(b - np.eye(len(b))[i] * h[i])) / 2 / h[i] for i in range(len(b))])


SCHEMES = {"iid": "Residuals drawn at random", "cshet": "Drawn within each unit", "wild": "Wild", "csd": "Whole periods (cross-section dependence)", "mc": "Normal errors"}


def bcfe(Q, scheme="cshet", reps=250, infreps=100, seed=1, initial="det", crit=.002, maxit=60, cb=None):
    """Bootstrap-corrected fixed effects (Everaert and Pozzi 2007; De Vos, Everaert and Ruyssen 2015)."""
    rng = np.random.default_rng(seed)
    N, p = Q.N, Q.p
    T = int(Q.Ti.max())
    pos = np.arange(Q.n) - Q.st[Q.id]
    if scheme == "csd" and (Q.Ti != T).any():
        raise ModelError("Drawing whole periods needs a balanced panel.")
    X = np.zeros((N, T, Q.k - p))
    X[Q.id, pos] = Q.X
    msk = np.zeros((N, T), bool)
    msk[Q.id, pos] = True
    y0 = np.column_stack([Q.L[Q.st[:-1], l] for l in range(p)])
    n1 = np.maximum(msk.sum(1), 1)

    Xc = ((X - (X.sum(1) / n1[:, None])[:, None]) * msk[..., None]).reshape(N * T, -1)
    Gx, q = Xc.T @ Xc, Xc.shape[1]

    def fe(Y, L, Xr):
        """Vectorised within estimator; Y: R x N x T. The part of the regressors is the same in all samples."""
        R = len(Y)
        w = ((L - ((L * msk[..., None]).sum(2) / n1[:, None])[:, :, None]) * msk[..., None]).reshape(R, N * T, p).transpose(0, 2, 1)
        z = Y.reshape(R, N * T)
        G, g = np.zeros((R, p + q, p + q)), np.zeros((R, p + q))
        G[:, :p, :p], g[:, :p] = w @ w.transpose(0, 2, 1), np.einsum("rin,rn->ri", w, z)
        if q:
            c = (w.reshape(R * p, N * T) @ Xc).reshape(R, p, q)
            G[:, :p, p:], G[:, p:, :p], G[:, p:, p:], g[:, p:] = c, c.transpose(0, 2, 1), Gx, z @ Xc
        return np.linalg.solve(G, g[..., None])[..., 0]

    def draw(b, e, al, R, rg):
        """R artificial samples generated at b."""
        f = np.sqrt(n1 / np.maximum(n1 - 1, 1))
        E = np.zeros((N, T))
        E[Q.id, pos] = e
        E = E * f[:, None]
        if scheme == "mc":
            u = rg.normal(0, np.sqrt((E[msk] ** 2).mean()), (R, N, T))
        elif scheme == "iid":
            u = rg.choice(E[msk], (R, N, T))
        elif scheme == "wild":
            u = E * rg.choice([-1., 1.], (R, N, T))
        elif scheme == "csd":
            ix = rg.integers(0, T, (R, T))
            u = E[:, ix].transpose(1, 0, 2)
        else:
            ix = (rg.random((R, N, T)) * n1[None, :, None]).astype(int)
            u = E[np.arange(N)[None, :, None], ix]
        det = X @ b[p:] + al[:, None]
        Y = np.zeros((R, N, T))
        L = np.zeros((R, N, T, p))
        h = [np.broadcast_to(y0[:, l], (R, N)).copy() for l in range(p)]
        for t in range(T):
            for l in range(p):
                L[:, :, t, l] = h[l]
            Y[:, :, t] = sum(b[l] * h[l] for l in range(p)) + det[:, t] + u[:, :, t]
            h = [Y[:, :, t]] + h[:-1]
        return Y, L

    def solve(bf, Yv, W, rg, start=None):
        """Find b whose artificial samples give bf on average."""
        st = rg.bit_generator.state
        b = bf.copy() if start is None else start.copy()
        for it in range(maxit):
            rg.bit_generator.state = st            # common random numbers
            u = Yv - W @ b
            al = np.bincount(Q.id, u) / Q.Ti
            m = np.zeros(Q.k)
            c = 0
            while c < reps:
                R = min(reps - c, max(1, int(4e6 / (N * T * Q.k))))
                m += fe(*draw(b, u - al[Q.id], al, R, rg), X).sum(0)
                c += R
            d = bf - m / reps
            b = b + d
            b[:p] = b[:p] if np.abs(np.sum(b[:p])) < 1.2 else b[:p] / np.abs(np.sum(b[:p])) * 1.2
            if np.abs(d).max() < crit * max(np.abs(b).max(), .1) * .1:
                break
        return b, it + 1
    bf = Q.lsdv()[0]
    b, it = solve(bf, Q.y, Q.W, rng)
    if cb:
        cb(1 / (infreps + 1))
    out = []
    u = Q.y - Q.W @ b
    al = np.bincount(Q.id, u) / Q.Ti
    for a in range(infreps):
        g = np.random.default_rng(seed + 1000 + a)
        Y, L = draw(b, u - al[Q.id], al, 1, g)
        Yv, Wv = Y[0][Q.id, pos], np.column_stack([L[0][Q.id, pos], Q.X])
        f = Q.lsdv(Yv, Wv)[0]
        try:
            out.append(solve(f, Yv, Wv, g, f + b - bf)[0])
        except np.linalg.LinAlgError:
            pass
        if cb:
            cb((a + 2) / (infreps + 1))
    out = np.array(out)
    V = np.cov(out.T).reshape(Q.k, Q.k) if len(out) > 5 else np.full((Q.k, Q.k), np.nan)
    r = Q.res(b, V, lsdv=bf, boot=out, iters=it)
    r.lsdvse = lsdv(Q).se
    return r


# ------------------------------------------------- likelihood estimators
def qml(Q, projection=True, vce="robust"):
    """Quasi-maximum likelihood for the model in first differences (Hsiao, Pesaran and Tahmiscioglu 2002)."""
    if Q.p != 1:
        raise ModelError("The likelihood estimator is written for one lag of the outcome.")
    P, y = Q.P, Q.P[Q.yn]
    nx = Q.X.shape[1]
    rows = [np.arange(Q.st[i], Q.st[i + 1]) for i in range(Q.N)]
    T = int(Q.Ti.max())
    # first equation: the change of the outcome in the first usable period
    first = np.array([Q.t[r[0]] for r in rows])
    u = np.array([Q.id0[r[0]] for r in rows])
    D = lambda a: np.concatenate([np.full((len(a), 1), np.nan), np.diff(a, axis=1)], 1)
    Yc = y[u]
    dy = D(Yc)
    dX = [D(a[u]) for a in Q.Xc]
    # the lag of the first row gives one more change
    s0 = first
    ok1 = np.array([np.isfinite(dy[i, s0[i]]) for i in range(Q.N)])
    if projection and nx:
        C = np.zeros((Q.N, P.T, nx))
        for j, a in enumerate(dX):
            z = np.where(np.isfinite(a), a, 0.)
            for i in range(Q.N):
                e = Q.t[rows[i][-1]] + 1
                C[i, :e - s0[i] - (0), j] = z[i, s0[i]:e]
        C = C.reshape(Q.N, -1)
        C = C[:, C.std(0) > 0]
        C = C[:, indep(np.column_stack([np.ones(Q.N), C]))[1:] - 1 if False else [i - 1 for i in indep(np.column_stack([np.ones(Q.N), C])) if i > 0]]
        if C.shape[1] > Q.N / 3:                   # too many leads for the number of units: use their mean
            C = np.column_stack([np.array([np.nanmean(a[i, s0[i]:Q.t[rows[i][-1]] + 1]) for i in range(Q.N)]) for a in dX])
            C = C[:, [i - 1 for i in indep(np.column_stack([np.ones(Q.N), C])) if i > 0]]
    else:
        C = np.zeros((Q.N, 0))
    C1 = np.column_stack([np.ones(Q.N), C])
    m = C1.shape[1]
    Ys, Ws = [], []
    for i in range(Q.N):
        Ti = Q.Ti[i]
        t = np.arange(s0[i], s0[i] + Ti)
        Y = dy[i, t]
        W = np.zeros((Ti, 1 + nx + m))
        W[1:, 0] = dy[i, t[1:] - 1]
        for j, a in enumerate(dX):
            W[1:, 1 + j] = a[i, t[1:]]
        W[0, 1 + nx:] = C1[i]
        Ys.append(Y), Ws.append(W)
    Ts = np.unique(Q.Ti)
    grp = {q: np.where(Q.Ti == q)[0] for q in Ts}
    YY = {q: np.stack([Ys[i] for i in g]) for q, g in grp.items()}
    WW = {q: np.stack([Ws[i] for i in g]) for q, g in grp.items()}
    n = Q.n
    low = 1 - 1 / T

    def omega(q, w):
        O = 2 * np.eye(q) - np.eye(q, k=1) - np.eye(q, k=-1)
        O[0, 0] = w
        return O

    def conc(w, full=False):
        A, c, ld = 0, 0, 0.
        I = {}
        for q in Ts:
            O = omega(q, w)
            I[q] = np.linalg.inv(O)
            ld += len(grp[q]) * np.linalg.slogdet(O)[1]
            Z = np.einsum("ts,nsk->ntk", I[q], WW[q])
            A = A + np.einsum("ntk,ntj->kj", Z, WW[q])
            c = c + np.einsum("ntk,nt->k", Z, YY[q])
        b = np.linalg.solve(A, c)
        ss = 0.
        for q in Ts:
            e = YY[q] - WW[q] @ b
            ss += float(np.einsum("nt,ts,ns->", e, I[q], e))
        ll = -.5 * (n * np.log(2 * np.pi * ss / n) + ld + n)
        return (ll, b, ss / n) if full else -ll
    g = low + np.exp(np.linspace(-6, 5, 60))
    v = [conc(w) for w in g]
    i = int(np.argmin(v))
    o = optimize.minimize_scalar(lambda z: conc(low + np.exp(z)), bounds=(np.log(g[max(i - 1, 0)] - low), np.log(g[min(i + 1, 59)] - low)), method="bounded", options=dict(xatol=1e-10))
    w = low + np.exp(o.x)
    ll, b, s2 = conc(w, True)
    K = len(b)
    sc = np.r_[np.array([max(np.sqrt((np.concatenate([WW[q][..., j].ravel() for q in Ts]) ** 2).mean()), 1e-12) for j in range(K)])]

    def li(th):                                    # contribution of each unit
        bb, s, ww = th[:K] / sc, np.exp(th[K]), th[K + 1]
        out = np.zeros(Q.N)
        for q in Ts:
            O = omega(q, ww)
            e = YY[q] - WW[q] @ bb
            out[grp[q]] = -.5 * (q * np.log(2 * np.pi * s) + np.linalg.slogdet(O)[1] + np.einsum("nt,ts,ns->n", e, np.linalg.inv(O), e) / s)
        return out
    th = np.r_[b * sc, np.log(s2), w]
    h = np.r_[np.full(K, 1e-4), 1e-4, min(1e-4, (w - low) / 4)]
    I = np.diag(h)
    S = np.column_stack([(li(th + I[j]) - li(th - I[j])) / 2 / h[j] for j in range(K + 2)])
    f = lambda t: li(t).sum()
    H = np.array([[(f(th + I[a] + I[c]) - f(th + I[a] - I[c]) - f(th - I[a] + I[c]) + f(th - I[a] - I[c])) / 4 / h[a] / h[c] if c <= a else 0 for c in range(K + 2)] for a in range(K + 2)])
    H = -(H + np.tril(H, -1).T)
    Hi = np.linalg.pinv(H, hermitian=True)
    V = Hi if vce == "iid" else Hi @ (S.T @ S) @ Hi
    J = np.r_[1 / sc[:1 + nx]]
    V = V[:1 + nx, :1 + nx] * np.outer(J, J)
    r = Q.res(b[:1 + nx], V, lsdv=Q.lsdv()[0], ll=ll, omega=w, s2=s2, initial=m)
    r.psi = (S @ Hi)[:, :1 + nx] * J
    r.lsdvse = lsdv(Q).se
    return r


def mlsem(Q, homo=False):
    """Maximum likelihood with the initial outcome and all values of the regressors as predictors of the unit effect (Allison, Williams and Moral-Benito 2017; strictly exogenous regressors)."""
    T = int(Q.Ti.max())
    if (Q.Ti != T).any() or len(np.unique(Q.t)) != T:
        raise ModelError("The likelihood with free covariances needs a balanced panel. Restrict the sample to complete units.")
    if Q.p != 1:
        raise ModelError("The likelihood estimator is written for one lag of the outcome.")
    N, nx = Q.N, Q.nk
    Y = Q.y.reshape(N, T)
    X = Q.X[:, :nx].reshape(N, T, nx)
    y0 = Q.L[:, 0].reshape(N, T)[:, 0]
    C = np.column_stack([y0, X.reshape(N, -1)])
    C = C - C.mean(0)
    C = C[:, indep(C)]
    if N <= C.shape[1] + 5:
        raise ModelError("There are too few units for the number of periods and regressors.")
    W = np.concatenate([Q.L[:, 0].reshape(N, T, 1), X, np.broadcast_to(np.eye(T), (N, T, T)), np.repeat(C[:, None], T, 1)], -1)

    def split(v):
        s = np.full(T, np.exp(v[0])) if homo else np.exp(v[:T])
        return s, np.exp(v[-1])

    def conc(v, full=False):
        s, a = split(v)
        O = np.linalg.inv(np.diag(s) + a)
        A = np.einsum("nti,ts,nsj->ij", W, O, W)
        b = np.linalg.solve(A, np.einsum("nti,ts,ns->i", W, O, Y))
        e = Y - W @ b
        ll = -.5 * (N * T * np.log(2 * np.pi) + N * np.linalg.slogdet(np.diag(s) + a)[1] + np.einsum("nt,ts,ns->", e, O, e))
        return (ll, b, e, O) if full else -ll
    v0 = np.r_[np.full(1 if homo else T, np.log(max(float((Q.lsdv()[2] ** 2).mean()), 1e-12))), np.log(max(float((Q.lsdv()[2] ** 2).mean()), 1e-12))]
    o = min((optimize.minimize(conc, v0 + np.r_[np.zeros(len(v0) - 1), d], method="BFGS", options=dict(gtol=1e-6)) for d in (0, 1.5, -2)), key=lambda q: q.fun)
    ll, b, e, O = conc(o.x, True)
    K = len(b)
    sc = np.sqrt((W ** 2).mean((0, 1)))

    def f(th):
        s, a = split(th[K:])
        S = np.diag(s) + a
        u = Y - W @ (th[:K] / sc)
        return -.5 * (N * np.linalg.slogdet(S)[1] + np.einsum("nt,ts,ns->", u, np.linalg.inv(S), u))

    def grad(th):
        s, a = split(th[K:])
        S = np.diag(s) + a
        O = np.linalg.inv(S)
        u = Y - W @ (th[:K] / sc)
        z = u @ O
        g = np.einsum("nti,nt->i", W, z) / sc
        M = .5 * (z.T @ z - N * O)
        gs = np.diag(M) * s
        return np.r_[g, gs.sum() if homo else gs, M.sum() * a]
    th = np.r_[b * sc, o.x]
    H = -np.array([(grad(th + d) - grad(th - d)) / 2e-4 for d in np.eye(len(th)) * 1e-4])
    Hi = np.linalg.pinv((H + H.T) / 2, hermitian=True)
    k = 1 + nx
    V = Hi[:k, :k] / np.outer(sc[:k], sc[:k])
    nm = Q.names
    Q.names = nm[:k]
    W0 = Q.W
    Q.W = W0[:, :k]
    r = Q.res(b[:k], V, ll=ll, lsdv=None)
    Q.names, Q.W = nm, W0
    s, a = split(o.x)
    r.s2t, r.s2a, r.icpt = s, a, b[k:k + T]
    f = Q.lsdv()
    r.lsdv, r.lsdvse = f[0][:k], lsdv(Q).se[:k]
    return r


# ------------------------------------------- differencing without instruments
def fdls(Q, efficient=False, trend=False):
    """First-difference least squares (Han and Phillips 2010), valid up to and including a unit root, with exogenous regressors by iteration."""
    if Q.p != 1:
        raise ModelError("First-difference least squares is written for one lag of the outcome.")
    P = Q.P
    Y0 = P[Q.yn].copy()
    Xc = [np.where(np.isfinite(a), a, np.nan) for a in Q.Xc]
    nx = len(Xc)
    beta = np.zeros(nx)

    def step(Z):
        d = Z - lagc(Z)
        if trend:
            d = d - lagc(d)
        l = lagc(d)
        o = np.isfinite(d) & np.isfinite(l)
        A, B = np.where(o, l * l, 0), np.where(o, l * (2 * d + l), 0)
        if efficient:
            t = np.where(o.sum(0) > 1)[0]
            r = B[:, t].sum() / A[:, t].sum()
            m = (B - r * A)[:, t]
            C = np.linalg.pinv(m.T @ m)
            a, b = A[:, t].sum(0), B[:, t].sum(0)
            r = float(a @ C @ b) / float(a @ C @ a)
            return r, np.where(np.isfinite(l) & o, l, 0), (B - r * A), float(1 / (a @ C @ a)), o
        r = B.sum() / A.sum()
        e = (B - r * A).sum(1)
        return r, None, B - r * A, float(e @ e) / A.sum() ** 2, o
    back = lambda th: th if not trend else (lambda c: optimize.brentq(lambda q: -(1 - q) ** 2 / (3 - q) - c, -1, 1) if c < 0 else 1.)(float(np.clip(th, -1, 0)))
    rho = 0.
    for it in range(200):
        Z = Y0 - sum((b * a for b, a in zip(beta, Xc)), np.zeros_like(Y0))
        th, _, m, v, o = step(Z)
        r = back(th)
        if nx:
            y, L = P[Q.yn], lagc(P[Q.yn])
            q = [a - r * lagc(a) for a in Xc]
            w = np.isfinite(y - L)
            for a in q:
                w &= np.isfinite(a)
            w &= w.sum(1)[:, None] > 1
            i = np.unique(np.where(w)[0], return_inverse=True)[1]
            S = np.column_stack([a[w] for a in q])
            S, yy = S - gmean(S, i), (y - r * L)[w]
            yy = yy - gmean(yy, i)
            nb = np.linalg.lstsq(S, yy, rcond=None)[0]
            d = max(abs(r - rho), np.abs(nb - beta).max() / (1 + np.abs(nb).max()))
            beta, rho = nb, r
            if d < 1e-10:
                break
        else:
            rho = r
            break
    N = Q.N
    g = 1. if not trend else -1 / ((2 * (1 - rho) * (3 - rho) - (1 - rho) ** 2) / (3 - rho) ** 2 + 1e-12) if rho < 1 else np.nan
    V = np.zeros((1 + nx, 1 + nx))
    V[0, 0] = v * (g ** 2 if trend else 1)
    if nx:
        e = yy - S @ beta
        A = np.linalg.inv(S.T @ S)
        V[1:, 1:] = A @ crude(S * e[:, None], i) @ A * N / (N - 1)
    r = Q.res(np.r_[rho, beta], V, theta=th, lsdv=Q.lsdv()[0])
    r.lsdvse = lsdv(Q).se
    r.unit = ((th - 1) / np.sqrt(v), float(stats.norm.cdf((th - 1) / np.sqrt(v)))) if not trend else (th / np.sqrt(v), float(stats.norm.cdf(th / np.sqrt(v))))
    r.persist = "Regressors enter through the error: y - x'b follows the autoregression." if nx else None
    r.iid = np.sqrt(2 * (1 + rho) / o.sum()) if not trend and rho > -1 else None
    return r


def miv(Q, m=1):
    """Moment instrumental variables of Mehic and Nordstrom for an autoregression with unit effects."""
    if Q.nk:
        raise ModelError("This estimator is written for a pure autoregression. Remove the regressors or use X-differencing.")
    y, p, N = Q.P[Q.yn], Q.p, Q.P.N
    A, b, Zs = np.zeros((N, p, p)), np.zeros((N, p)), np.zeros(y.shape + (p,))
    used = 0
    for d in range(1, m + 1):
        L = p + d
        z = np.stack([lagc(y, s) - lagc(y, L) for s in range(1, p + 1)], -1)
        dy = y - lagc(y)
        o = np.isfinite(dy) & np.isfinite(z).all(-1)
        if not o.any():
            break
        used = d
        z = np.where(o[..., None], z, 0)
        dy = np.where(o, dy, 0)
        G = np.einsum("nti,ntj->nij", z, z)
        A += G - .5 * np.einsum("nii->ni", G)[:, :, None]
        b += np.einsum("nti,nt->ni", z, dy)
        Zs += z
    if not used:
        raise ModelError("The panel is too short for this differencing length.")
    Ai = np.linalg.inv(A.sum(0))
    phi = Ai @ b.sum(0)
    phi[0] += 1
    e = y - sum(phi[s] * lagc(y, s + 1) for s in range(p))
    o = np.isfinite(e)
    e = np.where(o, e - np.nansum(e, 1)[:, None] / np.maximum(o.sum(1), 1)[:, None], 0)
    s = np.einsum("nti,nt->ni", Zs, e)
    r = Q.res(phi, Ai @ (s.T @ s) @ Ai.T, lsdv=Q.lsdv()[0], used=used)
    r.lsdvse = lsdv(Q).se
    return r


def xdiff(Q, fgls=False):
    """X-differencing (Han, Phillips and Sul 2014); with regressors, the autoregression is that of the errors (Greenaway-McGrevy, Han and Sul 2014)."""
    P, y, p = Q.P, Q.P[Q.yn], Q.p

    def pfae(Y):
        N, T = Y.shape
        A, b = np.zeros((N, p, p)), np.zeros((N, p))
        S = np.zeros((N, p))
        pairs = []
        for t in range(p, T):
            for s in range(0, t - p):
                if s + p > T - 1:
                    continue
                w = Y[:, t] - Y[:, s]
                X = np.column_stack([Y[:, t - k] - Y[:, s + k] for k in range(1, p + 1)])
                o = np.isfinite(w) & np.isfinite(X).all(1)
                if not o.any():
                    continue
                X, w = np.where(o[:, None], X, 0), np.where(o, w, 0)
                A += np.einsum("ni,nj->nij", X, X)
                b += X * w[:, None]
        if A.sum() == 0:
            raise ModelError("The panel is too short for X-differencing at this lag order.")
        Ai = np.linalg.inv(A.sum(0))
        r = Ai @ b.sum(0)
        g = b - np.einsum("nij,j->ni", A, r)
        n = int((np.abs(g).sum(1) > 0).sum())
        return r, Ai @ (g.T @ g) @ Ai * n / (n - 1), g @ Ai
    if not Q.nk:
        rho, V, psi = pfae(y)
        r = Q.res(rho, V, Q.N - 1, lsdv=Q.lsdv()[0])
    else:
        X = np.stack(Q.Xc, -1)
        o = np.isfinite(y) & np.isfinite(X).all(-1)
        o &= o.sum(1)[:, None] > 1
        i = np.unique(np.where(o)[0], return_inverse=True)[1]
        dm = lambda a: a - gmean(a, i)
        b = np.linalg.lstsq(dm(X[o]), dm(y[o]), rcond=None)[0]
        U = np.full(y.shape, np.nan)
        U[o] = y[o] - X[o] @ b
        rho, V, _ = pfae(U)
        q = lambda a: a - sum(rho[l] * lagc(a, l + 1) for l in range(p))
        yy, XX = q(np.where(o, y, np.nan)), np.stack([q(np.where(o, X[..., j], np.nan)) for j in range(X.shape[-1])], -1)
        w = np.isfinite(yy) & np.isfinite(XX).all(-1)
        w &= w.sum(1)[:, None] > 1
        i = np.unique(np.where(w)[0], return_inverse=True)[1]
        A, c = dm(XX[w]), dm(yy[w])
        G = np.linalg.inv(A.T @ A)
        b = G @ A.T @ c
        e = c - A @ b
        n = i.max() + 1
        Vb = G @ crude(A * e[:, None], i) @ G * n / (n - 1)
        F = np.zeros((p + len(b),) * 2)
        F[:p, :p], F[p:, p:] = V, Vb
        r = Q.res(np.r_[rho, b], F, Q.N - 1, lsdv=Q.lsdv()[0])
        r.persist = "The autoregressive coefficients describe the errors of the static equation."
    r.lsdvse = lsdv(Q).se
    s = float(np.sum(r.b[:p]))
    se = float(np.sqrt(r.V[:p, :p].sum()))
    r.unit = ((s - 1) / se, float(stats.t.cdf((s - 1) / se, Q.N - 1)))
    return r


def hetar(df, y):
    """Mean and variance of unit-specific autoregressive coefficients (Pesaran and Yang 2024)."""
    P = Panel(df, [y])
    Y = P[y]
    Y = Y[np.isfinite(Y).all(1)]
    if len(Y) < 10:
        raise ModelError("Fewer than ten units are complete. This estimator needs a balanced panel.")
    d = np.diff(Y, axis=1)
    N, T = d.shape
    if T < 3:
        raise ModelError("At least four periods are needed.")
    g = [np.mean(d[:, l:] * d[:, :T - l], 1) for l in range(min(T, 5))]
    out = {}
    den = g[0] + g[1]
    c = {1: [1, 2, 1], 2: [1, 2, 2, 1], 3: [1, 2, 2, 2, 1]}
    F, M = {}, {}
    sc = []
    for s in (1, 2, 3):
        if T >= s + 2:
            num = sum(w * v for w, v in zip(c[s], g))
            th = num.mean() / den.mean()
            u = num - th * den
            F[s] = (th, float(np.sqrt((u ** 2).mean() / N) / abs(den.mean())))
            sc.append(u / den.mean())
            t = np.arange(s + 1, T)
            h = d[:, t] ** 2 + d[:, t] * d[:, t - 1]
            q = d[:, t] ** 2 + sum(w * d[:, t] * d[:, t - l] for l, w in enumerate(c[s]) if l > 0)
            e = q - th * h
            C = np.linalg.pinv(e.T @ e / N)
            hb, qb = h.mean(0), q.mean(0)
            v = float(hb @ C @ hb)
            tg = float(hb @ C @ qb) / v
            M[s] = (tg, 1 / np.sqrt(N * v), (q - tg * h) @ C @ hb / v)
    out["fdac"] = {s: v for s, v in F.items()}
    out["gmm"] = {s: v[:2] for s, v in M.items()}
    if 2 in F:
        z = sc[1] - 2 * F[1][0] * sc[0]
        out["var_fdac"] = (F[2][0] - F[1][0] ** 2, float(np.sqrt((z ** 2).mean() / N)))
        z = M[2][2] - 2 * M[1][0] * M[1][2]
        out["var_gmm"] = (M[2][0] - M[1][0] ** 2, float(np.sqrt((z ** 2).mean() / N)))
    return out | dict(N=N, T=T + 1)


# --------------------------------------------------- many instruments, long T
def ablasso(df, y, x, p=1, xlags=None, folds=0, splits=1, seed=1, cons=1.1, maxlag=None, basis="level", cb=None):
    """Arellano-Bond with instruments chosen by lasso period by period, optional cross-fitting (Chernozhukov, Fernandez-Val, Huang and Wang 2024)."""
    Q = Prep(df, y, x, p, xlags)
    P = Q.P
    D = lambda a: a - lagc(a)
    Y = D(P[y])
    W = [D(lagc(P[y], l)) for l in range(1, p + 1)] + [D(a) for a in Q.Xc]
    rng = np.random.default_rng(seed)
    n_sel = []

    def once(fold):
        G, g, info = np.zeros((P.N, Q.k, Q.k)), np.zeros((P.N, Q.k)), []
        used = 0
        for t in range(p + 1, P.T):
            Z = P[y][:, max(0, 0 if maxlag is None else t - 1 - maxlag):t - 1]
            ok = np.isfinite(Y[:, t]) & np.logical_and.reduce([np.isfinite(a[:, t]) for a in W])
            c = np.isfinite(Z[ok]).mean(0) > .9 if ok.any() else np.zeros(Z.shape[1], bool)
            Z = Z[:, c]
            if basis == "change" and Z.shape[1] > 1:   # same information, sparser: changes and the first level
                Z = np.column_stack([np.diff(Z, axis=1), Z[:, 0]])
            if not Z.shape[1]:
                continue
            ok &= np.isfinite(Z).all(1)
            i = np.where(ok)[0]
            if len(i) < 20:
                continue
            Zt = Z[i] - Z[i].mean(0)
            yt = Y[i, t] - Y[i, t].mean()
            Wt = np.column_stack([a[i, t] for a in W])
            Wt = Wt - Wt.mean(0)
            H = Wt.copy()                          # exogenous regressors instrument themselves
            f = fold[i] if fold is not None else np.zeros(len(i), int)
            L = Wt[:, p:]                          # selection concerns the lagged levels only, given the exogenous regressors
            for j in range(p):
                for k in np.unique(f):
                    tr = f != k if fold is not None else np.ones(len(i), bool)
                    if L.shape[1]:
                        pz = np.linalg.lstsq(L[tr], np.column_stack([Zt[tr], Wt[tr, j]]), rcond=None)[0]
                    else:
                        pz = np.zeros((0, Zt.shape[1] + 1))
                    U = np.column_stack([Zt, Wt[:, j]]) - L @ pz
                    m = U[tr].mean(0)
                    U = U - m
                    R, v = U[:, :-1], U[:, -1]
                    s = R[tr].std(0)
                    s = np.where(s > 1e-9, s, 1)
                    b = regul.rigorous(v[tr], R[tr] / s, np.arange(tr.sum()), cons)[0]
                    if not b.any():                # keep the strongest instrument
                        b[np.argmax(np.abs((R[tr] / s).T @ v[tr]))] = 1
                    q = b != 0
                    c = np.linalg.lstsq(R[tr][:, q], v[tr], rcond=None)[0]
                    te = f == k
                    H[te, j] = R[te][:, q] @ c + L[te] @ pz[:, -1] + m[-1]
                    info.append(q.sum())
            G[i] += np.einsum("ni,nj->nij", H, Wt)
            g[i] += H * yt[:, None]
            used += 1
        if not used:
            raise ModelError("No period has enough complete units for the selection of instruments.")
        Gi = np.linalg.inv(G.sum(0))
        b = Gi @ g.sum(0)
        s = g - np.einsum("nij,j->ni", G, b)
        return b, Gi @ (s.T @ s) @ Gi.T * Q.N / (Q.N - 1), np.mean(info), used
    if folds:
        R = []
        for a in range(splits):
            R.append(once(rng.permutation(np.arange(P.N) % folds)))
            if cb:
                cb((a + 1) / splits)
        bs = np.array([r[0] for r in R])
        # the median over the splits is not moved by one unlucky split (Chernozhukov et al. 2018)
        b = np.median(bs, 0)
        V = np.median([r[1] + np.outer(r[0] - b, r[0] - b) for r in R], 0)
        info = R[0][2:]
    else:
        b, V, *info = once(None)
    r = Q.res(b, V, lsdv=Q.lsdv()[0], picked=info[0], periods=info[1])
    r.lsdvse = lsdv(Q).se
    return r


# ----------------------------------------------- second stage, time-invariant variables
def stage2(df, r, z, zn, inst=(), cluster=True):
    """Coefficients of time-invariant variables with the first-stage error (Kripfganz and Schwarz 2019). inst replaces endogenous ones."""
    e = r.e
    P = Panel(df, list(z) + list(inst))
    ids = P.ids
    A = np.stack([P[v] for v in z] + [np.ones((P.N, P.T))], -1)
    B = np.stack([P[v] for v in (inst or z)] + [np.ones((P.N, P.T))], -1)
    T0 = P.t0
    if r.M is not None:
        X, idr, t0 = r.M.X, r.M.P.ids, r.M.P.t0
        nm = r.M.names
        drop = nm.index("Constant") if "Constant" in nm else None
        u = e + (r.b[drop] if drop is not None else 0)
    else:
        X = np.zeros(e.shape + (len(r.b),))
        X[r.prep.ok] = r.prep.W
        idr, t0, u, drop = r.prep.P.ids, r.prep.P.t0, e, None
    ix = np.searchsorted(ids, idr)
    s = slice(t0 - T0, t0 - T0 + e.shape[1])
    A, B = A[ix][:, s], B[ix][:, s]
    ok = np.isfinite(u) & np.isfinite(A).all(-1) & np.isfinite(B).all(-1)
    if B.shape[-1] < A.shape[-1]:
        raise ModelError("There are fewer instruments than time-invariant variables.")
    a, b, v = np.where(ok[..., None], A, 0), np.where(ok[..., None], B, 0), np.where(ok, u, 0)
    Zz = np.einsum("nti,ntj->ij", b, b)
    G = np.einsum("nti,ntj->ij", b, a)
    if len(indep(b[ok])) < b.shape[-1] or np.linalg.matrix_rank(G) < G.shape[1]:
        raise ModelError("The time-invariant variables or their instruments are collinear.")
    W = np.linalg.inv(Zz)
    H = np.linalg.inv(G.T @ W @ G) @ G.T @ W
    c = H @ np.einsum("nti,nt->i", b, v)
    w = np.where(ok, v - a @ c, 0)
    g = np.einsum("nti,nt->ni", b, w)
    X = np.where(ok[..., None], X, 0)
    F = np.einsum("nti,ntk->ik", b, X)
    if drop is not None:
        F[:, drop] = 0
    psi = getattr(r, "psi", None)
    if psi is None:
        psi = np.zeros((len(g), len(r.b)))
        note = "First-stage sampling error enters through its variance only."
        V = H @ (g.T @ g + F @ r.V @ F.T) @ H.T
    else:
        if r.M is not None and r.M.cl is not None:
            g = r.M.grp(g)
        elif len(psi) != len(g):
            q = np.zeros((len(g), psi.shape[1]))
            q[r.prep.ok.any(1)] = psi
            psi = q
        note = None
        q = g - psi @ F.T
        V = H @ (q.T @ q) @ H.T
    return Res(list(zn) + ["Constant"], c, V, np.inf, n=int(ok.sum()), dropped=[], naive=Res(list(zn) + ["Constant"], c, H @ (g.T @ g) @ H.T, np.inf), note=note)


# ---------------------------------------------------------- common factors
def ahn_horenstein(X, kmax):
    """Number of factors by the eigenvalue and growth ratios."""
    T, N = X.shape
    w = np.sort(np.linalg.eigvalsh(X @ X.T / (N * T)))[::-1]
    m = min(T, N)
    kmax = min(kmax, m - 2)
    mock = w[:m].sum() / np.log(m)
    q = np.r_[mock, w[:kmax + 1]]
    er = q[:-1] / q[1:]
    V = np.array([w[k:].sum() for k in range(kmax + 3)])
    mu = np.log(1 + np.r_[mock / V[0], w[:kmax + 1] / np.maximum(V[1:kmax + 2], 1e-300)])
    gr = mu[:-1] / mu[1:]
    return max(int(np.argmax(er)), int(np.argmax(gr)))


def ivdf(df, y, x, p=1, xlags=None, zlags=1, kmax=4, inst=None, mean_group=False, effects="id", rx=None, ru=None):
    """Two-stage IV with instruments cleared of common factors (Norkute, Sarafidis, Yamagata and Cui 2021)."""
    inst = list(inst or x)
    cols = [y] + list(x) + inst
    P = Panel(df, cols)
    Y = P[y]
    R = [lagc(Y, l) for l in range(1, p + 1)]
    nm = [lagged(y, l) for l in range(1, p + 1)]
    for v in x:
        a, b = (xlags or {}).get(v, (0, 0))
        for l in range(a, b + 1):
            R.append(lagc(P[v], l)), nm.append(lagged(v, l))
    Zl = [np.stack([lagc(P[v], l) for v in inst], -1) for l in range(zlags + 1)]
    ok = np.isfinite(Y)
    for a in R:
        ok &= np.isfinite(a)
    for a in Zl:
        ok &= np.isfinite(a).all(-1)
    t = ok.any(0)
    u = ok[:, t].all(1)
    if u.sum() < 5:
        raise ModelError("The estimator needs a balanced panel: fewer than five units are complete in every period.")
    T, N = int(t.sum()), int(u.sum())
    f = lambda a: a[u][:, t]

    def prep(a):
        a = f(a)
        if effects in ("id", "two"):
            a = a - a.mean(1, keepdims=True)
        if effects == "two":
            a = a - a.mean(0, keepdims=True)
        return a
    Yb, Xb = prep(Y), np.stack([prep(a) for a in R], -1)
    Zb = [np.stack([prep(a[..., j]) for j in range(a.shape[-1])], -1) for a in Zl]
    k, kz = Xb.shape[-1], len(inst)
    if T <= (zlags + 1) * kz + k:
        raise ModelError("There are too few periods for this number of instruments.")

    def fac(M, r):
        w, V = np.linalg.eigh(M @ M.T)
        F = V[:, ::-1][:, :r] * np.sqrt(len(M))
        return F
    ann = lambda F: np.eye(T) - F @ np.linalg.pinv(F) if F.shape[1] else np.eye(T)
    nf, Fx = [], []
    for a in Zb:
        M = a.transpose(1, 0, 2).reshape(T, -1)
        r = (nf[0] if nf else ahn_horenstein(M, kmax)) if rx is None else rx
        nf.append(r)
        Fx.append(fac(M, r))
    M0 = ann(Fx[0])
    # instruments cleared of the factors of their own period block
    Z1 = np.concatenate([np.einsum("ts,nsj->ntj", ann(Fx[l]), a) for l, a in enumerate(Zb)], -1)
    Z1 = np.einsum("ts,nsj->ntj", M0, Z1)

    def tsls(Z, Xs, Ys):
        A, B, c = np.einsum("nti,ntj->ij", Z, Xs), np.einsum("nti,ntj->ij", Z, Z), np.einsum("nti,nt->i", Z, Ys)
        Bi = np.linalg.pinv(B, hermitian=True)
        H = np.linalg.inv(A.T @ Bi @ A)
        b = H @ A.T @ Bi @ c
        return b, A, Bi, H
    b1, A, Bi, H = tsls(Z1, Xb, Yb)
    U = (Yb - Xb @ b1).T
    rr = ahn_horenstein(U, kmax) if ru is None else ru
    Fu = fac(U, rr)
    Mu = ann(Fu)
    V1 = (lambda s: H @ A.T @ Bi @ (s.T @ s) @ Bi @ A @ H)(np.einsum("nti,nt->ni", Z1, Yb - Xb @ b1))
    Z2 = np.einsum("ts,nsj->ntj", Mu, Z1)
    first = Res(nm, b1, V1, np.inf, n=N * T, dropped=[])
    Xs, Ys = np.einsum("ts,nsj->ntj", Mu, Xb), Yb @ Mu
    if mean_group:
        B = []
        for i in range(N):
            z = Z2[i]
            Pz = z @ np.linalg.pinv(z)
            B.append(np.linalg.lstsq(Pz @ Xs[i], Pz @ Ys[i], rcond=None)[0])
        B = np.array(B)
        b = B.mean(0)
        V = np.cov(B.T).reshape(k, k) / N
        r = Res(nm, b, V, np.inf, n=N * T, dropped=[], units=B)
        r.J = None
    else:
        s = np.einsum("nti,nt->ni", Z2, (Yb - Xb @ tsls(Z2, Xs, Ys)[0]) @ Mu)
        A = np.einsum("nti,ntj->ij", Z2, Xs)
        c = np.einsum("nti,nt->i", Z2, Ys)
        W, rk = ginv(s.T @ s)
        V = np.linalg.inv(A.T @ W @ A)
        b = V @ A.T @ W @ c
        g = c - A @ b
        J = float(g @ W @ g)
        r = Res(nm, b, V, np.inf, n=N * T, dropped=[], units=None)
        r.J = (J, rk - k, float(stats.chi2.sf(J, rk - k)) if rk > k else np.nan)
    e = Yb - Xb @ r.b
    r.first, r.rx, r.ru, r.N, r.T, r.ylags = first, nf, rr, N, T, list(range(p))
    r.F = Fu
    r.ts = P.ts[t]
    E = np.full(Y.shape, np.nan)
    E[np.ix_(np.where(u)[0], np.where(t)[0])] = e @ Mu
    r.e, r.M, r.rho = E, None, float((e @ Fu @ np.linalg.pinv(Fu) * e).sum() / (e ** 2).sum()) if rr else 0.
    return r


def factorgmm(df, y, x, p=1, xlags=None, proxies=None, lags=None, xinst=None, steps="two", past=1):
    """GMM for short panels with common factors replaced by observed proxies (Juodis and Sarafidis 2022): the covariances between instruments and loadings are extra coefficients."""
    P = Panel(df, [y] + list(x))
    Y = P[y]
    R = [lagc(Y, l) for l in range(1, p + 1)]
    nm = [lagged(y, l) for l in range(1, p + 1)]
    for v in x:
        a, b = (xlags or {}).get(v, (0, 0))
        for l in range(a, b + 1):
            R.append(lagc(P[v], l)), nm.append(lagged(v, l))
    ok = np.isfinite(Y)
    for a in R:
        ok &= np.isfinite(a)
    ts = np.where(ok.any(0))[0]
    F = [np.ones(P.T)] + [np.nanmean(P[v], 0) for v in ([y] + list(x) if proxies is None else proxies)]
    base = F[1:]
    for l in range(1, past + 1):                   # lagged averages, for factors that also move the regressors with a delay
        F += [np.r_[np.full(l, np.nan), a[:-l]] for a in base]
    F = np.column_stack(F)
    ts = ts[np.isfinite(F[ts]).all(1)]
    F = F[ts]
    F = F[:, indep(np.column_stack([F[:, :1], (F[:, 1:] - F[:, 1:].mean(0)) / np.maximum(F[:, 1:].std(0), 1e-300)]))]
    r, T, N = F.shape[1], len(ts), P.N
    if T <= r:
        raise ModelError("There are more factor proxies than periods. Use fewer regressors as proxies.")
    F = F / np.sqrt((F ** 2).mean(0))
    lags, xinst = lags or (1, r + 2), xinst or (0, r + 1)
    blocks = [(Y, lags)] + [(P[v], xinst) for v in x]
    mom = []
    for Z, (a, b) in blocks:                       # instrument dated s, equations t with a <= t - s <= b
        for s in range(P.T):
            q = [(j, t) for j, t in enumerate(ts) if a <= t - s <= b]
            if len(q) > r:
                mom.append((Z[:, s], q))
    m = sum(len(q) for _, q in mom)
    k = len(nm) + r * len(mom)
    if not mom or m < k:
        raise ModelError("There are too few moments. Allow more lags of the instruments or use fewer factor proxies.")
    g, G = np.zeros((N, m)), np.zeros((N, m, k))
    c = 0
    for h, (z, q) in enumerate(mom):
        for j, t in q:
            o = ok[:, t] & np.isfinite(z)
            g[o, c] = z[o] * Y[o, t]
            for i, a in enumerate(R):
                G[o, c, i] = z[o] * a[o, t]
            G[o, c, len(nm) + h * r:len(nm) + (h + 1) * r] = F[j]
            c += 1
    keep = np.abs(g).sum(0) > 0
    g, G = g[:, keep], G[:, keep]
    Gs = G.sum(0)
    sc = np.maximum(np.sqrt((Gs ** 2).sum(0)), 1e-300)
    sg = np.sqrt((g ** 2).sum(0))
    W = np.diag(1 / sg ** 2)

    def sol(W):
        A = (Gs / sc).T @ W @ (Gs / sc)
        Ai = np.linalg.pinv(A, rcond=1e-12, hermitian=True)
        return Ai @ (Gs / sc).T @ W @ g.sum(0) / sc, Ai / np.outer(sc, sc)
    b, V1 = sol(W)
    e = g - G @ b
    S = e.T @ e
    V = V1 @ Gs.T @ W @ S @ W @ Gs @ V1
    J = None
    if steps == "two":
        if len(S) > N:
            raise ModelError(f"There are {len(S)} moments and {N} units. Reduce the lags or use one step.")
        W, rk = ginv(S)
        b, V2 = sol(W)
        gb = W @ (g - G @ b).sum(0)
        D = np.zeros((k, k))
        for i in range(k):
            D[:, i] = V2 @ Gs.T @ W @ (G[:, :, i].T @ (e @ gb) + e.T @ (G[:, :, i] @ gb))
        V = V2 + D @ V2 + V2 @ D.T + D @ V @ D.T
        h = float((g - G @ b).sum(0) @ gb)
        J = (h, rk - k, float(stats.chi2.sf(h, rk - k)) if rk > k else np.nan)
    q = len(nm)
    out = Res(nm, b[:q], V[:q, :q], np.inf, n=int(ok.sum()), dropped=[], J=J, moments=len(S), nuisance=k - q, proxies=r, N=int(ok.any(1).sum()))
    out.ylags, out.M = list(range(p)), None
    out.e = np.where(ok, Y - sum(b[i] * np.where(ok, a, 0) for i, a in enumerate(R)), np.nan)
    return out


def halves(df, fit, splits=5, seed=1, cb=None):
    """Split the units in two halves to remove the bias from many instruments: twice the full estimate minus the mean of the halves (Chen, Chernozhukov and Fernandez-Val 2019)."""
    r = fit(df)
    ids = np.unique(df["_id"])
    rng = np.random.default_rng(seed)
    out = []
    for s in range(splits):
        p = rng.permutation(ids)
        h = []
        for part in (p[:len(p) // 2], p[len(p) // 2:]):
            q = fit(df[df["_id"].isin(part)])
            if len(q.b) != len(r.b):
                raise ModelError("A half of the units does not identify the model. Collapse the instruments or restrict their lags.")
            h.append(q.b)
        out.append(2 * r.b - np.mean(h, 0))
        if cb:
            cb((s + 1) / splits)
    r.raw = r.b
    r.splits = np.array(out)
    r.b = r.splits.mean(0)
    return r
