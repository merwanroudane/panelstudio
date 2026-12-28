"""Panel quantile ARDL family: mean group, pooled mean group, fixed effects and common correlated effects at several quantiles.

Developed by Dr Merwan Roudane. Conventions of xtpqardl, xtcspqardl and xtpqcce.
"""
import math
import numpy as np
from .base import CHI2, NORM, ModelError, cd, mg, out, pval, syminv, wald
from .cce import Spec, _jac, longrun, path
from .nbx import jit
from .qreg import rq


def hs(n, tau, level=.95):
    """Hall and Sheather (1988) bandwidth."""
    z = NORM.ppf(tau)
    f = NORM.pdf(z)
    return min(n ** (-1 / 3) * NORM.ppf(.5 + level / 2) ** (2 / 3) * (1.5 * f ** 2 / (2 * z ** 2 + 1)) ** (1 / 3), .999 * min(tau, 1 - tau))


def qr(X, y, tau):
    s = np.sqrt((X ** 2).mean(0))
    s = np.where(s > 0, s, 1)
    m = max(np.std(y), 1e-12)
    return rq(np.ascontiguousarray(X / s), y / m, float(tau)) * m / s


def qvar(X, y, b, tau, vce="iid", cluster=None):
    """Covariance of one quantile regression: iid (fitted sparsity), kernel (Powell sandwich), cluster."""
    n = len(y)
    h = hs(n, tau)
    XX = X.T @ X
    if vce == "iid":
        s = X.mean(0) @ (qr(X, y, tau + h) - qr(X, y, tau - h)) / (2 * h)
        return tau * (1 - tau) * s ** 2 * syminv(XX)
    u = y - X @ b
    sc = min(u.std(), (np.quantile(u, .75) - np.quantile(u, .25)) / 1.34898) or u.std()
    c = max((NORM.ppf(tau + h) - NORM.ppf(tau - h)) * sc, 1e-10)
    D = syminv((X * NORM.pdf(u / c)[:, None] / c).T @ X)
    if cluster is None:
        return tau * (1 - tau) * D @ XX @ D
    g = X * (tau - (u < 0))[:, None]
    S = np.array([g[cluster == i].sum(0) for i in np.unique(cluster)])
    return D @ S.T @ S @ D * len(S) / (len(S) - 1)


def check(u, t):
    return float((u * (t - (u < 0))).sum())


class QPanel:
    """method: mg, pooled (inverse-variance), pmg (common long run, csecm only), dfe (common slopes, unit intercepts)."""

    def __init__(self, s, taus, method="mg", vce="iid", lr="units", cb=None):
        self.s, self.taus, self.method, self.vce = s, list(taus), method, vce
        self.names, self.model, self.N, self.xn = s.names, s.model, len(s.use), s.xn
        K, Q, N = s.K, len(taus), self.N
        L = lambda b: longrun(s.role, b, s.xn, s.model)
        self.lrn = (["Adjustment"] if s.model in ("csardl", "dcce", "csecm") else []) + s.xn
        self.warn = [f"{len(s.drop)} unit(s) have too few periods for this specification and were left out."] if len(s.drop) else []
        D = [s.unit(i) for i in s.use]
        self.Bi, self.Vi = np.empty((N, Q, K)), np.empty((N, Q, K, K))
        self.U = np.full((Q, s.T, s.N), np.nan)
        rho = np.zeros((Q, 2))
        for i, (y, X, W, m) in enumerate(D):
            Z = np.column_stack([X, W])
            for t, a in enumerate(taus):
                b = qr(Z, y, a)
                self.Bi[i, t] = b[:K]
                self.Vi[i, t] = qvar(Z, y, b, a, vce)[:K, :K]
                u = y - Z @ b
                self.U[t, m, s.use[i]] = u
                rho[t] += check(u, a), check(y - np.quantile(y, a, method="inverted_cdf"), a)
            if cb:
                cb((i + 1) / N)
        self.r1 = 1 - rho[:, 0] / rho[:, 1]
        self.LRi = np.array([[L(b) for b in B] for B in self.Bi])
        nl = self.LRi.shape[2]
        J = np.array([[_jac(L, b) for b in B] for B in self.Bi])
        VL = np.einsum("itab,itbc,itdc->itad", J, self.Vi, J)
        self.SLi, self.SEi = np.sqrt(np.maximum(np.diagonal(VL, axis1=2, axis2=3), 0)), np.sqrt(np.maximum(np.diagonal(self.Vi, axis1=2, axis2=3), 0))
        if method == "mg":
            b, V = mg(self.Bi.reshape(N, -1))
            l, Vl = mg(self.LRi.reshape(N, -1)) if lr == "units" else self._delta(b, V, L, Q, K)
        elif method == "pooled":
            b, V = self._pool(self.Bi, self.Vi)
            l, Vl = self._delta(b, V, L, Q, K)
        elif method == "dfe":
            b, V = self._dfe(D, taus)
            l, Vl = self._delta(b, V, L, Q, K)
        else:
            if s.model != "csecm":
                raise ModelError("The pooled mean group form needs the error-correction model.")
            lv = [j for j, r in enumerate(s.role) if r[0] == "lev"]
            sr = [j for j, r in enumerate(s.role) if r[0] in ("dy", "dx", "z")]
            th, Vt = self._pool(self.LRi[:, :, 1:], VL[:, :, 1:, 1:])
            th2 = th.reshape(Q, -1)
            B = np.zeros((N, Q, K))
            for i, (y, X, W, m) in enumerate(D):
                for t, a in enumerate(taus):
                    Z = np.column_stack([X[:, 0] - X[:, lv] @ th2[t], X[:, sr], W])
                    c = qr(Z, y, a)
                    B[i, t, 0], B[i, t, sr], B[i, t, lv] = c[0], c[1:1 + len(sr)], -c[0] * th2[t]
                    self.U[t, m, s.use[i]] = y - Z @ c
            self.Bi, self.LRfree = B, self.LRi
            b, V = mg(B.reshape(N, -1))
            l, Vl = np.zeros((Q, nl)), np.zeros((Q * nl, Q * nl))
            l[:, 0], l[:, 1:] = B[:, :, 0].mean(0), th2
            ia, it = np.arange(Q) * nl, np.array([t * nl + j for t in range(Q) for j in range(1, nl)])
            Vl[np.ix_(ia, ia)], Vl[np.ix_(it, it)] = mg(B[:, :, 0])[1], Vt
            l = l.ravel()
            self.LRi = np.dstack([B[:, :, 0], np.tile(th2, (N, 1, 1))])
            f, e = self.LRfree[:, :, 1:], None
            m, Vm = mg(f.reshape(N, -1))
            self.haus = []
            nx = nl - 1
            for t in range(Q):
                j = slice(t * nx, (t + 1) * nx)
                inv = syminv(np.array([syminv(v) for v in VL[:, t, 1:, 1:]]).sum(0))
                d, C = m[j] - th2[t], Vm[j, j] - inv
                h = float(d @ syminv(C) @ d)
                self.haus.append([h, nx, CHI2.sf(h, nx) if h >= 0 else np.nan])
        self.b, self.V = b.reshape(Q, K), V
        self.b_lr, self.V_lr = l.reshape(Q, nl), Vl
        self.se, self.se_lr = np.sqrt(np.maximum(np.diag(V), 0)).reshape(Q, K), np.sqrt(np.maximum(np.diag(Vl), 0)).reshape(Q, nl)
        self.cd = np.array([cd(u) for u in self.U])
        self.n = int(s.Ti[s.use].sum())
        self.Tr = (int(s.Ti[s.use].min()), s.Ti[s.use].mean(), int(s.Ti[s.use].max()))
        if self.lrn[0] == "Adjustment":
            self.conv = ((self.LRi[:, :, 0] < 0) & (self.LRi[:, :, 0] > -2)).mean(0)

    @staticmethod
    def _delta(b, V, L, Q, K):
        J = [_jac(L, a) for a in b.reshape(Q, K)]
        n = J[0].shape[0]
        G = np.zeros((Q * n, Q * K))
        for t in range(Q):
            G[t * n:(t + 1) * n, t * K:(t + 1) * K] = J[t]
        return np.concatenate([L(a) for a in b.reshape(Q, K)]), G @ V @ G.T

    @staticmethod
    def _pool(B, V):
        """Inverse-variance pooling at each quantile with the dispersion-robust covariance across quantiles."""
        N, Q, K = B.shape
        W = np.array([[syminv(v) for v in a] for a in V])
        P = np.array([syminv(w) for w in W.sum(0)])
        b = np.einsum("tab,itbc,itc->ta", P, W, B)
        g = np.einsum("tab,itbc,itc->ita", P, W, B - B.mean(0)).reshape(N, -1)
        return b.ravel(), g.T @ g * N / (N - 1)

    def _dfe(self, D, taus):
        s, K, N = self.s, self.s.K, len(D)
        kw = s.Kw - 1 if s.wn and s.wn[-1] == "constant" else s.Kw
        n = sum(len(d[0]) for d in D)
        if N > 150 or n * (N + K + kw) > 6e6:
            raise ModelError("The fixed-effects quantile estimator uses one dummy per unit and is limited to 150 units. Use the mean group or pooled estimator.")
        g = np.concatenate([[i] * len(d[0]) for i, d in enumerate(D)])
        y = np.concatenate([d[0] for d in D])
        Z = np.column_stack([np.vstack([d[1] for d in D]), np.vstack([d[2][:, :kw] for d in D]), (g[:, None] == np.arange(N)).astype(float)])
        k, Q = Z.shape[1], len(taus)
        B, S, P = [], [], []
        for t, a in enumerate(taus):
            b = qr(Z, y, a)
            u = y - Z @ b
            h = hs(n, a)
            sc = min(u.std(), (np.quantile(u, .75) - np.quantile(u, .25)) / 1.34898)
            c = max((NORM.ppf(a + h) - NORM.ppf(a - h)) * sc, 1e-10)
            f = NORM.pdf(u / c) / c
            # partial out the dummies with density weights
            w = f + 1e-12 * f.max()
            A = Z[:, :K + kw]
            A = A - np.array([np.average(A[g == i], axis=0, weights=w[g == i]) for i in range(N)])[g]
            G = syminv((A * w[:, None]).T @ A)
            e = A * (a - (u < 0))[:, None]
            S.append(np.array([e[g == i].sum(0) for i in range(N)]) @ G)
            B.append(b[:K])
            for i, d in enumerate(D):
                self.U[t, d[3], s.use[i]] = u[g == i]
        M = np.hstack([a[:, :K] for a in S])
        return np.concatenate(B), M.T @ M * N / (N - 1)

    # ---------------------------------------------------------------- tests
    def _r(self, j, n, base=None):
        """Restrictions: coefficient j equal over the quantiles."""
        Q = len(self.taus)
        R = np.zeros((Q - 1, Q * n))
        for t in range(Q - 1):
            R[t, t * n + j], R[t, (t + 1) * n + j] = 1, -1
        return R

    def equality(self):
        """Equality over the quantiles for each long-run and each short-run coefficient, and jointly."""
        o, nl, K = [], len(self.lrn), len(self.names)
        if len(self.taus) < 2:
            return o
        for j, v in enumerate(self.lrn):
            o.append(["Long run", v, *wald(self._r(j, nl), self.b_lr.ravel(), self.V_lr)])
        a = [j for j, v in enumerate(self.lrn) if v != "Adjustment"]
        if len(a) > 1:
            o.append(["Long run", "all regressors", *wald(np.vstack([self._r(j, nl) for j in a]), self.b_lr.ravel(), self.V_lr)])
        for j, v in enumerate(self.names):
            if not (self.method == "pmg" and self.s.role[j][0] == "lev"):
                o.append(["Coefficient", v, *wald(self._r(j, K), self.b.ravel(), self.V)])
        return o

    def symmetry(self):
        """Newey and Powell (1987): b(tau) + b(1 - tau) = 2 b(0.5)."""
        T = np.round(self.taus, 6)
        if .5 not in T:
            return []
        c, nl, o = int(np.flatnonzero(T == .5)[0]), len(self.lrn), []
        prs = [(i, int(np.flatnonzero(T == np.round(1 - a, 6))[0])) for i, a in enumerate(T) if a < .5 and np.round(1 - a, 6) in T]
        for i, k in prs:
            R = np.zeros((nl, len(T) * nl))
            for j in range(nl):
                R[j, i * nl + j], R[j, k * nl + j], R[j, c * nl + j] = 1, 1, -2
            for j, v in enumerate(self.lrn):
                o.append([f"{T[i]:g} / {T[k]:g}", v, *wald(R[j], self.b_lr.ravel(), self.V_lr)])
        return o

    def asymmetry(self):
        """Positive against negative partial sums at each quantile."""
        o, nl = [], len(self.lrn)
        for v in self.s.asym:
            i, k = self.lrn.index(v + "+"), self.lrn.index(v + "−")
            for t, a in enumerate(self.taus):
                R = np.zeros(len(self.taus) * nl)
                R[t * nl + i], R[t * nl + k] = 1, -1
                o.append([v, a, self.b_lr[t, i], self.b_lr[t, k], *wald(R, self.b_lr.ravel(), self.V_lr)])
        return o

    def swamy(self):
        """Slope homogeneity at each quantile (Galvao, Juhl, Montes-Rojas and Olmo 2017): S, df, p, standardised statistic, p."""
        o, (N, Q, K) = [], self.Vi.shape[:3]
        if self.method == "pmg":
            return o
        for t in range(Q):
            W = np.array([syminv(v) for v in self.Vi[:, t]])
            b = syminv(W.sum(0)) @ np.einsum("iab,ib->a", W, self.Bi[:, t])
            d = self.Bi[:, t] - b
            S = float(np.einsum("ia,iab,ib->", d, W, d))
            z = np.sqrt(N) * (S / N - K) / np.sqrt(2 * K)
            o.append([self.taus[t], S, (N - 1) * K, CHI2.sf(S, (N - 1) * K), z, NORM.sf(z)])
        return o

    def multipliers(self, t, H=20, level=95, reps=500, seed=1):
        """Cumulative multipliers at quantile number t."""
        K = len(self.names)
        b, V = self.b[t], self.V[t * K:(t + 1) * K, t * K:(t + 1) * K]
        r = np.random.default_rng(seed)
        e, Q = np.linalg.eigh((V + V.T) / 2)
        D = b + (r.normal(size=(reps, K)) * np.sqrt(np.maximum(e, 0))) @ Q.T
        c = [50 - level / 2, 50 + level / 2]
        return {v: (path(self.s, b, H, v), *np.percentile([path(self.s, a, H, v) for a in D], c, 0)) for v in self.s.xn}


# ---------------------------------------------- convolution-smoothed estimator
@jit
def _csnewton(y, W, tau, h, b, XX):
    """Damped Newton steps on the smoothed check function (convex, so the minimum is global)."""
    n, m = W.shape
    r2, r2p = np.sqrt(2.), np.sqrt(2 * np.pi)

    def Q(u):
        s = 0.
        for i in range(n):
            z = u[i] / h
            s += u[i] * (tau - .5 * math.erfc(z / r2)) + h * np.exp(-.5 * z * z) / r2p
        return s
    R = 0.
    for j in range(m):
        R += 1e-6 * XX[j, j] / m
    u = y - W @ b
    f = Q(u)
    for _ in range(300):
        g, H = np.zeros(m), np.zeros((m, m))
        for i in range(n):
            z = u[i] / h
            c, w = tau - .5 * math.erfc(z / r2), np.exp(-.5 * z * z) / r2p / h
            for j in range(m):
                g[j] += W[i, j] * c
                for l in range(m):
                    H[j, l] += w * W[i, j] * W[i, l]
        for j in range(m):
            H[j, j] += R
        d = np.linalg.solve(H, g)
        if np.abs(d).max() < 1e-9:
            break
        a, wd, gd = 1., W @ d, (g * d).sum()
        ok = False
        while a > 1e-8:
            v = u - a * wd
            fn = Q(v)
            if fn <= f - 1e-4 * a * gd:
                ok = True
                break
            a /= 2
        if not ok:
            break
        b, u, f = b + a * d, v, fn
    return b


def _csfit(y, W, tau, h):
    XX = W.T @ W
    return _csnewton(np.ascontiguousarray(y), np.ascontiguousarray(W), float(tau), float(h), syminv(XX) @ W.T @ y, XX)


def csqr(df, y, xs, taus, crlags=0, bc=True, c0=.5, bw=None, J=11, trend=False, asym=(), k=0., cb=None):
    """Smoothed quantile CCE mean group with the two-step bias correction (Zhang and Su 2026)."""
    s = Spec(df, y, xs, "cce", crlags=crlags, trend=trend, asym=asym, k=k)
    D = [s.unit(i) for i in s.use]
    K, m = s.K, s.K + s.Kw
    cut = np.quantile(np.flatnonzero(s.ok.any(1)), .5, method="inverted_cdf")
    q = lambda a, p: np.sort(a)[max(int(np.ceil(p * len(a))) - 1, 0)]

    def data(half=None):
        o = []
        for (yi, X, W, ok) in D:
            j = np.flatnonzero(ok)
            a = slice(None) if half is None else j <= cut if half == 0 else j > cut
            if len(yi[a]) >= m + 3:
                o.append((yi[a], np.column_stack([X, W])[a]))
        return o

    def fit(S, tau, h):
        return np.array([_csfit(yi, Z, tau, h)[:K] for yi, Z in S])

    def band(S, tau):
        T = np.mean([len(a[0]) for a in S])
        r = np.concatenate([yi - Z @ (syminv(Z.T @ Z) @ Z.T @ yi) for yi, Z in S])
        h = c0 * r.std(ddof=1) * T ** (-7 / 24)
        r = np.concatenate([yi - Z @ _csfit(yi, Z, tau, h) for yi, Z in S])
        a = min(r.std(ddof=1), max((q(r, .75) - q(r, .25)) / 1.34898, 1e-12))
        return c0 * a * T ** (-7 / 24)
    cc = .5 + .1 * np.arange(J)
    s2, s4 = (cc ** 2).sum(), (cc ** 4).sum()
    g = (s4 - s2 * cc ** 2) / (J * s4 - s2 ** 2)

    def smooth(S, tau, h):
        return sum(a * fit(S, tau, c * h).mean(0) for a, c in zip(g, cc))
    A, H = data(), [data(0), data(1)]
    if bc and min(map(len, H)) < 2:
        raise ModelError(f"The bias correction splits the sample in two halves, and each half needs at least {m + 3} periods per unit. Switch the correction off or use fewer cross-section average lags.")
    b0, b1, se, hh, Bi, V = [], [], [], [], [], []
    U = np.full((len(taus), s.T, s.N), np.nan)
    for t, tau in enumerate(taus):
        h = bw or band(A, tau)
        B = fit(A, tau, h)
        e = B.mean(0)
        c = 2 * smooth(A, tau, h) - .5 * sum(smooth(S, tau, band(S, tau)) for S in H) if bc else e
        d = B - c
        O = d.T @ d / len(B) ** 2
        b0.append(e), b1.append(c), se.append(np.sqrt(np.diag(O))), hh.append(h), Bi.append(B), V.append(O)
        for i, (yi, Z), a in zip(s.use, A, D):
            U[t, np.flatnonzero(a[3]), i] = yi - Z @ _csfit(yi, Z, tau, h)
        if cb:
            cb((t + 1) / len(taus))
    return dict(taus=list(taus), names=s.names, raw=np.array(b0), b=np.array(b1), se=np.array(se), h=hh, Bi=np.array(Bi).transpose(1, 0, 2), V=V, ids=s.ids[s.use], U=U, uid=s.ids, ut=s.t, N=len(A), n=sum(len(a[0]) for a in A), T=int(np.median([len(a[0]) for a in A])))


def ecm2(df, y, xs, taus, p=1, q=1, crlags=3, reps=100, seed=1, cb=None):
    """Two-step quantile error-correction model: pooled long run with cross-section averages, then unit-by-unit adjustment."""
    from .base import cube, diff, lag
    s = Spec(df, y, xs, "cce", crlags=crlags)
    D = [s.unit(i) for i in s.use]
    K, N, Q = s.K, len(D), len(taus)
    r = np.random.default_rng(seed)
    dr = [r.integers(0, N, N) for _ in range(reps)]
    Z = [np.column_stack([a[1], a[2]]) for a in D]

    def level(w, a):
        """Pooled quantile regression after removing unit effects estimated at the mean (Canay 2011)."""
        yy, ZZ = [D[j][0] for j in w], [Z[j] for j in w]
        c = np.linalg.lstsq(np.vstack([z - z.mean(0) for z in ZZ]), np.concatenate([v - v.mean() for v in yy]), rcond=1e-10)[0]
        e = [(v - z @ c).mean() for v, z in zip(yy, ZZ)]
        e = np.array(e) - np.mean(e)
        return qr(np.vstack(ZZ), np.concatenate([v - f for v, f in zip(yy, e)]), a), e
    L, V, B, SR = np.empty((Q, K)), np.empty((Q, K, K)), [], None
    A, _, _ = cube(df, [y] + list(xs))
    dy, dx = diff(A[y]), [diff(A[v]) for v in xs]
    nm = ["Adjustment"] + [f"ΔL{l}.{y}" if l > 1 else f"ΔL.{y}" for l in range(1, p)] + [("Δ" if l == 0 else f"ΔL{l}." if l > 1 else "ΔL.") + v for v in xs for l in range(q)]
    Bi = np.full((N, Q, len(nm)), np.nan)
    U = np.full((Q, s.T, s.N), np.nan)
    for t, a in enumerate(taus):
        b, fe = level(range(N), a)
        L[t] = b[:K]
        bs = np.array([level(w, a)[0][:K] for w in dr])
        V[t] = np.cov(bs.T).reshape(K, K)
        E = np.full((s.T, s.N), np.nan)
        for i, d, f in zip(s.use, D, fe):
            E[d[3], i] = d[0] - f - np.column_stack([d[1], d[2]]) @ b
        R = [lag(E)] + [lag(dy, l) for l in range(1, p)] + [lag(v, l) for v in dx for l in range(q)]
        for c, i in enumerate(s.use):
            X = np.column_stack([v[:, i] for v in R] + [np.ones(s.T)])
            m = np.isfinite(X).all(1) & np.isfinite(dy[:, i])
            if m.sum() >= X.shape[1] + 4:
                g = qr(X[m], dy[m, i], a)
                Bi[c, t] = g[:-1]
                U[t, np.flatnonzero(m), i] = dy[m, i] - X[m] @ g
        if cb:
            cb((t + 1) / Q)
    ok = np.isfinite(Bi).all((1, 2))
    if ok.sum() < 2:
        raise ModelError("Too few periods per unit for the second step.")
    b, Vb = mg(Bi[ok].reshape(ok.sum(), -1))
    return dict(taus=list(taus), xs=s.names, lr=L, lrse=np.sqrt(np.array([np.diag(v) for v in V])), V=V, names=nm, b=b.reshape(Q, -1), se=np.sqrt(np.diag(Vb)).reshape(Q, -1), Bi=Bi, U=U, uid=s.ids, ut=s.t, ids=s.ids[s.use], N=int(ok.sum()), n=sum(len(d[0]) for d in D))
