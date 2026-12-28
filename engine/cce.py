"""Estimators with common correlated effects: CS-ARDL, CS-DL, CS-ECM, dynamic and static CCE, AMG, and CCE with breaks.

Developed by Dr Merwan Roudane. Conventions of xtdcce2 (Ditzen), xtmg (Eberhardt) and xtkpybreak.
"""
import itertools
import numpy as np
import pandas as pd
from .base import CHI2, NORM, Fit, ModelError, cd, csmean, cube, diff, fourier, lag, mg, out, posneg, pval, robust_mg, stack, syminv, wald

MODELS = {"csardl": "CS-ARDL", "csdl": "CS-DL", "csecm": "CS-ECM", "dcce": "Dynamic CCE", "cce": "Static CCE"}


def _name(v, l, d=False):
    b = f"Δ{v}" if d else v
    return b if l == 0 else f"L.{b}" if l == 1 else f"L{l}.{b}"


def _recmean(a):
    """Deviation from the mean of the earlier values (recursive mean adjustment)."""
    m = np.isfinite(a)
    s, n = np.cumsum(np.where(m, a, 0), 0), np.cumsum(m, 0)
    with np.errstate(all="ignore"):
        q = lag(np.where(n > 0, s / n, np.nan))
    return a - q


class Spec:
    """Regression design: y, regressors (T x N x K), partialled-out terms (cross-section averages, constant, trend, Fourier)."""

    def __init__(self, df, y, xs, model="csardl", p=1, q=1, asym=(), csa=None, crlags=3, trend=False, const=True, k=0., full=False, recursive=False, extra=(), nocsa=False, scalar_y0=True, current=True,
                 group=None, whole=None, endog=(), inst=(), instlags=(), rcce=None, rscale=False):
        """group: variable that defines the clusters of the averages. whole: {variable: averages by period code} from a larger panel.
        endog, inst, instlags: regressors to instrument, outside instruments, lags of the regressors used as instruments.
        rcce: number of regularised averages, or "er" / "gr" (static model). trend and const may be "common"."""
        A, self.ids, self.t = cube(df, [y] + list(xs) + list(csa or []) + list(extra) + ([group] if group else []) + list(inst))
        T, N = A[y].shape
        self.T, self.N, self.y, self.xs, self.model, self.asym = T, N, y, list(xs), model, [a for a in xs if a in asym]
        q = [int(q)] * len(xs) if np.isscalar(q) else [int(a) for a in q]
        lev, qv = {}, []
        for x, b in zip(xs, q):
            if x in self.asym:
                lev[x + "+"], lev[x + "−"] = posneg(A[x])
                qv += [b, b]
            else:
                lev[x] = A[x]
                qv.append(b)
        self.xn, self.p, self.q = list(lev), int(p), qv
        Y = self.Y0 = A[y]
        nm, C, self.role = [], [], []

        def add(n, a, r):
            nm.append(n), C.append(a), self.role.append(r)
        dep = Y
        if model in ("csardl", "dcce"):
            for l in range(1, self.p + 1):
                add(_name(y, l), lag(Y, l), ("y", l))
            for v, b in zip(lev, qv):
                for l in range(b + 1):
                    add(_name(v, l), lag(lev[v], l), ("x", v, l))
        elif model == "csecm":
            dep = diff(Y)
            add(_name(y, 1), lag(Y), ("ec",))
            for v in lev:
                add(_name(v, 0 if current else 1), lev[v] if current else lag(lev[v]), ("lev", v))
            for l in range(1, self.p):
                add(_name(y, l, True), lag(diff(Y), l), ("dy", l))
            for v, b in zip(lev, qv):
                for l in range(b):
                    add(_name(v, l, True), lag(diff(lev[v]), l), ("dx", v, l))
        elif model == "csdl":
            for v in lev:
                add(v, lev[v], ("lev", v))
            for v, b in zip(lev, qv):
                for l in range(b):
                    add(_name(v, l, True), lag(diff(lev[v]), l), ("dx", v, l))
        else:
            for v in lev:
                add(v, lev[v], ("lev", v))
        for v in extra:
            add(v, A[v], ("z", v))
        if trend == "common":
            add("trend", np.repeat(np.arange(1., T + 1)[:, None], N, 1), ("z", "trend"))
        if const == "common":
            add("constant", np.ones((T, N)), ("z", "constant"))
        self.args = dict(y=y, xs=list(xs), model=model, p=p, q=q, asym=tuple(asym), csa=csa, crlags=crlags, trend=trend, const=const, k=k, full=full, recursive=recursive, extra=tuple(extra), nocsa=nocsa,
                         scalar_y0=scalar_y0, current=current, group=group, whole=whole, endog=tuple(endog), inst=tuple(inst), instlags=tuple(instlags), rcce=rcce, rscale=rscale)
        X = stack(C, T, N)
        if recursive:
            dep = _recmean(dep)
            X = np.stack([_recmean(X[:, :, j]) for j in range(X.shape[2])], 2)
        self.iv, self.Z = [], None
        if endog:
            self.iv = [j for j, r in enumerate(self.role) if (r[0] == "lev" and r[1] in endog and (model != "csecm" or current)) or (r[0] in ("x", "dx") and r[1] in endog and r[2] == 0)]
            I, self.zn = [], []
            for v in inst:
                I.append(A[v])
                self.zn.append(v)
            for v in endog:
                for l in instlags:
                    I.append(lag(lev[v], l))
                    self.zn.append(_name(v, l))
            nz = len(I)
            ex = [j for j in range(X.shape[2]) if j not in self.iv]
            if nz < len(self.iv):
                raise ModelError(f"{len(self.iv)} terms are endogenous ({', '.join(nm[j] for j in self.iv)}) but there are only {nz} instruments. Add instruments or more lags.")
            Z = np.concatenate([X[:, :, ex], stack([_recmean(a) for a in I] if recursive else I, T, N)], 2)
            self.Z, self.over = Z, nz - len(self.iv)
        ok = np.isfinite(dep) & np.isfinite(X).all(2) & (np.isfinite(self.Z).all(2) if self.iv else True)
        src = {y: Y} | lev if csa is None else {v: A[v] for v in csa}
        cl = {}
        W, self.wn = [], []
        if not nocsa:
            for v, a in src.items():
                a = _recmean(a) if recursive else a
                if whole is not None:
                    m = np.repeat(np.array([whole[v].get(int(c), np.nan) for c in self.t])[:, None], N, 1)
                elif group:
                    m = np.full((T, N), np.nan)
                    with np.errstate(all="ignore"):
                        for g in np.unique(A[group][np.isfinite(A[group])]):
                            b = np.where((A[group] == g) & (True if full else ok), a, np.nan)
                            c = np.isfinite(b).sum(1)
                            m = np.where(A[group] == g, np.where(c > 0, np.nansum(b, 1) / np.maximum(c, 1), np.nan)[:, None], m)
                else:
                    m = csmean(a, None if full else ok)
                if not full and whole is None:
                    m = np.where(ok.any(1)[:, None], m, np.nan)
                L = crlags if np.isscalar(crlags) else crlags.get(v, max(crlags.values()))
                if model == "csdl" and v == y and scalar_y0:
                    L = 0
                for l in range(int(L) + 1):
                    W.append(lag(m, l))
                    self.wn.append("mean " + v if l == 0 else f"L{l}.mean {v}")
        self.nr = None
        if rcce and W:
            if model != "cce" or group:
                raise ModelError("The regularised averages are defined for the static CCE model with averages over all units.")
            r = np.flatnonzero(ok.any(1))
            M = np.stack([w[r].max(1) if whole is not None else np.nanmax(np.where(ok[r], w[r], np.nan), 1) for w in W], 1)
            G, self.nr, _ = regularise(M, rcce, np.stack([a for a in src.values()], 2)[r] if rscale else None, ok[r], bool(const))
            W, self.wn = [], []
            for j in range(self.nr):
                w = np.full((T, N), np.nan)
                w[r] = G[:, [j]]
                W.append(w)
                self.wn.append(f"component {j + 1}")
        if k:
            s, c = fourier(T, N, k)
            W += [s, c]
            self.wn += ["sin", "cos"]
        if trend and trend != "common":
            W.append(np.repeat(np.arange(1., T + 1)[:, None], N, 1))
            self.wn.append("trend")
        if const and const != "common":
            W.append(np.ones((T, N)))
            self.wn.append("constant")
        self.current, self.const_unit = current, int(bool(const) and const != "common")
        self.dep, self.X, self.W, self.names, self.lev = dep, X, stack(W, T, N), nm, lev
        self.ok = ok & np.isfinite(self.W).all(2)
        self.K, self.Kw = X.shape[2], self.W.shape[2]
        self.Ti = self.ok.sum(0)
        need = self.K + self.Kw + 2
        self.need = need
        self.use = np.flatnonzero(self.Ti >= need)
        self.drop = np.flatnonzero(self.Ti < need)
        if len(self.use) < 2:
            raise ModelError(f"Each unit needs at least {need} usable periods for this specification ({self.K} regressors and {self.Kw} cross-section averages and deterministic terms); the median unit has {int(np.median(self.Ti))}. "
                             "Use fewer lags or fewer cross-section averages.")

    def unit(self, i, half=None):
        m = self.ok[:, i].copy()
        if half is not None:
            j = np.flatnonzero(self.ok.any(1))
            c = (j[0] + j[-1]) // 2
            m &= np.arange(self.T) <= c if half == 0 else np.arange(self.T) > c
        return self.dep[m, i], self.X[m, i], self.W[m, i], m


def nfactors(X, kmax, stand=5, extra=False, seed=1):
    """Number of factors by the eigenvalue ratio and the growth ratio (Ahn and Horenstein 2013). stand = 5: demeaned over both
    dimensions and scaled, as in xtnumfac. extra: adds a zero-mean column (Juodis 2022, remark 6)."""
    X = np.asarray(X, float)
    if stand in (4, 5):
        X = X - X.mean(0) - X.mean(1)[:, None] + X.mean()
    elif stand in (2, 3):
        X = X - X.mean(0)
    if stand in (3, 5):
        X = X / np.where(X.std(0) > 1e-12, X.std(0), 1)
    T = len(X)

    def one(X):
        N, m = X.shape[1], min(X.shape)
        mu = np.maximum(np.linalg.svd(X, compute_uv=False) ** 2 / (N * T), 1e-300)
        km = min(kmax, m - 1)
        V = np.array([mu[j:].sum() for j in range(m)] + [1e-300])
        mock = (X ** 2).mean() / np.log(m)
        ev = np.r_[mock, mu[:km + 1]]
        er = ev[:-1] / ev[1:]
        g = np.r_[mock, [mu[j] / max(V[j + 1], 1e-300) for j in range(km + 1)]]
        return int(er.argmax()), int((np.log1p(g[:-1]) / np.log1p(g[1:])).argmax())
    if not extra:
        return one(X)
    rg = np.random.default_rng(seed)
    D = np.array([one(np.column_stack([X, X.sum(1) * rg.choice([-1., 1.], T) / X.shape[1]])) for _ in range(99)])
    return tuple(int(np.bincount(d).argmax()) for d in D.T)                    # most frequent choice over the random signs


def regularise(M, how, raw=None, ok=None, demean=True):
    """Principal components of the averages M (T x m) (Juodis 2022). how: er, gr or a number. raw: data (T x N x m) to scale with."""
    F = M - M.mean(0) if demean else M
    if raw is not None:
        g = ok & np.isfinite(raw).all(2)
        D = raw - M[:, None, :]
        if demean:
            D = D - np.nansum(np.where(g[..., None], D, 0), 0) / np.maximum(g.sum(0), 1)[None, :, None]
        D = D[g]
        e, Q = np.linalg.eigh(D.T @ D / len(D))
        F = F @ (Q / np.sqrt(np.maximum(e, 1e-12 * e.max()))) @ Q.T
    m = M.shape[1]
    n = nfactors(F, m, extra=True)
    r = int(how) if how not in ("er", "gr") else n[how == "gr"]
    r = min(max(r, 1), m if how not in ("er", "gr") else max(m - 1, 1))
    U, s, _ = np.linalg.svd(F, full_matrices=False)
    return np.sqrt(len(F)) * U[:, :r], r, dict(n=n, share=s ** 2 / (s ** 2).sum())


def longrun(role, b, xn, model):
    """Long-run coefficients of one coefficient vector: adjustment first, then one effect per regressor."""
    if model in ("csardl", "dcce"):
        a = 1 - sum(b[j] for j, r in enumerate(role) if r[0] == "y")
        return np.r_[-a, [sum(b[j] for j, r in enumerate(role) if r[0] == "x" and r[1] == v) / a for v in xn]]
    if model == "csecm":
        a = b[0]
        return np.r_[a, [-b[j] / a for j, r in enumerate(role) if r[0] == "lev"]]
    return np.r_[[b[j] for j, r in enumerate(role) if r[0] == "lev"]]


def _jac(f, b, h=1e-6):
    b = np.asarray(b, float)
    f0 = f(b)
    J = np.empty((len(f0), len(b)))
    for j in range(len(b)):
        e = h * max(1, abs(b[j]))
        u, d = b.copy(), b.copy()
        u[j] += e
        d[j] -= e
        J[:, j] = (f(u) - f(d)) / (2 * e)
    return J


def path(d, b, H, v):
    """Cumulative response of y to a permanent unit increase of v (a unit fall for a negative partial sum)."""
    r, s = d.role, -1. if v.endswith("−") else 1.
    y = np.zeros(H + 1)
    with np.errstate(all="ignore"):
        if d.model in ("csardl", "dcce"):
            f = {a[1]: b[j] for j, a in enumerate(r) if a[0] == "y"}
            g = {a[2]: b[j] for j, a in enumerate(r) if a[0] == "x" and a[1] == v}
            for h in range(H + 1):
                y[h] = sum(c * y[h - l] for l, c in f.items() if h >= l) + s * sum(c for l, c in g.items() if l <= h)
        elif d.model == "csecm":
            ph, t = b[0], b[[j for j, a in enumerate(r) if a == ("lev", v)][0]]
            f = {a[1]: b[j] for j, a in enumerate(r) if a[0] == "dy"}
            g = {a[2]: b[j] for j, a in enumerate(r) if a[0] == "dx" and a[1] == v}
            dy = np.zeros(H + 1)
            for h in range(H + 1):
                dy[h] = ph * (y[h - 1] if h else 0) + s * t * (d.current or h >= 1) + sum(c * dy[h - l] for l, c in f.items() if h >= l) + s * g.get(h, 0.)
                y[h] = (y[h - 1] if h else 0) + dy[h]
        else:
            t = b[[j for j, a in enumerate(r) if a == ("lev", v)][0]]
            g = {a[2]: b[j] for j, a in enumerate(r) if a[0] == "dx" and a[1] == v}
            y[:] = [s * (t + g.get(h, 0.)) for h in range(H + 1)]
    return np.clip(y, -1e12, 1e12)


class CCE:
    def __init__(self, s, pooled=False, jack=False, vce="np", robust=False, pool=()):
        """pooled: all coefficients are equal over the units. pool: numbers of the columns with equal coefficients (the others vary)."""
        com = [j for j, r in enumerate(s.role) if r in (("z", "trend"), ("z", "constant"))]
        pool = sorted(set(pool) | set(com)) if not pooled else []
        if len(pool) == s.K:
            pooled, pool = True, []
        self.pool, self.kw = pool, dict(pooled=pooled, jack=jack, vce=vce, robust=robust, pool=tuple(pool))
        self.s, self.pooled, self.jack, self.vce = s, pooled, jack, vce
        self.names, self.model, self.N = s.names, s.model, len(s.use)
        self.warn = [f"{len(s.drop)} unit(s) have too few periods for this specification and were left out."] if len(s.drop) else []
        K = s.K
        B, S2, GX, GY, E, parts = [], [], np.zeros((K, K)), np.zeros(K), np.full((s.T, s.N), np.nan), []
        SE, G, D, halves = [], [], [], [[], []]
        fs = []
        for i in s.use:
            y, X, W, m = s.unit(i)
            Q = s.Z[m, i] if s.iv else None
            Z = out(np.column_stack([y, X]), W)
            Xh = Z[:, 1:]
            if s.iv:
                Q = out(Q, W)
                Xh = Q @ np.linalg.lstsq(Q, Xh, rcond=1e-10)[0]
                nz = Q.shape[1] - (K - len(s.iv))               # first stage: F test of the outside instruments
                r0 = out(Z[:, 1:][:, s.iv], Q[:, :K - len(s.iv)])
                r1 = Z[:, 1:][:, s.iv] - Xh[:, s.iv]
                fs.append(((r0 ** 2).sum(0) - (r1 ** 2).sum(0)) / nz / ((r1 ** 2).sum(0) / max(len(y) - s.Kw - Q.shape[1], 1)))
            f = Fit(Z[:, 0], Xh)
            if s.iv:
                f.u = Z[:, 0] - Z[:, 1:] @ f.b
                f.rss = float(f.u @ f.u)
            df = len(y) - K - s.Kw
            v = f.rss / df
            b = f.b
            B.append(b)
            SE.append(np.sqrt(np.maximum(np.diag(f.XXi) * v, 0)))
            S2.append(f.rss)
            D.append(np.linalg.lstsq(W, y - X @ b, rcond=None)[0])
            G.append(f.XXi * v)
            E[m, i] = f.u
            parts.append((Z[:, 0], Z[:, 1:], m, Xh, Q))
            if jack:
                for h in (0, 1):
                    y, X, W, a = s.unit(i, h)
                    Q = s.Z[a, i] if s.iv else None
                    if len(y) < K + s.Kw + 1:
                        raise ModelError(f"The jackknife needs at least {K + s.Kw + 1} usable periods in each half of the sample. Use fewer cross-section average lags.")
                    A = out(np.column_stack([y, X]), W)
                    if s.iv:
                        Q = out(Q, W)
                        A[:, 1:] = Q @ np.linalg.lstsq(Q, A[:, 1:], rcond=1e-10)[0]
                    halves[h].append((Fit(A[:, 0], A[:, 1:]).b, A))
        self.Bi, self.SEi, self.Vi = np.array(B), np.array(SE), G
        self.first = dict(zip([s.names[j] for j in s.iv], np.median(fs, 0))) if s.iv else {}
        L = lambda b: longrun(s.role, b, s.xn, s.model)
        self.haslr = s.model in ("csardl", "dcce", "csecm", "csdl", "cce")
        self.lrn = (["Adjustment"] if s.model in ("csardl", "dcce", "csecm") else []) + s.xn
        bmg = self.Bi.mean(0)
        if pooled:
            if s.iv:                                        # one first stage for all units
                P1 = syminv(sum(a[4].T @ a[4] for a in parts)) @ sum(a[4].T @ a[1] for a in parts)
                parts = [(*a[:3], a[4] @ P1, a[4]) for a in parts]
            GX, GY = sum(a[3].T @ a[3] for a in parts), sum(a[3].T @ a[0] for a in parts)
            b = syminv(GX) @ GY
            if jack:
                h = [syminv(sum(a[:, 1:].T @ a[:, 1:] for _, a in H)) @ sum(a[:, 1:].T @ a[:, 0] for _, a in H) for H in halves]
                b = 2 * b - .5 * (h[0] + h[1])
            Ts = np.array([len(p[0]) for p in parts])
            E[:] = np.nan
            for i, (y, X, m, *_) in zip(s.use, parts):
                E[m, i] = y - X @ b
            if vce == "np":
                Psi = sum(X.T @ X / len(y) for y, _, _, X, _ in parts) / self.N
                R = sum((X.T @ X / len(y)) @ np.outer(c - bmg, c - bmg) @ (X.T @ X / len(y)) for (y, _, _, X, _), c in zip(parts, self.Bi)) / (self.N - 1)
                V = syminv(Psi) @ R @ syminv(Psi) / self.N
            elif vce == "ols":
                n = sum(len(a[0]) for a in parts)
                V = syminv(GX) * np.nansum(E ** 2) / (n - K - self.N * s.Kw)
            else:
                R = np.zeros((K, K))
                for i, (y, X, m, Xh, _) in zip(s.use, parts):
                    g = Xh * (y - X @ b)[:, None]
                    if vce == "cluster":
                        a = g.sum(0)
                        R += np.outer(a, a)
                    else:
                        M = int(np.round(4 * (len(y) / 100) ** (2 / 9)))
                        R += g.T @ g
                        for j in range(1, M + 1):
                            c = g[j:].T @ g[:-j]
                            R += (1 - j / (M + 1)) * (c + c.T)
                V = syminv(GX) @ R @ syminv(GX)
            self.b, self.V = b, V
            J = _jac(L, b)
            self.b_lr, self.V_lr = L(b), J @ V @ J.T
            self.LRi = np.array([L(c) for c in self.Bi])
        elif pool:
            self._partly(parts, halves, E, L)
        else:
            if jack:
                H = [np.array([a for a, _ in h]) for h in halves]
                LR = 2 * np.array([L(b) for b in self.Bi]) - .5 * (np.array([L(b) for b in H[0]]) + np.array([L(b) for b in H[1]]))
                self.Bi = 2 * self.Bi - .5 * (H[0] + H[1])
            else:
                LR = np.array([L(b) for b in self.Bi])
            self.LRi = LR
            self.b, self.V = mg(self.Bi)
            self.b_lr, self.V_lr = mg(LR)
            if robust:
                self.b, a = robust_mg(self.Bi)
                self.V = np.diag(a ** 2)
                self.b_lr, a = robust_mg(LR)
                self.V_lr = np.diag(a ** 2)
        self.SLi = np.array([np.sqrt(np.maximum(np.diag(j @ v @ j.T), 0)) for j, v in ((_jac(L, b), v) for b, v in zip(self.Bi, self.Vi))])
        self.se, self.se_lr = np.sqrt(np.maximum(np.diag(self.V), 0)), np.sqrt(np.maximum(np.diag(self.V_lr), 0))
        if pooled or pool:
            c = np.tile(self.b, (self.N, 1)) if pooled else self.Bi
            D = [np.linalg.lstsq(s.W[s.ok[:, i], i], s.dep[s.ok[:, i], i] - s.X[s.ok[:, i], i] @ a, rcond=None)[0] for i, a in zip(s.use, c)]
        self.D, self.wn = np.array(D).reshape(self.N, -1), s.wn
        self.det, dv = mg(self.D)
        self.det_se = np.sqrt(np.diag(dv))
        self.U, self.cd = E, cd(E)
        self.n = int(s.Ti[s.use].sum())
        self.Tr = (int(s.Ti[s.use].min()), s.Ti[s.use].mean(), int(s.Ti[s.use].max()))
        rss = np.nansum(E ** 2)
        d = np.where(s.ok, s.dep, np.nan)[:, s.use]
        tss = np.nansum((d - np.nanmean(d, 0)) ** 2)
        self.r2 = 1 - rss / tss
        self.npar = self.N * s.Kw + (K if pooled else self.N * (K - len(pool)) + len(pool))
        self.rmse = np.sqrt(rss / (self.n - self.npar))
        self.r2a = 1 - self.rmse ** 2 / (tss / (self.n - self.N))                    # Holly, Pesaran and Yamagata (2010), eq. 3.14 and 3.15
        k = self.npar - self.N * s.Kw                       # all slopes zero, given the averages
        self.F = ((sum(a[0] @ a[0] for a in parts) - rss) / k / self.rmse ** 2, k, self.n - self.npar)
        self.adj = float(self.b_lr[0]) if self.lrn[0] == "Adjustment" else np.nan
        if np.isfinite(self.adj):
            self.conv = float(((self.LRi[:, 0] < 0) & (self.LRi[:, 0] > -2)).mean())
        a = np.abs(self.LRi - np.median(self.LRi, 0)) > 20 * (np.median(np.abs(self.LRi - np.median(self.LRi, 0)), 0) + 1e-12)
        if not pooled and a.any():
            self.warn.append("Some units have extreme long-run coefficients because their adjustment is close to zero. Compare the average with the outlier-robust average.")

    def _partly(self, parts, halves, E, L):
        """Some coefficients pooled, the others by unit: least squares with the restriction, then averages. The covariance follows the
        contribution of each unit to the pooled coefficients and, through them, to the averages."""
        s, N, K, P = self.s, self.N, self.s.K, self.pool
        H = [j for j in range(K) if j not in P]
        Bu = self.Bi[:, P]                                  # unrestricted unit estimates of the pooled coefficients

        def fit(S):
            Pt = [out(X[:, P], X[:, H]) for _, X in S]
            A, g = np.array([p.T @ p for p in Pt]), np.array([p.T @ y for p, (y, _) in zip(Pt, S)])
            C = syminv(A.sum(0))
            b = C @ g.sum(0)
            J = np.array([np.linalg.lstsq(X[:, H], X[:, P], rcond=None)[0] for _, X in S])
            h = np.array([Fit(y - X[:, P] @ b, X[:, H]).b for y, X in S])
            return b, h, C, A, J, Pt
        S = [(a[0], a[3]) for a in parts]
        b, h, C, A, J, Pt = fit(S)
        if self.jack:
            z = [fit([(a[:, 0], a[:, 1:]) for _, a in q]) for q in halves]
            b, h = 2 * b - .5 * (z[0][0] + z[1][0]), 2 * h - .5 * (z[0][1] + z[1][1])
        B = np.empty((N, K))
        B[:, P], B[:, H] = b, h
        E[:] = np.nan
        for i, (y, X, m, *_), c in zip(s.use, parts, B):
            E[m, i] = y - X @ c
        if self.vce == "cluster":
            ps = np.array([C @ p.T @ (y - X @ c) for p, (y, X, *_), c in zip(Pt, parts, B)])
        else:
            ps = np.einsum("ab,ibc,ic->ia", C, A, Bu - Bu.mean(0))
        q = np.empty((N, K))
        q[:, P], q[:, H] = ps, (h - h.mean(0)) / N - ps @ J.mean(0).T
        w = N / (N - 1)
        self.b, self.V, self.Bi = B.mean(0), w * q.T @ q, B
        LR = np.array([L(c) for c in B])
        G = np.array([_jac(L, c) for c in B])
        D = np.mean([g[:, P] - g[:, H] @ j for g, j in zip(G, J)], 0)
        r = (LR - LR.mean(0)) / N + ps @ D.T
        self.b_lr, self.LRi = LR.mean(0), LR
        if s.model == "csecm":                              # a pooled level is divided by the average adjustment
            t, J0 = L(self.b), _jac(L, self.b)
            v = [j for j, a in enumerate(s.role) if a[0] == "lev"]
            for n, j in enumerate(v):
                if j in P:
                    self.b_lr[1 + n], r[:, 1 + n] = t[1 + n], q @ J0[1 + n]
        self.V_lr = w * r.T @ r
        for i, (y, X, m, Xh, _) in enumerate(parts):        # unit standard errors given the pooled coefficients
            e = y - X @ B[i]
            v = np.zeros((K, K))
            v[np.ix_(H, H)] = syminv(Xh[:, H].T @ Xh[:, H]) * (e @ e) / max(len(y) - K - s.Kw, 1)
            self.Vi[i], self.SEi[i] = v, np.sqrt(np.maximum(np.diag(v), 0))
        self.SEi[:, P] = np.nan

    def fitted(self):
        """Unit coefficients in use, fitted values, and residuals that keep the common factors (T x N)."""
        s = self.s
        c = np.tile(self.b, (self.N, 1)) if self.pooled else self.Bi
        xb, wd = np.full((s.T, s.N), np.nan), np.full((s.T, s.N), np.nan)
        for i, a, d in zip(s.use, c, self.D):
            m = s.ok[:, i]
            xb[m, i], wd[m, i] = s.X[m, i] @ a, s.W[m, i] @ d
        k = [j for j, n in enumerate(self.wn) if n in ("constant", "trend", "sin", "cos")]
        det = np.full((s.T, s.N), np.nan)
        for i, d in zip(s.use, self.D):
            m = s.ok[:, i]
            det[m, i] = s.W[m, i][:, k] @ d[k] if k else 0.
        dep = np.where(np.isfinite(xb), s.dep, np.nan)
        return dict(dep=dep, fit=xb + wd, u=dep - xb - wd, uf=dep - xb - det, xb=xb)

    def asymmetry(self):
        """Symmetry of the long-run and of the summed short-run effects: name, plus, minus, Wald, df, p, then the short run."""
        o = []
        for v in self.s.asym:
            a = np.zeros(len(self.b_lr))
            a[self.lrn.index(v + "+")], a[self.lrn.index(v + "−")] = 1, -1
            c = np.zeros(len(self.b))
            for j, r in enumerate(self.s.role):
                if r[0] == ("x" if self.model in ("csardl", "dcce") else "dx") and r[1] in (v + "+", v + "−"):
                    c[j] = 1 if r[1].endswith("+") else -1
            o.append([v, a.clip(0) @ self.b_lr, -a.clip(None, 0) @ self.b_lr, *wald(a, self.b_lr, self.V_lr), c.clip(0) @ self.b, -c.clip(None, 0) @ self.b, *(wald(c, self.b, self.V) if c.any() else np.full(3, np.nan))])
        return o

    def path(self, b, H, v):
        return path(self.s, b, H, v)

    def multipliers(self, H=20, level=95, reps=1000, seed=1):
        L = NORM.ppf(.5 + level / 200)
        r = np.random.default_rng(seed)
        e, Q = np.linalg.eigh((self.V + self.V.T) / 2)
        D = self.b + (r.normal(size=(reps, len(self.b))) * np.sqrt(np.maximum(e, 0))) @ Q.T
        P = {v: np.array([self.path(b, H, v) for b in D]) for v in self.s.xn}
        c = [50 - level / 2, 50 + level / 2]
        o = {v: (self.path(self.b, H, v), *np.percentile(P[v], c, 0)) for v in self.s.xn}
        self.asy = {v: (o[v + "+"][0] + o[v + "−"][0], *np.percentile(P[v + "+"] + P[v + "−"], c, 0)) for v in self.s.asym}
        return o


def amg(df, y, xs, trend=False, impose=False, robust=False):
    """Augmented mean group (Eberhardt and Bond 2009; Eberhardt and Teal 2010)."""
    A, ids, t = cube(df, [y] + list(xs))
    Y, X = A[y], stack([A[x] for x in xs], *A[y].shape)
    T, N = Y.shape
    dy, dX = diff(Y), np.stack([diff(X[:, :, j]) for j in range(X.shape[2])], 2)
    ok = np.isfinite(dy) & np.isfinite(dX).all(2)
    ti, ii = np.nonzero(ok)
    t0, t1 = ti.min(), ti.max()
    D = (ti[:, None] == np.arange(t0, t1 + 1)).astype(float) - (ti[:, None] - 1 == np.arange(t0, t1 + 1))
    f = Fit(dy[ti, ii], np.column_stack([dX[ti, ii], D]))
    c = np.zeros(T)
    c[t0:t1 + 1] = f.b[len(xs):]
    tt = [t0]
    lv = np.isfinite(Y) & np.isfinite(X).all(2) & (np.arange(T) >= tt[0] - 1)[:, None]
    lv[:tt[0] - 1] = False
    B, SE, E, U = [], [], np.full((T, N), np.nan), []
    for i in range(N):
        m = lv[:, i]
        Z = [X[m, i]] + ([] if impose else [c[m][:, None]]) + ([np.arange(1., T + 1)[m][:, None]] if trend else []) + [np.ones((m.sum(), 1))]
        Z = np.hstack(Z)
        if m.sum() < Z.shape[1] + 2:
            continue
        g = Fit(Y[m, i] - (c[m] if impose else 0), Z)
        B.append(g.b)
        SE.append(g.se())
        E[m, i] = g.u
        U.append(i)
    if len(U) < 2:
        raise ModelError("Too few periods per unit for the augmented mean group estimator.")
    B = np.array(B)
    b, V = mg(B)
    se = np.sqrt(np.diag(V))
    rb, rs = robust_mg(B)
    n = int(np.isfinite(E).sum())
    return dict(names=list(xs) + ([] if impose else ["Common dynamic process"]) + (["Trend"] if trend else []) + ["Constant"], b=b, se=se, V=V, rb=rb, rse=rs, Bi=B, SEi=np.array(SE), ids=ids[U], cdp=c, t=t, U=E, cd=cd(E), n=n, N=len(U),
                rmse=np.sqrt(np.nansum(E ** 2) / (n - B.size)))


def breaks(df, y, xs, m=1, loadings=True, withy=False, trim=.1, const=True):
    """CCE with common structural breaks (Baltagi, Feng and Wang 2025; Kapetanios, Pesaran and Yamagata 2011). m = 0 gives CCE for I(1) factors."""
    A, ids, t = cube(df, [y] + list(xs))
    Y, X = A[y], stack([A[x] for x in xs], *A[y].shape)
    ok = np.isfinite(Y) & np.isfinite(X).all(2)
    r = ok.any(1)
    Y, X, t, ok = Y[r], X[r], t[r], ok[r]
    if not ok.all():
        raise ModelError("This estimator needs a balanced panel for the chosen variables.")
    T, N, k = X.shape
    H = np.column_stack(([np.ones(T)] if const else []) + ([Y.mean(1)] if withy else []) + [X.mean(1)])
    p = H.shape[1]
    q = k + p
    b, bp = [], None
    if m:
        h = max(int(np.floor(trim * T)), q + 1)
        if (m + 1) * h > T:
            raise ModelError(f"{m} break(s) need at least {(m + 1) * h} periods with this trimming; the panel has {T}.")
        C = np.full((T, T), np.inf)
        W = np.concatenate([X, np.repeat(H[:, None], N, 1)], 2)
        cx = np.concatenate([np.zeros((1, N, q, q)), np.einsum("tni,tnj->tnij", W, W).cumsum(0)])
        cy = np.concatenate([np.zeros((1, N, q)), (W * Y[:, :, None]).cumsum(0)])
        c2 = np.concatenate([np.zeros((1, N)), (Y ** 2).cumsum(0)])
        for a in range(T):
            for e in range(a + h, T + 1):
                g, v = cx[e] - cx[a], cy[e] - cy[a]
                C[a, e - 1] = sum((c2[e] - c2[a]) - np.einsum("ni,ni->n", v, np.stack([np.linalg.lstsq(G, u, rcond=None)[0] for G, u in zip(g, v)]))) if N * T * T < 2e5 else (c2[e] - c2[a] - np.einsum("ni,nij,nj->n", v, np.linalg.pinv(g, hermitian=True), v)).sum()
        O, P = np.full((T, m + 1), np.inf), np.zeros((T, m + 1), int)
        O[:, 0] = C[0]
        for s in range(1, m + 1):
            for j in range((s + 1) * h - 1, T):
                l = np.arange(s * h - 1, j - h + 1)
                c = O[l, s - 1] + C[l + 1, j]
                O[j, s], P[j, s] = c.min(), l[c.argmin()]
        j = T - 1
        for s in range(m, 0, -1):
            j = P[j, s]
            b.insert(0, int(j))
        bp = O[T - 1, m]
    cut = [0] + [a + 1 for a in b] + [T]
    R = m + 1
    HH = np.zeros((T, p * R))
    if loadings and m:
        for a in range(R):
            HH[cut[a]:cut[a + 1], a * p:(a + 1) * p] = H[cut[a]:cut[a + 1]]
    else:
        HH = H
    B, SE, S = [], [], []
    E = np.empty((T, N))
    for i in range(N):
        Z = np.zeros((T, k * R))
        for a in range(R):
            Z[cut[a]:cut[a + 1], a * k:(a + 1) * k] = X[cut[a]:cut[a + 1], i]
        Q = out(np.column_stack([Y[:, i], Z]), HH)
        f = Fit(Q[:, 0], Q[:, 1:])
        B.append(f.b)
        S.append(Q[:, 1:].T @ Q[:, 1:])
        E[:, i] = f.u
        if m:
            w = int(np.floor(4 * (T / 100) ** (2 / 9)))
            g = Q[:, 1:] * f.u[:, None]
            M = g.T @ g
            for j in range(1, w + 1):
                c = g[j:].T @ g[:-j]
                M = M + (1 - j / (w + 1)) * (c + c.T)
            SE.append(np.sqrt(np.diag(f.XXi @ M @ f.XXi)))
        else:
            SE.append(np.sqrt(np.diag(f.XXi) * f.rss / max(T - p - k, 1)))
    B, S = np.array(B), np.array(S)
    bm, V = mg(B)
    bpool = syminv(S.sum(0)) @ np.einsum("nij,nj->i", S, B)
    Psi, D = S.sum(0) / (N * T), B - bm
    Rm = sum(s / T @ np.outer(d, d) @ s / T for s, d in zip(S, D)) / (N - 1)
    Vp = syminv(Psi) @ Rm @ syminv(Psi) / N
    return dict(b=bm.reshape(R, k), V=V, se=np.sqrt(np.diag(V)).reshape(R, k), bp=bpool.reshape(R, k), sep=np.sqrt(np.diag(Vp)).reshape(R, k), breaks=[int(t[a]) for a in b], ssr=bp if m else float((E ** 2).sum()), Bi=B, SEi=np.array(SE), ids=ids, U=E, cd=cd(E), T=T, N=N, H=H, t=t, cut=cut,
                chow=[wald(np.hstack([np.zeros((k, k * a)), -np.eye(k), np.eye(k), np.zeros((k, k * (R - a - 2)))]), bm, V) for a in range(R - 1)])


# ------------------------------------------------------------- bootstrap
def _simulate(f, w):
    """Dependent variable (levels, T x N) rebuilt from the unit equations with the residuals of period t multiplied by w[t]."""
    s = f.s
    A = s.Y0
    c = np.tile(f.b, (f.N, 1)) if f.pooled else f.Bi
    Y = A.copy()
    own = [j for j, r in enumerate(s.role) if r[0] in ("y", "ec", "dy")]
    oth = [j for j in range(s.K) if j not in own]
    for i, b, d in zip(s.use, c, f.D):
        m = s.ok[:, i]
        X, W = s.X[m, i], s.W[m, i]
        M = np.column_stack([X, W])
        h = np.clip((M * (M @ syminv(M.T @ M))).sum(1), 0, .99)
        e = f.U[m, i] / np.sqrt(1 - h)
        base = X[:, oth] @ b[oth] + W @ d + (e - e.mean()) * w[m]
        y = Y[:, i]
        for t, a in zip(np.flatnonzero(m), base):
            for j in own:
                r = s.role[j]
                a += b[j] * (y[t - 1] if r[0] == "ec" else y[t - r[1]] if r[0] == "y" else y[t - r[1]] - y[t - r[1] - 1])
            y[t] = a + (y[t - 1] if s.model == "csecm" else 0.)
    return Y


def bootstrap(df, f, kind="units", reps=199, seed=1, level=95, cb=None):
    """Bootstrap of the coefficients and of the long run. units: resamples whole units (Westerlund, Petrova and Norkute 2019).
    wild: random signs by period, common to all units, with the lags of y rebuilt."""
    s, rg = f.s, np.random.default_rng(seed)
    ids = np.asarray(s.ids)[s.use]
    d = df[df._id.isin(ids)].sort_values(["_id", "_t"])
    if kind == "wild" and s.args["recursive"]:
        raise ModelError("The wild bootstrap is not available with the recursive mean adjustment. Resample the units.")
    G = [g for _, g in d.groupby("_id")]
    o0, S0 = np.r_[f.b, f.b_lr], np.r_[f.se, f.se_lr]
    B, Q, bad = [], [], 0
    for r in range(reps):
        try:
            if kind == "units":
                j = rg.integers(0, len(G), len(G))
                n = np.repeat(np.arange(1, len(j) + 1), [len(G[a]) for a in j])
                g = pd.concat([G[a] for a in j], ignore_index=True)
                g["_id"] = n
            else:
                Y = _simulate(f, rg.choice([-1., 1.], s.T))
                g = df.copy()
                i, t = np.searchsorted(s.ids, g._id.to_numpy()), g._t.to_numpy() - s.t[0]
                g[s.y] = Y[t, i]
            z = CCE(Spec(g, **s.args), **f.kw)
            v, e = np.r_[z.b, z.b_lr], np.r_[z.se, z.se_lr]
            if len(v) != len(o0) or not np.isfinite(v).all():
                raise ModelError("")
            B.append(v)
            with np.errstate(all="ignore"):
                Q.append((v - o0) / e)
        except (ModelError, np.linalg.LinAlgError):
            bad += 1
        if cb:
            cb((r + 1) / reps)
    if len(B) < max(20, reps // 2):
        raise ModelError(f"{bad} of the {reps} bootstrap samples could not be estimated. Use fewer lags or averages.")
    B, Q = np.array(B), np.array(Q)
    a = (100 - level) / 200
    lo, hi = np.nanquantile(Q, [1 - a, a], 0)
    pc = np.quantile(B, [a, 1 - a], 0)
    K = len(f.b)
    cut = lambda v: (v[:K], v[K:])
    return dict(se=cut(B.std(0, ddof=1)), t=cut(np.column_stack([o0 - S0 * lo, o0 - S0 * hi])), pc=cut(pc.T), n=len(B), bad=bad, kind=kind, draws=cut(B.T))


# ------------------------------------------- number and choice of averages
def rankcondition(df, y, xs, csa=None, crit="gr", shrink="none", reps=2000, seed=1, demean=True, kmax=7):
    """Classifier of the rank condition for static CCE (De Vos, Everaert and Sarafidis 2024): RC = 1 when the rank g of the average
    loadings is not below the number m of factors in the data. demean: removes the unit means first, as the unit constants of the model do."""
    vs = list(dict.fromkeys([y] + list(xs)))
    cs = list(csa or vs)
    A, ids, t = cube(df, list(dict.fromkeys(vs + cs)))
    ok = np.all([np.isfinite(a) for a in A.values()], 0)
    r = ok.any(1)
    if not ok[r].all():
        raise ModelError("The rank condition test needs a balanced panel. Balance the panel on the Data page.")
    A = {v: a[r] - (a[r].mean(0) if demean else 0) for v, a in A.items()}
    T, N = A[y].shape
    K = len(cs)
    if T < 2 * K:
        raise ModelError("Too few periods for the rank condition test.")
    m = nfactors(np.concatenate([A[v] for v in vs], 1), kmax)[crit == "gr"]
    Z = np.stack([A[v] for v in cs], 2)
    sd = Z.reshape(-1, K).std(0)
    Z = Z / sd if demean else Z                             # units of measurement do not matter
    rg = np.random.default_rng(seed)
    if shrink == "none":
        P = np.eye(T)
    elif shrink == "random":
        P = rg.normal(size=(K, T)) / np.sqrt(T)
    else:
        P = np.tile(np.eye(K), int(np.ceil(T / K)))[:, :T]
        P = P / P.sum(1, keepdims=True)
    Zb = P @ Z.mean(1)
    D = np.einsum("ab,bic->iac", P, Z) - Zb
    v = D.transpose(0, 2, 1).reshape(N, -1)                 # vec by columns
    n1 = Zb.shape[0]
    e1, V1 = np.linalg.eigh(Zb @ Zb.T)
    e2, V2 = np.linalg.eigh(Zb.T @ Zb)
    e1, V1, V2 = np.maximum(e1[::-1], 0), V1[:, ::-1], V2[:, ::-1]
    rows, g = [], 0
    for n0 in range(K):
        st = N * e1[n0:min(n1, K)].sum()
        w = np.einsum("ai,nab,bj->nij", V1[:, n0:], D, V2[:, n0:]).reshape(N, -1)
        ev = np.linalg.svd(w / np.sqrt(N), compute_uv=False) ** 2
        q = rg.chisquare(1, (reps, len(ev))) @ ev
        p = float((q >= st).mean())
        rows.append([n0, st, np.quantile(q, .95), p])
        if p >= .05:
            break
        g += 1
    return dict(RC=int(g >= m), g=g, m=m, table=rows, N=N, T=T, K=K)


def criteria(df, y, xs, cand=None, pooled=False, trend=False, const=True, cb=None):
    """IC1, IC2, PC1 and PC2 of every set of averages (Margaritella and Westerlund 2023), for the static model."""
    cand = list(cand or [y] + list(xs))
    if len(cand) > 8:
        raise ModelError("Compare at most eight variables; the number of sets doubles with each one.")
    S = [c for r in range(len(cand), 0, -1) for c in itertools.combinations(cand, r)]
    A = cube(df, list(dict.fromkeys([y] + list(xs) + cand)))[0]
    ok = np.all([np.isfinite(a) for a in A.values()], 0)
    d = df[df[list(A)].notna().all(axis=1)]                 # the same observations for every set
    o, base = [], None
    for j, c in enumerate(S):
        f = CCE(Spec(d, y, xs, "cce", csa=list(c), crlags=0, trend=trend, const=const), pooled)
        n, T = f.N, f.n / f.N
        s = np.nansum(f.U ** 2) / f.n
        base = base or s
        a, L1, L2 = (n + T) / (n * T), np.log(n * T / (n + T)), np.log(min(n, T))
        m = len(c)
        o.append(dict(set=c, n=m, v=[np.log(s) + m * a * L1, np.log(s) + m * a * L2, s + m * base * a * L1, s + m * base * a * L2], b=f.b, se=f.se, cd=f.cd))
        if cb:
            cb((j + 1) / len(S))
    v = np.array([a["v"] for a in o])
    return dict(rows=o, best=v.argmin(0), names=["IC1", "IC2", "PC1", "PC2"], xn=f.names)
