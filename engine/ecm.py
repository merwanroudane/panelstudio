"""Panel ARDL in error-correction form: PMG, MG and DFE, with optional partial sums, Fourier terms and cross-section averages.

Developed by Dr Merwan Roudane. Follows xtpmg, pnardl, xtpfardl, xtpfnardl and xtcsnardl.
"""
import numpy as np
from scipy import optimize
from .base import CHI2, NORM, Fit, ModelError, cd, csmean, cube, diff, fourier, halflife, lag, mg, out, posneg, pval, stack, syminv, wald


class Design:
    """Everything the regressions need: dy, the lagged level of y, the long-run regressors and the short-run block."""

    def __init__(self, df, y, xs, p=1, q=1, asym=(), lin=(), current=True, trend=False, const=True, csa=0, csalags=0, csavars=None, k=0., common_csa=False):
        A, self.ids, self.t = cube(df, [y] + list(xs) + list(lin) + list(csavars or []))
        T, N = A[y].shape
        self.T, self.N, self.y, self.xs, self.asym, self.lin, self.raw = T, N, y, list(xs), [a for a in xs if a in asym], list(lin), A
        self.p, self.trend, self.const, self.current, self.k = int(p), trend, const, current, float(k)
        q = [int(q)] * len(xs) if np.isscalar(q) else [int(a) for a in q]
        if len(q) != len(xs):
            raise ModelError("Give one lag order for each regressor.")
        self.q = q
        self.lev, self.qv, self.src = {}, [], []
        for x, b in zip(xs, q):
            if x in self.asym:
                self.lev[x + "+"], self.lev[x + "−"] = posneg(A[x])
                self.qv += [b, b]
                self.src += [x, x]
            else:
                self.lev[x] = A[x]
                self.qv.append(b)
                self.src.append(x)
        self.xn = list(self.lev)
        Y = A[y]
        dy = diff(Y)
        self.sr, S = [], []
        for j in range(1, self.p):
            self.sr.append(f"ΔL{j}.{y}" if j > 1 else f"ΔL.{y}")
            S.append(lag(dy, j))
        self.pos = {"y": list(range(len(S)))}
        for v, b in zip(self.xn, self.qv):
            d = diff(self.lev[v])
            a = len(S)
            for j in range(b):
                self.sr.append(f"Δ{v}" if j == 0 else f"ΔL{j}.{v}" if j > 1 else f"ΔL.{v}")
                S.append(lag(d, j))
            self.pos[v] = list(range(a, len(S)))
        for v in lin:
            self.sr.append(f"Δ{v}")
            S.append(diff(A[v]))
        self.nsr = len(S)
        self.extra = []
        LX = [self.lev[v] if current else lag(self.lev[v]) for v in self.xn]
        base = np.isfinite(dy) & np.isfinite(lag(Y)) & np.all([np.isfinite(a) for a in LX + S], 0) if LX else np.isfinite(dy)
        self.csn = []
        CS = []
        if csa:
            src = {y: Y} | (self.lev if csavars is None else {v: A[v] for v in csavars})
            for v, a in src.items():
                m = csmean(a)
                for l in range(csalags + 1):
                    self.csn.append(f"mean {v}" if l == 0 else f"L{l}.mean {v}" if l > 1 else f"L.mean {v}")
                    CS.append(lag(m, l))
        self.nlr = len(LX)
        if common_csa:
            LX, self.xn2 = LX + CS, self.xn + self.csn
        else:
            S, self.xn2 = S + CS, self.xn
            self.extra += self.csn
        if k:
            s, c = fourier(T, N, k)
            S += [s, c]
            self.extra += [f"sin(2π·{k:g}t/T)", f"cos(2π·{k:g}t/T)"]
        if trend:
            S.append(np.repeat(np.arange(1., T + 1)[:, None], N, 1))
            self.extra.append("trend")
        self.srn = self.sr + self.extra
        self.DY, self.LY, self.LX, self.S = dy, lag(Y), stack(LX, T, N), stack(S, T, N)
        self.ok = base & np.isfinite(self.LX).all(2) & np.isfinite(self.S).all(2) & np.isfinite(self.LY) & np.isfinite(dy)
        self.kx, self.ks = self.LX.shape[2], self.S.shape[2]
        need = 1 + self.kx + self.ks + const + 1
        self.Ti = self.ok.sum(0)
        self.use = np.flatnonzero(self.Ti >= need + 1)
        self.need = need
        self.drop = np.flatnonzero(self.Ti < need + 1)
        if len(self.use) < 2:
            raise ModelError(f"The model has {need} coefficients per unit and most units have fewer usable periods ({int(np.median(self.Ti))} on average). Use fewer lags, fewer regressors or fewer cross-section averages.")

    def unit(self, i):
        m = self.ok[:, i]
        W = self.S[m, i]
        if self.const:
            W = np.column_stack([W, np.ones(m.sum())])
        return self.DY[m, i], self.LY[m, i], self.LX[m, i], W

    def names(self):
        return self.srn + (["constant"] if self.const else [])


class Result:
    """b_lr, V_lr; b_sr, V_sr (first element: adjustment coefficient); unit coefficients."""

    def __init__(self, d, kind):
        self.d, self.kind = d, kind
        self.lr, self.sr = list(d.xn2), ["Adjustment (ECT)"] + d.names()
        self.n, self.N = int(d.Ti[d.use].sum()), len(d.use)
        self.Tr = (int(d.Ti[d.use].min()), d.Ti[d.use].mean(), int(d.Ti[d.use].max()))
        self.warn = []
        if len(d.drop):
            self.warn.append(f"{len(d.drop)} unit(s) have too few periods for this specification and were left out.")

    def finish(self, U):
        self.U = U
        self.cd = cd(U)
        self.phi = float(self.b_sr[0])
        self.se_lr, self.se_sr = np.sqrt(np.maximum(np.diag(self.V_lr), 0)), np.sqrt(np.maximum(np.diag(self.V_sr), 0))
        u = U[:, self.d.use]
        dy = np.where(self.d.ok, self.d.DY, np.nan)[:, self.d.use]
        self.rss = np.nansum(u ** 2)
        self.r2 = 1 - self.rss / np.nansum((dy - np.nanmean(dy, 0)) ** 2)
        self.rmse = np.sqrt(self.rss / self.n)
        if hasattr(self, "Bi"):
            ph = self.Bi[:, 0]
            self.conv = float(((ph < 0) & (ph > -2)).mean())
        return self

    # ------------------------------------------------------------- tests
    def asymmetry(self):
        """Long-run and short-run symmetry for each split regressor: statistic, df, p-value."""
        o = []
        for v in self.d.asym:
            i, j = self.d.xn.index(v + "+"), self.d.xn.index(v + "−")
            R = np.zeros(len(self.b_lr))
            R[i], R[j] = 1, -1
            a = wald(R, self.b_lr, self.V_lr)
            s = np.zeros(len(self.b_sr))
            for t in self.d.pos[v + "+"]:
                s[1 + t] = 1
            for t in self.d.pos[v + "−"]:
                s[1 + t] = -1
            b = wald(s, self.b_sr, self.V_sr) if s.any() else np.full(3, np.nan)
            o.append([v, self.b_lr[i], self.b_lr[j], *a, s.clip(0) @ self.b_sr if s.any() else np.nan, -s.clip(None, 0) @ self.b_sr if s.any() else np.nan, *b])
        return o

    def causality(self):
        """For each regressor: Wald tests of its short-run terms, and of these together with the adjustment coefficient."""
        o = []
        for v in self.d.xn:
            j = [1 + t for t in self.d.pos.get(v, [])]
            if not j:
                continue
            I = np.eye(len(self.b_sr))
            o.append([v, *wald(I[j], self.b_sr, self.V_sr), *wald(I[[0] + j], self.b_sr, self.V_sr)])
        return o

    def fourier_test(self):
        j = [i for i, n in enumerate(self.sr) if n.startswith(("sin(", "cos("))]
        return wald(np.eye(len(self.sr))[j], self.b_sr, self.V_sr) if j else None

    # -------------------------------------------------------- multipliers
    def coefs(self):
        """Average coefficients as one vector: long run, then short run."""
        return np.r_[self.b_lr, self.b_sr]

    def path(self, b, H, v):
        """Response of y to a permanent unit increase in regressor v (for a negative partial sum, a unit fall)."""
        d = self.d
        th, sr = b[:len(self.b_lr)], b[len(self.b_lr):]
        phi, lam, j = sr[0], sr[1:][d.pos["y"]], d.xn.index(v)
        dl = sr[1:][d.pos[v]]
        s = -1. if v.endswith("−") else 1.
        y, dy = np.zeros(H + 1), np.zeros(H + 1)
        with np.errstate(all="ignore"):
            for h in range(H + 1):
                x = s * th[j] if (d.current or h >= 1) else 0.
                a = phi * ((y[h - 1] if h else 0.) - x)
                a += sum(lam[l] * dy[h - 1 - l] for l in range(len(lam)) if h - 1 - l >= 0)
                a += s * dl[h] if h < len(dl) else 0.
                dy[h] = a
                y[h] = (y[h - 1] if h else 0.) + a
        return np.clip(y, -1e12, 1e12)

    def multipliers(self, H=20, level=95, how="sim", reps=1000, seed=1):
        """Cumulative dynamic multipliers with bands. how: sim (average coefficients, simulated band) or units (mean of the unit paths)."""
        names, L = self.d.xn, NORM.ppf(.5 + level / 200)
        o = {}
        if how == "units" and hasattr(self, "Bi"):
            B = np.column_stack([self.LRi if self.LRi is not None else np.tile(self.b_lr, (len(self.Bi), 1)), self.Bi])
            ok = (self.Bi[:, 0] < 0) & (self.Bi[:, 0] > -2)
            P = {v: np.array([self.path(b, H, v) for b in B[ok]]) for v in names}
            for v in names:
                m, s = P[v].mean(0), P[v].std(0, ddof=1) / np.sqrt(ok.sum())
                o[v] = (m, m - L * s, m + L * s, P[v])
        else:
            b = self.coefs()
            k = len(self.b_lr)
            V = np.zeros((len(b),) * 2)
            V[:k, :k], V[k:, k:] = self.V_lr, self.V_sr
            if getattr(self, "V_joint", None) is not None:
                V = self.V_joint
            r = np.random.default_rng(seed)
            e, Q = np.linalg.eigh((V + V.T) / 2)
            D = b + (r.normal(size=(reps, len(b))) * np.sqrt(np.maximum(e, 0))) @ Q.T
            D = D[(D[:, k] < 0) & (D[:, k] > -2)]
            if len(D) < 20:
                D = b[None]
            P = {v: np.array([self.path(a, H, v) for a in D]) for v in names}
            a = [50 - level / 2, 50 + level / 2]
            for v in names:
                lo, hi = np.percentile(P[v], a, 0)
                o[v] = (self.path(b, H, v), lo, hi, P[v])
        self.asy = {}
        for v in self.d.asym:
            A, B = P[v + "+"], P[v + "−"]
            m = o[v + "+"][0] + o[v + "−"][0]
            if how == "units":
                s = (A + B).std(0, ddof=1) / np.sqrt(len(A))
                self.asy[v] = (m, m - L * s, m + L * s)
            else:
                self.asy[v] = (m, *np.percentile(A + B, [50 - level / 2, 50 + level / 2], 0))
        return {v: x[:3] for v, x in o.items()}

    def gap(self, H=20):
        """Share of a disequilibrium left after h periods for the average adjustment coefficient."""
        return (1 + self.phi) ** np.arange(H + 1)


# ------------------------------------------------------------- estimators
def pmg(d, start=None):
    """Pooled mean group by maximum likelihood (Pesaran, Shin and Smith 1999)."""
    r = Result(d, "PMG")
    U = [d.unit(i) for i in d.use]
    Zs = []
    for dy, ly, X, W in U:
        Z = out(np.column_stack([dy, ly, X]), W)
        Zs.append(Z.T @ Z)
    S, Ti = np.array(Zs), np.array([len(u[0]) for u in U], float)
    kx = d.kx

    def f(th, grad=True):
        c = np.r_[0., 1., -th]
        e = S @ c
        see, sde = np.einsum("j,ij->i", c, e), e[:, 0]
        rss = S[:, 0, 0] - sde ** 2 / see
        rss = np.maximum(rss, 1e-300)
        ll = -.5 * (Ti * (np.log(2 * np.pi * rss / Ti) + 1)).sum()
        if not grad:
            return -ll
        ph = sde / see
        # derivative of rss: -2 phi * x'(residual)
        g = 2 * ph[:, None] * (S[:, 2:, 0] - ph[:, None] * e[:, 2:])
        return -ll, .5 * (Ti / rss) @ g

    sc = np.sqrt(np.maximum(np.diagonal(S.sum(0))[2:], 1e-300))     # scaling for the optimiser
    ly, X = np.concatenate([u[1] for u in U]), np.vstack([u[2] for u in U])
    st = [np.linalg.lstsq(X, ly, rcond=None)[0]]
    A = S.sum(0)
    st.append(np.linalg.lstsq(A[2:, 2:], A[2:, 1], rcond=None)[0])
    try:
        b = np.array([Fit(u[0], np.column_stack([u[1], u[2], u[3]])).b[:1 + kx] for u in U])
        b = b[(b[:, 0] < -.02)]
        st.append(np.median(-b[:, 1:] / b[:, :1], 0))
    except (ModelError, np.linalg.LinAlgError):
        pass
    if start is not None:
        st = [np.asarray(start, float)]
    best = None
    for s in st:
        th = s.copy()
        for _ in range(30):                             # back-substitution steps
            c = np.r_[0., 1., -th]
            e = S @ c
            see = np.einsum("j,ij->i", c, e)
            ph = e[:, 0] / see
            s2 = np.maximum(S[:, 0, 0] - e[:, 0] ** 2 / see, 1e-300) / Ti
            Q = (ph ** 2 / s2)[:, None, None] * S[:, 2:, 2:]
            v = (ph / s2)[:, None] * (S[:, 2:, 0] - ph[:, None] * S[:, 2:, 1])
            new = -np.linalg.lstsq(Q.sum(0), v.sum(0), rcond=None)[0]
            if not np.isfinite(new).all():
                break
            th = new
        g = lambda z: (lambda a: (a[0], a[1] / sc))(f(z / sc))
        o = optimize.minimize(g, th * sc, jac=True, method="BFGS", options=dict(gtol=1e-9, maxiter=500))
        if np.isfinite(o.fun) and (best is None or o.fun < best[0] - 1e-9):
            best = (o.fun, o.x / sc)
    if best is None:
        raise ModelError("The likelihood could not be maximised. Check for regressors that are nearly collinear.")
    r.ll, th = -best[0], best[1]
    B, G, E = [], np.zeros((kx, kx)), np.full((d.T, d.N), np.nan)
    parts, s2 = [], []
    for i, (dy, ly, X, W) in zip(d.use, U):
        Z = np.column_stack([ly - X @ th, W])
        m = Fit(dy, Z)
        v = m.rss / m.n
        ZZ = syminv(Z.T @ Z)
        XZ = X.T @ Z
        G += m.b[0] ** 2 / v * (X.T @ X - XZ @ ZZ @ XZ.T)
        parts.append((m.b, v, ZZ, XZ))
        B.append(m.b)
        s2.append(v)
        E[d.ok[:, i], i] = m.u
    r.b_lr, r.V_lr = th, syminv(G)
    r.Bi, r.LRi, r.s2 = np.array(B), None, np.array(s2)
    r.SEi = np.array([np.sqrt(np.maximum(np.diag(v * ZZ + b[0] ** 2 * (ZZ @ XZ.T) @ r.V_lr @ (XZ @ ZZ)), 0)) for b, v, ZZ, XZ in parts])
    r.b_sr, r.V_sr = mg(r.Bi)
    r.sigma = r.s2.mean()
    k = kx + r.N * (1 + d.ks + d.const) + r.N
    r.aic, r.bic = -2 * r.ll + 2 * k, -2 * r.ll + k * np.log(r.n)
    return r.finish(E)


def mgroup(d):
    """Mean group (Pesaran and Smith 1995): separate regressions, averages of the coefficients."""
    r = Result(d, "MG")
    B, SB, LR, SL, E, s2, ll = [], [], [], [], np.full((d.T, d.N), np.nan), [], 0
    kx = d.kx
    for i in d.use:
        dy, ly, X, W = d.unit(i)
        m = Fit(dy, np.column_stack([ly, X, W]))
        b, V = m.b, m.V
        ph = b[0]
        G = np.zeros((kx, len(b)))
        G[:, 0], G[:, 1:1 + kx] = b[1:1 + kx] / ph ** 2, -np.eye(kx) / ph
        LR.append(-b[1:1 + kx] / ph)
        SL.append(np.sqrt(np.maximum(np.diag(G @ V @ G.T), 0)))
        j = np.r_[0, 1 + kx:len(b)]
        B.append(b[j])
        SB.append(np.sqrt(np.diag(V))[j])
        s2.append(m.rss / m.n)
        ll += m.ll
        E[d.ok[:, i], i] = m.u
    r.Bi, r.SEi, r.LRi, r.SLi, r.s2, r.ll = np.array(B), np.array(SB), np.array(LR), np.array(SL), np.array(s2), ll
    r.b_lr, r.V_lr = mg(r.LRi)
    r.b_sr, r.V_sr = mg(r.Bi)
    J = mg(np.column_stack([r.LRi, r.Bi]))
    r.V_joint = J[1]
    r.sigma = r.s2.mean()
    k = r.N * (1 + kx + d.ks + d.const) + r.N
    r.aic, r.bic = -2 * ll + 2 * k, -2 * ll + k * np.log(r.n)
    if (np.abs(r.LRi - np.median(r.LRi, 0)) > 20 * (np.median(np.abs(r.LRi - np.median(r.LRi, 0)), 0) + 1e-12)).any():
        r.warn.append("Some units have extreme long-run coefficients (adjustment coefficients close to zero). Read the mean group averages together with the outlier-robust averages.")
    return r.finish(E)


def dfe(d, cluster=True):
    """Dynamic fixed effects: all slopes common, unit intercepts."""
    r = Result(d, "DFE")
    Y, Z, g = [], [], []
    for i in d.use:
        dy, ly, X, W = d.unit(i)
        A = np.column_stack([dy, ly, X, W[:, :d.ks]])
        A = A - A.mean(0) if d.const else A
        Y.append(A[:, 0])
        Z.append(A[:, 1:])
        g += [i] * len(A)
    y, Z, g = np.concatenate(Y), np.vstack(Z), np.array(g)
    m = Fit(y, Z)
    n, k = Z.shape
    k = m.rank
    if cluster:
        M = np.zeros((Z.shape[1],) * 2)
        for i in d.use:
            s = Z[g == i].T @ m.u[g == i]
            M += np.outer(s, s)
        G = len(d.use)
        V = G / (G - 1) * (n - 1) / (n - k - d.const) * m.XXi @ M @ m.XXi
    else:
        V = m.XXi * m.rss / (n - k - (len(d.use) if d.const else 0))
    kx, b = d.kx, m.b
    G = np.zeros((kx, len(b)))
    G[:, 0], G[:, 1:1 + kx] = b[1:1 + kx] / b[0] ** 2, -np.eye(kx) / b[0]
    j = np.r_[0, 1 + kx:len(b)]
    r.sr = ["Adjustment (ECT)"] + d.srn
    r.b_lr, r.V_lr = -b[1:1 + kx] / b[0], G @ V @ G.T
    r.b_sr, r.V_sr = b[j], V[np.ix_(j, j)]
    H = np.vstack([G, np.eye(len(b))[j]])
    r.V_joint = H @ V @ H.T
    r.ll, r.sigma = m.ll, m.rss / (n - k - len(d.use))
    p = k + len(d.use) + 1
    r.aic, r.bic = -2 * m.ll + 2 * p, -2 * m.ll + p * np.log(n)
    E = np.full((d.T, d.N), np.nan)
    a = 0
    for i in d.use:
        t = d.Ti[i]
        E[d.ok[:, i], i] = m.u[a:a + t]
        a += t
    r.fe = np.array([(d.DY[d.ok[:, i], i] - np.column_stack([d.LY[d.ok[:, i], i], d.LX[d.ok[:, i], i], d.S[d.ok[:, i], i]]) @ b).mean() for i in d.use])
    return r.finish(E)


def pmgls(d, common=False):
    """Pooled mean group by least squares, as in xtdcce2 (Ditzen 2018): the levels of the regressors have pooled coefficients in the
    error-correction equation, which are then divided by minus the average adjustment. common: the adjustment is pooled too."""
    r = Result(d, "PMG-LS")
    kx, kp = d.kx, d.kx + bool(common)
    A, g, Bu, U = [], [], [], []
    for i in d.use:
        dy, ly, X, W = d.unit(i)
        P, H = (np.column_stack([ly, X]), W) if common else (X, np.column_stack([ly, W]))
        Pt = out(P, H)
        A.append(Pt.T @ Pt)
        g.append(Pt.T @ dy)
        Bu.append(Fit(dy, np.column_stack([P, H])).b[:kp])
        U.append((dy, P, H))
    A, Bu, N = np.array(A), np.array(Bu), r.N
    C = syminv(A.sum(0))
    b = C @ np.sum(g, 0)
    ps = np.einsum("ab,ibc,ic->ia", C, A, Bu - Bu.mean(0))              # contribution of each unit to the pooled coefficients
    B, SE, J, E, ll, s2 = [], [], [], np.full((d.T, d.N), np.nan), 0., []
    for i, (dy, P, H) in zip(d.use, U):
        m = Fit(dy - P @ b, H)
        B.append(m.b)
        SE.append(m.se())
        J.append(np.linalg.lstsq(H, P, rcond=None)[0])
        ll += m.ll
        s2.append(m.rss / m.n)
        E[d.ok[:, i], i] = m.u
    B, J = np.array(B), np.mean(J, 0)
    ph = (B - B.mean(0)) / N - ps @ J.T                                 # the averages move with the pooled coefficients
    if common:
        phi, th, pt, B = b[0], b[1:], ps, np.column_stack([np.full(N, b[0]), B])
        ph, dp = np.column_stack([ps[:, 0], ph]), ps[:, 0]
        SE = np.column_stack([np.full(N, np.nan), np.array(SE)])
        pt = ps[:, 1:]
    else:
        phi, th, pt, dp = B[:, 0].mean(), b, ps, ph[:, 0]
    r.b_lr = -th / phi
    ps = np.column_stack([-pt / phi + np.outer(dp, th) / phi ** 2, ph])
    V = N / (N - 1) * ps.T @ ps
    r.V_joint, r.V_lr = V, V[:kx, :kx]
    r.b_sr, r.V_sr = B.mean(0), V[kx:, kx:]
    r.Bi, r.SEi, r.LRi, r.s2, r.ll = B, np.array(SE), None, np.array(s2), ll
    r.sigma = r.s2.mean()
    k = kp + N * (1 + d.ks + d.const - bool(common)) + N
    r.aic, r.bic = -2 * ll + 2 * k, -2 * ll + k * np.log(r.n)
    return r.finish(E)


EST = {"PMG": pmg, "MG": mgroup, "DFE": dfe, "PMG-LS": pmgls, "PMG-LSC": lambda d: pmgls(d, True)}


def hausman(c, e, k=None, sigmamore=False, psd=True):
    """Hausman test on the long-run coefficients. c: consistent under both hypotheses; e: efficient under the null."""
    k = k or len(e.b_lr)
    b = c.b_lr[:k] - e.b_lr[:k]
    Vc = c.V_lr[:k, :k] * ((e.sigma / c.sigma) ** 2 if sigmamore else 1.)
    V = Vc - e.V_lr[:k, :k]
    ev = np.linalg.eigvalsh((V + V.T) / 2)
    neg = bool(ev.min() < -1e-12 * abs(ev).max())
    h = float(b @ syminv(V) @ b)
    df = int((np.abs(ev) > 1e-12 * abs(ev).max()).sum())
    return dict(stat=h, df=df, p=CHI2.sf(h, df) if h >= 0 else np.nan, indefinite=neg, diff=b, se=np.sqrt(np.where(np.diag(V) > 0, np.diag(V), np.nan)))


# ---------------------------------------------------------- specification
def lagselect(df, y, xs, asym=(), pmax=3, qmax=3, crit="BIC", lin=(), how="unit"):
    """Lag orders unit by unit (first p, then each q), and the most frequent order over the units."""
    A, ids, _ = cube(df, [y] + list(xs) + list(lin))
    lev = {}
    for x in xs:
        if x in asym:
            lev[x + "+"], lev[x + "−"] = posneg(A[x])
        else:
            lev[x] = A[x]
    Y, dy = A[y], diff(A[y])
    names = list(lev)
    N = Y.shape[1]
    P = np.full((N, 1 + len(names)), np.nan)
    ok = np.isfinite(lag(Y)) & np.all([np.isfinite(lag(dy, j)) for j in range(max(pmax, 1))], 0)
    for v in names:
        ok &= np.isfinite(lev[v]) & np.all([np.isfinite(lag(diff(lev[v]), j)) for j in range(max(qmax, 1))], 0)
    tab = {}
    for i in range(N):
        m = ok[:, i]
        n = m.sum()

        def ic(p, qs):
            C = [lag(Y)[m, i]] + [lev[v][m, i] for v in names] + [lag(dy, j)[m, i] for j in range(1, p)]
            for v, b in zip(names, qs):
                C += [lag(diff(lev[v]), j)[m, i] for j in range(b)]
            X = np.column_stack(C + [np.ones(n)])
            if n <= X.shape[1] + 1:
                return np.inf
            f = Fit(dy[m, i], X)
            return -2 * f.ll + f.rank * (2 if crit == "AIC" else np.log(n))
        if n < 6 + len(names):
            continue
        qs = [min(1, qmax)] * len(names)
        v = [ic(p, qs) for p in range(1, pmax + 1)]
        if not np.isfinite(v).any():
            continue
        p = int(np.argmin(v)) + 1
        for j in range(len(names)):
            w = [ic(p, qs[:j] + [b] + qs[j + 1:]) for b in range(qmax + 1)]
            qs[j] = int(np.argmin(w))
        P[i] = [p] + qs
        tab[ids[i]] = [p] + qs
    if not tab:
        raise ModelError("No unit has enough periods for this maximum lag order.")
    R = np.array(list(tab.values()))
    mode = [int(np.bincount(R[:, j].astype(int)).argmax()) for j in range(R.shape[1])]
    return dict(names=["p"] + names, units=tab, mode=mode, mean=R.mean(0))


def choose_k(df, y, xs, grid, how="units", **o):
    """Fourier frequency with the smallest sum of squared residuals."""
    S = []
    for k in grid:
        d = Design(df, y, xs, k=k, **o)
        if how == "pooled":
            Z, Y = [], []
            for i in d.use:
                dy, ly, X, W = d.unit(i)
                Y.append(dy)
                Z.append(np.column_stack([ly, X, W]))
            S.append(Fit(np.concatenate(Y), np.vstack(Z)).rss)
        else:
            S.append(sum(Fit(u[0], np.column_stack(u[1:])).rss for u in map(d.unit, d.use)))
    S = np.array(S)
    return float(grid[int(S.argmin())]), S


def bootstrap(df, fit, reps=200, seed=1, cb=None):
    """Resampling of whole units; fit(df) returns a Result. Long-run and average short-run coefficients."""
    r = np.random.default_rng(seed)
    g = {i: a for i, a in df.groupby("_id")}
    ids = list(g)
    import pandas as pd
    B = []
    for b in range(reps):
        s = r.choice(ids, len(ids))
        d = pd.concat([g[i].assign(_id=j + 1) for j, i in enumerate(s)], ignore_index=True)
        try:
            B.append(fit(d).coefs())
        except (ModelError, np.linalg.LinAlgError, ValueError):
            pass
        if cb:
            cb((b + 1) / reps)
    if len(B) < max(10, reps // 4):
        raise ModelError("Too many bootstrap samples failed. Use a smaller model.")
    return np.array(B)
