"""Instrumental variables for panel data: estimators, identification, exogeneity and weak-instrument tests.

Developed by Dr Merwan Roudane.
"""
import json
import pathlib
import numpy as np
from scipy import stats, optimize
from .base import ModelError, syminv, indep
from .lin import Res, absorb, gmean, gsum, crude, vcov, fedof, ols
from .static import Sub, components, theta, fit_r2, tsls

EST = {"2sls": "Two-stage least squares", "liml": "LIML", "fuller": "Fuller (1)", "gmm": "Two-step efficient GMM", "cue": "Continuously updated GMM", "cf": "Control function"}
EFF = {"fe": "Unit effects (within)", "two": "Unit and period effects", "fd": "First differences", "re": "Random effects, G2SLS", "ec": "Random effects, EC2SLS", "nosa": "Random effects, G2SLS with simple components", "be": "Between", "pool": "Pooled"}
try:
    SY = json.loads((pathlib.Path(__file__).parent / "weakiv.json").read_text())
except OSError:
    SY = {}


class Data:
    """Outcome, endogenous and exogenous regressors and instruments after the effects are removed."""

    def __init__(self, S, y, X2, X1, Z, model="fe", names=((), (), ()), need=True):
        self.need = need
        a, b, c = X2.shape[1], X1.shape[1], Z.shape[1]
        M = np.column_stack([y, X2, X1, Z])
        self.S, self.groups, self.con, self.model = S, (), False, model
        self.lost = 0
        self.w1 = None
        if model in ("fe", "two"):
            self.groups = [S.id] + ([S.t] if model == "two" else [])
            M, self.lost = absorb(M, self.groups), fedof(self.groups)
        elif model == "fd":
            j = S.lagrow()
            o = j >= 0
            if not o.any():
                raise ModelError("There are no consecutive periods.")
            M, self.S, self.con = (M - M[j])[o], Sub(S, o), True
            self.rows = o
        elif model == "be":
            M, self.con = gmean(M, S.id, False), True
        elif model == "pool":
            self.con = True
        self.y, self.X2, self.X1, self.Z = M[:, 0], M[:, 1:1 + a], M[:, 1 + a:1 + a + b], M[:, 1 + a + b:]
        self.n2, self.n1, self.nz = [list(v) for v in names]
        if self.con:
            self.X1 = np.column_stack([self.X1, np.ones(len(M))])
            self.n1 += ["Constant"]
        self.raw = np.column_stack([y, X2, X1, Z])
        self.clean()

    def clean(self):
        """Drop exogenous regressors and instruments without own variation."""
        Q = np.column_stack([self.X1, self.Z])
        k = self.X1.shape[1]
        sd = np.sqrt((Q ** 2).mean(0))
        ref = np.r_[self.raw[:, 1 + self.X2.shape[1]:].std(0)[:k - self.con], np.ones(int(self.con)), self.raw[:, 1 + self.X2.shape[1]:].std(0)[k - self.con:]]
        ok = np.where(sd > 1e-8 * np.maximum(ref, 1e-300))[0]
        kp = [ok[i] for i in indep(Q[:, ok])]
        a, b = [i for i in kp if i < k], [i - k for i in kp if i >= k]
        self.dropped = [n for i, n in enumerate(self.n1) if i not in a] + [n for i, n in enumerate(self.nz) if i not in b]
        self.X1, self.Z = self.X1[:, a], self.Z[:, b]
        self.n1, self.nz = [self.n1[i] for i in a], [self.nz[i] for i in b]
        if not self.need:
            return
        if not self.nz:
            raise ModelError("No excluded instrument is left once the effects are removed.")
        if len(self.nz) < self.X2.shape[1]:
            raise ModelError(f"There are {self.X2.shape[1]} endogenous regressors and only {len(self.nz)} excluded instruments.")

    @property
    def W(self):
        return np.column_stack([self.X2, self.X1])

    @property
    def Q(self):
        return np.column_stack([self.Z, self.X1])

    @property
    def n(self):
        return len(self.y)

    def partial(self):
        """y, X2 and Z after the exogenous regressors are partialled out."""
        M = np.column_stack([self.y, self.X2, self.Z])
        if self.X1.shape[1]:
            M = M - self.X1 @ np.linalg.lstsq(self.X1, M, rcond=None)[0]
        k = self.X2.shape[1]
        return M[:, 0], M[:, 1:1 + k], M[:, 1 + k:]


def meat(D, Q, e, vce, lags=None, kernel="bartlett"):
    """Sum of the outer products of the moments, robust in the chosen way."""
    if vce == "iid":
        return Q.T @ Q * float(e @ e) / (D.n - D.lost)
    if D.model == "be":
        s = Q * e[:, None]
        return s.T @ s
    M = vcov(D.S, Q, e, vce, np.eye(Q.shape[1]), D.groups, lags, kernel, small=False)[0]
    return M * D.n / (D.n - D.lost) if vce in ("robust", "nw") else M


def _inv(A):
    try:
        return syminv(A)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(A, hermitian=True)


def _kclass(D):
    """Smallest root of the LIML determinantal equation."""
    Y = np.column_stack([D.y, D.X2])
    r = lambda B: Y - B @ np.linalg.lstsq(B, Y, rcond=None)[0] if B.shape[1] else Y
    A, C = r(D.X1), r(D.Q)
    return float(np.linalg.eigvals(np.linalg.solve(C.T @ C, A.T @ A)).real.min())


def fit(D, est="2sls", vce="cluster", small=True, lags=None, kernel="bartlett", alpha=1.):
    """Estimate y on [X2, X1] with instruments [Z, X1]."""
    W, Q, y, n = D.W, D.Q, D.y, D.n
    if D.model == "be" and vce not in ("iid", "robust"):
        vce = "robust"
    k = W.shape[1]
    PW = Q @ np.linalg.lstsq(Q, W, rcond=None)[0]
    if len(indep(PW)) < k:
        raise ModelError("The instruments do not identify all the coefficients.")
    A = syminv(PW.T @ W)
    b = A @ PW.T @ y
    kap, J = 1., None
    m = lambda e: meat(D, Q, e, vce, lags, kernel)
    if est in ("liml", "fuller"):
        kap = _kclass(D)
        if est == "fuller":
            kap -= alpha / (n - D.lost - Q.shape[1])
        H = W - kap * (W - PW)
        A = syminv(H.T @ W)
        b = A @ H.T @ y
        e = y - W @ b
        V = A * float(e @ e) / (n - D.lost) if vce == "iid" else A @ meat(D, H, e, vce, lags, kernel) @ A
    elif est in ("gmm", "cue"):
        G, g = Q.T @ W, Q.T @ y
        S1 = _inv(m(y - W @ b))
        b = np.linalg.solve(G.T @ S1 @ G, G.T @ S1 @ g)
        if est == "cue":
            sc = np.sqrt((W ** 2).mean(0))
            u0 = y.std()

            def f(v):
                e = y - W @ (v * u0 / sc)
                q = Q.T @ e
                return float(q @ np.linalg.solve(m(e), q))
            o = optimize.minimize(f, b * sc / u0, method="BFGS", options=dict(gtol=1e-7))
            o = optimize.minimize(f, o.x, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-11, maxiter=400 * k))
            b = o.x * u0 / sc
            S1 = _inv(m(y - W @ b))
        V = syminv(G.T @ S1 @ G)
        e = y - W @ b
        J = float((Q.T @ e) @ S1 @ (Q.T @ e))
    else:
        e = y - W @ b
        V = A * float(e @ e) / (n - D.lost) if vce == "iid" else A @ meat(D, PW, e, vce, lags, kernel) @ A
    N = D.S.N if D.model != "be" else n
    df, f = np.inf, 1.
    if small:
        free = 0 if vce in ("cluster", "two") and D.groups else D.lost
        if vce == "two" and D.model == "two":
            free = 1
        elif vce == "cluster" and D.groups:
            free = max(D.lost - N, 1)
        d = n - k - free
        if vce in ("cluster", "two"):
            c = N if vce == "cluster" else min(N, D.S.T)
            f, df = c / (c - 1) * (n - 1) / d, c - 1
        elif vce in ("dk", "time"):
            c = len(np.unique(D.S.tt))
            f, df = c / (c - 1) * (n - 1) / d, c - 1
        else:
            f, df = (n - D.lost) / d, d
    r = Res(D.n2 + D.n1, b, V * f, df, n=n, kap=kap, e=e, vce=vce, est=est, D=D, s2=float(e @ e) / (n - k - D.lost), dropped=D.dropped, J=J)
    r.over = overid(D, r, lags, kernel)
    return r


def overid(D, r, lags=None, kernel="bartlett"):
    """Sargan or Hansen test of the overidentifying restrictions."""
    q = D.Q.shape[1] - D.W.shape[1]
    if q == 0:
        return None
    if r.est in ("liml", "fuller") and r.vce == "iid":
        J = (D.n - D.lost) * float(r.e @ (D.Q @ np.linalg.lstsq(D.Q, r.e, rcond=None)[0])) / float(r.e @ r.e)
    elif r.est in ("gmm", "cue"):
        J = r.J
    else:
        J = _J(D.Q, D.W, D.y, _inv(meat(D, D.Q, r.e, r.vce, lags, kernel)))
    return J, q, float(stats.chi2.sf(J, q)), "Sargan" if r.vce == "iid" else "Hansen J"


def _J(Q, W, y, S1):
    G, g = Q.T @ W, Q.T @ y
    b = np.linalg.lstsq(G.T @ S1 @ G, G.T @ S1 @ g, rcond=None)[0]
    v = Q.T @ (y - W @ b)
    return float(v @ S1 @ v)


def _first(D, Q, W, vce, lags, kernel):
    b = np.linalg.lstsq(Q.T @ Q, Q.T @ D.y, rcond=None)[0] if Q.shape[1] == W.shape[1] and Q is W else None
    P = Q @ np.linalg.lstsq(Q, W, rcond=None)[0]
    return np.linalg.lstsq(P.T @ W, P.T @ D.y, rcond=None)[0]


def cstat(D, test, vce, lags=None, kernel="bartlett"):
    """Difference-in-Hansen test that the listed instruments (excluded or exogenous regressors) are exogenous."""
    nm = D.nz + D.n1
    out = [i for i, v in enumerate(nm) if v in test]
    keep = [i for i in range(len(nm)) if i not in out]
    W, Q = D.W, D.Q
    if len(keep) < W.shape[1]:
        raise ModelError("The remaining instruments would not identify the model.")
    e = D.y - W @ _first(D, Q, W, vce, lags, kernel)
    S = meat(D, Q, e, vce, lags, kernel)
    J1 = _J(Q, W, D.y, _inv(S))
    J0 = _J(Q[:, keep], W, D.y, _inv(S[np.ix_(keep, keep)]))
    c = max(J1 - J0, 0)
    return c, len(out), float(stats.chi2.sf(c, len(out))), J0


def endog(D, vce, which=None, lags=None, kernel="bartlett"):
    """Endogeneity test: the regressors under test added to the instruments (robust Durbin-Wu-Hausman)."""
    ix = [i for i, v in enumerate(D.n2) if which is None or v in which]
    W = D.W
    Q = np.column_stack([D.Q, D.X2[:, ix]])
    e = D.y - W @ _first(D, Q, W, vce, lags, kernel)
    S = meat(D, Q, e, vce, lags, kernel)
    k = D.Q.shape[1]
    c = max(_J(Q, W, D.y, _inv(S)) - _J(D.Q, W, D.y, _inv(S[:k, :k])), 0)
    return c, len(ix), float(stats.chi2.sf(c, len(ix)))


def davidson_mackinnon(D, vce="iid", which=None):
    """Exogeneity test by the added first-stage residuals (Davidson and MacKinnon 1993; Wooldridge 1995)."""
    ix = [i for i, v in enumerate(D.n2) if which is None or v in which]
    v = D.X2[:, ix] - D.Q @ np.linalg.lstsq(D.Q, D.X2[:, ix], rcond=None)[0]
    X = np.column_stack([D.W, v])
    A = syminv(X.T @ X)
    b = A @ X.T @ D.y
    e = D.y - X @ b
    k = D.W.shape[1]
    vce = vce if D.model != "be" or vce == "iid" else "robust"
    V, df, _ = vcov(D.S, X, e, vce, A, D.groups, extra=0) if D.model != "be" else (A * float(e @ e) / (D.n - X.shape[1]), D.n - X.shape[1], 0)
    s = b[k:]
    F = float(s @ np.linalg.solve(V[k:, k:], s)) / len(ix)
    return dict(F=F, q=len(ix), df=df, p=float(stats.f.sf(F, len(ix), df)), b=s, se=np.sqrt(np.diag(V))[k:], names=[D.n2[i] for i in ix])


def controlfun(D, reps=299, seed=1, cb=None):
    """Control function estimates (equal to 2SLS in the linear model) with a bootstrap over units for every stage."""
    if D.model == "be":
        raise ModelError("The control function is not available for the between estimator.")

    def one(w):
        q = np.sqrt(w)[:, None]
        v = D.X2 - D.Q @ np.linalg.lstsq(D.Q * q, D.X2 * q, rcond=None)[0]
        X = np.column_stack([D.W, v])
        return np.linalg.lstsq(X * q, D.y * q[:, 0], rcond=None)[0]
    b = one(np.ones(D.n))
    r = np.random.default_rng(seed)
    N = D.S.N
    B = []
    for a in range(reps):
        w = np.bincount(r.integers(0, N, N), minlength=N)[D.S.id].astype(float)
        try:
            B.append(one(w))
        except np.linalg.LinAlgError:
            pass
        if cb:
            cb((a + 1) / reps)
    V = np.cov(np.array(B).T)
    k = D.W.shape[1]
    out = Res(D.n2 + D.n1 + ["Residual: " + v for v in D.n2], b, V, np.inf, n=D.n, dropped=D.dropped)
    out.endo = out.wald(range(k, len(b)))
    return out


# ------------------------------------------------------------- first stage
def kp(D, vce, lags=None, kernel="bartlett"):
    """Kleibergen-Paap rank statistics (LM and Wald), Cragg-Donald and Anderson statistics."""
    _, X, Z = D.partial()
    n, m, L = len(X), X.shape[1], Z.shape[1]
    Qz, Qx = Z.T @ Z / n, X.T @ X / n
    iz, ix = np.linalg.inv(np.linalg.cholesky(Qz)), np.linalg.inv(np.linalg.cholesky(Qx))
    T = iz @ (Z.T @ X / n) @ ix.T
    U, s, Vt = np.linalg.svd(T, full_matrices=True)
    V = Vt.T
    r2 = float(s[-1] ** 2)
    lost = D.lost + D.X1.shape[1]
    out = dict(anderson=n * r2 if not D.groups else (n - D.lost) * r2, cd=(n - lost - L) / L * r2 / (1 - r2), df=L - m + 1)
    out["anderson_p"] = float(stats.chi2.sf(out["anderson"], L - m + 1))
    if vce == "iid":
        return out | dict(lm=out["anderson"], lmp=out["anderson_p"], wald=np.nan, F=out["cd"])
    K = m - 1
    u22, v22 = U[K:, K:], V[K:, K:]
    h = lambda A: (lambda w, q: q @ np.diag(np.sqrt(np.maximum(w, 0))) @ q.T)(*np.linalg.eigh(A @ A.T))
    aq = U[:, K:] @ np.linalg.inv(u22) @ h(u22)
    bq = h(v22) @ np.linalg.inv(v22.T) @ V[:, K:].T
    B = np.kron(bq, aq.T)
    lab = B @ T.T.ravel()
    R = np.kron(ix, iz)
    for nm, res in (("lm", X), ("wald", X - Z @ np.linalg.lstsq(Z, X, rcond=None)[0])):
        M = np.column_stack([Z * res[:, [j]] for j in range(m)])
        S0 = _gmeat(D, M, vce, lags, kernel) / n
        C = B @ R @ S0 @ R.T @ B.T
        out[nm] = n * float(lab @ np.linalg.solve(C, lab))
    if vce == "robust" and D.groups:
        out["lm"] *= (n - D.lost) / n
    out["lmp"] = float(stats.chi2.sf(out["lm"], L - m + 1))
    N = D.S.N if vce == "cluster" else min(D.S.N, D.S.T) if vce == "two" else D.S.T
    if vce in ("cluster", "two", "dk", "time"):
        free = max(D.lost - D.S.N, 0) if D.groups else 0
        out["F"] = out["wald"] / (n - 1) * (n - D.X1.shape[1] - L - free) * (N - 1) / N / L
    else:
        out["F"] = out["wald"] / n * (n - lost - L) / L
    return out


def _gmeat(D, s, vce, lags=None, kernel="bartlett"):
    """Covariance (sum) of moment contributions s."""
    if D.model == "be":
        return s.T @ s
    return vcov(D.S, s, np.ones(len(s)), vce, np.eye(s.shape[1]), D.groups, lags, kernel, small=False)[0]


def first(D, vce, lags=None, kernel="bartlett"):
    """First-stage regressions: excluded-instrument F, partial and Shea R2, Sanderson-Windmeijer and effective F."""
    y, X, Z = D.partial()
    n, m, L = len(y), X.shape[1], Z.shape[1]
    P = np.linalg.lstsq(Z, X, rcond=None)[0]
    Xh = Z @ P
    E = X - Xh
    vce = vce if D.model != "be" or vce == "iid" else "robust"
    A = syminv(Z.T @ Z)
    k = L + D.X1.shape[1]
    XX, HH = np.linalg.inv(X.T @ X), np.linalg.inv(Xh.T @ Xh)
    out = []
    for j in range(m):
        d = dict(name=D.n2[j], b=P[:, j])
        V, df = _fv(D, Z, E[:, j], vce, A, k, lags, kernel)
        d["fit"] = Res(D.nz, P[:, j], V, df)
        w = float(P[:, j] @ np.linalg.solve(V, P[:, j]))
        d["F"], d["df"] = (w / L, L, df), df
        d["pF"] = float(stats.f.sf(w / L, L, df))
        d["r2"] = 1 - float(E[:, j] @ E[:, j]) / float(X[:, j] @ X[:, j])
        d["shea"] = XX[j, j] / HH[j, j]
        if m == 1:
            q = np.linalg.cholesky(np.linalg.inv(Z.T @ Z / n))       # orthonormal instruments
            pt = q.T @ (Z.T @ X[:, 0] / n)
            W2 = q.T @ meat(D, Z, E[:, 0], vce, lags, kernel) @ q / n * ((n - D.lost) / (n - k - D.lost) if vce in ("iid", "robust", "nw") else (n - 1) / n * (lambda g: g / (g - 1))(D.S.N if vce == "cluster" else min(D.S.N, D.S.T) if vce == "two" else D.S.T))
            tr = np.trace(W2)
            Fe = n * float(pt @ pt) / tr
            ev = np.linalg.eigvalsh(W2).max()
            cv = {}
            for tau in (5, 10, 20, 30):
                x = 100 / tau
                ke = tr ** 2 * (1 + 2 * x) / (np.trace(W2 @ W2) + 2 * x * tr * ev)
                cv[tau] = float(stats.ncx2.isf(.05, ke, x * ke) / ke)
            d["eff"] = (Fe, cv)
        elif L >= m:                                # Sanderson and Windmeijer (2016)
            o = [i for i in range(m) if i != j]
            g = np.linalg.lstsq(Xh[:, o], X[:, j], rcond=None)[0]
            u = X[:, j] - X[:, o] @ g
            c = np.linalg.lstsq(Z, u, rcond=None)[0]
            V, df = _fv(D, Z, u - Z @ c, vce, A, k, lags, kernel)
            w = float(c @ np.linalg.solve(V, c))
            d["sw"] = (w / (L - m + 1), L - m + 1, df, float(stats.f.sf(w / (L - m + 1), L - m + 1, df)))
        out.append(d)
    return out


def _fv(D, Z, e, vce, A, k, lags, kernel):
    n = len(e)
    if vce == "iid":
        d = n - k - D.lost
        return A * float(e @ e) / d, d
    M = A @ meat(D, Z, e, vce, lags, kernel) @ A
    if vce in ("cluster", "two", "time", "dk"):
        N = D.S.N if vce == "cluster" else D.S.T if vce in ("time", "dk") else min(D.S.N, D.S.T)
        free = max(D.lost - D.S.N, 0) if D.groups else 0
        return M * (n - 1) / (n - k - free) * N / (N - 1), N - 1
    d = n - k - D.lost
    return M * (n - D.lost) / d, d


def stockyogo(L, m):
    """Critical values of Stock and Yogo (2005) for L instruments and m endogenous regressors."""
    out = {}
    for k, v in SY.items():
        q = v.get(str(m), {}).get(str(L))
        if q is not None:
            out[k] = q
    return out


# ---------------------------------------------- inference robust to weak instruments
def _clrp(lr, rk, k):
    """P-value of the conditional likelihood ratio test (Andrews, Moreira and Stock 2007)."""
    if k == 1:
        return float(stats.chi2.sf(lr, 1))
    x = (np.arange(400) + .5) / 400                # sine of the angle, one-dimensional quadrature
    a = np.pi * (x - .5)
    s = np.sin(a)
    w = np.cos(a) ** (k - 2)
    w = w / w.sum()
    return float(1 - (w * stats.chi2.cdf((rk + lr) / (1 + rk * s ** 2 / max(lr, 1e-12)), k)).sum())


def weakstats(D, b0, vce, lags=None, kernel="bartlett", part=None):
    """Anderson-Rubin, Kleibergen K and J and CLR statistics at b0, score form."""
    y, X, Z = part or D.partial()
    n, L, m = len(y), Z.shape[1], X.shape[1]
    e = y - X @ np.atleast_1d(b0)
    s = Z.T @ e
    if vce == "iid":
        c = np.column_stack([e, X])
        r = c - Z @ np.linalg.lstsq(Z, c, rcond=None)[0]
        Om = r.T @ r / (n - L - D.X1.shape[1] - D.lost)
        S = np.kron(Om, Z.T @ Z)
    else:
        S = _gmeat(D, np.column_stack([Z * e[:, None]] + [Z * X[:, [j]] for j in range(m)]), vce, lags, kernel)
    Pe = S[:L, :L]
    Pi = _inv(Pe)
    ar = float(s @ Pi @ s)
    De = np.column_stack([Z.T @ X[:, j] - S[(j + 1) * L:(j + 2) * L, :L] @ Pi @ s for j in range(m)])
    h = De.T @ Pi @ s
    k = float(h @ np.linalg.lstsq(De.T @ Pi @ De, h, rcond=None)[0])
    out = dict(AR=(ar, L, float(stats.chi2.sf(ar, L))), K=(k, m, float(stats.chi2.sf(k, m))))
    if L > m:
        out["J"] = (ar - k, L - m, float(stats.chi2.sf(ar - k, L - m)))
    if m == 1:
        Vd = S[L:, L:] - S[L:, :L] @ Pi @ S[:L, L:]
        rk = float(De[:, 0] @ _inv(Vd) @ De[:, 0])
        lr = .5 * (ar - rk + np.sqrt(max((ar + rk) ** 2 - 4 * rk * (ar - k), 0)))
        out["CLR"] = (lr, None, _clrp(lr, rk, L))
    return out


def weaksets(D, r, vce, level=95, points=161, wide=8., lags=None, kernel="bartlett", cb=None):
    """Confidence sets by test inversion for one endogenous regressor."""
    if D.X2.shape[1] != 1:
        raise ModelError("Confidence sets by test inversion are drawn for one endogenous regressor. With more, use the joint tests.")
    P = D.partial()
    b, s = r.b[0], r.se[0]
    g = np.linspace(b - wide * s, b + wide * s, points)
    keys = ["AR", "K", "CLR"]
    p = {k: np.empty(points) for k in keys}
    f = lambda v: weakstats(D, [v], vce, lags, kernel, P)
    for i, v in enumerate(g):
        t = f(v)
        for k in keys:
            p[k][i] = t[k][2]
        if cb:
            cb((i + 1) / points)
    p["Wald"] = 2 * stats.norm.sf(np.abs(g - b) / s)
    a = 1 - level / 100
    sets = {}
    for k, v in p.items():
        o = v > a
        I = []
        i = 0
        while i < points:
            if o[i]:
                j = i
                while j + 1 < points and o[j + 1]:
                    j += 1
                ends = []
                for q, w in ((i, i - 1), (j, j + 1)):
                    if w < 0 or w >= points:
                        ends.append(-np.inf if w < 0 else np.inf)
                    elif k == "Wald":
                        ends.append(b + (1 if w > q else -1) * s * stats.norm.isf(a / 2))
                    else:
                        ends.append(float(optimize.brentq(lambda u: f(u)[k][2] - a, *sorted((g[q], g[w])), xtol=1e-7 * s + 1e-15)))
                I.append(tuple(ends))
                i = j
            i += 1
        sets[k] = I
    return dict(grid=g, p=p, sets=sets, zero=f(0.), level=level)


# ----------------------------------------------- random effects, other designs
def reiv(S, y, X2, X1, Z, names, how="g2", vce="iid", nosa=False):
    """G2SLS of Balestra and Varadharajan-Krishnakumar (1987) and EC2SLS of Baltagi (1981)."""
    X, Q = np.column_stack([X2, X1]), np.column_stack([Z, X1])
    dm, bar = lambda a: a - S.mean(a), S.mean
    Wq, Bq = dm(Q), bar(Q)
    kw = [i for i in range(X.shape[1]) if dm(X)[:, i].std() > 1e-9 * max(X[:, i].std(), 1e-300)]
    b = tsls(dm(y), dm(X)[:, kw], Wq[:, indep(Wq)])[0]
    u = dm(y) - dm(X)[:, kw] @ b
    se2 = float(u @ u) / (S.n - S.N - len(kw))
    C = np.ones((S.N, 1))
    f = lambda a: gmean(a, S.id, False)
    XB, QB, yB = np.column_stack([f(X), C]), np.column_stack([f(Q), C]), f(y)
    q = indep(QB)
    if S.N <= XB.shape[1]:
        raise ModelError("There are too few units for the between step.")
    if nosa:                                       # between residual variance less the within share
        bB = tsls(yB, XB, QB[:, q])[0]
        e = yB - XB @ bB
        su2 = max(float(e @ e) / (S.N - XB.shape[1]) - se2 * float(np.mean(1 / S.Ti)), 0)
    else:
        w = np.sqrt(S.Ti)[:, None]
        bB = tsls(yB, XB, QB[:, q])[0]
        e = (yB - XB @ bB) * w[:, 0]
        G = XB * w
        H = QB[:, q]
        Ph = H @ np.linalg.lstsq(H, XB, rcond=None)[0]
        A = np.linalg.inv(Ph.T @ XB)
        tr = float(np.trace(np.linalg.inv(G.T @ G) @ (G * S.Ti[:, None]).T @ G))
        su2 = max((float(e @ e) - (S.N - XB.shape[1]) * se2) / (S.n - tr), 0)
    th = theta(S, se2, su2)[S.id]
    st = lambda a: a - (th * bar(a) if a.ndim == 1 else th[:, None] * bar(a))
    sg = lambda a: np.column_stack([st(a), 1 - th])
    ys, Xs = st(y), sg(X)
    if how == "ec":
        Qs = np.column_stack([Wq, Bq * (1 - th)[:, None], 1 - th])
    else:
        Qs = sg(Q)
    Qs = Qs[:, indep(Qs)]
    P = Qs @ np.linalg.lstsq(Qs, Xs, rcond=None)[0]
    if len(indep(P)) < Xs.shape[1]:
        raise ModelError("The instruments do not identify all the coefficients.")
    A = syminv(P.T @ Xs)
    bb = A @ P.T @ ys
    e = ys - Xs @ bb
    k = len(bb)
    if vce == "iid":
        V, df = A * float(e @ e) / (S.n - k), np.inf
    else:
        V, df = A @ crude(P * e[:, None], S.id) @ A * S.N / (S.N - 1), np.inf
    r = Res(list(names) + ["Constant"], bb, V, df, n=S.n, s2=se2, sigma_u=su2 ** .5, sigma_e=se2 ** .5, dropped=[], vce=vce, est=how)
    r.ue = y - X @ bb[:-1] - bb[-1]
    r.r2 = fit_r2(S, y, X @ bb[:-1])
    r.over = None
    q = Qs.shape[1] - k
    if q > 0:
        if vce == "iid":
            g = Qs @ np.linalg.lstsq(Qs, e, rcond=None)[0]
            J = S.n * float(g @ e) / float(e @ e)
        else:
            J = _J(Qs, Xs, ys, _inv(crude(Qs * e[:, None], S.id)))
        r.over = (J, q, float(stats.chi2.sf(J, q)), "Sargan" if vce == "iid" else "Hansen J")
    return r


def lewbel(S, y, X2, X1, n2, n1, model="fe", Z=None, nz=()):
    """Instruments built from heteroskedastic first-stage errors (Lewbel 2012)."""
    g = [S.id] + ([S.t] if model == "two" else []) if model in ("fe", "two") else []
    f = (lambda a: absorb(a, g)) if g else (lambda a: a - a.mean(0))
    A, B = f(X1), f(X2)
    if not A.shape[1]:
        raise ModelError("The method builds its instruments from the exogenous regressors. Choose at least one.")
    H = A if Z is None or not Z.shape[1] else np.column_stack([A, f(Z)])
    e = B - H @ np.linalg.lstsq(H, B, rcond=None)[0]
    G, nm, bp = [], [], []
    for j in range(B.shape[1]):
        w = e[:, j] ** 2
        C = np.column_stack([A, np.ones(S.n)])
        q = w - C @ np.linalg.lstsq(C, w, rcond=None)[0]
        lm = S.n * (1 - float(q @ q) / float(((w - w.mean()) ** 2).sum()))
        bp.append((n2[j], lm, A.shape[1], float(stats.chi2.sf(lm, A.shape[1]))))
        for i in range(A.shape[1]):
            G.append((A[:, i] - A[:, i].mean()) * e[:, j])
            nm.append(f"({n1[i]} - mean) x residual of {n2[j]}")
    G = np.column_stack(G)
    if Z is not None and Z.shape[1]:
        G, nm = np.column_stack([Z, G]), list(nz) + nm
    return G, nm, bp


def plausible(D, r, lo, hi, points=5, vce="cluster", level=95, om=None):
    """Union of confidence intervals and local-to-zero intervals when instruments may enter the outcome equation (Conley, Hansen and Rossi 2012)."""
    from itertools import product
    L = D.Z.shape[1]
    lo, hi = np.broadcast_to(lo, L).astype(float), np.broadcast_to(hi, L).astype(float)
    pts = points if points ** L <= 4000 else max(2, int(4000 ** (1 / L)))
    ax = [np.unique(np.linspace(a, b, pts)) for a, b in zip(lo, hi)]
    if np.prod([len(a) for a in ax]) > 5000:
        raise ModelError("There are too many combinations. Use fewer instruments.")
    W, Q = D.W, D.Q
    P = Q @ np.linalg.lstsq(Q, W, rcond=None)[0]
    A = syminv(P.T @ W)
    b0, T = A @ P.T @ D.y, A @ P.T @ D.Z
    f = float(np.mean(np.diag(r.V) / np.maximum(np.diag(A @ meat(D, P, r.e, r.vce) @ A if r.vce != "iid" else A * float(r.e @ r.e) / D.n), 1e-300)))
    L0, U0 = np.full(len(b0), np.inf), np.full(len(b0), -np.inf)
    z = r.tcrit(level)
    curve = []
    for g in product(*ax):
        g = np.array(g)
        b = b0 - T @ g
        e = D.y - D.Z @ g - W @ b
        V = (A * float(e @ e) / D.n if r.vce == "iid" else A @ meat(D, P, e, r.vce) @ A) * f
        s = np.sqrt(np.diag(V))
        L0, U0 = np.minimum(L0, b - z * s), np.maximum(U0, b + z * s)
        curve.append(np.r_[g, b[0], s[0]])
    mu = (lo + hi) / 2
    Om = np.diag(((hi - lo) / 2) ** 2 / 3) if om is None else om       # prior of the direct effects: uniform on the range
    bl = b0 - T @ mu
    Vl = r.V + T @ Om @ T.T
    sl = np.sqrt(np.diag(Vl))
    return dict(names=r.names, lo=L0, hi=U0, ltz=(bl, sl, bl - 1.96 * sl, bl + 1.96 * sl), curve=np.array(curve), z=z)


def kinky(D, rho, level=95, reps=399, seed=1):
    """Kinky least squares (Kiviet 2020): estimates for postulated correlations between the regressor and the error, without instruments."""
    if D.X2.shape[1] != 1:
        raise ModelError("Kinky least squares needs exactly one endogenous regressor.")
    if D.model == "be":
        raise ModelError("Kinky least squares is not available for the between estimator.")
    W, y = D.W, D.y
    k = W.shape[1]
    M = np.column_stack([y, W])
    rho = np.asarray(rho, float)
    mom = np.array([gsum(M * M[:, [j]], D.S.id, D.S.N) for j in range(k + 1)])     # by unit
    n = D.n - D.lost

    def one(G):
        A = np.linalg.inv(G[1:, 1:])
        b = A @ G[1:, 0]
        s2 = (G[0, 0] - G[1:, 0] @ b) / n
        sx2 = G[1, 1] / D.n
        c = A[:, 0] * D.n                          # inverse moment matrix, first column
        t = 1 - rho ** 2 * sx2 * c[0]
        with np.errstate(invalid="ignore"):
            se = np.sqrt(np.where(t > 0, s2 / t, np.nan))
        return b[:, None] - np.outer(c, rho * np.sqrt(sx2) * se)
    B = one(mom.sum(1))
    r = np.random.default_rng(seed)
    bs = []
    for _ in range(reps):
        w = np.bincount(r.integers(0, D.S.N, D.S.N), minlength=D.S.N)
        bs.append(one(np.einsum("i,jik->jk", w, mom)))
    se = np.nanstd(np.array(bs), 0, ddof=1)
    z = stats.norm.isf((1 - level / 100) / 2)
    return dict(rho=rho, b=B[0], se=se[0], lo=B[0] - z * se[0], hi=B[0] + z * se[0], names=D.n2 + D.n1, B=B, SE=se)


def fejiv(S, y, x, X1, Z, name):
    """Jackknife IV with unit effects and many instruments (Chao, Swanson and Woutersen 2023)."""
    n = S.n
    if n > 4000:
        raise ModelError("The jackknife IV estimator builds matrices of the size of the sample. It is limited to 4,000 observations here.")
    M = absorb(np.column_stack([y, x, X1, Z]), [S.id])
    y_, x_, W, Zd = M[:, 0], M[:, 1], M[:, 2:2 + X1.shape[1]], M[:, 2 + X1.shape[1]:]
    W, Zd = W[:, indep(W)] if W.shape[1] else W, Zd
    pr = lambda B: B @ np.linalg.pinv(B.T @ B) @ B.T if B.shape[1] else np.zeros((n, n))
    MQ = np.eye(n) - (S.id[:, None] == S.id[None]) / S.Ti[S.id][:, None]
    Pw = pr(W)
    Zt = Zd - Pw @ Zd
    Po = pr(Zt[:, indep(Zt)])
    MX = MQ - Pw - Po
    th = np.linalg.solve(MX * MX, np.diag(Po))
    R = Po - (MX * th) @ MX
    d = float(x_ @ R @ x_)
    b = float(x_ @ R @ y_) / d
    e = MX @ (y_ - b * x_)
    H = np.linalg.inv(MQ * MQ)
    vs, ue = H @ (e * e), H @ (e * (MX @ x_))
    g = R @ x_
    V = (float((g ** 2 * vs).sum()) + float(ue @ (R * R) @ ue)) / d ** 2
    return Res([name], np.array([b]), np.array([[V]]), np.inf, n=n, K=Zt.shape[1])
