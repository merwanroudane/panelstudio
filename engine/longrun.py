"""Estimators of the long-run relation: pooled Bewley, system PMG, Breitung, MGMW, PME, FMOLS, DOLS, and CCE variants.

Developed by Dr Merwan Roudane. Conventions of xtpb, xtpanelcoint, xtpcmg, xtdyncce, xtgcce, xtbestcce and xttvpivmg.
"""
import itertools
import numpy as np
from .base import CHI2, NORM, Fit, ModelError, cd, cube, diff, lag, mg, out, syminv, wald

LAB = {"pb": "Pooled Bewley (PB)", "pbj": "Pooled Bewley, jackknife", "pbb": "Pooled Bewley, bootstrap", "spmg": "System PMG", "breitung": "Breitung two-step", "mgmw": "MGMW (sub-period means)",
       "fmg": "Group-mean FMOLS", "fmp": "Pooled FMOLS", "dg": "Group-mean DOLS", "dp": "Pooled DOLS", "fe": "Fixed effects OLS"}


def load(df, y, xs, balanced=False):
    """Lists of T_i arrays (consecutive periods), or T x N arrays."""
    A, ids, t = cube(df, [y] + list(xs))
    Y, X = A[y], np.stack([A[v] for v in xs], 2)
    ok = np.isfinite(Y) & np.isfinite(X).all(2)
    if balanced:
        r = ok.any(1)
        Y, X, ok, t = Y[r], X[r], ok[r], t[r]
        if not ok.all():
            raise ModelError("This estimator needs a balanced panel for the chosen variables.")
        return Y, X, ids, t
    o, u = [], []
    for i in range(Y.shape[1]):
        j = np.flatnonzero(ok[:, i])
        if len(j):
            if j[-1] - j[0] + 1 != len(j):
                raise ModelError(f"Unit number {i + 1} has gaps inside its sample. This estimator needs consecutive periods.")
            o.append((Y[j, i], X[j, i]))
            u.append(i)
    return o, ids[u], t, (Y.shape, [np.flatnonzero(ok[:, i]) for i in u], u)


def _res(names, b, V, **k):
    b, V = np.asarray(b, float), np.atleast_2d(V)
    return dict(names=list(names), b=b, V=V, se=np.sqrt(np.maximum(np.diag(V), 0)), warn=k.pop("warn", []), **k)


# ------------------------------------------------------------- pooled Bewley
def _pbparts(y, X, p):
    T, k = X.shape
    n = T - p
    if n < (p + 1) * k + p + 2:
        raise ModelError(f"The pooled Bewley estimator needs at least {(p + 1) * k + 2 * p + 2} periods per unit (per half sample for the jackknife) with {p} lag(s) and {k} regressor(s).")
    c = lambda a: a - a.mean(0)
    L = lambda a, j: a[p - j:T - j]
    H = c(np.column_stack([L(X, j) for j in range(p + 1)] + [L(y, j) for j in range(1, p + 1)]))
    Z = np.column_stack([L(X, j) - L(X, j + 1) for j in range(p)] + [L(y, j) - L(y, j + 1) for j in range(p)])
    Q = np.linalg.qr(H)[0]
    Zt = Q @ (Q.T @ Z)
    M = lambda a: (lambda f: f - Zt @ np.linalg.lstsq(Zt, f, rcond=1e-12)[0])(Q @ (Q.T @ a))
    Xc, yc = c(X[p:]), c(y[p:])
    MX, My = M(Xc), M(yc)
    return Xc.T @ MX, MX.T @ yc, MX, My


def _pbfit(S, p):
    P = [_pbparts(y, X, p) for y, X in S]
    A, g = sum(a[0] for a in P), sum(a[1] for a in P)
    return syminv(A) @ g, A, P


def _pbV(A, W):
    N = len(W)
    iA = syminv(A / N)
    return iA @ (W.T @ W / N) @ iA / N


def _pbjk(S, p, kap=1 / 3):
    b, A, P = _pbfit(S, p)
    H = [[], []]
    for y, X in S:
        T = len(y)
        a = T // 2 if T % 2 == 0 else (T + 1) // 2
        H[0].append((y[:a], X[:a]))
        H[1].append((y[a if T % 2 == 0 else a - 1:], X[a if T % 2 == 0 else a - 1:]))
    f = [_pbfit(h, p) for h in H]
    bj = b - kap * ((f[0][0] + f[1][0]) / 2 - b)
    w = lambda Q: np.array([(MX.T @ (My - MX @ bj)) for _, _, MX, My in Q])
    return bj, _pbV(A, (1 + kap) * w(P) - 2 * kap * w(f[0][2]) - 2 * kap * w(f[1][2]))


def pb(df, y, xs, p=1, bias="none", reps=500, seed=1, btx="varx", px=None, common=False, level=95, cb=None):
    """Pooled Bewley (Chudik, Pesaran and Smith 2023); bias: none, jackknife, bootstrap."""
    S, ids, t, pos = load(df, y, xs)
    b, A, P = _pbfit(S, p)
    N, k = len(S), len(xs)
    wv = lambda b, A, P: _pbV(A, np.array([MX.T @ (My - MX @ b) for _, _, MX, My in P]))
    V = wv(b, A, P)
    raw = b
    ci = None
    if bias == "jackknife":
        b, V = _pbjk(S, p)
    if bias == "bootstrap" or (bias == "jackknife" and reps):
        px = px or p
        r = np.random.default_rng(seed)
        th = raw if bias == "bootstrap" else b
        G = []
        for Y, X in S:
            T, D = len(Y), np.diff(X, axis=0)
            dy = np.diff(Y)
            Z = np.column_stack([np.ones(T - p), Y[p - 1:-1] - X[p - 1:-1] @ th] + [D[p - 1 - j:T - 1 - j] for j in range(p)] + [dy[p - 1 - j:T - 1 - j] for j in range(1, p)])
            g = np.linalg.lstsq(Z, dy[p - 1:], rcond=1e-12)[0]
            u = np.r_[np.zeros(p), dy[p - 1:] - Z @ g]
            hx = ux = None
            if btx != "fixed":
                R = np.column_stack([np.ones(T - px)] + [D[px - 1 - j:T - 1 - j] for j in range(1, px)] + ([dy[px - 1 - j:T - 1 - j] for j in range(1, px)] if btx == "varxy" else []))
                hx = np.linalg.lstsq(R, D[px - 1:], rcond=1e-12)[0]
                ux = np.vstack([np.zeros((px, k)), D[px - 1:] - R @ hx])
            G.append((g, u, hx, ux))
        Tn, pp = pos[0][0], pos[1]

        def sim():
            c = r.choice([-1., 1.], Tn)
            o = []
            for (Y, X), (g, u, hx, ux), j in zip(S, G, pp):
                T = len(Y)
                a = c[j] if common else r.choice([-1., 1.], T)
                Ys, Xs = Y.copy(), X.copy()
                if btx == "varx" and px == 1:
                    Xs[1:] = X[0] + np.cumsum(hx[0] + ux[1:] * a[1:, None], 0)
                elif btx != "fixed":
                    m = max(p, px)
                if btx != "fixed" and not (btx == "varx" and px == 1):
                    for s in range(px, T):
                        h = [np.ones(1)] + [Xs[s - q] - Xs[s - q - 1] for q in range(1, px)] + ([np.array([Ys[s - q] - Ys[s - q - 1]]) for q in range(1, px)] if btx == "varxy" else [])
                        Xs[s] = Xs[s - 1] + np.concatenate(h) @ hx + ux[s] * a[s]
                        if btx == "varxy" and s >= p:
                            z = np.r_[1., Ys[s - 1] - Xs[s - 1] @ th, (Xs[s - np.arange(p)] - Xs[s - 1 - np.arange(p)]).ravel(), [Ys[s - q] - Ys[s - q - 1] for q in range(1, p)]]
                            Ys[s] = Ys[s - 1] + z @ g + u[s] * a[s]
                if btx != "varxy":
                    d = np.diff(Xs, axis=0)
                    f = g[0] + sum(d[p - 1 - q:T - 1 - q] @ g[2 + q * k:2 + (q + 1) * k] for q in range(p)) + u[p:] * a[p:]
                    ec = Xs @ th
                    for s in range(p, T):
                        Ys[s] = Ys[s - 1] + f[s - p] + g[1] * (Ys[s - 1] - ec[s - 1]) + sum(g[2 + p * k + q - 1] * (Ys[s - q] - Ys[s - q - 1]) for q in range(1, p))
                o.append((Ys, Xs))
            return o
        B, Q = [], []
        for m in range(reps):
            s = sim()
            if bias == "jackknife":
                c, W = _pbjk(s, p)
            else:
                c, A1, P1 = _pbfit(s, p)
                W = wv(c, A1, P1)
            B.append(c), Q.append(np.sqrt(np.diag(W)))
            if cb:
                cb((m + 1) / reps)
        B, Q = np.array(B), np.array(Q)
        if bias == "bootstrap":
            e = B.mean(0) - raw
            b = raw - e
            V = wv(b, A, P)
            tq = np.quantile(np.abs((B - e - raw) / Q), level / 100, axis=0)
        else:
            tq = np.quantile(np.abs((B - th) / Q), level / 100, axis=0)
        s = np.sqrt(np.diag(V))
        ci = np.column_stack([b - tq * s, b + tq * s])
    # unit-by-unit error correction with the estimated long run
    ec, E = [], np.full(pos[0], np.nan)
    for (Y, X), j, i in zip(S, pos[1], pos[2]):
        e = Y - X @ b
        D, dy = np.diff(X, axis=0), np.diff(Y)
        T = len(Y)
        Z = np.column_stack([e[p - 1:-1]] + [D[p - 1 - q:T - 1 - q] for q in range(p)] + [dy[p - 1 - q:T - 1 - q] for q in range(1, p)] + [np.ones(T - p)])
        f = Fit(dy[p - 1:], Z)
        ec.append([f.b[0], f.se()[0], 1 - f.rss / f.tss])
        E[j[p:], i] = f.u
    ec = np.array(ec)
    return _res(xs, b, V, raw=raw, ci=ci, ec=ec, ids=ids, U=E, cd=cd(E), n=sum(len(s[0]) for s in S), N=N)


# --------------------------------------------------- system PMG and Breitung
def _sys(S, p):
    o = []
    for Y, X in S:
        Z = np.column_stack([Y, X])
        T = len(Z)
        D = np.diff(Z, axis=0)
        W = np.column_stack([D[p - 1 - j:T - 1 - j] for j in range(1, p)] + [np.ones(T - p)])
        if T - p < W.shape[1] + Z.shape[1] + 2:
            raise ModelError(f"Each unit needs at least {p + W.shape[1] + Z.shape[1] + 2} periods for this lag order.")
        M = lambda a: out(a, W)
        o.append((M(D[p - 1:]), M(Y[p - 1:-1]), M(X[p - 1:-1])))
    return o


def _spmg(o, b, tol, maxit):
    def step(b):
        F, G = [], []
        for dz, y, x in o:
            e = y - x @ b
            f = e @ dz / (e @ e)
            u = dz - np.outer(e, f)
            F.append(f), G.append(np.linalg.inv(u.T @ u / len(u)))
        return F, G
    F, G = step(b)
    for it in range(maxit):
        k = o[0][2].shape[1]
        A, v = np.zeros((k, k)), np.zeros(k)
        for (dz, y, x), f, g in zip(o, F, G):
            A += (f @ g @ f) * (x.T @ x)
            v += x.T @ (dz - np.outer(y, f)) @ g @ f
        n = -np.linalg.solve(A, v)
        F, G = step(n)
        d = np.abs(n - b).max()
        b = n
        if d < tol:
            break
    A = sum((f @ g @ f) * (x.T @ x) for (_, _, x), f, g in zip(o, F, G))
    return b, syminv(A), np.array(F), it + 1, d < tol


def _eg(S):
    y, x = np.concatenate([a - a.mean() for a, _ in S]), np.vstack([b - b.mean(0) for _, b in S])
    return np.linalg.lstsq(x, y, rcond=None)[0]


def spmg(df, y, xs, p=2, tol=1e-6, maxit=500, boot=0, seed=1, level=95, cb=None):
    """System PMG (Chudik, Pesaran and Smith 2023): one long-run relation, every variable may adjust."""
    S, ids, t, pos = load(df, y, xs)
    o = _sys(S, p)
    b, V, F, it, ok = _spmg(o, _eg(S), tol, maxit)
    ci = None
    if boot:
        r = np.random.default_rng(seed)
        U = []
        for (Y, X), f in zip(S, F):
            Z = np.column_stack([Y, X])
            T, D = len(Z), np.diff(Z, axis=0)
            e = Z[:, 0] - X @ b
            R = np.column_stack([D[p - 1 - j:T - 1 - j] for j in range(1, p)] + [np.ones(T - p)])
            d = D[p - 1:] - np.outer(e[p - 1:-1], f)
            C = np.linalg.lstsq(R, d, rcond=None)[0]
            U.append((Z, f, C, d - R @ C))
        m, Q = Z.shape[1], []
        for q in range(boot):
            w = r.choice([-1., 1.], pos[0][0])
            Sb = []
            for (Z, f, C, u), j in zip(U, pos[1]):
                Zs, a = Z.copy(), w[j]
                for s in range(p, len(Z)):
                    h = np.concatenate([Zs[s - l] - Zs[s - l - 1] for l in range(1, p)] + [np.ones(1)])
                    Zs[s] = Zs[s - 1] + f * (Zs[s - 1, 0] - Zs[s - 1, 1:] @ b) + h @ C + u[s - p] * a[s]
                Sb.append((Zs[:, 0], Zs[:, 1:]))
            try:
                c, W, _, _, k = _spmg(_sys(Sb, p), b, tol, 100)
                if k:
                    Q.append(np.abs(c - b) / np.sqrt(np.diag(W)))
            except np.linalg.LinAlgError:
                pass
            if cb:
                cb((q + 1) / boot)
        s = np.sqrt(np.diag(V))
        if len(Q) >= 10:
            h = np.quantile(np.array(Q), level / 100, axis=0)
            ci = np.column_stack([b - h * s, b + h * s])
    return _res(xs, b, V, ci=ci, adj=F, adjn=[y] + list(xs), ids=ids, iters=it, ok=ok, n=sum(len(s[0]) - p for s in S), N=len(S), warn=[] if ok else ["The iterations did not converge. Try another lag order."])


def breitung(df, y, xs, p=2):
    """Breitung (2005) two-step estimator of one long-run relation."""
    S, ids, t, _ = load(df, y, xs)
    o = _sys(S, p)
    k = len(xs)
    A, v, Q = np.zeros((k, k)), np.zeros(k), []
    al = []
    for (Y, X), (dz, yl, xl) in zip(S, o):
        T = len(Y)
        e = Fit(Y, np.column_stack([X, np.ones(T)])).u
        Z = np.column_stack([Y, X])
        D = np.diff(Z, axis=0)
        R = np.column_stack([e[p - 1:-1]] + [D[p - 1 - j:T - 1 - j] for j in range(1, p)] + [np.ones(T - p)])
        c = np.linalg.lstsq(R, D[p - 1:], rcond=None)[0]
        u = D[p - 1:] - R @ c
        g = np.linalg.inv(u.T @ u / (T - 1 - p))
        a = c[0]
        al.append(a)
        z = dz @ (g @ a) / (a @ g @ a) - yl
        A += xl.T @ xl
        v += xl.T @ z
        Q.append((z, xl))
    b = -np.linalg.solve(A, v)
    M = sum(((z + x @ b) @ (z + x @ b) / (len(z) - 1)) * (x.T @ x) for z, x in Q)
    iA = syminv(A)
    return _res(xs, b, iA @ M @ iA, adj=np.array(al), adjn=[y] + list(xs), ids=ids, n=sum(len(a[0]) for a in Q), N=len(S))


def mgmw(df, y, xs, q=5):
    """Estimator from means of q sub-periods (Müller and Watson approach for panels)."""
    S, ids, t, _ = load(df, y, xs)
    k = len(xs)
    A, v, P = np.zeros((k, k)), np.zeros(k), []
    for Y, X in S:
        m = len(Y) // q
        if m < 1:
            raise ModelError(f"Each unit needs at least {q} periods.")
        a = Y[:m * q].reshape(q, m).mean(1)
        c = X[:m * q].reshape(q, m, k).mean(1)
        a, c = a - a.mean(), c - c.mean(0)
        P.append((a, c))
        A += c.T @ c
        v += c.T @ a
    b, iA = np.linalg.solve(A, v), syminv(A)
    g = np.array([c.T @ (a - c @ b) for a, c in P])
    return _res(xs, b, iA @ (g.T @ g) @ iA, ids=ids, n=sum(len(s[0]) for s in S), N=len(S))


def pme(df, vs, q=2, delta=.25, rank=None):
    """Pooled minimum eigenvalue estimator (Chudik, Pesaran and Smith): number of long-run relations and their coefficients."""
    S, ids, t, _ = load(df, vs[0], vs[1:])
    m, n = len(vs), len(S)
    W = []
    Tm = np.mean([len(s[0]) for s in S])
    for Y, X in S:
        Z = np.column_stack([Y, X])
        h = len(Z) // q
        w = Z[:h * q].reshape(q, h, m).mean(1)
        W.append(w - w.mean(0))
    Q = sum(w.T @ w for w in W) / (n * q)
    ev, U = np.linalg.eigh(Q)
    d = np.sqrt(np.diag(Q))
    er = np.linalg.eigvalsh(Q / np.outer(d, d))
    r = int((er < Tm ** -delta).sum()) if rank is None else rank
    o = dict(names=vs, Q=Q, ev=ev, er=er, thr=Tm ** -delta, r=r, N=n, T=Tm, q=q)
    if 0 < r < m:
        B = U[:, :r]
        Th = B[r:] @ np.linalg.inv(B[:r])
        B0 = np.vstack([np.eye(r), Th])
        iQ = np.linalg.inv(Q[r:, r:])
        z = np.array([((w.T @ (w @ B0)) / q)[r:].T.ravel() for w in W])
        K = np.kron(np.eye(r), iQ)
        V = K @ (z.T @ z / n) @ K / n
        o |= dict(theta=Th, se=np.sqrt(np.diag(V)).reshape(r, m - r).T)
    return o


# -------------------------------------------------------------- FMOLS, DOLS
def lrw(kern, M, T):
    j = np.arange(1, T)
    x = j / M
    with np.errstate(all="ignore"):
        if kern == "parzen":
            return np.where(x <= .5, 1 - 6 * x ** 2 + 6 * x ** 3, np.where(x < 1, 2 * (1 - x) ** 3, 0))
        if kern == "qs":
            a = 6 * np.pi * x / 5
            return 25 / (12 * np.pi ** 2 * x ** 2) * (np.sin(a) / a - np.cos(a))
        return np.where(x < 1, 1 - x, 0)


def andrews(v, kern="bartlett"):
    T = len(v)
    a, b = v[:-1], v[1:]
    r = (a * b).sum(0) / np.maximum((a * a).sum(0), 1e-300)
    s = ((b - a * r) ** 2).sum(0) / T
    d = (s ** 2 / (1 - r) ** 4).sum() or 1e-10
    a2 = (4 * r ** 2 * s ** 2 / (1 - r) ** 8).sum() / d
    a1 = (4 * r ** 2 * s ** 2 / ((1 - r) ** 6 * (1 + r) ** 2)).sum() / d
    return max(float(np.ceil({"bartlett": 1.1447 * (a1 * T) ** (1 / 3), "parzen": 2.6614 * (a2 * T) ** .2, "qs": 1.3221 * (a2 * T) ** .2}[kern])), 1.)


def lrcov(u, kern="bartlett", M=None):
    """Two-sided and one-sided long-run covariance (lag 0 included; Delta[i, j] sums E u_i(t-s) u_j(t))."""
    T = len(u)
    M = M or andrews(u, kern)
    M = min(M, T - 1.)
    w = lrw(kern, M, T)
    S = u.T @ u / T
    D = S.copy()
    for j in np.flatnonzero(np.abs(w) > 1e-12):
        D += w[j] * (u[:-j - 1].T @ u[j + 1:]) / T
    return D + D.T - S, D


def _poly(X, powers):
    """Regressors with powers; derivative sums for the bias term."""
    C, src = [], []
    for j, q in enumerate(powers):
        for a in range(1, q + 1):
            C.append(X[:, j] ** a)
            src.append((j, a))
    return np.column_stack(C), src


def coreg(df, y, xs, how="fmg", powers=None, trend=False, kern="bartlett", M=None, leads=2, lags=2):
    """FMOLS and DOLS, group-mean and pooled, with optional powers of the regressors (cointegrating polynomial regression)."""
    S, ids, t, pos = load(df, y, xs)
    powers = powers or [1] * len(xs)
    P = []
    B, SE, Om, E, ct = [], [], [], np.full(pos[0], np.nan), []
    for (Y, X), ix, iu in zip(S, pos[1], pos[2]):
        T = len(Y)
        if how in ("fmg", "fmp", "fe"):
            y1, X1, v = Y[1:], X[1:], np.diff(X, axis=0)
            Z, src = _poly(X1, powers)
            n = T - 1
            D = np.column_stack([np.ones(n)] + ([np.arange(n)] if trend else []))
            if n < Z.shape[1] + D.shape[1] + 3:
                raise ModelError(f"Each unit needs at least {Z.shape[1] + D.shape[1] + 4} periods.")
            Zt, yt = out(Z, D), out(y1, D)
            ixx = ix[1:]
            P.append([yt, Zt, v, X1, src, y1, ixx, iu])
        else:
            dX = np.diff(X, axis=0)
            a = np.arange(lags + 1, T - leads)
            Z, src = _poly(X[a], powers)
            W = np.column_stack([np.ones(len(a))] + ([a] if trend else []) + [dX[a - 1 + j] for j in range(-lags, leads + 1)])
            if len(a) < Z.shape[1] + W.shape[1] + 2:
                raise ModelError(f"Each unit needs at least {Z.shape[1] + W.shape[1] + 3 + leads + lags} periods with {leads} lead(s) and {lags} lag(s).")
            P.append([out(Y[a], W), out(Z, W), None, None, src, None, ix[a], iu])
    names = [xs[j] + ("" if a == 1 else "²" if a == 2 else "³") for j, a in P[0][4]]
    pooled = how in ("fmp", "dp", "fe")
    A = sum(p[1].T @ p[1] for p in P)
    b0 = syminv(A) @ sum(p[1].T @ p[0] for p in P) if pooled else None
    g = np.zeros(len(names))
    MM = np.zeros((len(names),) * 2)
    for p in P:
        yt, Z, v, X1, src = p[:5]
        ZZ = Z.T @ Z
        bo = b0 if pooled else syminv(ZZ) @ Z.T @ yt
        u = yt - Z @ bo
        if how in ("fmg", "fmp"):
            O, D = lrcov(np.column_stack([u, v - v.mean(0)]), kern, M)
            iv = np.linalg.pinv(O[1:, 1:], hermitian=True)
            w = O[0, 0] - O[0, 1:] @ iv @ O[1:, 0]
            ys = yt - out(v, np.column_stack([np.ones(len(v))] + ([np.arange(len(v))] if trend else []))) @ iv @ O[1:, 0]
            lam = D[1:, 0] - D[1:, 1:] @ iv @ O[1:, 0]
            c = np.array([lam[j] * (a * X1[:, j] ** (a - 1)).sum() for j, a in src])
            q = Z.T @ ys - c
        else:
            O, _ = lrcov(u[:, None], kern, M)
            w, q = O[0, 0], Z.T @ yt
        w = max(w, 1e-300)
        Om.append(w)
        g += q
        MM += w * ZZ
        bi = syminv(ZZ) @ q
        B.append(bi)
        SE.append(np.sqrt(np.diag(syminv(ZZ)) * w))
    B, SE = np.array(B), np.array(SE)
    N = len(P)
    if pooled:
        b, V = syminv(A) @ g, syminv(A) @ MM @ syminv(A)
    else:
        b = B.mean(0)
        V = sum(w * syminv(p[1].T @ p[1]) for w, p in zip(Om, P)) / N ** 2
    for p, bi in zip(P, B):
        E[p[6], p[7]] = p[0] - p[1] @ (b if pooled else bi)
    # Swamy test of equal unit slopes
    Vi = [p[1].T @ p[1] / w for p, w in zip(P, Om)]
    bw = syminv(sum(Vi)) @ sum(v @ a for v, a in zip(Vi, B))
    s = sum((a - bw) @ v @ (a - bw) for v, a in zip(Vi, B))
    k = len(b)
    sw = [s, (N - 1) * k, CHI2.sf(s, (N - 1) * k), np.sqrt(N) * (s / N - k) / np.sqrt(2 * k)]
    r = _res(names, b, V, Bi=B, SEi=SE, ids=ids, swamy=sw, U=E, cd=cd(E), n=sum(len(p[0]) for p in P), N=N, src=P[0][4])
    if not pooled:
        r["seh"] = np.sqrt(np.diag(mg(B)[1]))
    return r


def turning(b, V, q, level=95):
    """Turning points of b1 x + b2 x^2 (+ b3 x^3) with delta-method intervals."""
    z = NORM.ppf(.5 + level / 200)
    f = (lambda c: np.array([-c[0] / (2 * c[1])])) if q == 2 else (lambda c: (lambda d: np.array([(-c[1] + d) / (3 * c[2]), (-c[1] - d) / (3 * c[2])]))(np.sqrt(c[1] ** 2 - 3 * c[0] * c[2])))
    with np.errstate(all="ignore"):
        x = f(b[:q])
        if not np.isfinite(x).all():
            return []
        J = np.array([(f(b[:q] + h) - f(b[:q] - h)) / (2 * np.abs(h).sum()) for h in np.diag(1e-5 * np.maximum(np.abs(b[:q]), 1e-3))]).T
    s = np.sqrt(np.maximum(np.diag(J @ V[:q, :q] @ J.T), 0))
    c = [2 * b[1]] * len(x) if q == 2 else 2 * b[1] + 6 * b[2] * x
    return [[a, e, a - z * e, a + z * e, "maximum" if h < 0 else "minimum"] for a, e, h in zip(x, s, c)]


# ------------------------------------------------- pooled dynamic CCE variants
def _csa(Z, L, const):
    """Averages and their lags; the first rows keep the pre-sample values given in Z."""
    T = len(Z) - L
    q = [Z[L - l:L - l + T] for l in range(L + 1)]
    return np.column_stack(([np.ones(T)] if const else []) + q)


def _ccep(Y, W, Q):
    H = np.linalg.qr(Q)[0] if np.linalg.matrix_rank(Q) == Q.shape[1] else np.linalg.svd(Q, full_matrices=False)[0][:, :np.linalg.matrix_rank(Q)]
    M = lambda a: a - np.tensordot(H, np.tensordot(H, a, (0, 0)), (1, 0))
    MY, MW = M(Y), M(W)
    A = np.einsum("tia,tib->ab", MW, MW)
    b = syminv(A) @ np.einsum("tia,ti->a", MW, MY)
    E = MY - MW @ b
    return b, A, E, MW, H


def dynccep(df, y, xs, L=1, ar=True, bias="none", vce="cluster", M=1, reps=399, seed=1, weights="rademacher", const=True, median=False, level=95, cb=None):
    """Pooled dynamic CCE with bias corrections and the recursive-design wild bootstrap (Juodis, Stauskas and Tromp 2026)."""
    Y0, X0, ids, t = load(df, y, xs, True)
    T0, N, k = X0.shape
    s = max(int(ar), L)
    Y, X = Y0[s:], X0[s:]
    T, kw = len(Y), k + ar

    def fit(YY, XX):
        """Full-length arrays (pre-sample rows first)."""
        n = len(YY) - s
        W = np.concatenate(([YY[s - 1:-1][:, :, None]] if ar else []) + [XX[s:]], 2)
        Q = _csa(np.column_stack([YY.mean(1), XX.mean(1)])[s - L:], L, const)
        if n <= Q.shape[1] + 2:
            raise ModelError(f"The sample{' halves' if bias == 'hpj' else ''} must have more than {Q.shape[1] + 2} periods with these cross-section average lags.")
        return _ccep(YY[s:], W, Q) + (Q,)

    def corr(YY, XX):
        b, A, E, MW, H, Q = fit(YY, XX)
        n = len(E)
        if bias == "hpj":
            h = n // 2
            b1, b2 = fit(YY[:s + n - h], XX[:s + n - h])[0], fit(YY[h:], XX[h:])[0]  # odd T: the middle period is in both halves
            b = 2 * b - (b1 + b2) / 2
        elif bias == "an":
            P = H @ H.T
            G = np.where((np.arange(n)[None] > np.arange(n)[:, None]) & (np.arange(n)[None] <= np.arange(n)[:, None] + M), P, 0)
            W = np.concatenate(([YY[s - 1:-1][:, :, None]] if ar else []) + [XX[s:]], 2)
            b = b + syminv(A / (N * n)) @ np.einsum("ti,ts,sia->a", E, G, W) / N / n
        elif bias == "dvs" and ar:
            P, c = H @ H.T, H.shape[1]
            hs = np.array([np.trace(P, -j) for j in range(1, n)])
            Si = syminv(A / (N * n))
            W = np.concatenate([YY[s - 1:-1][:, :, None], XX[s:]], 2)
            d = b.copy()
            for _ in range(200):
                r = np.clip(d[0], -.9999, .9999)
                R = YY[s:] - W @ d
                R = R - H @ (H.T @ R)
                new = b + (R ** 2).sum() / (N * (n - c)) / n * Si[:, 0] * (r ** np.arange(n - 1) @ hs)
                dd = np.abs(new - d).max()
                d = new
                if dd < 1e-10:
                    break
            b = d
        return b, A, E, MW, H, Q
    b, A, E, MW, H, Q = corr(Y0, X0)
    e = (Y - np.concatenate(([Y0[s - 1:-1][:, :, None]] if ar else []) + [X], 2) @ b)
    e = e - H @ (H.T @ e)
    g = np.einsum("tia,ti->ia", MW, e)
    V = syminv(A) @ (g.T @ g) @ syminv(A) * N / (N - 1)
    ci = Bd = None
    if vce == "jackknife":
        D = np.array([corr(np.delete(Y0, i, 1), np.delete(X0, i, 1))[0] for i in range(N)])
        V = (N - 1) / N * (D - D.mean(0)).T @ (D - D.mean(0))
    if vce == "bootstrap":
        r = np.random.default_rng(seed)
        lo = np.linalg.lstsq(Q, Y - np.concatenate(([Y0[s - 1:-1][:, :, None]] if ar else []) + [X], 2) @ b, rcond=1e-10)[0]
        F = Q @ lo
        Xb = X @ b[ar:]
        Bd = []
        for m in range(reps):
            w = {"rademacher": lambda: r.choice([-1., 1.], (T, N)), "normal": lambda: r.normal(size=(T, N)), "mammen": lambda: np.where(r.random((T, N)) < (np.sqrt(5) + 1) / (2 * np.sqrt(5)), -(np.sqrt(5) - 1) / 2, (np.sqrt(5) + 1) / 2)}[weights]()
            u = F + Xb + e * w
            Ys = Y0.copy()
            for q in range(T):
                Ys[s + q] = u[q] + (b[0] * Ys[s + q - 1] if ar else 0)
            Bd.append(corr(Ys, X0)[0])
            if cb:
                cb((m + 1) / reps)
        Bd = np.array(Bd)
        V = np.cov(Bd.T).reshape(kw, kw)
        a = (100 - level) / 200
        ci = np.column_stack([2 * b - np.quantile(Bd, 1 - a, 0), 2 * b - np.quantile(Bd, a, 0)])
        if median:
            b = 2 * b - np.median(Bd, 0)
    lr = None
    if ar:
        d = 1 - b[0]
        J = np.column_stack([b[1:] / d ** 2, np.eye(k) / d])
        lr = _res(xs, b[1:] / d, J @ V @ J.T)
    U = np.full(Y0.shape, np.nan)
    U[s:] = E
    return _res(([f"L.{y}"] if ar else []) + list(xs), b, V, ci=ci, draws=Bd, lr=lr, U=U, cd=cd(U), n=T * N, N=N, T=T)


def gcce(df, y, xs, cce=True, cb=None):
    """Generalised CCE mean group with jackknife standard errors (Lu, Su and Ba 2026)."""
    Y, X, ids, t = load(df, y, xs, True)
    T, N, k = X.shape
    if N * k > 800:
        raise ModelError("The generalised CCE estimator solves one system over all units and is limited to 800 unit slopes.")
    if T <= 2 * k + 3:
        raise ModelError(f"This estimator needs more than {2 * k + 3} periods.")
    Z = np.column_stack([Y.mean(1), X.mean(1)])
    G = np.linalg.qr(Z)[0]
    M = lambda a: a - G @ (G.T @ a)
    Yt, Xt = M(Y), M(X.reshape(T, -1))
    Gr, Hr = Xt.T @ Xt, Xt.T @ Yt
    Xa = np.column_stack([np.ones(N), X.mean(0)])

    def fit(j):
        c = (j[:, None] * k + np.arange(k)).ravel()
        A = np.eye(len(j)) - Xa[j] @ np.linalg.pinv(Xa[j])
        S = Gr[np.ix_(c, c)] * np.kron(A, np.ones((k, k)))
        return np.linalg.lstsq(S, (Hr[np.ix_(c, j)] * np.kron(A, np.ones((k, 1)))).sum(1), rcond=1e-11)[0].reshape(-1, k)
    B = fit(np.arange(N))
    D = []
    for i in range(N):
        D.append(fit(np.delete(np.arange(N), i)).mean(0))
        if cb:
            cb((i + 1) / N)
    D = np.array(D) - np.mean(D, 0)
    o = _res(xs, B.mean(0), (N - 1) / N * D.T @ D, Bi=B, ids=ids, n=N * T, N=N)
    if cce:
        W = np.column_stack([np.ones(T), Z])
        o["cce"] = np.array([np.linalg.lstsq(np.column_stack([X[:, i], W]), Y[:, i], rcond=None)[0][:k] for i in range(N)]).mean(0)
    return o


def bestcce(df, y, xs, how="pooled", select=True, penalty="log", noy=False, fe=True, reps=999, seed=1, level=95, cb=None):
    """CCE with selected cross-section averages and the cross-section bootstrap (Stauskas and De Vos 2024)."""
    Y, X, ids, t = load(df, y, xs, True)
    T, N, k = X.shape
    C = np.concatenate([Y[:, :, None], X], 2)
    cn = ["mean " + v for v in [y] + list(xs)]
    c0 = list(range(int(noy), k + 1))
    XX = np.einsum("tia,sib->tsab", X, X) if T * k <= 200 else None
    pen = {"log": (N + T) / (N * T) * np.log(min(N, T)), "sqrt": 1 / np.sqrt(min(N, T)), "nt": 1 / (N * T)}[penalty]

    def fit(Y, X, F, need=False):
        q = np.linalg.qr(F)[0]
        M = lambda a: a - np.tensordot(q, np.tensordot(q, a, (0, 0)), (1, 0))
        MX, MY = M(X), M(Y)
        A, g = np.einsum("tia,tib->iab", MX, MX), np.einsum("tia,ti->ia", MX, MY)
        if how == "pooled":
            b = syminv(A.sum(0)) @ g.sum(0)
            if not need:
                return b
            bi = np.array([syminv(a) @ c for a, c in zip(A, g)])
            d = np.einsum("iab,ib->ia", A / T, bi - bi.mean(0))
            P = syminv(A.sum(0) / (N * T))
            return b, P @ (d.T @ d / (N - 1)) @ P / N, bi, A
        bi = np.linalg.solve(A, g[..., None])[..., 0]
        return bi.mean(0) if not need else (*mg(bi), bi, A)
    base = lambda F: np.column_stack([np.ones(T), F]) if fe else F
    tab, best = [], None
    for r in range(max(1, k if select else len(c0)), len(c0) + 1):
        for s in itertools.combinations(c0, r):
            F = C[:, :, list(s)].mean(1)
            A = fit(Y, X, base(F), True)[3].sum(0) / (N * T)
            sg, ld = np.linalg.slogdet(A)
            v = ld + len(s) * k * pen if sg > 0 else np.inf
            tab.append([", ".join(cn[j] for j in s), len(s), v])
            if best is None or v < best[0]:
                best = v, list(s)
    s = best[1] if select else c0
    b, V, bi, _ = fit(Y, X, base(C[:, :, s].mean(1)), True)
    r = np.random.default_rng(seed)
    B = []
    for m in range(reps):
        j = r.integers(0, N, N)
        B.append(fit(Y[:, j], X[:, j], base(C[:, j][:, :, s].mean(1))))
        if cb:
            cb((m + 1) / reps)
    o = _res(xs, b, V, Bi=bi, ids=ids, used=[cn[j] for j in s], table=tab, n=N * T, N=N)
    if reps:
        B = np.array(B)
        a = (100 - level) / 200
        o |= dict(draws=B, bse=B.std(0, ddof=1), ci=np.quantile(B, [a, 1 - a], 0).T)
    return o


# ------------------------------------------------ time-varying mean group (IV)
def tvmg(df, y, exog, endog=(), inst=(), h=.5, l=None, kern="gaussian", fe="none", const=True, cv=False, level=95, cb=None):
    """Kernel-weighted unit regressions averaged over units, with instruments where needed (Bai, Marcellino and Kapetanios)."""
    if len(inst) < len(endog):
        raise ModelError("Give at least as many instruments as endogenous regressors.")
    vs = list(dict.fromkeys([y] + list(exog) + list(endog) + list(inst)))
    Y, X, ids, t = load(df, vs[0], vs[1:], True)
    T, N, _ = X.shape
    pick = lambda c: X[:, :, [vs.index(v) - 1 for v in c]]
    one = [np.ones((T, N, 1))] if const else []
    xs = list(endog) + list(exog)
    R, Z = np.concatenate([pick(xs)] + one, 2), np.concatenate([pick(list(inst) + list(exog))] + one, 2)
    ne, k = len(endog), R.shape[2]
    d = np.abs(np.arange(T)[:, None] - np.arange(T))
    K = lambda b: {"gaussian": np.exp(-.5 * (d / b) ** 2), "epanechnikov": .75 * np.maximum(1 - (d / b) ** 2, 0), "rectangle": (d <= b).astype(float), "exponential": np.exp(-d / b)}[kern]
    if fe == "fixed":
        Y, R, Z = Y - Y.mean(0), R - R.mean(0), Z - Z.mean(0)
        if const:
            R, Z, k = R[:, :, :-1], Z[:, :, :-1], k - 1

    def first(l):
        if not ne:
            return R
        w = K(T ** l)
        P = np.einsum("ts,sia,sib->tiab", w, Z, Z)
        G = np.linalg.solve(P + 1e-12 * np.eye(Z.shape[2]) * np.trace(P, axis1=2, axis2=3)[..., None, None], np.einsum("ts,sia,sib->tiab", w, Z, R[:, :, :ne]))
        H = R.copy()
        H[:, :, :ne] = np.einsum("tia,tiab->tib", Z, G)
        return H

    def second(H, h):
        w = K(T ** h)
        A = np.einsum("ts,sia,sib->tiab", w, H, R)
        return np.linalg.solve(A, np.einsum("ts,sia,si->tia", w, H, Y)[..., None])[..., 0]
    l = l or h
    grid = None
    try:
        if cv:
            g = np.round(np.arange(.3, .86, .05), 2)
            grid = np.full((len(g), len(g) if ne else 1), np.nan)
            for b, q in enumerate(g if ne else [h]):
                H = first(q)
                for a, p in enumerate(g):
                    B = second(H, p)
                    m = int(T ** p)
                    if 2 * m + 1 > T:
                        continue
                    lo = (B.sum(1, keepdims=True) - B) / (N - 1)
                    grid[a, b] = ((Y - (R * lo).sum(2))[m:T - m] ** 2).mean()
                if cb:
                    cb((b + 1) / (len(g) if ne else 1))
            a, b = np.unravel_index(np.nanargmin(grid), grid.shape)
            h, l = float(g[a]), float(g[b]) if ne else float(g[a])
        B = second(first(l), h)
    except np.linalg.LinAlgError:
        raise ModelError("Some local regressions are singular. Use a larger bandwidth or fewer regressors.")
    b, s = B.mean(1), B.std(1, ddof=1) / np.sqrt(N)
    z = NORM.ppf(.5 + level / 200)
    c, V = mg(B[int(T ** h) if 2 * int(T ** h) + 1 < T else 0:max(T - int(T ** h), 1)].mean(0))
    return dict(names=xs + (["Constant"] if const and fe != "fixed" else []), b=b, se=s, lo=b - z * s, hi=b + z * s, avg=c, avgse=np.sqrt(np.diag(V)), t=t, h=h, l=l, trim=int(T ** h), grid=grid, Bi=B, ids=ids, n=N * T, N=N, T=T)


# ------------------------------------------------ mean group distributed lag
def mgdl(df, y, shock, h=8, group=None, ar=True, aug=True, bonf=False, level=95):
    """Mean group distributed-lag responses to a shock; the averages are taken inside each group when a group variable is given."""
    A, ids, t = cube(df, [y, shock])
    g = df.drop_duplicates("_id").set_index("_id")[group].reindex(ids).astype(str).to_numpy() if group else np.repeat("All units", len(ids))
    B, W, use = [], [], []
    for i in range(len(ids)):
        Y, V = A[y][:, i], A[shock][:, i]
        X = np.column_stack([lag(V, l) for l in range(h + 1)] + ([lag(Y)] if ar else []) + [np.ones(len(Y))])
        ok = np.isfinite(Y) & np.isfinite(X).all(1)
        if ok.sum() < X.shape[1] + 3:
            continue
        f = Fit(Y[ok], X[ok])
        B.append(f.b[:h + 1]), W.append(f.V[:h + 1, :h + 1]), use.append(i)
    if len(B) < 3:
        raise ModelError(f"Fewer than 3 units have enough observations for a horizon of {h}.")
    B, W, g = np.array(B), np.array(W), g[use]
    C, L = np.cumsum(B, 1), np.tril(np.ones((h + 1, h + 1)))
    gs = sorted(set(g))
    z = NORM.ppf(1 - (1 - level / 100) / 2 / (len(gs) if bonf else 1))
    R = []
    for v in gs:
        j = np.flatnonzero(g == v)
        n = len(j)
        if n < 2:
            continue
        s = lambda D, S: np.sqrt(((D - D.mean(0)) ** 2).sum(0) / (n * (n - 1)) + (S.mean(0) / n if aug else 0))
        d, c = B[j], C[j]
        sd, sc = s(d, np.einsum("iaa->ia", W[j])), s(c, np.einsum("ab,ibc,ac->ia", L, W[j], L))
        R.append(dict(name=v, n=n, irf=d.mean(0), se=sd, cum=c.mean(0), cse=sc, lo=c.mean(0) - z * sc, hi=c.mean(0) + z * sc, ilo=d.mean(0) - z * sd, ihi=d.mean(0) + z * sd))
    if not R:
        raise ModelError("Each group needs at least 2 units.")
    return dict(groups=R, h=h, Bi=B, ids=ids[use], g=g, N=len(B))
