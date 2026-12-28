"""Panel cointegration tests.

Developed by Dr Merwan Roudane. Conventions of xtcointtest, xtpedroni, xtwest, xtccecoint, xtcadfcoint, xtboundpanico, xtdhcoint, xtbreakcoint,
xtpcointegwe, xtpcointegboot, xtnonlincoint, xtmulticointgrat, xthkrcoint and xturcoint.
"""
import numpy as np
from .base import CHI2, NORM, ModelError, cube, lrvar, out, pca, syminv
from .unitroot import TAB, adfreg, det, nfac, pick


def data(df, y, xs):
    C, ids, t = cube(df, [y] + list(xs))
    Y, X = C[y], np.stack([C[x] for x in xs], 2)
    k = np.isfinite(Y).any(1) & np.isfinite(X).any((1, 2))
    Y, X, t = Y[k], X[k], t[k]
    if not (np.isfinite(Y).all() and np.isfinite(X).all()):
        raise ModelError("This test needs a balanced panel without missing values for the chosen variables.")
    return Y, X, ids, t


def diff0(a):
    return np.diff(a, axis=0)


def bols(y, X, j=0):
    """Batched OLS: y (..., n), X (..., n, k). Coefficients, t statistic of column j, residuals, ssr."""
    s = np.sqrt((X ** 2).mean(-2, keepdims=True))
    s = np.where(s > 0, s, 1)
    Z = X / s
    G = np.swapaxes(Z, -1, -2) @ Z
    G = G + 1e-13 * np.eye(G.shape[-1])
    Q = np.linalg.inv(G)
    b = (Q @ (np.swapaxes(Z, -1, -2) @ y[..., None]))[..., 0]
    e = y - (Z @ b[..., None])[..., 0]
    r = (e ** 2).sum(-1)
    n, k = X.shape[-2:]
    se = np.sqrt(np.maximum(Q[..., j, j] * r / (n - k), 1e-300))
    return b / s[..., 0, :], b[..., j] / se, e, r


def blrv(u, M):
    """Batched Bartlett long-run variance over the last axis."""
    T = u.shape[-1]
    v = (u ** 2).sum(-1) / T
    for j in range(1, min(M, T - 1) + 1):
        v = v + 2 * (1 - j / (M + 1)) * (u[..., j:] * u[..., :-j]).sum(-1) / T
    return v


def fejer(u, M):
    """One-sided part, sum of w_j u_{t+j} u_t' / T."""
    T = len(u)
    a = np.zeros((u.shape[1], u.shape[1]))
    for j in range(1, M + 1):
        a += (1 - j / (M + 1)) * u[j:].T @ u[:-j]
    return a / T


def bwT(T):
    return int(4 * (T / 100) ** (2 / 9))


# ------------------------------------------------------------ first generation
def pedroni(Y, X, d="c", p=1, crit="fixed", M=None, demean=False):
    """Seven statistics of Pedroni (1999, 2004)."""
    if not (np.isfinite(Y).all() and np.isfinite(X).all()):
        raise ModelError("This test needs a balanced panel without missing values for the chosen variables.")
    if demean:
        Y, X = Y - Y.mean(1, keepdims=True), X - X.mean(1, keepdims=True)
    T, N = Y.shape
    k = X.shape[2]
    if k > 7:
        raise ModelError("The Pedroni moments cover at most seven regressors.")
    d = "c" if d == "n" else d
    M = bwT(T) if M is None else M
    A = np.zeros((N, 8))
    U = []
    for i in range(N):
        e = out(Y[:, i], np.column_stack([X[:, i], det(d, np.arange(T))]))
        n = out(diff0(Y[:, i]), diff0(X[:, i]))
        L = lrvar(n, M)
        de, el = np.diff(e), e[:-1]
        u = de - el * (el @ de) / (el @ el)
        s2, l2 = u @ u / len(u), lrvar(u, M)
        r = adfreg(e, "n", p, crit)
        q = r[1]
        W = np.column_stack([de[q - j:len(de) - j] for j in range(1, q + 1)]) if q else None
        a, b = out(de[q:], W), out(el[q:], W)
        ss = r[2] @ r[2] / (len(r[2]) - q - 1)
        A[i] = L, el @ el, el @ de - T * (l2 - s2) / 2, l2, s2, a @ b, b @ b, ss
        U.append([r[0], q])
    L, ee, ed, l2, s2, ab, bb, ss = A.T
    c = T
    w = ee / L
    st = np.array([np.sqrt(N) * N * c ** 2 / w.sum(), np.sqrt(N) * c * (ed / L).sum() / w.sum(), (ed / L).sum() / np.sqrt((l2 / L).mean() * w.sum()), (ab / L).sum() / np.sqrt((bb / L).sum() * (ss / L).mean()),
                   c * (ed / ee).sum() / np.sqrt(N), (ed / np.sqrt(ee * l2)).sum() / np.sqrt(N), (ab / np.sqrt(bb * ss)).sum() / np.sqrt(N)])
    m, v = (np.array(TAB["pedroni"][d][a])[k - 1][[0, 1, 2, 2, 3, 4, 4]] for a in ("MEAN", "VARIANCE"))
    z = (st - m * np.sqrt(N)) / np.sqrt(v)
    P = np.r_[NORM.sf(z[0]), NORM.cdf(z[1:])]
    nm = ["Panel v", "Panel rho", "Panel PP", "Panel ADF", "Group rho", "Group PP", "Group ADF"]
    return dict(rows=[[a, b, c] for a, b, c in zip(nm, z, P)], units=dict(ADF=np.array(U)[:, 0], Lags=np.array(U)[:, 1].astype(int)), M=M)


def kao(Y, X, p=1, M=None, demean=False):
    """Kao (1999)."""
    if not (np.isfinite(Y).all() and np.isfinite(X).all()):
        raise ModelError("This test needs a balanced panel without missing values for the chosen variables.")
    if demean:
        Y, X = Y - Y.mean(1, keepdims=True), X - X.mean(1, keepdims=True)
    T, N = Y.shape
    M = bwT(T) if M is None else M
    Z = np.concatenate([Y[:, :, None], X], 2)
    # innovations from pooled first-order autoregressions
    W = np.stack([Z[1:, :, j] - Z[:-1, :, j] * (Z[1:, :, j] * Z[:-1, :, j]).sum() / (Z[:-1, :, j] ** 2).sum() for j in range(Z.shape[2])], 2)
    W = W - W.mean(0)
    S = sum(W[:, i].T @ W[:, i] / (T - 1) for i in range(N)) / N
    F = sum(fejer(W[:, i], M) for i in range(N)) / N
    O = S + F + F.T
    f = lambda A: A[0, 0] - A[0, 1:] @ np.linalg.solve(A[1:, 1:], A[1:, 0])
    s, s0 = f(S), f(O)
    Y, X, T = Y[1:], X[1:], T - 1
    y, x = (Y - Y.mean(0)).T.ravel(), (X - X.mean(0)).transpose(1, 0, 2).reshape(N * T, -1)
    e = out(y, x).reshape(N, T).T
    a, b = e[1:].T.ravel(), e[:-1].T.ravel()
    r = a @ b / (b @ b)
    n = T - 1
    u = a - r * b
    t = (r - 1) * np.sqrt(b @ b) / np.sqrt(u @ u / (N * n))
    de = diff0(e)
    q = p
    A = de[q:].T.ravel()
    W = np.column_stack([e[q:-1].T.ravel()] + [de[q - j:len(de) - j].T.ravel() for j in range(1, q + 1)])
    c = np.linalg.lstsq(W, A, rcond=None)[0]
    v = A - W @ c
    h = out(W[:, 0], W[:, 1:]) if q else W[:, 0]
    ta = c[0] * np.sqrt(h @ h) / np.sqrt(v @ v / len(v))
    g = np.sqrt(6 * N * s) / (2 * np.sqrt(s0))
    k = np.sqrt(s0 / (2 * s) + 3 * s / (10 * s0))
    R = [["Modified Dickey-Fuller t", (np.sqrt(N) * n * (r - 1) + 3 * np.sqrt(N) * s / s0) / np.sqrt(3 + 36 * s ** 2 / (5 * s0 ** 2))], ["Dickey-Fuller t", (t + g) / k], ["Augmented Dickey-Fuller t", (ta + g) / k],
         ["Unadjusted modified Dickey-Fuller t", (np.sqrt(N) * n * (r - 1) + 3 * np.sqrt(N)) / np.sqrt(51 / 5)], ["Unadjusted Dickey-Fuller t", np.sqrt(5 / 4) * t + np.sqrt(15 * N / 8)]]
    return dict(rows=[a + [NORM.cdf(a[1])] for a in R], rho=r, M=M)


# Westerlund (2005) variance ratio, recovered from the reference implementation: [group mean, group var, panel mean, panel var] by regressors
VR = {"c": [[.0308481, .0005238, .0441727, .0016161], [.0194613, .0002783, .0295278, .001423], [.0126381, .0001309, .0191341, .0010417], [.0088533, .0000622, .0129071, .0005133], [.0064734, .000032, .0091309, .0002774],
            [.004881, .0000172, .0067055, .0001356], [.0037456, .0000091, .0049203, .0000623]],
      "t": [[.0084777, .0000215, .0104465, .0000475], [.0065522, .0000148, .0081742, .0000403], [.0051598, .0000103, .0064326, .0000288], [.0041625, .0000071, .005198, .0000235], [.0033213, .0000043, .0040575, .0000126],
            [.0027287, .000003, .0033181, .000009], [.0022717, .0000019, .0027321, .0000056]]}


def vratio(Y, X, d="c", demean=False, raw=False):
    if demean:
        Y, X = Y - Y.mean(1, keepdims=True), X - X.mean(1, keepdims=True)
    T, N = Y.shape
    d = "c" if d == "n" else d
    if X.shape[2] > 7:
        raise ModelError("The moments of this test cover at most seven regressors.")
    e = np.column_stack([out(Y[:, i], np.column_stack([X[:, i], det(d, np.arange(T))])) for i in range(N)])
    E, R = (np.cumsum(e, 0) ** 2).sum(0), (e ** 2).sum(0)
    g, p = (E / R).mean() / T ** 2, E.sum() / R.sum() / T ** 2
    if raw:
        return g, p
    m = VR[d][X.shape[2] - 1]
    a, b = np.sqrt(N) * (g - m[0]) / np.sqrt(m[1]), np.sqrt(N) * (p - m[2]) / np.sqrt(m[3])
    return dict(rows=[["Variance ratio, some panels cointegrated", a, NORM.cdf(a)], ["Variance ratio, all panels cointegrated", b, NORM.cdf(b)]], units=dict(VR=E / R / T ** 2))


def _west(y, X, d, p, q, w):
    """Batched pieces of the error-correction test. y (..., T), X (..., T, k); p lags, q leads."""
    T, k = X.shape[-2:]
    dy, dX = np.diff(y), np.diff(X, axis=-2)
    n0, n1 = p, T - 1 - q                              # rows of the differenced arrays
    t = np.arange(n0, n1)
    h = y.shape[:-1]
    Dt = np.broadcast_to(det(d, t + 2), h + (len(t), {"n": 0, "c": 1, "t": 2}[d]))
    Ly = [dy[..., t - j][..., None] for j in range(1, p + 1)]
    W = np.concatenate([Dt, X[..., t, :]] + Ly + [dX[..., t - j, :] for j in range(-q, p + 1)], -1)
    R = np.concatenate([y[..., t][..., None], W], -1)
    b, ts, e, ssr = bols(dy[..., t], R)
    c = {"n": 0, "c": 1, "t": 2}[d]
    # residual of the equation without the contribution of the differenced regressors, over all available periods
    s = np.arange(p, T - 1)
    H = np.concatenate([y[..., s][..., None], np.broadcast_to(det(d, s + 2), h + (len(s), c)), X[..., s, :]] + [dy[..., s - j][..., None] for j in range(1, p + 1)], -1)
    u = dy[..., s] - (H @ b[..., :1 + c + k + p, None])[..., 0]
    z = dy - dy.mean(-1, keepdims=True) if d == "t" else dy
    return b[..., 0], ts, np.sqrt(blrv(u, w) / blrv(z, w)), e, W, R[..., 0], dy[..., t]


def westerlund(Y, X, d="c", p=1, q=0, pmin=None, qmin=None, w=2, reps=0, seed=1, ids=None, cb=None):
    """Error-correction tests of Westerlund (2007): Gt, Ga, Pt, Pa. Y, X: arrays (missing edges allowed); lags and leads by AIC when pmin or qmin is given."""
    N, k = Y.shape[1], X.shape[2]
    if k > 6:
        raise ModelError("The Westerlund moments cover at most six regressors.")
    S = []
    for i in range(N):
        j = np.flatnonzero(np.isfinite(Y[:, i]) & np.isfinite(X[:, i]).all(1))
        if len(j) == 0 or j[-1] - j[0] + 1 != len(j):
            raise ModelError("The Westerlund test needs unit series without gaps.")
        S.append((Y[j, i], X[j, i]))
    c = {"n": 0, "c": 1, "t": 2}[d]
    dfr = lambda T, a, b: T - a - b - 1 - c - 1 - k - a - k * (a + b + 1)
    G = []
    for y, x in S:
        best = None
        for a in range(p, (p if pmin is None else pmin) - 1, -1):
            for b in range(q, (q if qmin is None else qmin) - 1, -1):
                if dfr(len(y), a, b) < 2:
                    if pmin is None and qmin is None:
                        raise ModelError("Too few periods for these lags and leads. Choose fewer lags, leads or regressors.")
                    continue
                r = _west(y, x, d, a, b, w)
                n = len(r[3])
                ic = n * (np.log(r[3] @ r[3] / n) + np.log(2 * np.pi) + 1) + 2 * (r[4].shape[1] + 1)
                if best is None or ic < best[0]:
                    best = ic, a, b, r
        if best is None:
            raise ModelError("Too few periods for these lags and leads.")
        G.append(best)
    T = np.array([len(s[0]) for s in S])
    P, Q = np.array([g[1] for g in G]), np.array([g[2] for g in G])

    def panel(Ts, a, b, parts):
        """parts: list by unit of (R1, y residual, dy residual, e) at the average lags."""
        wt = np.array([dfr(Ts, a, b)])
        top = sum((v / s[..., None] * u).sum(-1) for s, v, u, e in parts)
        bot = sum((v ** 2).sum(-1) for s, v, u, e in parts)
        al = top / bot
        sg = sum((e ** 2).sum(-1) / wt / s ** 2 for s, v, u, e in parts) / len(parts)
        return al / (np.sqrt(sg) / np.sqrt(bot)), wt * al

    def parts(y, x, a, b):
        r = _west(y, x, d, a, b, w)
        W = r[4]
        s = np.sqrt((W ** 2).mean(-2, keepdims=True))
        Z = W / np.where(s > 0, s, 1)
        H = np.linalg.inv(np.swapaxes(Z, -1, -2) @ Z + 1e-13 * np.eye(Z.shape[-1])) @ np.swapaxes(Z, -1, -2)
        res = lambda v: v - (Z @ (H @ v[..., None]))[..., 0]
        return r[2], res(r[5]), res(r[6]), r[3]
    ai = np.array([g[3][0] for g in G])
    ti = np.array([g[3][1] for g in G])
    a1 = np.array([g[3][2] for g in G])
    gai = np.array([dfr(t, a, b) for t, a, b in zip(T, P, Q)]) * ai / a1
    ma, mb = int(P.mean()), int(Q.mean())
    pt, pa = panel(T.mean(), ma, mb, [parts(y, x, ma, mb) for y, x in S])
    st = np.array([ti.mean(), gai.mean(), float(np.ravel(pt)[0]), float(np.ravel(pa)[0])])
    m = np.array([[TAB["west"][s + v][c][k - 1] for v in ("mean", "var")] for s in ("gt", "ga", "pt", "pa")])
    sn = np.sqrt(N)
    z = np.array([sn * (st[0] - m[0, 0]), sn * (st[1] - m[1, 0]), st[2] - sn * m[2, 0], sn * (st[3] - m[3, 0])]) / np.sqrt(m[:, 1])
    o = dict(rows=[[a, b, c_, NORM.cdf(c_)] for a, b, c_ in zip(["Gt", "Ga", "Pt", "Pa"], st, z)], units=dict(alpha=ai, t=ti, Ga=gai, Lags=P, Leads=Q))
    if reps:
        if len(set(T)) > 1:
            raise ModelError("The bootstrap needs a balanced panel.")
        T = T[0]
        a, b = ma, mb
        E, DX, B = [], [], []
        for y, x in S:                               # restricted model without the levels
            dy, dx = np.diff(y), diff0(x)
            t = np.arange(a, T - 1 - b)
            H = np.column_stack([dy[t - j] for j in range(1, a + 1)] + [dx[t - j] for j in range(-b, a + 1)] + [det(d, t)] if d != "n" else [dy[t - j] for j in range(1, a + 1)] + [dx[t - j] for j in range(-b, a + 1)])
            g = np.linalg.lstsq(H, dy[t], rcond=None)[0]
            e = dy[t] - H @ g
            E.append(e - e.mean()), DX.append(dx[t] - dx[t].mean(0)), B.append(g)
        E, DX, B = np.array(E), np.array(DX), np.array(B)
        L = E.shape[1]
        rg = np.random.default_rng(seed)
        out_ = []
        nb = 50
        done = 0
        while done < reps:
            R = min(nb, reps - done)
            n = T + a + b + 20
            ix = rg.integers(0, L, (R, n))
            e, dx = E[:, ix].transpose(1, 0, 2), DX[:, ix].transpose(1, 0, 2, 3)          # rep, unit, time
            u = e.copy()
            for h, j in enumerate(range(-b, a + 1)):
                v = np.einsum("rntk,nk->rnt", dx, B[:, a + h * k:a + (h + 1) * k])
                if j >= 0:
                    u[..., j:] += v[..., :n - j]
                else:
                    u[..., :n + j] += v[..., -j:]
            for t in range(a, n):
                for j in range(1, a + 1):
                    u[..., t] += B[:, j - 1] * u[..., t - j]
            s = slice(n - b - T, n - b)
            y, x = np.cumsum(u[..., s], -1), np.cumsum(dx[..., s, :], -2)
            r = _west(y, x, d, a, b, w)
            v = parts(y, x, a, b)
            f = dfr(T, a, b)
            p1, p2 = panel(T, a, b, [tuple(q_[:, i] for q_ in v) for i in range(N)])
            out_.append(np.column_stack([r[1].mean(1), (f * r[0] / r[2]).mean(1), p1, p2]))
            done += R
            if cb:
                cb(done / reps)
        D = np.vstack(out_)
        for i in range(4):
            o["rows"][i].append((D[:, i] <= st[i]).mean())
        o["dist"] = D
    return o


# ----------------------------------------------- tests with cross-section averages
def cadfcoint(Y, X, model=1, est="pooled", r=None, p=1, crit="fixed", m=0, trim=.15, slope=False, loadings=False, cce=True, trunc=True, Tb=None):
    """Pooled or individual CCE estimation and CADF regressions of the residuals (Banerjee and Carrion-i-Silvestre 2017, 2025).

    model: 0 none, 1 constant, 2 trend, 3 constant and level shifts, 4 trend and level shifts, 5 trend with level and slope shifts."""
    T, N = Y.shape
    k = X.shape[2]
    r = k + 1 if r is None else int(np.clip(r, 1, k + 1))
    t = np.arange(1, T + 1.)
    A = np.column_stack([Y.mean(1), X.mean(1)])

    def dets(bk, imp=False):
        c = [] if model == 0 else [np.ones(T)]
        c += [t] if model in (2, 4, 5) else []
        for b in bk if model >= 3 else ():
            c.append((t > b) * 1.)
            c += [np.where(t > b, t - b, 0)] if model == 5 else []
            c += [(t == b + 1) * 1.] if imp else []
        return np.column_stack(c) if c else np.empty((T, 0))

    def fit(bk):
        D = dets(bk)
        U = [(t > b) * 1. for b in bk]
        H = np.column_stack([D] + ([A] + ([u[:, None] * A for u in U] if loadings else []) if cce else []))
        Z = np.concatenate([X] + ([u[:, None, None] * X for u in U] if slope else []), 2)
        My = out(Y, H)
        K = Z.shape[2]
        MZ = out(Z.reshape(T, -1), H).reshape(T, N, K)
        if est == "pooled":
            b = np.linalg.pinv(np.einsum("tnj,tnl->jl", MZ, MZ)) @ np.einsum("tnj,tn->j", MZ, My)
            B = np.tile(b, (N, 1))
        else:
            B = np.array([np.linalg.lstsq(MZ[:, i], My[:, i], rcond=None)[0] for i in range(N)])
            B = np.tile(B.mean(0), (N, 1)) if est == "mg" else B
        E = Y - np.einsum("tnk,nk->tn", Z, B)
        return ((My - np.einsum("tnk,nk->tn", MZ, B)) ** 2).sum(), B, E
    h = int(trim * T)
    path = None
    if Tb is None:
        if m == 0:
            Tb = ()
        elif m == 1:
            g = [(b,) for b in range(h + 1, T - h + 1)]
        else:
            g = [(b, c) for b in range(h + 1, T - 2 * h + 1) for c in range(b + h, T - h + 1)]
        if m:
            v = [fit(b)[0] for b in g]
            Tb = g[int(np.argmin(v))]
            path = np.array([[b[0], a] for a, b in zip(v, g)]) if m == 1 else None
    ssr, B, E = fit(Tb)
    D = dets(Tb, True)
    if cce:
        F = np.column_stack([E.mean(1), A[:, 1:r]])
        dF, F1 = diff0(F), F[:-1]
        if loadings and Tb:
            U = [(t > b)[1:, None] * 1. for b in Tb]
            F1, dF = np.column_stack([F1] + [u * F1[:, :1] for u in U]), np.column_stack([dF] + [u * dF[:, :1] for u in U])
    else:
        F1 = dF = np.empty((T - 1, 0))
    dE = diff0(E)
    ts, L = np.empty(N), np.empty(N, int)
    for i in range(N):
        def reg(q, s):
            n = np.arange(s, T - 1)
            W = np.column_stack([E[n, i], F1[n], dF[n], D[n + 1]] + [np.column_stack([dE[n - j, i], dF[n - j]]) for j in range(1, q + 1)])
            if len(n) <= W.shape[1] + 1:
                raise ModelError("Too few periods for these lags and factors.")
            Q = np.linalg.pinv(W.T @ W, hermitian=True)
            b = Q @ W.T @ dE[n, i]
            e = dE[n, i] - W @ b
            s2 = e @ e / (T - W.shape[1])
            return np.log(s2) + W.shape[1] * (np.log(T) if crit == "BIC" else 2) / T, b[0] / np.sqrt(Q[0, 0] * s2)
        L[i] = p if crit == "fixed" else np.argmin([reg(q, p)[0] for q in range(p + 1)])
        ts[i] = reg(L[i], L[i])[1]
    k1, k2 = (6.19, 2.61) if model in (0, 1, 3) else (6.42, 1.70)
    tt = ts.clip(-k1, k2) if trunc and cce else ts
    o = dict(stat=tt.mean(), units=dict(t=ts, Lags=L), beta=B, breaks=Tb, path=path, r=r, N=N, T=T, k=k, model=model, ssr=ssr, E=E, est=est)
    if cce and not Tb and model in (1, 2):
        o["cv"] = {a: ccecv(model, k + 1, r, p, T, N, a) for a in (.05, .10)}
    return o


def ccecv(model, k1, r, p, T, N, a):
    TG, NG = np.array([30, 50, 70, 100, 200.]), np.array([20, 30, 50, 70, 100, 200.])
    p, add = min(p, 2), 0 if k1 <= 4 else 1
    q = int(np.clip(k1, 2, 4))

    def one(e):
        A = np.array(TAB["cce"][f"M{model}r{e}_{q}"])[p * 5:p * 5 + 5, 0 if a == .05 else 6:][:, :6] - add * (.05 if model == 2 and e == "E" else .02)
        return float(np.interp(np.clip(T, 30, 200), TG, [np.interp(np.clip(N, 20, 200), NG, z) for z in A]))
    return one("1") + (r - 1) / (k1 - 1) * (one("E") - one("1"))


def simcadf(o, reps=200, seed=1, cb=None, **kw):
    """Simulated distribution of the mean statistic without cointegration, for the same dimensions and break dates."""
    rg = np.random.default_rng(seed)
    N, T, k = o["N"], o["T"], o["k"]
    S = np.empty(reps)
    I = []
    for b in range(reps):
        q = cadfcoint(np.cumsum(rg.normal(size=(T, N)), 0), np.cumsum(rg.normal(size=(T, N, k)), 0), o["model"], o["est"], o["r"], kw.get("p", 0), "fixed", 0, Tb=o["breaks"], slope=kw.get("slope", False),
                      loadings=kw.get("loadings", False), cce=kw.get("cce", True))
        S[b] = q["stat"]
        I.append(q["units"]["t"])
        if cb:
            cb((b + 1) / reps)
    I = np.ravel(I)
    o["p"] = (np.sum(S <= o["stat"]) + 1) / (reps + 1)
    o["simcv"] = np.quantile(S, [.01, .05, .1])
    o["units"]["p"] = np.array([(I <= t).mean() for t in o["units"]["t"]])
    return o


def bounds(Y, X, model=1, r=None, p=None, crit="BIC", method="surface"):
    """Panel bounds test with common factors (Banerjee and Carrion-i-Silvestre 2026): polar critical values for I(0) and I(1) regressors."""
    T, N = Y.shape
    k = X.shape[2]
    r = 1 + k if r is None else int(np.clip(r, 1, 1 + k))
    fixed = crit == "fixed"
    p = max(int(4 * (T / 100) ** .25), 1) if p is None else max(p, 1)
    D = det({0: "n", 1: "c", 2: "t"}[model], np.arange(1, T + 1))
    A = np.column_stack([Y.mean(1), X.mean(1)])
    H = np.column_stack([D, A])
    My, MX = out(Y, H), out(X.reshape(T, -1), H).reshape(T, N, k)
    G = np.einsum("tnj,tnl->njl", MX, MX)
    g = np.einsum("tnj,tn->nj", MX, My)
    b = np.linalg.solve(G.sum(0), g.sum(0))
    Bi = np.array([np.linalg.lstsq(G[i], g[i], rcond=None)[0] for i in range(N)])
    Q = np.linalg.inv(G.mean(0) / T)
    d = np.einsum("njl,nl->nj", G / T, Bi - Bi.mean(0))
    V = Q @ (d.T @ d / (N - 1)) @ Q / N
    Z = Y - X @ b
    F = A[:, :r]
    dF, dY, dX = diff0(F), diff0(Y), diff0(X)
    ts, L, al = np.full(N, np.nan), np.zeros(N, int), np.empty(N)
    n = np.arange(p - 1, T - 1)
    c = D.shape[1]
    for i in range(N):
        W0 = np.column_stack([dY[:, i], dX[:, i]])
        best = None
        for q in ([p] if fixed else range(1, p + 1)):
            W = np.column_stack([D[n + 1], Z[n, i], F[n]] + [W0[n - j] for j in range(1, q)] + [dF[n - j] for j in range(q)] + [dX[n, i]])
            if len(n) <= W.shape[1] + 1:
                if fixed or q == 1:
                    raise ModelError("Too few periods for these lags and factors.")
                break
            R = np.linalg.pinv(W.T @ W, hermitian=True)
            a = R @ W.T @ dY[n, i]
            e = dY[n, i] - W @ a
            v = np.log(e @ e / len(n)) + W.shape[1] * (np.log(len(n)) if crit == "BIC" else 2) / len(n)
            if best is None or v < best[0]:
                best = v, a[c] / np.sqrt(R[c, c] * (e @ e) / (len(n) - W.shape[1])), q, a[c]
        _, ts[i], L[i], al[i] = best
    S = np.array(TAB["xbp"])[model * 15:model * 15 + 15, :8]
    z = np.array([1, 1 / N, 1 / N ** 2, 1 / T, 1 / T ** 2, 1 / (N * T), r, r / N, r / T, r * r, k, k / N, k / T, k * k, r * k])
    cv = (z @ S).reshape(4, 2)
    if method == "asymptotic":
        cv = np.vstack([np.full((2, 2), np.nan), asycv(model, r, N), np.full(2, np.nan)])
    s = ts.mean()
    return dict(stat=s, cv=cv, units=dict(rho=al, t=ts, Lags=L), beta=b, V=V, r=r, N=N, T=T, decision=["no cointegration" if s > c[0] else "cointegration" if s < c[1] else "inconclusive" for c in cv])


_C1 = """-.78 -.78 -.68 -.68 -.63 -.63 -.78 -1.60 -.68 -1.55 -.63 -1.53 -.78 -1.96 -.68 -1.91 -.63 -1.88 -.78 -2.25 -.67 -2.19 -.63 -2.17 -.78 -2.50 -.68 -2.43 -.63 -2.41 -.78 -2.72 -.68 -2.65 -.63 -2.62
-1.84 -1.84 -1.75 -1.75 -1.71 -1.71 -1.84 -2.20 -1.75 -2.14 -1.71 -2.11 -1.84 -2.47 -1.75 -2.40 -1.71 -2.38 -1.84 -2.70 -1.75 -2.63 -1.71 -2.61 -1.84 -2.91 -1.75 -2.84 -1.71 -2.81 -1.84 -3.10 -1.75 -3.02 -1.71 -2.99
-2.46 -2.46 -2.38 -2.38 -2.34 -2.34 -2.46 -2.70 -2.38 -2.63 -2.34 -2.60 -2.46 -2.92 -2.38 -2.84 -2.34 -2.81 -2.46 -3.10 -2.38 -3.03 -2.34 -3.00 -2.46 -3.28 -2.38 -3.21 -2.34 -3.18 -2.45 -3.44 -2.37 -3.37 -2.34 -3.34"""


def asycv(model, r, N):
    A = np.array(_C1.split(), float).reshape(18, 6)[model * 6 + min(r, 5)]
    return np.array([np.interp(np.clip(N, 20, 60), [20, 40, 60], A[j::2]) for j in (0, 1)])


# ------------------------------------------------------------- tests with common factors
def durbinh(Y, X, kmax=5, M=None, first=False):
    """Durbin-Hausman tests (Westerlund 2008)."""
    T, N = Y.shape
    dY, dX = (np.diff(Y, axis=0, prepend=0), np.diff(X, axis=0, prepend=0)) if first else (diff0(Y), diff0(X))
    E = np.column_stack([out(dY[:, i], dX[:, i]) for i in range(N)])
    M = bwT(T) if M is None else M
    k = nfac(E, kmax)
    F, L = pca(E, k)[:2]
    e = np.cumsum(E - F @ L, 0)
    a, b = e[1:], e[:-1]
    ab, bb, aa = (a * b).sum(0), (b * b).sum(0), (a * a).sum(0)
    r1, r2 = ab / bb, aa / ab
    u = a - b * r1
    s, w = (u ** 2).mean(0), np.array([lrvar(u[:, i], M) for i in range(N)])
    g = (r2 - r1) ** 2 * bb * w / s ** 2
    p1, p2 = ab.sum() / bb.sum(), aa.sum() / ab.sum()
    u = a - b * p1
    s, w = (u ** 2).mean(0).mean(), np.mean([lrvar(u[:, i], M) for i in range(N)])
    P = w * (p2 - p1) ** 2 * bb.sum() / s ** 2
    z1 = np.sqrt(N) * (g.mean() - 5.5464) / np.sqrt(36.7673)
    z2 = np.sqrt(N) * (P / N - 1 / .5005) / np.sqrt(.5005 ** -4 * .3348)
    return dict(rows=[["DH group", z1, NORM.sf(z1)], ["DH panel", z2, NORM.sf(z2)]], units=dict(DH=g), k=k, M=M)


MQ = np.array([[-20.151, -13.730, -11.022, -29.246, -21.313, -17.829], [-31.621, -23.535, -19.923, -38.619, -31.356, -27.435], [-41.064, -32.296, -28.399, -50.019, -40.180, -35.685], [-48.501, -40.442, -36.592, -58.140, -48.421, -44.079],
               [-58.383, -48.617, -44.111, -64.729, -55.818, -55.286], [-66.978, -57.040, -52.312, -74.251, -64.393, -59.555]])


def mqtest(F, d="c", N=None):
    """Number of common stochastic trends, MQ_c of Bai and Ng (2004): rows (trends under H0, statistic, 5% value)."""
    T = len(F)
    Z = out(F, det(d, np.arange(T))) if d != "n" else F
    V = np.linalg.eigh(Z.T @ Z / T ** 2)[1][:, ::-1]
    R = []
    m = min(F.shape[1], 6)
    J = 4 * int(np.ceil((min(T, N or T) / 100) ** .25))
    while m > 0:
        y = Z @ V[:, :m]
        a, b = y[1:], y[:-1]
        Q = np.linalg.pinv(b.T @ b)
        e = a - b @ Q @ b.T @ a
        S = sum((1 - j / (J + 1)) * e[:-j].T @ e[j:] for j in range(1, J + 1)) / T
        Ph = .5 * (a.T @ b + b.T @ a - T * (S + S.T)) @ Q
        s = T * (np.linalg.eigvals(Ph).real.min() - 1)
        c = MQ[m - 1, 4 if d == "t" else 1]
        R.append([m, s, c])
        if s >= c:
            break
        m -= 1
    return R, m


def breakcoint(Y, X, model=2, kmax=5, p=4, crit="tstat", trim=.15, it=20):
    """Tests with factors and one break per unit (Banerjee and Carrion-i-Silvestre 2015).

    model: 1 constant, 2 trend, 3 constant and level shift, 4 trend and level shift, 5 trend and slope shift at a common date."""
    T, N = Y.shape
    t = np.arange(2, T + 1.)
    lo, hi = int(trim * T), int((1 - trim) * T)
    dX = diff0(X)

    def D(b):
        c = [] if model in (1, 3) else [np.ones(T - 1)]
        if model >= 3:
            c.append((t == b + 1) * 1.)
        if model == 5:
            c.append((t > b + 1) * 1.)
        return np.column_stack(c) if c else np.empty((T - 1, 0))

    def step(dY, C):
        """Break dates and residuals for data net of the common component."""
        W = dY - C
        if model < 3:
            return None, np.column_stack([out(dY[:, i], np.column_stack([D(0), dX[:, i]])) if C is None else out(W[:, i], np.column_stack([D(0), dX[:, i]])) for i in range(N)])
        S = np.array([[(out(W[:, i], np.column_stack([D(b), dX[:, i]])) ** 2).sum() for i in range(N)] for b in range(lo, hi + 1)])
        bk = np.full(N, S.sum(1).argmin()) if model == 5 else S.argmin(0)
        bk = bk + lo
        return bk, np.column_stack([out(W[:, i], np.column_stack([D(bk[i]), dX[:, i]])) for i in range(N)])
    dY = diff0(Y)
    C = np.zeros((T - 1, N))
    bk, e = step(dY, C)
    old, k, F = np.inf, 0, np.empty((T - 1, 0))
    for j in range(it if kmax else 0):
        R = e + C if j else e                                                   # residuals that still contain the factors
        g = [np.log((R ** 2).mean())]
        ev = pca(R, 0)[2]
        n = T - 1
        g += [np.log(max(ev[q:].sum(), 1e-300) / (N * n)) + q * (N + n) / (N * n) * np.log(N * n / (N + n)) for q in range(1, min(kmax, N - 1) + 1)]
        k = int(np.argmin(g))
        if k == 0:
            C = np.zeros((n, N))
            bk, e = step(dY, C)
            break
        F, L = pca(R, k)[:2]
        C = F @ L
        bk, e = step(dY, C)
        s = (e ** 2).sum()
        if abs(old - s) < 1e-8 * s:
            break
        old = s
    F = F[:, :k]
    u = np.cumsum(e, 0)
    R = [adfreg(u[:, i], "n", p, crit) for i in range(N)]
    a = np.array([r[0] for r in R])
    if model in (1, 3):
        m, v = -0.41632799, 0.98339487
    elif model in (2, 4):
        m, v = -1.5377067, 0.35005403
    else:
        M = [(-1.6803178, .40488013), (-1.8163351, .41454518), (-1.9198423, .40165997), (-1.9805257, .36829752), (-1.998013, .35833849), (-1.9752734, .36808259), (-1.9125286, .39040626), (-1.816865, .4229098), (-1.6755147, .39749512)]
        m, v = M[int(np.clip(np.ceil((bk[0] / T - .05) * 10 - 1e-9) - 1, 0, 8))]
    z = np.sqrt(N) * (a.mean() - m) / np.sqrt(v)
    o = dict(rows=[["Z(t-bar)", z, NORM.cdf(z)]], units=dict(ADF=a, Lags=np.array([r[1] for r in R])), k=k, breaks=bk, F=np.cumsum(F, 0))
    if k:
        o["mq"], o["trends"] = mqtest(o["F"], "t" if model in (2, 4) else "c", N)
    return o


def edgerton(Y, X, model="level", p=None, M=None, trim=.1, kmax=5):
    """LM-based tests with a break in the level or in the regime (Westerlund and Edgerton 2008): Z_phi and Z_tau."""
    T, N = Y.shape
    p = bwT(T) if p is None else p
    M = bwT(T) if M is None else M
    t = np.arange(1, T + 1.)
    lo, hi = int(round(trim * T)), int(round((1 - trim) * T))

    def Z(i, b):
        c = [X[:, i], t]
        if model != "none":
            c.append((t > b) * 1.)
        if model == "regime":
            c.append((t > b)[:, None] * X[:, i])
        return np.column_stack(c)
    dY = diff0(Y)
    bk = np.zeros(N, int)
    if model != "none":
        bk = np.array([lo + int(np.argmin([(out(dY[:, i], diff0(Z(i, b))) ** 2).sum() for b in range(lo, hi + 1)])) for i in range(N)])
    E = np.column_stack([out(dY[:, i], diff0(Z(i, bk[i]))) for i in range(N)])
    k = nfac(np.vstack([np.zeros(N), E]), kmax) if kmax else 0
    C = np.zeros((T, N))
    if k:
        F, L = pca(E, k)[:2]
        C[1:] = np.cumsum(F @ L, 0)
    A = []
    for i in range(N):
        z = Z(i, bk[i])
        g = np.linalg.lstsq(diff0(z), dY[:, i], rcond=None)[0]
        s = Y[:, i] - (Y[0, i] - z[0] @ g) - z @ g - C[:, i]
        ds = np.diff(s)
        W = np.column_stack([s[p:-1]] + [ds[p - j:T - 1 - j] for j in range(1, p + 1)] + [np.ones(T - 1 - p)])
        Q = np.linalg.pinv(W.T @ W, hermitian=True)
        a = Q @ W.T @ ds[p:]
        u = ds[p:] - W @ a
        v = u @ u / len(u)
        A.append([a[0] / np.sqrt(v * Q[0, 0]), (T - p - 1) * a[0] * np.sqrt(lrvar(ds[p:], M) / v)])
    A = np.array(A)
    z1, z2 = np.sqrt(N) * (A[:, 0].mean() + 1.9675) / np.sqrt(.3301), np.sqrt(N) * (A[:, 1].mean() + 8.4376) / np.sqrt(25.8964)
    return dict(rows=[["Z tau", z1, NORM.cdf(z1)], ["Z phi", z2, NORM.cdf(z2)]], units=dict(tau=A[:, 0], phi=A[:, 1]), breaks=bk if model != "none" else None, k=k, p=p, M=M)


def _fm(y, x, d, q):
    """Fully modified residuals; also the coefficients (regressors first, then the deterministic terms)."""
    T, k = x.shape
    w = np.column_stack([x, det(d, np.arange(1, T + 1))])
    u = out(y, w)
    dx = diff0(x)
    e = np.column_stack([u[1:], dx])
    F = fejer(e, q)
    S0 = e.T @ e / (T - 1)
    S, D = S0 + F + F.T, S0 + F.T
    h = np.linalg.solve(S[1:, 1:], S[1:, 0])
    a = T * np.r_[D[1:, 0] - D[1:, 1:] @ h, np.zeros(w.shape[1] - k)]
    Y, W = y[1:] - dx @ h, w[1:]
    b = np.linalg.solve(W.T @ W, W.T @ Y - a)
    return b, Y - W @ b


def lmboot(Y, X, d="c", q=None, reps=199, seed=1, cb=None):
    """LM test of cointegration with a sieve bootstrap that keeps the dependence between units (Westerlund and Edgerton 2007)."""
    T, N = Y.shape
    k = X.shape[2]
    d = "c" if d == "n" else d
    q = bwT(T) if q is None else max(q, 1)
    mu, vr = {"c": [(.11601, .01151), (.08464, .00559), (.06539, .00266), (.05295, .00144), (.04442, .00086)], "t": [(.0553, .00115), (.04686, .00078), (.04063, .00056), (.03532, .00036), (.03133, .00027)]}[d][min(k, 5) - 1]

    def one(y, x):
        b, u = _fm(y, x, d, q)
        return b, u, (np.cumsum(u) ** 2).sum() / (T * T * max(lrvar(u, q), 1e-12))
    B, R, U, L = [], [], [], []
    for i in range(N):
        b, u, l = one(Y[:, i], X[:, i])
        w = np.column_stack([u, diff0(X[:, i])])
        w = w - w.mean(0)
        H = np.column_stack([w[q - j:len(w) - j] for j in range(1, q + 1)])
        g = np.linalg.solve(H.T @ H, H.T @ w[q:])
        e = w[q:] - H @ g
        B.append(b), R.append(g), U.append(e - e.mean(0)), L.append(l)
    st = lambda l: np.sqrt(N) * (np.mean(l) - mu) / np.sqrt(vr)
    s = st(L)
    rg = np.random.default_rng(seed)
    D = np.empty(reps)
    G = np.array(R).reshape(N, q, k + 1, k + 1)
    U, B = np.array(U), np.array(B)
    dt = det(d, np.arange(1, T + 1))
    for r in range(reps):
        w = U[:, rg.integers(0, U.shape[1], T + 20)].copy()
        for t in range(1, T + 20):
            for j in range(1, min(q, t) + 1):
                w[:, t] += np.einsum("na,nab->nb", w[:, t - j], G[:, j - 1])
        w = w[:, 20:]
        x = np.cumsum(w[:, :, 1:], 1)
        y = np.einsum("ntk,nk->nt", x, B[:, :k]) + B[:, k:] @ dt.T + w[:, :, 0]
        D[r] = st([one(y[i], x[i])[2] for i in range(N)])
        if cb:
            cb((r + 1) / reps)
    return dict(rows=[["LM", s, NORM.sf(s), (D >= s).mean()]], units=dict(LM=np.array(L)), dist=D, q=q)


def adfmin(Y, X, d="c", p=1, trim=.15):
    """Minimum statistics over one unknown level break per unit (Westerlund 2006)."""
    T, N = Y.shape
    k = X.shape[2]
    if k > 5:
        raise ModelError("The moments of this test cover at most five regressors.")
    t = np.arange(1, T + 1.)
    g = range(int(round(trim * T)), int(round((1 - trim) * T)) + 1)
    D = det("t" if d == "t" else "c", t)
    S = np.empty((N, len(g), 4))
    for a, b in enumerate(g):
        for i in range(N):
            e = out(Y[:, i], np.column_stack([D, t > b, X[:, i]]))
            el, de = e[:-1], np.diff(e)
            h = el @ el
            u = de - el * (el @ de) / h
            l = lrvar(u, p)
            io = (l - u @ u / len(u)) / 2
            z = el @ de - T * io
            q = max(p, 1)
            r = adfreg(e, "n", q - 1)
            v = r[2]
            S[i, a] = z / np.sqrt(h * l), T * z / h, r[0] * np.sqrt(len(v) / (len(v) - q)), T * r[4]
    j = 1 if d == "t" else 0
    m1 = [[-3.49890, -3.85190, -4.18972, -4.51141, -4.76502], [-3.95088, -4.24887, -4.55330, -4.75105, -4.99327]][j][k - 1]
    m2 = [[-25.00168, -30.29004, -35.68431, -41.31450, -46.09029], [-31.54225, -36.59367, -41.98604, -46.05167, -50.97382]][j][k - 1]
    v1 = [[.39038, .36498, .36336, .35969, .32972], [.33317, .34686, .32819, .34866, .33897]][j][k - 1]
    v2 = [[72.38729, 83.39962, 99.14725, 115.23283, 117.25124], [78.17861, 96.40939, 104.02695, 125.02231, 132.19716]][j][k - 1]
    M = S.min(1)
    z = np.sqrt(N) * (M.mean(0) - np.array([m1, m2, m1, m2])) / np.sqrt([v1, v2, v1, v2])
    return dict(rows=[[a, b, NORM.cdf(b)] for a, b in zip(["Z tau (semiparametric)", "Z rho (semiparametric)", "ADF tau (parametric)", "ADF rho (parametric)"], z)], units=dict(Z_tau=M[:, 0], ADF_tau=M[:, 2]), breaks=S[:, :, 2].argmin(1) + g[0])


def cusum(Y, X, d="c", q=None):
    """CUSUM test of the null of cointegration with fully modified residuals (Westerlund 2005)."""
    T, N = Y.shape
    k = X.shape[2]
    if k > 5:
        raise ModelError("The moments of this test cover at most five regressors.")
    q = bwT(T) if q is None else q
    C = np.empty(N)
    for i in range(N):
        u = _fm(Y[:, i], X[:, i], d, q)[1]
        C[i] = (abs(np.cumsum(u)) / np.sqrt(len(u) * max(lrvar(u, q), 1e-12))).max()
    m = [[1.063552, .930258, .8435, .77149, .727086], [.751281, .676628, .619667, .573433, .539597], [.584626, .553611, .52182, .499409, .477681]]["nct".index(d)][k - 1]
    v = [[.183683, .126593, .093796, .070758, .059383], [.050239, .037289, .02852, .021072, .017286], [.018457, .015716, .013679, .012123, .010621]]["nct".index(d)][k - 1]
    z = np.sqrt(N) * (C.mean() - m) / np.sqrt(v)
    return dict(rows=[["CUSUM", z, NORM.sf(z)]], units=dict(CUSUM=C), q=q)


def hkr(Y, X, d="c", K=None, M=None, J=None, grid=True):
    """Test of the null of cointegration from residual autocovariances at lag K (Hadri, Kurozumi and Rao 2015)."""
    T, N = Y.shape
    k = X.shape[2]
    d = "c" if d == "n" else d
    M = max(int(2 * (T / 100) ** .2), 1) if M is None else M
    J = max(int(12 * (T / 100) ** .25), 1) if J is None else J
    K = max(int((2 * T) ** .5), 1) if K is None else K
    n = T - 2 * M - 1
    if n - K < 5:
        raise ModelError("Too few periods for these lags.")
    V = np.concatenate([np.zeros((1, N, k)), diff0(X)])
    s = np.arange(M + 1, T - M)
    R = np.empty((n, N))
    for i in range(N):
        W = np.column_stack([det(d, s + 1), X[s, i]] + [V[s - j, i] for j in range(-M, M + 1)])
        R[:, i] = out(Y[s, i], W)
    sg = (R ** 2).mean(0)
    w = np.array([max(lrvar(R[:, i], J), 1e-300) for i in range(N)])
    r = R / np.sqrt(sg)
    bc = w / sg
    pc = k + (2 if d == "t" else 1)

    def pool(Z, b, K):
        A = (Z[K:] * Z[:-K]).sum(1) if Z.ndim == 2 else Z[K:] * Z[:-K]
        c = A.sum() / np.sqrt(len(A))
        o = lrvar(A, J)
        o = o if o > 0 else A @ A / len(A)
        x = (c + pc * np.sum(b) / np.sqrt(len(A))) / np.sqrt(o)
        return c / np.sqrt(o), x
    a, b = pool(r, bc, K)
    u = np.array([pool(r[:, i], bc[i], K)[1] for i in range(N)])
    o = dict(rows=[["S (bias corrected)", b, NORM.sf(b)], ["S (without correction)", a, NORM.sf(a)]], units=dict(S=u, p=NORM.sf(u)), K=K, M=M, J=J)
    if grid:
        lo, hi = max(int((.5 * T) ** .5), 2), min(int((3 * T) ** .5), n - 5)
        o["path"] = np.array([[q, pool(r, bc, q)[1]] for q in range(lo, hi + 1)])
    return o


# ------------------------------------------------------------------- nonlinear tests
def _omay(y, X, p, tr):
    """Batched one-sided Wald statistic of the exponential error-correction regression. y (..., T), X (..., T, k)."""
    T, k = X.shape[-2:]
    h = y.shape[:-1]
    D = np.concatenate([np.broadcast_to(det("t" if tr else "c", np.arange(1, T + 1)), h + (T, 2 if tr else 1)), X], -1)
    u = bols(y, D)[2]
    dy, dX = np.diff(y), np.diff(X, axis=-2)
    t = np.arange(p, T - 1)
    v = u[..., t]
    R = np.concatenate([v[..., None], v[..., None] ** 2, np.ones(h + (len(t), 1)), dX[..., t, :]] + [np.concatenate([dy[..., t - j][..., None], dX[..., t - j, :]], -1) for j in range(1, p + 1)], -1)
    s = np.sqrt((R ** 2).mean(-2, keepdims=True))
    Z = R / s
    Q = np.linalg.inv(np.swapaxes(Z, -1, -2) @ Z + 1e-13 * np.eye(Z.shape[-1]))
    b = (Q @ np.swapaxes(Z, -1, -2) @ dy[..., t][..., None])[..., 0]
    e = dy[..., t] - (Z @ b[..., None])[..., 0]
    s2 = (e ** 2).sum(-1) / (len(t) - Z.shape[-1])
    a, c, f = Q[..., 0, 0] * s2, Q[..., 1, 1] * s2, Q[..., 0, 1] * s2
    return (b[..., 0] - b[..., 1] * f / c) ** 2 / (a - f ** 2 / c) + np.where(b[..., 1] < 0, b[..., 1] ** 2 / c, 0)


def omay(Y, X, p=1, q=1, trend=False, reps=299, seed=1, cb=None):
    """Nonlinear error-correction test with a sieve bootstrap common to all units (Omay, Emirmahmutoglu and Denaux 2017)."""
    T, N = Y.shape
    y, x = Y.T, X.transpose(1, 0, 2)
    s = _omay(y, x, p, trend)
    q = max(q, 1)
    dz = np.concatenate([np.diff(y)[..., None], np.diff(x, axis=1)], 2)
    H = np.concatenate([dz[:, q - j:T - 1 - j] for j in range(1, q + 1)], 2)
    G = np.linalg.solve(np.swapaxes(H, 1, 2) @ H, np.swapaxes(H, 1, 2) @ dz[:, q:])
    W = dz[:, q:] - H @ G
    W = W - W.mean(1, keepdims=True)
    m = dz.shape[2]
    rg = np.random.default_rng(seed)
    B = []
    done = 0
    while done < reps:
        R = min(100, reps - done)
        ix = rg.integers(0, W.shape[1], (R, T - 1))
        z = W[:, ix].transpose(1, 0, 2, 3).copy()
        for t in range(1, T - 1):
            for j in range(1, min(q, t) + 1):
                z[:, :, t] += np.einsum("rna,nab->rnb", z[:, :, t - j], G[:, (j - 1) * m:j * m])
        z = np.concatenate([np.zeros((R, N, 1, m)), np.cumsum(z, 2)], 2)
        B.append(_omay(z[..., 0], z[..., 1:], p, trend))
        done += R
        if cb:
            cb(done / reps)
    B = np.vstack(B)
    D = B.mean(1)
    return dict(rows=[["Mean statistic", s.mean(), (D >= s.mean()).mean()]], units=dict(tau=s, p=(B >= s).mean(0)), cv=np.quantile(D, [.9, .95, .99]), dist=D)


def _kss(v, pmax, tr, grid):
    """Batched search over the fractional frequency and the lags by AIC: statistic, frequency, lag."""
    T = v.shape[-1]
    h = v.shape[:-1]
    dv = np.diff(v)
    best = np.full(h, np.inf)
    S, K, P = np.zeros(h), np.zeros(h), np.zeros(h, int)
    for p in range(pmax + 1):
        t = np.arange(p, T - 1)
        A = [v[..., t][..., None] ** 3] + [dv[..., t - j][..., None] for j in range(1, p + 1)]
        for k in grid:
            tt = t + 2
            c = [np.ones(len(t)), np.sin(2 * np.pi * k * tt / T), np.cos(2 * np.pi * k * tt / T)] + ([tt / T] if tr else [])
            R = np.concatenate(A + [np.broadcast_to(np.column_stack(c), h + (len(t), len(c)))], -1)
            _, ts, _, ssr = bols(dv[..., t], R)
            a = len(t) * np.log(ssr / len(t)) + 2 * R.shape[-1]
            i = a < best
            best, S, K, P = np.where(i, a, best), np.where(i, ts, S), np.where(i, k, K), np.where(i, p, P)
    return S, K, P


def olayeni(Y, X, pmax=1, step=.1, trend=False, reps=199, block=None, seed=1, cb=None):
    """Fractional-frequency flexible Fourier nonlinear cointegration test with sequential panel selection (Olayeni, Tiwari and Wohar 2021)."""
    T, N = Y.shape
    grid = np.arange(.1, 2 + 1e-9, step)
    D = np.concatenate([np.broadcast_to(det("t" if trend else "c", np.arange(1, T + 1)), (N, T, 2 if trend else 1)), X.transpose(1, 0, 2)], 2)
    H = np.swapaxes(np.linalg.pinv(D), 1, 2)
    res = lambda v: v - np.einsum("ntk,...nk->...nt", D, np.einsum("ntk,...nt->...nk", H, v))
    u = res(Y.T)
    s, k, p = _kss(u, pmax, trend, grid)
    du = np.diff(u)
    M = max(int(np.ceil(np.sqrt(T))), 2) if not block else block
    rg = np.random.default_rng(seed)
    B = []
    done = 0
    while done < reps:
        R = min(25, reps - done)
        ix = np.empty((R, T - 1), int)
        ix[:, 0] = rg.integers(0, T - 1, R)
        for t in range(1, T - 1):
            ix[:, t] = np.where(rg.random(R) < 1 / M, rg.integers(0, T - 1, R), (ix[:, t - 1] + 1) % (T - 1))
        z = du[:, ix].transpose(1, 0, 2)
        z = np.concatenate([np.zeros((R, N, 1)), np.cumsum(z, 2)], 2)
        B.append(_kss(res(z), pmax, trend, grid)[0])
        done += R
        if cb:
            cb(done / reps)
    B = np.vstack(B)
    A = np.ones(N, bool)
    seq = []
    for j in np.argsort(s):                               # sequential panel selection: the smallest statistic leaves first
        seq.append([len(seq) + 1, s[A].mean(), (B[:, A].mean(1) <= s[A].mean()).mean(), s[j], k[j], j])
        A[j] = False
    D = B.mean(1)
    return dict(rows=[["Mean statistic", s.mean(), (D <= s.mean()).mean()]], units=dict(KSS=s, k=k, Lags=p, p=(B <= s).mean(0)), cv=np.quantile(D, [.1, .05, .01]), dist=D, seq=seq)


# --------------------------------------------------------------- multicointegration
def multi(Y, X, d="c", approach="factors", rmax=5, p=3, crit="BIC"):
    """Multicointegration between flows and stocks (Berenguer-Rico and Carrion-i-Silvestre 2006). Y, X: flows; d: n, c, t or q."""
    T, N = Y.shape
    k = X.shape[2]
    t = np.arange(1, T + 1.)
    D = np.empty((T, 0)) if d == "n" else np.column_stack([np.ones(T)] + ([t] if d in "tq" else []) + ([t * t] if d == "q" else []))
    TG = [50, 100, 250, 1000]
    if approach == "indep":
        if k > 2:
            raise ModelError("The moments of this test cover at most two flow regressors.")
        R = [adfreg(out(np.cumsum(Y[:, i]), np.column_stack([D, np.cumsum(X[:, i], 0), X[:, i]])), "n", p, crit) for i in range(N)]
        a = np.array([[r[4], r[0], r[1]] for r in R])
        f = []
        for i, r in enumerate(R):
            q = r[1]
            e = out(np.cumsum(Y[:, i]), np.column_stack([D, np.cumsum(X[:, i], 0), X[:, i]]))
            de = np.diff(e)
            W = np.column_stack([e[q:-1]] + [de[q - j:T - 1 - j] for j in range(1, q + 1)])
            f.append(np.linalg.lstsq(W, de[q:], rcond=None)[0][1:].sum())
        nm = {"n": "none", "c": "c", "t": "ct", "q": "ctt"}[d]
        g = lambda s: [np.interp(T, TG, np.array(TAB["mcg"][f"{nm}{s}{k}"])[min(k, 4)][j::2]) for j in (0, 1)]
        (m1, v1), (m2, v2) = g("rho"), g("t")
        z1, z2 = np.sqrt(N) * ((T * a[:, 0] / (1 - np.array(f))).mean() - m1) / np.sqrt(v1), np.sqrt(N) * (a[:, 1].mean() - m2) / np.sqrt(v2)
        return dict(rows=[["Z rho", z1, NORM.cdf(z1)], ["Z t", z2, NORM.cdf(z2)]], units=dict(ADF=a[:, 1], Lags=a[:, 2].astype(int)))
    U = np.empty((T, N))
    for i in range(N):
        S = np.cumsum(out(Y[:, i], np.column_stack([D, X[:, i]])))
        U[:, i] = out(Y[:, i], np.column_stack([D, S]))
    dU = diff0(U)
    dU = dU - dU.mean(0)
    r = nfac(dU, rmax)
    F, L = pca(dU, r)[:2]
    e = np.vstack([np.zeros(N), np.cumsum(dU - F @ L, 0)])
    f = np.vstack([np.zeros(r), np.cumsum(F, 0)])
    dd = {"n": "n", "c": "c"}.get(d, "t")
    a = [adfreg(e[:, i], dd, p, crit) for i in range(N)]
    ts = np.array([q[0] for q in a])
    M = np.array([[-.401, 1.167, -.410, 1.054, -.420, .996, -.421, .970], [-1.563, .415, -1.554, .378, -1.540, .357, -1.529, .339]])[0 if d == "c" else 1]
    m, v = np.interp(T, TG, M[::2]), np.interp(T, TG, M[1::2])
    # the residuals of the PANIC decomposition are tested without deterministic terms with these moments
    b = [adfreg(e[:, i], "n", p, crit) for i in range(N)]
    tn = np.array([q[0] for q in b])
    z = np.sqrt(N) * (tn.mean() - m) / np.sqrt(v)
    zl = np.sqrt(N) * (ts.mean() - m) / np.sqrt(v)
    cf = [adfreg(f[:, j], dd, p, crit)[0] for j in range(r)]
    return dict(rows=[["Idiosyncratic component, Z", z, NORM.cdf(z)]], units=dict(ADF=tn, Lags=np.array([q[1] for q in b])), k=r, factors=cf, F=f, cv=-1.95 if d == "n" else -2.86 if d == "c" else -3.41, alt=zl)
