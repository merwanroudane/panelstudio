"""SUR-ARDL: one ARDL equation per unit, estimated jointly by feasible GLS, with bounds tests.

Developed by Dr Merwan Roudane. Follows surardl (Arif and Furuoka 2026; McNown, Sam and Goh 2018 for the bootstrap).
"""
import itertools
import json
import pathlib
import numpy as np
from .base import CHI2, NORM, ModelError, cube, holm, syminv
from scipy import stats

TAB = json.loads((pathlib.Path(__file__).parent / "tables.json").read_text())
CASES = {1: "No constant, no trend", 2: "Constant in the long-run relation only", 3: "Constant, no trend", 4: "Constant, trend in the long-run relation only", 5: "Constant and trend"}


def bounds(case, k, n, small):
    """Critical values: F rows 10, 5, 2.5 and 1 percent (I(0), I(1)); t the same; Narayan values for small samples (10, 5, 1)."""
    c = str(case)
    F = np.array(TAB["pssF"][c][k]).reshape(-1, 2) if k <= 10 else None
    t = np.array(TAB["psst"][c][k]).reshape(-1, 2) if c in TAB["psst"] and k <= 10 else None
    if small and c in TAB["narF"] and k <= 7:
        A = np.array(TAB["narF"][c])
        r = np.array([np.interp(n, A[:, 0], A[:, j]) for j in range(1, 49)])
        r = np.array([r[i * 16 + 2 * k:i * 16 + 2 * k + 2] for i in range(3)])
        return {.10: r[2], .05: r[1], .01: r[0]} if r[0, 0] > r[2, 0] else {.10: r[0], .05: r[1], .01: r[2]}, t, "Narayan (2005)"
    return ({a: F[i] for i, a in enumerate((.10, .05, .025, .01))} if F is not None else None), t, "Pesaran, Shin and Smith (2001)"


def decide(v, lo, hi, right=True):
    a, b, c = (v, lo, hi) if right else (-v, -lo, -hi)
    return "Cointegration" if a > c else "No cointegration" if a < b else "Inconclusive"


class Spec:
    def __init__(self, N, K, lags, case, y="y", xs=()):
        self.N, self.K, self.lags, self.case = N, K, np.asarray(lags, int), case
        self.L = max(1, self.lags.max())
        self.eq, off = [], 0
        for i in range(N):
            p, q = self.lags[i, 0], self.lags[i, 1:]
            n = ["L." + y] + ["L." + v for v in xs] + [f"ΔL{j}.{y}" if j > 1 else f"ΔL.{y}" for j in range(1, p)]
            sr = [list(range(1 + K, len(n)))]
            for k in range(K):
                a = len(n)
                n += [(f"Δ{xs[k]}" if j == 0 else f"ΔL{j}.{xs[k]}" if j > 1 else f"ΔL.{xs[k]}") for j in range(q[k])]
                sr.append(list(range(a, len(n))))
            R = list(range(K + 1))
            if case >= 4:
                n.append("trend")
                R += [len(n) - 1] if case == 4 else []
            if case >= 2:
                n.append("constant")
                R += [len(n) - 1] if case == 2 else []
            self.eq.append(dict(n=n, R=R, off=off, m=len(n), sr=sr))
            off += len(n)
        self.M = off

    def build(self, Z):
        """Z: (T, N, 1+K) or with a leading replication axis. Returns lists of y and X."""
        T, L = Z.shape[-3], self.L
        D = np.diff(Z, axis=-3)
        Y, X = [], []
        g = lambda A, a, b: A[..., a:b, :, :]
        for i in range(self.N):
            p, q = self.lags[i, 0], self.lags[i, 1:]
            c = [Z[..., L - 1:T - 1, i, v] for v in range(self.K + 1)]
            d = lambda j, v: D[..., L - 1 - j:T - 1 - j, i, v]
            c += [d(j, 0) for j in range(1, p)]
            for k in range(self.K):
                c += [d(j, k + 1) for j in range(q[k])]
            one = np.ones(c[0].shape)
            if self.case >= 4:
                c.append(one * np.arange(L + 1, T + 1))
            if self.case >= 2:
                c.append(one)
            Y.append(d(0, 0))
            X.append(np.stack(c, -1))
        return Y, X


def _sigma(U, m, df):
    T = U.shape[-2]
    S = np.swapaxes(U, -1, -2) @ U
    m = np.asarray(m, float)
    d = {"T": np.full((len(m),) * 2, float(T)), "max": T - np.maximum.outer(m, m), "geo": np.sqrt(np.outer(T - m, T - m)), "sum": np.where(T - np.add.outer(m, m) > 0, T - np.add.outer(m, m), T)}[df]
    return S / d


def _gls(Y, X, S):
    Si = np.linalg.inv(S)
    N, m = len(Y), [x.shape[-1] for x in X]
    o = np.r_[0, np.cumsum(m)]
    sh = Y[0].shape[:-1]
    A, b = np.zeros(sh + (o[-1],) * 2), np.zeros(sh + (o[-1],))
    for i in range(N):
        Xi = np.swapaxes(X[i], -1, -2)
        w = sum(Si[..., i, j, None] * Y[j] for j in range(N))
        b[..., o[i]:o[i + 1]] = (Xi @ w[..., None])[..., 0]
        for j in range(i, N):
            B = Si[..., i, j, None, None] * (Xi @ X[j])
            A[..., o[i]:o[i + 1], o[j]:o[j + 1]] = B
            A[..., o[j]:o[j + 1], o[i]:o[i + 1]] = np.swapaxes(B, -1, -2)
    V = np.linalg.inv(A)
    b = (V @ b[..., None])[..., 0]
    return b, V, np.stack([Y[i] - (X[i] @ b[..., o[i]:o[i + 1], None])[..., 0] for i in range(N)], -1)


def _ols(Y, X):
    B, V, U = [], [], []
    for y, x in zip(Y, X):
        xt = np.swapaxes(x, -1, -2)
        P = np.linalg.inv(xt @ x)
        b = (P @ (xt @ y[..., None]))[..., 0]
        u = y - (x @ b[..., None])[..., 0]
        B.append(b), U.append(u)
        V.append(P * ((u ** 2).sum(-1) / (x.shape[-2] - x.shape[-1]))[..., None, None])
    return B, V, np.stack(U, -1)


def fit(Y, X, df="T", iters=0, tol=1e-7, ols=False):
    m = [x.shape[-1] for x in X]
    B, Vo, U = _ols(Y, X)
    if ols:
        o = np.r_[0, np.cumsum(m)]
        V = np.zeros(Y[0].shape[:-1] + (o[-1],) * 2)
        for i in range(len(m)):
            V[..., o[i]:o[i + 1], o[i]:o[i + 1]] = Vo[i]
        return np.concatenate(B, -1), V, U, _sigma(U, m, df), U, 0
    S = _sigma(U, m, df)
    b, V, E = _gls(Y, X, S)
    n = 1
    for n in range(1, iters + 1):
        S = _sigma(E, m, df)
        c, V, E = _gls(Y, X, S)
        d = (np.abs(c - b) / (1e-3 + np.abs(b))).max()
        b = c
        if d < tol:
            break
    return b, V, E, S, U, n


def _stats(s, b, V):
    o = []
    for e in s.eq:
        r = []
        for idx in (e["R"], range(1, s.K + 1)):
            j = e["off"] + np.asarray(idx)
            v = b[..., j]
            r.append((v * np.linalg.solve(V[..., j[:, None], j], v[..., None])[..., 0]).sum(-1) / len(j))
        l = e["off"]
        o.append(np.stack([r[0], b[..., l] / np.sqrt(V[..., l, l]), r[1]], -1))
    return np.stack(o, -2)          # F, t on the lagged level, F on the lagged regressors


def surardl(df, y, xs, lags=1, case=3, crit=None, pmax=2, qmax=2, sigma="T", method="twostep", small=None, boot=0, target="each", dgp="ecm", mo=1, seed=1, level=95, cb=None):
    """lags: number, (p, q1, ...) or N rows; crit: AIC or BIC for a unit-by-unit choice."""
    A, ids, t = cube(df, [y] + list(xs))
    Z = np.stack([A[v] for v in [y] + list(xs)], 2)
    ok = np.isfinite(Z).all((1, 2))
    if not ok.any():
        raise ModelError("There is no period in which all units are observed. The system needs a common sample.")
    j = np.flatnonzero(ok)
    if j[-1] - j[0] + 1 != len(j):
        raise ModelError("The common sample has gaps. The system needs consecutive periods.")
    Z, t = Z[j], t[j]
    T0, N, k1 = Z.shape
    K = k1 - 1
    if N < 2:
        raise ModelError("The system needs at least two units.")
    if crit:
        Lm = max(pmax, qmax, 1)
        lags = np.zeros((N, k1), int)
        for i in range(N):
            best = None
            for c in itertools.product(range(1, pmax + 1), *[range(0, qmax + 1)] * K):
                s = Spec(1, K, [c], case, y, xs)
                Y, X = s.build(Z[:, i:i + 1])
                h = Lm - s.L
                Y, X = Y[0][h:], X[0][h:]
                n, m = X.shape
                if n <= m + 1:
                    continue
                u = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
                v = n * np.log(u @ u / n) + m * (np.log(n) if crit == "BIC" else 2)
                if best is None or v < best[0]:
                    best = v, c
            lags[i] = best[1]
    else:
        lags = np.asarray([lags] * k1 if np.isscalar(lags) else lags, int)
        lags = np.tile(lags, (N, 1)) if lags.ndim == 1 else lags
    s = Spec(N, K, lags, case, y, xs)
    T = T0 - s.L
    if T <= max(e["m"] for e in s.eq) + 1:
        raise ModelError(f"Each equation has up to {max(e['m'] for e in s.eq)} coefficients and only {T} periods are available.")
    if T <= N:
        raise ModelError(f"The joint covariance matrix needs more periods than units ({T} periods, {N} units). Select fewer units on the data page.")
    Y, X = s.build(Z)
    it = 200 if method == "iterated" else 0
    b, V, U, S, U0, nit = fit(Y, X, sigma, it, ols=method == "ols")
    bo, Vo = fit(Y, X, ols=True)[:2]
    St, So = _stats(s, b, V), _stats(s, bo, Vo)
    se, seo = np.sqrt(np.diag(V)), np.sqrt(np.diag(Vo))
    z = NORM.ppf(.5 + level / 200)
    eqs, LR, G = [], [], np.zeros((N * K, s.M))
    small = T < 80 if small is None else small
    F, tt, src = bounds(case, K, T, small)
    for i, e in enumerate(s.eq):
        a = slice(e["off"], e["off"] + e["m"])
        u = U[:, i]
        d = Y[i] - Y[i].mean()
        W = np.column_stack([X[i][1:], u[:-1]])
        r = u[1:] - W @ np.linalg.lstsq(W, u[1:], rcond=None)[0]
        lm = (T - 1) * (1 - r @ r / ((u[1:] - u[1:].mean()) ** 2).sum())
        eqs.append(dict(id=ids[i], names=e["n"], b=b[a], se=se[a], bo=bo[a], seo=seo[a], r2=1 - u @ u / (d @ d), rmse=np.sqrt(u @ u / (T - e["m"])), bg=[lm, CHI2.sf(lm, 1)], lags=lags[i], F=St[i, 0], t=St[i, 1], Fx=St[i, 2], Fo=So[i, 0], to=So[i, 1]))
        l = e["off"]
        for k in range(K):
            c = l + 1 + k
            lam, be = b[l], b[c]
            G[i * K + k, l], G[i * K + k, c] = be / lam ** 2, -1 / lam
            q = i * K + k
            sd = np.sqrt(G[q] @ V @ G[q])
            # Fieller set
            A2, B2, C2 = lam ** 2 - z * z * V[l, l], 2 * (be * lam - z * z * V[l, c]), be ** 2 - z * z * V[c, c]
            D = B2 ** 2 - 4 * A2 * C2
            if A2 > 0 and D > 0:
                fi = sorted([(-B2 - np.sqrt(D)) / (2 * A2), (-B2 + np.sqrt(D)) / (2 * A2)])
            else:
                fi = [np.nan, np.nan]
            LR.append([i, k, -be / lam, sd, *fi, -bo[c] / bo[l]])
    LR = np.array(LR)
    R = np.corrcoef(U0.T)             # OLS residuals: they decide whether the joint step is needed
    iu = np.triu_indices(N, 1)
    bp = T * (R[iu] ** 2).sum()
    cd = np.sqrt(2 * T / (N * (N - 1))) * R[iu].sum()
    o = dict(ids=ids, t=t[s.L:], T=T, N=N, K=K, eqs=eqs, LR=LR, V=V, b=b, U=U, S=S, R=R, spec=s, F=F, tt=tt, src=src, nit=nit, bp=[bp, N * (N - 1) / 2, CHI2.sf(bp, N * (N - 1) / 2)], cd=[cd, 2 * NORM.sf(abs(cd))], xs=list(xs), warn=[], method=method)
    # pooling tests
    lr = LR[:, 2]
    VL = G @ V @ G.T
    pool = []
    for k in range(K):
        C = np.zeros((N - 1, N * K))
        C[:, k] = -1
        C[np.arange(N - 1), np.arange(1, N) * K + k] = 1
        w = C @ lr @ syminv(C @ VL @ C.T) @ C @ lr
        pool.append([f"Equal long-run coefficient of {xs[k]}", w, N - 1, CHI2.sf(w, N - 1)])
    C = np.kron(np.column_stack([-np.ones(N - 1), np.eye(N - 1)]), np.eye(K))
    w = C @ lr @ syminv(C @ VL @ C.T) @ C @ lr
    pool.append(["Equal long-run coefficients (all)", w, len(C), CHI2.sf(w, len(C))])
    j = [e["off"] for e in s.eq]
    C = np.column_stack([-np.ones(N - 1), np.eye(N - 1)])
    w = C @ b[j] @ syminv(C @ V[np.ix_(j, j)] @ C.T) @ C @ b[j]
    pool.append(["Equal adjustment coefficients", w, N - 1, CHI2.sf(w, N - 1)])
    if (lags == lags[0]).all():
        q = [np.concatenate([e["off"] + np.array(sum(e["sr"], []), int)]) for e in s.eq]
        if len(q[0]):
            C = np.zeros(((N - 1) * len(q[0]), s.M))
            for i in range(1, N):
                for a in range(len(q[0])):
                    C[(i - 1) * len(q[0]) + a, [q[i][a], q[0][a]]] = 1, -1
            w = C @ b @ syminv(C @ V @ C.T) @ C @ b
            pool.append(["Equal short-run coefficients", w, len(C), CHI2.sf(w, len(C))])
    o["pool"] = pool
    if boot:
        o |= _boot(s, Z, Y, X, St, sigma, it, method == "ols", boot, target, dgp, mo, seed, cb)
        if o["fails"]:
            o["warn"].append(f"{o['fails']} of {boot} bootstrap samples were not usable and were left out.")
    return o


def _boot(s, Z, Y, X, St, df, it, ols, B, target, dgp, mo, seed, cb):
    """Recursive bootstrap under no level relation: rows of residuals are drawn jointly over units."""
    r = np.random.default_rng(seed)
    T0, N, k1 = Z.shape
    K, L = s.K, s.L
    T = T0 - L
    Lg = max(L, mo + 1)
    Tb = T0 - Lg
    D = np.diff(Z, axis=0)
    # equations of the regressors
    G, VR = [], np.zeros((Tb, N, K))
    det = lambda tt: ([tt] if s.case >= 4 else []) + ([np.ones_like(tt)] if s.case >= 2 else [])
    tr = np.arange(1., T0 + 1)
    for i in range(N):
        if dgp == "ecm":
            W = np.column_stack([Z[Lg - 1:-1, i]] + [D[Lg - 1 - j:T0 - 1 - j, i] for j in range(1, mo + 1)] + det(tr[Lg:]))
            c = np.linalg.lstsq(W, D[Lg - 1:, i, 1:], rcond=None)[0]
            VR[:, i] = D[Lg - 1:, i, 1:] - W @ c
            G.append(c)
        else:
            VR[:, i] = D[Lg - 1:, i, 1:]
    c = G[0].shape[0] if G else 0
    VR = (VR - VR.mean(0)) * np.sqrt(Tb / (Tb - c) if Tb > c else 1)
    tg = [None] if target == "all" else list(range(N))
    F = np.full((B, N, 3), np.nan)
    fails = 0
    ch = 50
    for q, u in enumerate(tg):
        keep = [[a for a in range(e["m"]) if a not in e["R"]] if u is None or i == u else list(range(e["m"])) for i, e in enumerate(s.eq)]
        XR = [x[:, k] for x, k in zip(X, keep)]
        b, _, UR, *_ = fit(Y, XR, df, it, ols=ols)
        off = np.r_[0, np.cumsum([len(k) for k in keep])]
        th = []
        for i, e in enumerate(s.eq):
            v = np.zeros(e["m"])
            v[keep[i]] = b[off[i]:off[i + 1]]
            th.append(v)
        m = np.array([len(k) for k in keep])
        UR = UR[T - Tb:]
        UR = (UR - UR.mean(0)) * np.sqrt(Tb / np.maximum(Tb - m, 1))
        for a in range(0, B, ch):
            n = min(ch, B - a)
            idx = r.integers(0, Tb, (n, Tb))
            Zs = np.tile(Z, (n, 1, 1, 1))
            Ds = np.tile(D, (n, 1, 1, 1))
            for t in range(Lg, T0):
                jr = idx[:, t - Lg]
                for i in range(N):
                    if dgp == "ecm":
                        w = np.concatenate([Zs[:, t - 1, i]] + [Ds[:, t - 1 - j, i] for j in range(1, mo + 1)] + [np.full((n, 1), v) for v in ([t + 1.] if s.case >= 4 else []) + ([1.] if s.case >= 2 else [])], 1)
                        dx = w @ G[i] + VR[jr, i]
                    else:
                        dx = VR[jr, i]
                    Ds[:, t - 1, i, 1:] = dx
                    Zs[:, t, i, 1:] = Zs[:, t - 1, i, 1:] + dx
                    p, ql = s.lags[i, 0], s.lags[i, 1:]
                    c = [Zs[:, t - 1, i]] + [Ds[:, t - 1 - j, i, :1] for j in range(1, p)]
                    for k in range(K):
                        c += [Ds[:, t - 1 - j, i, k + 1:k + 2] for j in range(ql[k])]
                    c += [np.full((n, 1), v) for v in ([t + 1.] if s.case >= 4 else []) + ([1.] if s.case >= 2 else [])]
                    dy = np.concatenate(c, 1) @ th[i] + UR[jr, i]
                    Ds[:, t - 1, i, 0] = dy
                    Zs[:, t, i, 0] = Zs[:, t - 1, i, 0] + dy
            good = np.isfinite(Zs).all((1, 2, 3)) & (np.abs(Zs).max((1, 2, 3)) < 1e4 * (1 + np.abs(Z).max()))
            fails += int((~good).sum())
            if good.any():
                try:
                    Yb, Xb = s.build(Zs[good])
                    bb, Vb, *_ = fit(Yb, Xb, df, 0 if it == 0 else 20, ols=ols)
                    R = _stats(s, bb, Vb)
                    k = a + np.flatnonzero(good)
                    if u is None:
                        F[k] = R
                    else:
                        F[k, u] = R[:, u]
                except np.linalg.LinAlgError:
                    fails += int(good.sum())
            if cb:
                cb((q * B + a + n) / (B * len(tg)))
    p, cv = np.full((N, 3), np.nan), np.full((N, 3, 3), np.nan)
    for i in range(N):
        d = F[np.isfinite(F[:, i]).all(1), i]
        if len(d) < 20:
            continue
        p[i] = [(d[:, 0] >= St[i, 0]).mean(), (d[:, 1] <= St[i, 1]).mean(), (d[:, 2] >= St[i, 2]).mean()]
        cv[i] = [np.quantile(d[:, 0], [.9, .95, .99]), np.quantile(d[:, 1], [.1, .05, .01]), np.quantile(d[:, 2], [.9, .95, .99])]
    con = []
    for i in range(N):
        a = p[i] < .05
        con.append("Cointegration" if a.all() else "Degenerate case: only the regressors matter" if a[0] and a[2] else "Degenerate case: only the lagged dependent variable matters" if a[0] and a[1] else "No cointegration")
    return dict(bp_=p, bcv=cv, bcon=con, draws=F, fails=fails)


def pairs(o, k=None):
    """Pairwise equality of the long-run coefficients (or of the adjustment coefficients when k is None), Holm p-values."""
    s, N, K = o["spec"], o["N"], o["K"]
    P = np.full((N, N), np.nan)
    L, iu = [], list(zip(*np.triu_indices(N, 1)))
    g = np.zeros((N, s.M))
    v = np.zeros(N)
    for i, e in enumerate(s.eq):
        l = e["off"]
        if k is None:
            g[i, l], v[i] = 1, o["b"][l]
        else:
            c = l + 1 + k
            g[i, l], g[i, c], v[i] = o["b"][c] / o["b"][l] ** 2, -1 / o["b"][l], -o["b"][c] / o["b"][l]
    W = g @ o["V"] @ g.T
    for i, j in iu:
        L.append(CHI2.sf((v[i] - v[j]) ** 2 / (W[i, i] + W[j, j] - 2 * W[i, j]), 1))
    for (i, j), p in zip(iu, holm(np.array(L))):
        P[i, j] = P[j, i] = p
    return P
