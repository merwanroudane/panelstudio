"""Breaks at unknown dates in the slopes of a fixed-effects model (Bai and Perron 1998; Karavias, Narayan and Westerlund 2023), with a wild bootstrap over units."""
from itertools import combinations
import numpy as np
from .base import ModelError


class Breaks:
    """y and X as units x periods arrays with NaN where missing. The unit effects, and period effects on request, stay constant; the slopes in X shift, those in Z do not."""

    def __init__(self, Y, X, Z=None, trim=.15, period=False):
        ok = np.isfinite(Y) & np.isfinite(X).all(-1) & (np.isfinite(Z).all(-1) if Z is not None else True)
        ok &= ok.sum(1)[:, None] > 1
        u, p = ok.any(1), ok.any(0)
        self.ok, self.units, self.per = ok[np.ix_(u, p)], np.where(u)[0], np.where(p)[0]
        f = lambda A: np.where(self.ok if A.ndim == 2 else self.ok[..., None], np.nan_to_num(A[u][:, p]), 0.)
        self.N, self.T = self.ok.shape
        Y, X = f(Y), f(X)
        W = np.zeros((self.N, self.T, 0)) if Z is None else f(Z)
        if period:
            D = np.zeros((self.N, self.T, self.T - 1))
            for t in range(1, self.T):
                D[:, t, t - 1] = self.ok[:, t]
            W = np.concatenate([W, D], -1)
        self.k, self.X, self.W = X.shape[-1], X, W
        self.c = self.ok.sum(1).astype(float)
        self.dm = lambda A: np.where(self.ok if A.ndim == 2 else self.ok[..., None], A - (A.sum(1) / (self.c if A.ndim == 2 else self.c[:, None]))[:, None], 0.)
        self.y, self.w = self.dm(Y), self.dm(W)
        self.n = int(self.ok.sum())
        self.h = max(int(np.ceil(trim * self.T - 1e-9)), 1)
        # moments of every period-specific regressor x_t = x * 1(t): enough for any partition
        k, T = self.k, self.T
        self.P = np.zeros((self.N, T, T, k)) if self.N * T * T * k <= 4e7 else None
        if self.P is None:
            raise ModelError("The sample is too large for the search over break dates. Use fewer units or periods.")
        for t in range(T):
            a = np.zeros((self.N, T, k))
            a[:, t] = X[:, t]
            self.P[:, :, t] = self.dm(a)
        F = self.P.reshape(self.N * T, T * k)
        w, y = self.w.reshape(self.N * T, -1), self.y.reshape(-1)
        self.Q = None
        if w.shape[1]:
            q, r = np.linalg.qr(w)
            q = q[:, np.abs(np.diag(r)) > 1e-9 * max(np.abs(np.diag(r)).max(), 1e-300)]
            self.Q = q
            F, y = F - q @ (q.T @ F), y - q @ (q.T @ y)
        self.F, self.yy = F, y
        self.A, self.b = F.T @ F, F.T @ y

    def S(self, d):
        """Sums over the segments ended by the break dates d (last period of each regime)."""
        s = np.zeros((self.T * self.k, (len(d) + 1) * self.k))
        e = [0] + [a + 1 for a in d] + [self.T]
        for j in range(len(e) - 1):
            for t in range(e[j], e[j + 1]):
                s[t * self.k:(t + 1) * self.k, j * self.k:(j + 1) * self.k] = np.eye(self.k)
        return s

    def parts(self, m):
        return [d for d in combinations(range(self.h - 1, self.T - self.h), m) if all(b - a >= self.h for a, b in zip(d, d[1:]))]

    def ssr(self, d, b=None):
        s = self.S(d)
        A, g = s.T @ self.A @ s, s.T @ (self.b if b is None else b)
        return -(g * np.linalg.lstsq(A, g, rcond=1e-10)[0]).sum(0)          # relative to y'y

    def fit(self, d, y=None, one=False):
        s = self.S(d)
        X = self.F @ s
        y = self.yy if y is None else y
        A = np.linalg.pinv(X.T @ X, hermitian=True)
        be = A @ X.T @ y
        e = (y - X @ be).reshape(self.N, self.T)
        g = np.einsum("itk,it->ik", X.reshape(self.N, self.T, -1), e)
        c = self.N / (self.N - 1) * (self.n - 1) / max(self.n - self.N - len(be), 1)
        return dict(b=be, V=c * A @ (g.T @ g) @ A, e=e, ssr=float((e ** 2).sum()), X=X, A=A)

    def wald(self, d, y=None, robust=True):
        """Equal slopes across all regimes."""
        q = self.fit(d, y)
        m, k = len(d), self.k
        R = np.zeros((m * k, (m + 1) * k))
        for j in range(m):
            R[j * k:(j + 1) * k, j * k:(j + 1) * k], R[j * k:(j + 1) * k, (j + 1) * k:(j + 2) * k] = -np.eye(k), np.eye(k)
        V = q["V"] if robust else q["A"] * q["ssr"] / max(self.n - self.N - len(q["b"]), 1)
        a = R @ q["b"]
        return float(a @ np.linalg.lstsq(R @ V @ R.T, a, rcond=None)[0]) / (m * k)

    def best(self, m, y=None):
        P = self.parts(m)
        if not P:
            raise ModelError(f"{m} breaks do not fit in {self.T} periods with this trimming.")
        b = None if y is None else self.F.T @ y
        v = [float(self.ssr(d, b)) for d in P]
        return P[int(np.argmin(v))], P, np.array(v)


def _fast(B, P, robust):
    """Wald statistics at every partition for many outcomes at once: returns f(Y) with Y n x B."""
    k, N, T = B.k, B.N, B.T
    pre = []
    for d in P:
        m = len(d)
        X = B.F @ B.S(d)
        A = np.linalg.pinv(X.T @ X, hermitian=True)
        R = np.zeros((m * k, (m + 1) * k))
        for j in range(m):
            R[j * k:(j + 1) * k, j * k:(j + 1) * k], R[j * k:(j + 1) * k, (j + 1) * k:(j + 2) * k] = -np.eye(k), np.eye(k)
        pre.append((X, A, R @ A, m * k, (N / (N - 1) if N > 1 else 1) * (B.n - 1) / max(B.n - N - X.shape[1], 1)))

    def f(Y):
        out = np.zeros((len(pre), Y.shape[1]))
        for a, (X, A, RA, q, c) in enumerate(pre):
            be = A @ (X.T @ Y)
            E = Y - X @ be
            r = RA @ (X.T @ Y)
            if robust:
                g = np.einsum("itk,itb->ibk", X.reshape(N, T, -1), E.reshape(N, T, -1)) @ RA.T
                V = np.einsum("ibk,ibl->bkl", g, g) * c
            else:
                V = (RA @ X.T @ X @ RA.T)[None] * ((E ** 2).sum(0) / max(B.n - N - X.shape[1], 1))[:, None, None]
            out[a] = np.einsum("kb,bk->b", r, np.linalg.solve(V + 1e-13 * np.trace(V, axis1=1, axis2=2)[:, None, None] * np.eye(q), r.T[..., None])[..., 0]) / q
        return out
    return f


def test(B, mmax=3, reps=199, seed=1, robust=True, cb=None):
    """sup Wald tests of m breaks against none, their maximum, and the sequential test of one more break. p-values from a wild bootstrap by unit."""
    g = np.random.default_rng(seed)
    S0 = B.fit(())
    rows, curve, dates = [], None, {0: ()}
    ms = [m for m in range(1, mmax + 1) if B.parts(m)]
    if not ms:
        raise ModelError(f"{B.T} periods are too few for a break with this trimming.")
    sgn = np.where(g.random((B.N, reps)) < .5, -1., 1.)

    def boot(q):
        fit = q["X"] @ q["b"]
        return fit[:, None] + (q["e"][:, :, None] * sgn[:, None]).reshape(B.N * B.T, reps)
    Y0 = boot(S0)
    st, bt = {}, {}
    for a, m in enumerate(ms):
        d, P, v = B.best(m)
        dates[m] = d
        if m > 1:                                  # several breaks: at the dates of the best fit, searched again in each draw
            st[m] = B.wald(d, robust=robust)
            G = B.F.T @ Y0
            L = np.array([B.ssr(p, G) for p in P])
            w = L.argmin(0)
            bt[m] = np.array([B.wald(P[i], Y0[:, j], robust) for j, i in enumerate(w)])
        else:
            F = _fast(B, P, robust)
            s = F(B.yy[:, None])[:, 0]
            st[m], bt[m] = float(s.max()), F(Y0).max(0)
            if m == 1:
                curve = (np.array([p[0] for p in P]), s, bt[1])
        rows.append(("0", str(m), st[m], (1 + (bt[m] >= st[m]).sum()) / (reps + 1), float(np.quantile(bt[m], .95))))
        if cb:
            cb(.6 * (a + 1) / len(ms))
    M, Mb = max(st.values()), np.max(list(bt.values()), 0)
    rows.append(("0", f"1 to {ms[-1]}, unknown", M, (1 + (Mb >= M).sum()) / (reps + 1), float(np.quantile(Mb, .95))))
    seq, l = [], 0
    while l < ms[-1]:                              # one more break inside any regime, given l breaks
        d0 = dates[l]
        P = [tuple(sorted(d0 + (t,))) for t in range(B.h - 1, B.T - B.h) if t not in d0]
        P = [p for p in P if all(b - a >= B.h for a, b in zip(p, p[1:]))]
        if not P:
            break
        q0 = B.fit(d0)

        def one(p, y):
            j = next(i for i, t in enumerate(p) if t not in d0)
            q, k = B.fit(p, y), B.k
            R = np.zeros((k, len(q["b"])))
            R[:, j * k:(j + 1) * k], R[:, (j + 1) * k:(j + 2) * k] = -np.eye(k), np.eye(k)
            V = q["V"] if robust else q["A"] * q["ssr"] / max(B.n - B.N - len(q["b"]), 1)
            a = R @ q["b"]
            return float(a @ np.linalg.lstsq(R @ V @ R.T, a, rcond=None)[0]) / k
        s = max(one(p, B.yy) for p in P)
        r2 = min(reps, 199)
        Yb = boot(q0)[:, :r2]
        b = np.array([max(one(p, Yb[:, j]) for p in P) for j in range(r2)])
        pv = (1 + (b >= s).sum()) / (r2 + 1)
        seq.append((str(l), str(l + 1), s, pv, float(np.quantile(b, .95))))
        if cb:
            cb(.6 + .4 * (l + 1) / ms[-1])
        if pv > .05:
            break
        l += 1
    n = B.n
    ic = []
    for m in [0] + ms:
        s = B.fit(dates[m])["ssr"]
        k = (m + 1) * B.k + m
        ic.append((m, s, np.log(s / n) + k * np.log(n) / n, np.log(s / n) + 2 * k / n))
    return dict(rows=rows, seq=seq, chosen=l, dates=dates, curve=curve, ic=ic)


def interval(B, d, reps=199, seed=1, level=95):
    """Intervals of the break dates: a wild bootstrap around the model with breaks, dates estimated again in each draw."""
    q = B.fit(d)
    g = np.random.default_rng(seed + 1)
    Y = (q["X"] @ q["b"])[:, None] + (q["e"][:, :, None] * np.where(g.random((B.N, reps)) < .5, -1., 1.)[:, None]).reshape(B.N * B.T, reps)
    P = B.parts(len(d))
    G = B.F.T @ Y
    w = np.array([B.ssr(p, G) for p in P]).argmin(0)
    D = np.array([P[i] for i in w])
    a = (100 - level) / 200
    return np.quantile(D, a, 0, method="inverted_cdf"), np.quantile(D, 1 - a, 0, method="inverted_cdf"), D
