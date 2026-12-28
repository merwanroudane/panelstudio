"""Interior point solver for quantile regressions with many unit effects.

Developed by Dr Merwan Roudane. The unit effects are never formed as dummies: they are removed from the Newton system
by a Schur complement, so thousands of units are fast. One solver serves fixed effects, penalised effects
(Koenker 2004), several quantiles with common effects, period effects and objectives with a linear term.
"""
import numpy as np
from .base import ModelError
from .nbx import jit, ca


@jit
def _bnd(v, dv):
    b = 1e20
    for i in range(len(v)):
        if dv[i] < 0:
            t = -v[i] / dv[i]
            if t < b:
                b = t
    return b


@jit
def _dt(v, Z, ga, g, N):
    n, k = Z.shape
    a, b = np.zeros(N), np.zeros(k)
    for i in range(n):
        a[g[i]] += ga[i] * v[i]
        for j in range(k):
            b[j] += Z[i, j] * v[i]
    return a, b


@jit
def _dm(a, b, Z, ga, g):
    n, k = Z.shape
    o = np.empty(n)
    for i in range(n):
        s = ga[i] * a[g[i]]
        for j in range(k):
            s += Z[i, j] * b[j]
        o[i] = s
    return o


@jit
def _fac(q, Z, ga, g, N):
    n, k = Z.shape
    D = np.zeros(N)
    C = np.zeros((N, k))
    E = np.zeros((k, k))
    for i in range(n):
        w = q[i] * ga[i]
        D[g[i]] += w * ga[i]
        for j in range(k):
            z = Z[i, j]
            if z != 0:
                C[g[i], j] += w * z
                u = q[i] * z
                for l in range(j + 1):
                    E[j, l] += u * Z[i, l]
    d = np.empty(k)                                 # scale of each column, before the unit effects are removed
    for j in range(k):
        d[j] = 1 / np.sqrt(E[j, j]) if E[j, j] > 1e-300 else 1.0
    for h in range(N):
        if D[h] <= 0:
            D[h] = 1e-300
        for j in range(k):
            c = C[h, j] / D[h]
            if c != 0:
                for l in range(j + 1):
                    E[j, l] -= c * C[h, l]
    t = 0.0
    for j in range(k):
        t += abs(E[j, j])
        for l in range(j):
            E[l, j] = E[j, l]
    if not np.isfinite(t):
        return D, C, np.full((k, k), np.nan)
    # near the solution few rows keep weight and a column can vanish: unit diagonal, then a ridge at the size of the rounding error
    for j in range(k):
        for l in range(k):
            E[j, l] *= d[j] * d[l]
    for j in range(k):
        E[j, j] = max(E[j, j], 0.0) + 1e-14
    if k:
        E = np.linalg.inv(E)
        for j in range(k):
            for l in range(k):
                E[j, l] *= d[j] * d[l]
    return D, C, E


@jit
def _sol(F, r1, r2):
    D, C, S = F
    N, k = C.shape
    rr = r2.copy()
    for h in range(N):
        t = r1[h] / D[h]
        for j in range(k):
            rr[j] -= C[h, j] * t
    b = np.zeros(k)
    for i in range(k):
        for j in range(k):
            b[i] += S[i, j] * rr[j]
    a = np.empty(N)
    for h in range(N):
        t = r1[h]
        for j in range(k):
            t -= C[h, j] * b[j]
        a[h] = t / D[h]
    return a, b


@jit
def _ipm(y, Z, ga, g, N, tau, cl, maxit, tol):
    """min over (a, b) of sum rho_tau(y - ga a[g] - Z b) + cl'b. tau holds one level for each row. Returns a, b, dual, iterations, converged."""
    n, k = Z.shape
    bet = .99995
    x = 1 - tau
    s = tau.copy()
    b1, b2 = _dt(x, Z, ga, g, N)
    b2 = b2 + cl
    F = _fac(np.ones(n), Z, ga, g, N)
    c1, c2 = _dt(-y, Z, ga, g, N)
    A, B = _sol(F, c1, c2)
    r = -y - _dm(A, B, Z, ga, g)
    z = np.maximum(r, 0.0)
    for i in range(n):
        if abs(r[i]) < 1e-6:                        # rows fitted exactly, such as single rows of a unit: start inside, and keep z - w equal to the residual
            z[i] += .001
    w = z - r
    gap = (z * x).sum() + (w * s).sum()
    stall = it = 0
    conv = False
    mb = 1.0
    if N:
        mb = max(mb, np.abs(b1).max())
    if k:
        mb = max(mb, np.abs(b2).max())
    while it < maxit:
        p1, p2 = _dt(x, Z, ga, g, N)
        p1, p2 = b1 - p1, b2 - p2
        rp = 0.0
        if N:
            rp = max(rp, np.abs(p1).max())
        if k:
            rp = max(rp, np.abs(p2).max())
        obj = abs((y * x).sum())
        if (rp <= 1e-8 * (1 + mb) and gap <= tol * (1 + obj)) or (stall >= 3 and rp <= 1e-7 * (1 + mb) and gap <= 1e-7 * (1 + obj)):
            conv = True
            break
        it += 1
        q = 1 / (z / x + w / s)
        if not np.isfinite(q.sum()):
            conv = gap <= 1e-6 * (1 + obj)
            break
        rr = z - w
        F = _fac(q, Z, ga, g, N)
        e1, e2 = _dt(q * rr, Z, ga, g, N)
        da, db = _sol(F, e1 + p1, e2 + p2)
        dx = q * (_dm(da, db, Z, ga, g) - rr)
        ds = -dx
        dz = -z * (dx / x + 1)
        dw = -w * (ds / s + 1)
        fp = min(bet * min(_bnd(x, dx), _bnd(s, ds)), 1.0)
        fd = min(bet * min(_bnd(w, dw), _bnd(z, dz)), 1.0)
        if min(fp, fd) < 1:
            mu = (z * x).sum() + (w * s).sum()
            gg = ((z + fd * dz) * (x + fp * dx)).sum() + ((w + fd * dw) * (s + fp * ds)).sum()
            mu = mu * (gg / mu) ** 3 / (2 * n)
            dxdz, dsdw = dx * dz, ds * dw
            xi = mu * (1 / x - 1 / s)
            t = q * (rr - xi + dxdz / x - dsdw / s)
            e1, e2 = _dt(t, Z, ga, g, N)
            da, db = _sol(F, e1 + p1, e2 + p2)
            dx = q * (_dm(da, db, Z, ga, g) + xi - rr - dxdz / x + dsdw / s)
            ds = -dx
            dz = (mu - (x * z + dxdz + z * dx)) / x
            dw = (mu - (s * w + dsdw + w * ds)) / s
            fp = min(bet * min(_bnd(x, dx), _bnd(s, ds)), 1.0)
            fd = min(bet * min(_bnd(w, dw), _bnd(z, dz)), 1.0)
        xo, so, zo, wo, Ao, Bo, go = x, s, z, w, A, B, gap
        x, s = x + fp * dx, s + fp * ds
        A, B = A + fd * da, B + fd * db
        w, z = w + fd * dw, z + fd * dz
        gap = (z * x).sum() + (w * s).sum()
        if not (np.isfinite(gap) and np.isfinite(A).all() and np.isfinite(B).all()):
            x, s, z, w, A, B, gap = xo, so, zo, wo, Ao, Bo, go
            conv = gap <= 1e-6 * (1 + obj)
            break
        stall = stall + 1 if gap > .5 * go else 0
    return -A, -B, x, it, conv


def _lp(y, Z, ga, g, N, tau, c):
    """The same problem as a sparse linear programme, for the rare samples on which the interior point method stops early."""
    import scipy.sparse as sp
    from scipy.optimize import linprog
    n, k = Z.shape
    if n > 20000:
        return None
    A = sp.hstack([sp.csr_matrix((ga, (np.arange(n), g)), (n, N)), sp.csr_matrix(Z), sp.eye(n), -sp.eye(n)]).tocsr()
    o = linprog(np.r_[np.zeros(N), c, tau, 1 - tau], A_eq=A, b_eq=y, bounds=[(None, None)] * (N + k) + [(0, None)] * (2 * n), method="highs")
    if o.status:
        return None
    return o.x[:N], o.x[N:N + k], np.clip(o.eqlin.marginals + 1 - tau, 0, 1)


def solve(y, Z, g, N, tau, ga=None, cl=None, maxit=150, tol=1e-10):
    """Scaled call of the solver. tau: number or one level for each row. Returns unit effects, slopes, dual variables."""
    y, Z = np.asarray(y, float), np.atleast_2d(np.asarray(Z, float))
    n, k = Z.shape
    s = np.sqrt((Z ** 2).mean(0)) if k else np.ones(0)
    s = np.where(s > 0, s, 1.)
    m = max(float(np.std(y)), 1e-12)
    ga = np.ones(n) if ga is None else np.asarray(ga, float)
    c = np.zeros(k) if cl is None else np.asarray(cl, float) / s
    a, b, d, it, ok = _ipm(y / m, np.ascontiguousarray(Z / s), ga, np.asarray(g, np.int64), int(N), np.broadcast_to(np.asarray(tau, float), n).copy(), c, maxit, tol)
    if not ok:
        q = _lp(y / m, Z / s, ga, np.asarray(g, np.int64), int(N), np.broadcast_to(np.asarray(tau, float), n), c)
        if q is not None:
            a, b, d = q
        elif not np.isfinite(b).all():
            raise ModelError("The quantile regression did not converge. Check for regressors that are nearly collinear.")
    return a * m, b * m / s, d


def plain(y, X, tau):
    """Quantile regression without unit effects."""
    from .quant import qr
    return qr(X, y, tau)


def rho(u, tau):
    return u * (tau - (u < 0))
