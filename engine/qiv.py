"""Endogenous regressors in panel quantile models: inverse quantile regression with effects, smoothed GMM, and quantile regression with non-additive effects.

Developed by Dr Merwan Roudane. Formulas follow the papers named in each function.
"""
import numpy as np
from scipy.optimize import minimize
from .base import CHI2, NORM, ModelError, syminv
from .feqr import QFit, _fe, _half, concom, dband, kernel, meat, need, pfe, qdiag, smk, sub
from .ipm import rho, solve
from .lin import absorb, gmean, gsum
from .nbx import jit


def tsls(S, y, X, D, Z):
    """Two-stage least squares within the units: coefficients (D first), standard errors, first stage F of every endogenous regressor."""
    W, R, v = absorb(np.column_stack([D, X]), [S.id]), absorb(np.column_stack([Z, X]), [S.id]), absorb(y, [S.id])
    P = R @ np.linalg.lstsq(R, W, rcond=None)[0]
    A = syminv(P.T @ P)
    b = A @ P.T @ v
    e = v - W @ b
    g = gsum(P * e[:, None], S.id)
    k, F = D.shape[1], []
    Xw, Zw = R[:, Z.shape[1]:], R[:, :Z.shape[1]]
    for j in range(k):
        r = lambda M: W[:, j] - M @ np.linalg.lstsq(M, W[:, j], rcond=None)[0] if M.shape[1] else W[:, j]
        a, c = r(Xw), r(R)
        q, d = Zw.shape[1], S.n - S.N - R.shape[1]
        F.append((a @ a - c @ c) / q / (c @ c / d))
    return b, np.sqrt(np.diag(A @ (g.T @ g) @ A)), np.array(F)


# ------------------------------------------------------- inverse quantile regression
def ivqr(S, y, X, D, Z, xn, dn, taus, lam=0., vce="cluster", proj=True, mj=False, spj=False, npt=15, width=6., cb=None):
    """Fixed effects instrumental variable quantile regression (Chernozhukov and Hansen 2006; Harding and Lamarche 2009): choose the coefficients of D so that the excluded
    instruments have no effect in the quantile regression of y - D a on the effects, X and Z. proj: the instruments are combined into their first stage fit, one for each
    endogenous regressor. lam > 0: penalised effects. mj, spj: modified and split-panel jackknife (Arellano, Higgins and Weidner 2026)."""
    kd, kz, kx, n = D.shape[1], Z.shape[1], X.shape[1], S.n
    if kz < kd:
        raise ModelError("There are fewer instruments than endogenous regressors.")
    if kd > 3:
        raise ModelError("At most three endogenous regressors.")
    need(S, np.column_stack([D, X, Z]))
    b0, s0, F1 = tsls(S, y, X, D, Z)
    if proj and kz > kd:
        R = absorb(np.column_stack([Z, X]), [S.id])
        Z = Z @ np.linalg.lstsq(R, absorb(D, [S.id]), rcond=None)[0][:kz]
        kz = kd
    Zw = absorb(Z, [S.id])
    if kx:
        Zw = Zw - absorb(X, [S.id]) @ np.linalg.lstsq(absorb(X, [S.id]), Zw, rcond=None)[0]
    W = Zw.T @ Zw / n
    M = np.column_stack([X, Z])

    def fit(a, q, cl=None):
        v = y - D @ a
        if lam:
            al, b = pfe(S, v, M, [q], lam, [1.])
            return al + b[0, -1], b[0, :-1]
        return _fe(S, v, M, q, cl=cl)[:2]

    def crit(a, q, cl=None):
        g = fit(np.atleast_1d(a), q, cl)[1][kx:]
        return float(g @ W @ g)
    def solve_a(q, cl=None, c0=None):
        if kd == 1:
            c, w = b0[0] if c0 is None else c0[0], max(s0[0], 1e-6) * width / (1 if c0 is None else 2)
            G = {}
            for _ in range(8):
                for v in np.linspace(c - w, c + w, npt):
                    G.setdefault(float(v), crit(v, q, cl))
                K = np.array(sorted(G))
                f = np.array([G[v] for v in K])
                i = int(f.argmin())
                if 0 < i < len(K) - 1:
                    break
                c = K[i]
            lo, hi = K[max(i - 1, 0)], K[min(i + 1, len(K) - 1)]
            r = (np.sqrt(5) - 1) / 2
            u, v = hi - r * (hi - lo), lo + r * (hi - lo)
            fu, fv = crit(u, q, cl), crit(v, q, cl)
            for _ in range(28):
                if fu < fv:
                    hi, v, fv = v, u, fu
                    u = hi - r * (hi - lo)
                    fu = crit(u, q, cl)
                else:
                    lo, u, fu = u, v, fv
                    v = lo + r * (hi - lo)
                    fv = crit(v, q, cl)
            return np.array([u if fu < fv else v]) if min(fu, fv) <= f[i] else np.array([K[i]]), (K, f)
        c = b0[:kd] if c0 is None else c0
        r = minimize(crit, c, (q, cl), "Nelder-Mead", options=dict(initial_simplex=np.vstack([c, c + np.diag(2 * s0[:kd])]), xatol=1e-4 * s0[:kd].min(), fatol=1e-12, maxiter=200))
        return r.x, None
    B, Vs, out = [], [], []
    for iq, q in enumerate(taus):
        a, prof = solve_a(q)
        al, t = fit(a, q)
        e = y - D @ a - al[S.id] - M @ t
        # joint limit distribution of (a, b)
        h = dband(e, q)
        f = kernel(e / h) / h
        s = np.maximum(np.bincount(S.id, f, S.N), 1e-12)
        mu = gsum(M * f[:, None], S.id, S.N) / s[:, None]
        Psi = M - mu[S.id]
        Ja, Jt = (Psi * f[:, None]).T @ D / n, (Psi * f[:, None]).T @ M / n
        Ji = np.linalg.pinv(Jt)
        I = Psi * (q - (e < 0))[:, None]
        Om = meat(I, I, S.id, S.t, vce) / n if vce != "iid" else q * (1 - q) * Psi.T @ Psi / n
        Jg = Ji[kx:]
        H = Jg.T @ W @ Jg
        K_ = np.linalg.pinv(Ja.T @ H @ Ja) @ Ja.T @ H
        L = Ji[:kx] @ (np.eye(kx + kz) - Ja @ K_)
        T = np.vstack([K_, L])
        V = T @ Om @ T.T / n
        Vg = (Ji @ Om @ Ji.T / n)[kx:, kx:]
        g = t[kx:]
        d = dict(tau=q, alpha=al, e=e, gamma=g, F=F1, crit=float(g @ W @ g), over=float(g @ syminv(Vg) @ g) if kz > kd else np.nan, f=f)
        if prof:                                              # set robust to weak instruments: Wald test of the instruments at every value of the coefficient
            K, ds = np.linspace(a[0] - 5 * max(np.sqrt(V[0, 0]), s0[0]), a[0] + 5 * max(np.sqrt(V[0, 0]), s0[0]), 41), []
            for v in K:
                gg = fit(np.array([v]), q)[1][kx:]
                ds.append(float(gg @ syminv(Vg) @ gg))
            d["dual"] = (K, np.array(ds), float(CHI2.ppf(.95, kz)))
        b = np.r_[a, t[:kx]]
        d["b0"] = b
        if mj and not lam:
            u = y - D @ a - M @ t
            c, bT, _, d["S"] = concom(S, u, M, q)
            a1, _ = solve_a(q, c, a)
            b = np.r_[a1, fit(a1, q, c)[1][:kx]]
            V = V * (1 + (bT * S.Ti).sum() / S.n / (q * (1 - q)))
        elif spj and not lam:
            hb = [ivqr(sub(S, g), y[g], X[g], D[g], Z[g], xn, dn, [q], 0., vce, False)[0].b[0] for g in (_half(S), ~_half(S))]
            b = 2 * b - (hb[0] + hb[1]) / 2
        B.append(b), Vs.append(V), out.append(d)
        if cb:
            cb((iq + 1) / len(taus))
    F = qdiag(list(dn) + list(xn), taus, np.array(B), Vs, S, "Instrumental variable quantile regression" + (", penalised effects" if lam else ", modified jackknife" if mj else ", split-panel jackknife" if spj else ""), "Analytical")
    F.alpha = np.array([d["alpha"] for d in out])
    F.U = np.array([d["e"] for d in out])
    return F, out, dict(b=b0, se=s0, F=F1)


# ---------------------------------------------------------------- smoothed GMM
def _profile(r, id_, N, tau, h, a=None):
    """Unit effects that solve mean G((a - r) / h) = tau."""
    if a is None:
        o = np.lexsort((r, id_))
        Ti = np.bincount(id_, minlength=N)
        st = np.r_[0, np.cumsum(Ti)[:-1]]
        a = r[o][st + np.minimum((tau * Ti).astype(int), Ti - 1)]
    lo, hi = np.full(N, np.inf), np.full(N, -np.inf)
    np.minimum.at(lo, id_, r - h), np.maximum.at(hi, id_, r + h)
    Ti = np.bincount(id_, minlength=N)
    a = np.clip(a, lo, hi)
    for _ in range(100):
        G, K = smk((a[id_] - r) / h)
        m = np.bincount(id_, G, N) / Ti - tau
        if np.abs(m).max() < 1e-11:
            break
        # the fourth order kernel is not monotone everywhere: Newton steps are kept inside a bracket
        d = np.bincount(id_, K, N) / Ti / h
        lo, hi = np.where(m < 0, a, lo), np.where(m > 0, a, hi)
        n = a - m / np.where(np.abs(d) > 1e-12, d, 1)
        a = np.where((np.abs(d) > 1e-12) & (n > np.minimum(lo, hi)) & (n < np.maximum(lo, hi)), n, (lo + hi) / 2)
    return a


def spgmm(S, y, X, D, Z, xn, dn, taus, steps=2, hscale=1., lags=None, spj=False, scaled=True, cb=None):
    """Smoothed GMM quantile regression with fixed effects (Galvao, Hong and Kato; xtpqgmm): unit effects profiled out, instruments (X, Z).
    steps 0: just identified moments after projection of the regressors on the instruments (SP-MM); 1: identity weights; 2: efficient weights with a Bartlett long-run covariance inside the units."""
    W, I = np.column_stack([D, X]), np.column_stack([Z, X])
    if I.shape[1] < W.shape[1]:
        raise ModelError("There are fewer instruments than endogenous regressors.")
    need(S, W), need(S, I)
    nm = list(dn) + list(xn)

    def est(S, y, W, I, q):
        n = len(y)
        Iw, Ww = absorb(I, [S.id]), absorb(W, [S.id])
        P = Iw @ np.linalg.lstsq(Iw, Ww, rcond=None)[0]
        yw = absorb(y, [S.id])
        b = np.linalg.solve(P.T @ Ww, P.T @ yw)
        if D.shape[1] == 0:
            b = _fe(S, y, W, q)[1]
        e = y - W @ b
        e = e - np.array([np.quantile(v, q) for v in np.split(e, np.cumsum(S.Ti)[:-1])])[S.id]
        s = min(e.std(ddof=1), np.subtract(*np.percentile(e, [75, 25])) / 1.349) or e.std(ddof=1)
        z = NORM.ppf(q)
        h = hscale * (s if scaled else 1.) * (4.5 * NORM.pdf(z) ** 4 / (2 * z * z + 1) ** 2) ** .2 * S.Ti.mean() ** (-2 / 7)
        over = I.shape[1] > W.shape[1]
        J1 = P if over and steps == 0 else I
        L = max(1, int(S.Ti.mean() ** .2)) if lags is None else lags

        def mom(b, M, a=None, der=False):
            r = y - W @ b
            a = _profile(r, S.id, S.N, q, h, a)
            G, K = smk((a[S.id] - r) / h)
            m = M.T @ (q - G) / n
            if not der:
                return m, a
            f = K / h
            s = np.bincount(S.id, f, S.N)
            s = np.where(np.abs(s) > 1e-10, s, 1e-10)
            g = gsum(W * f[:, None], S.id, S.N) / s[:, None]           # -d a_i / d b
            return m, a, -(M * f[:, None]).T @ (W - g[S.id]) / n, f, G

        def newton(b, M, A):
            a = None
            m, a, J, *_ = mom(b, M, None, True)
            Q = m @ A @ m
            for _ in range(200):
                try:
                    d = -np.linalg.solve(J.T @ A @ J + 1e-10 * np.trace(J.T @ A @ J) * np.eye(len(b)), J.T @ A @ m)
                except np.linalg.LinAlgError:
                    break
                t = 1.
                while t > 1e-7:
                    m1, a1 = mom(b + t * d, M)
                    if m1 @ A @ m1 < Q * (1 - 1e-8 * t):
                        break
                    t /= 2
                if t <= 1e-7 or np.abs(t * d).max() < 1e-10 * (1 + np.abs(b).max()):
                    break
                b = b + t * d
                m, a, J, *_ = mom(b, M, None, True)
                Q = m @ A @ m
            return b, Q

        def best(b, M, A):
            b1, Q = newton(b, M, A)
            sc = np.sqrt(np.diag(M.T @ M / n))
            if np.abs(mom(b1, M)[0] / sc).max() > 1e-7 and M.shape[1] == len(b):
                st = np.vstack([b1, b1 + np.diag(.1 * (np.abs(b1) + s / np.maximum(Ww.std(0), 1e-12)))])
                r = minimize(lambda c: (lambda m: m @ A @ m)(mom(c, M)[0]), b1, method="Nelder-Mead", options=dict(initial_simplex=st, xatol=1e-7, fatol=1e-16, maxiter=400 * len(b)))
                b2, Q2 = newton(r.x, M, A)
                b1, Q = (b2, Q2) if Q2 < Q else (b1, Q)
            return b1, Q

        def var(b, M, A):
            m, a, J, f, G = mom(b, M, None, True)
            s = np.bincount(S.id, f, S.N)
            s = np.where(np.abs(s) > 1e-10, s, 1e-10)
            g = gsum(M * f[:, None], S.id, S.N) / s[:, None]
            u = (M - g[S.id]) * (q - G)[:, None]
            Om = u.T @ u / n
            for l in range(1, L + 1):
                j = np.arange(l, n)
                j = j[S.id[l:] == S.id[:-l]]
                c = u[j].T @ u[j - l] / n
                Om = Om + (1 - l / (L + 1)) * (c + c.T)
            B = np.linalg.pinv(J.T @ A @ J)
            return B @ J.T @ A @ Om @ A @ J @ B / n, Om, a, m
        A1 = np.eye(J1.shape[1]) if steps else syminv(J1.T @ J1 / n)
        b1, _ = best(b, J1, A1)
        V1, _, a1, _ = var(b1, J1, A1)
        r = dict(b=b1, V=V1, alpha=a1, h=h, J=np.nan, df=I.shape[1] - W.shape[1])
        if steps == 2 and over:
            _, Om, _, _ = var(b1, I, A1)
            A2 = syminv(Om)
            b2, _ = best(b1, I, A2)
            V2, _, a2, m2 = var(b2, I, A2)
            r.update(b=b2, V=V2, alpha=a2, J=float(n * m2 @ A2 @ m2), b1=b1, se1=np.sqrt(np.diag(V1)))
            r["pJ"] = float(CHI2.sf(r["J"], r["df"]))
        return r
    out = []
    m = _half(S)
    for i, q in enumerate(taus):
        r = est(S, y, W, I, q)
        if spj:
            h = [est(sub(S, g), y[g], W[g], I[g], q)["b"] for g in (m, ~m)]
            r["b0"], r["b"] = r["b"], 2 * r["b"] - (h[0] + h[1]) / 2
        r["tau"] = q
        r["e"] = y - W @ r["b"] - r["alpha"][S.id]
        out.append(r)
        if cb:
            cb((i + 1) / len(taus))
    F = qdiag(nm, taus, np.array([r["b"] for r in out]), [r["V"] for r in out], S, "Smoothed GMM" + {0: ", method of moments", 1: ", one step", 2: ", two steps"}[steps] + (", split-panel jackknife" if spj else ""), "Bartlett long-run covariance inside the units")
    F.alpha, F.U = np.array([r["alpha"] for r in out]), np.array([r["e"] for r in out])
    return F, out


# --------------------------------------------------------- non-additive effects (Powell)
@jit
def _pmom(b, y, X, Z, per, P, tau, ord_, st, id_, N):
    """Moments of Powell (2022): period quantiles of y - X b, then sums over the units of 1(y <= g_t + X b) Z."""
    n, k = X.shape
    r = y.copy()
    for i in range(n):
        for j in range(k):
            r[i] -= X[i, j] * b[j]
    g = np.empty(P)
    for p in range(P):
        v = np.sort(r[ord_[st[p]:st[p + 1]]])
        m = len(v)
        c = int(np.ceil(tau * m - 1e-9)) - 1
        g[p] = v[max(c, 0)]
    q = Z.shape[1]
    G = np.zeros((N, q))
    for i in range(n):
        if r[i] <= g[per[i]]:
            for j in range(q):
                G[id_[i], j] += Z[i, j]
    return G / n, g


def powell(S, y, X, names, taus, Z=None, per=True, mcmc=0, burn=0, seed=1, starts=5, cb=None):
    """Quantile regression for panel data with non-additive fixed effects (Powell 2022): the unit effect is a part of the disturbance, the coefficients keep their unconditional meaning.
    Z: instruments (the regressors when they are exogenous). mcmc: adaptive Metropolis draws of the quasi-posterior."""
    Z = X if Z is None else Z
    Zc = absorb(Z, [S.id])
    if len(Zc.T) < X.shape[1]:
        raise ModelError("There are fewer instruments than endogenous regressors.")
    pt = S.t if per else np.zeros(S.n, np.int64)
    P = int(pt.max()) + 1
    o = np.argsort(pt, kind="stable")
    st = np.r_[0, np.cumsum(np.bincount(pt, minlength=P))]
    n, k, N = S.n, X.shape[1], S.N
    rg = np.random.default_rng(seed)
    out = []
    yc, Xc = absorb(y, [S.id]), absorb(X, [S.id])
    for iq, q in enumerate(taus):
        base = [_fe(S, y, X, q)[1], np.linalg.lstsq(np.linalg.lstsq(Zc, Xc, rcond=None)[0].T @ Zc.T @ Xc, np.linalg.lstsq(Zc, Xc, rcond=None)[0].T @ Zc.T @ yc, rcond=None)[0]]
        base.append(solve(y, np.column_stack([X, np.ones(n)]) if P == 1 else X, pt if P > 1 else np.zeros(n, np.int64), P, q)[1][:k])
        sc = np.maximum(np.abs(base[0] - base[1]), .05 * y.std() / np.maximum(Xc.std(0), 1e-12))
        A = syminv(Zc.T @ Zc / n) / (q * (1 - q)) * 1.

        def obj(b, A):
            G, _ = _pmom(b, y, X, Zc, pt, P, q, o, st, S.id, N)
            m = G.sum(0)
            return n * m @ A @ m

        def search(A, B0):
            best = None
            for b in B0:
                r = minimize(obj, b, (A,), "Nelder-Mead", options=dict(initial_simplex=np.vstack([b, b + np.diag(sc)]), xatol=1e-5 * sc.min(), fatol=1e-10, maxiter=400 * k))
                if best is None or r.fun < best.fun:
                    best = r
            return best
        r = search(A, base + [base[0] + sc * rg.normal(size=k) for _ in range(starts)])
        G, g = _pmom(r.x, y, X, Zc, pt, P, q, o, st, S.id, N)
        A2 = syminv((G - G.mean(0)).T @ (G - G.mean(0)) * n)
        r = search(A2, [r.x] + base[:2])
        b = r.x
        G, g = _pmom(b, y, X, Zc, pt, P, q, o, st, S.id, N)
        e = y - X @ b - g[pt]
        sd = min(e.std(ddof=1), np.subtract(*np.percentile(e, [75, 25])) / 1.349) or e.std(ddof=1)
        h = 1.0589 * sd * n ** -.2
        f = NORM.pdf(e / h) / h
        w = np.maximum(np.bincount(pt, f, P), 1e-12)
        mx = gsum(X * f[:, None], pt, P) / w[:, None]
        J = (Zc * f[:, None]).T @ (X - mx[pt]) / n
        G0 = G - G.mean(0)
        Om = G0.T @ G0 * n
        B = np.linalg.pinv(J.T @ A2 @ J)
        V = B @ J.T @ A2 @ Om @ A2 @ J @ B / n
        m = G.sum(0)
        d = dict(tau=q, b=b, V=V, gamma=g, e=e, J=float(n * m @ A2 @ m), df=Z.shape[1] - k)
        if mcmc:
            D, acc = _metro(lambda c: -.5 * obj(c, A2), b, V * 2.38 ** 2 / k, mcmc, burn, rg, None if not cb else lambda v: cb((iq + v) / len(taus)))
            d.update(draws=D, acc=acc, b=D.mean(0), V=np.atleast_2d(np.cov(D.T)), bmode=b, diag=mcdiag(D))
        out.append(d)
        if cb:
            cb((iq + 1) / len(taus))
    F = qdiag(names, taus, np.array([d["b"] for d in out]), [d["V"] for d in out], S, "Non-additive effects (Powell)" + (", MCMC" if mcmc else ""), "Clustered by unit" if not mcmc else "Quasi-posterior")
    F.U = np.array([d["e"] for d in out])
    return F, out


def _metro(lp, b, C, M, burn, rg, cb=None):
    """Adaptive random walk Metropolis, target acceptance 0.234."""
    k = len(b)
    L = np.linalg.cholesky(C + 1e-10 * np.trace(C) * np.eye(k) + 1e-300 * np.eye(k))
    mu, S, s, x, l = b.copy(), C.copy(), 0., b.copy(), lp(b)
    D, a = np.empty((M, k)), 0
    for t in range(M + burn):
        z = x + np.exp(s) * L @ rg.normal(size=k)
        lz = lp(z)
        p = min(1., np.exp(min(lz - l, 0)))
        if rg.random() < p:
            x, l = z, lz
            a += t >= burn
        g = (t + 1) ** -.6
        s += g * (p - .234)
        d = x - mu
        mu = mu + g * d
        S = S + g * (np.outer(d, d) * 2.38 ** 2 / k - S)
        if t % 50 == 49:
            try:
                L = np.linalg.cholesky(S + 1e-9 * np.trace(S) * np.eye(k))
            except np.linalg.LinAlgError:
                pass
        if t >= burn:
            D[t - burn] = x
        if cb and t % 200 == 0:
            cb(t / (M + burn))
    return D, a / M


def mcdiag(D):
    """Effective sample size, Geweke z, split Gelman-Rubin and autocorrelations."""
    n, k = D.shape
    R = []
    for j in range(k):
        x = D[:, j] - D[:, j].mean()
        f = np.fft.rfft(x, 2 * n)
        ac = np.fft.irfft(f * np.conj(f))[:n]
        ac = ac / max(ac[0], 1e-300)
        s = 0.
        for l in range(1, n - 1, 2):
            if ac[l] + ac[l + 1] < 0:
                break
            s += ac[l] + ac[l + 1]
        ess = n / max(1 + 2 * s, 1 / n)
        a, b = D[:n // 10, j], D[n // 2:, j]
        v = lambda z: z.var() / max(len(z) * ess / n, 1)
        gw = (a.mean() - b.mean()) / np.sqrt(max(v(a) + v(b), 1e-300))
        c = np.array_split(D[:, j], 4)
        m = min(map(len, c))
        c = np.array([z[:m] for z in c])
        Wv = c.var(1, ddof=1).mean()
        rh = np.sqrt(((m - 1) / m * Wv + c.mean(1).var(ddof=1)) / max(Wv, 1e-300))
        R.append(dict(ess=ess, geweke=gw, rhat=rh, acf=ac[:41]))
    return R
