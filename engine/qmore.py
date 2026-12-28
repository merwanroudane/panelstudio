"""More panel quantile models: autoregressive errors, expectiles, mixed effects, mixtures, unconditional quantiles, minimum distance, distribution of the unit slopes, interactive effects.

Developed by Dr Merwan Roudane. Formulas follow the papers named in each function.
"""
import numpy as np
from scipy.optimize import minimize
from .base import NORM, ModelError, syminv
from .feqr import Draw, QFit, _fe, const, dband, finish, kernel, meat, need, qdiag
from .ipm import plain, rho
from .lin import absorb, gmean, gsum, wabsorb
from .nbx import jit


# ------------------------------------------------------------ autoregressive errors
def arq(S, y, X, names, taus, p=1, fe=False, vce="cluster", lags=0, reps=100, seed=1, cb=None):
    """Quantile regression with AR(p) errors (Linden 2026; xtqregark), conditional form: minimise sum rho(e_t - phi_1 e_{t-1} - ...), e = y - X b - a_i.
    Slopes given phi and phi given the slopes are exact quantile regressions; they alternate, and phi is polished by a simplex on the profiled loss."""
    W = X if fe else const(X)
    if fe:
        need(S, X)

    def rows(S):
        J = np.column_stack([S.lagrow(j) for j in range(1, p + 1)])
        c = np.flatnonzero((J >= 0).all(1))
        return c, J[c]

    def fit(c, J, id_, y, W, q):
        g = np.unique(id_[c], return_inverse=True)[1]
        N = g.max() + 1

        class s:
            pass
        s.id, s.N = g, N
        F = lambda v, f: v[c] - sum(f[j] * v[J[:, j]] for j in range(p))

        def slopes(f):
            if fe:
                a, b, _, _ = _fe(s, F(y, f), F(W, f), q)
                r = F(y, f) - a[g] - F(W, f) @ b
                return b, a, r
            b = plain(F(y, f), F(W, f), q)
            return b, np.zeros(N), F(y, f) - F(W, f) @ b

        def phis(b, a):                          # with effects, a_i (1 - sum phi) is the intercept of the filtered equation
            e = y - W @ b
            if fe:
                E = np.column_stack([e[J[:, j]] for j in range(p)])
                return _fe(s, e[c], E, q)[1]
            return plain(e[c], np.column_stack([e[J[:, j]] for j in range(p)]), q)
        best = None
        e0 = y - W @ (_fe(Draw(id_, np.zeros(len(id_), int)), y, W, q)[1] if fe else plain(y, W, q))
        for f in (np.zeros(p), phis(slopes(np.zeros(p))[0], None)):
            L = np.inf
            for _ in range(60):
                b, a, r = slopes(f)
                l = rho(r, q).sum()
                if l > L * (1 - 1e-9):
                    break
                L, k = l, (b, a, r, f)
                f = phis(b, a)
            if best is None or L < best[0]:
                best = (L, k)
        r = minimize(lambda f: rho(slopes(f)[2], q).sum(), best[1][3], method="Nelder-Mead", options=dict(initial_simplex=np.vstack([best[1][3], best[1][3] + .05 * np.eye(p)]), xatol=1e-6, fatol=1e-9, maxiter=80 * p))
        if r.fun < best[0]:
            b, a, z = slopes(r.x)
            best = (r.fun, (b, a, z, r.x))
        b, a, z, f = best[1]
        return b, f, a, z, s
    c, J = rows(S)
    if len(c) < W.shape[1] + p + 5:
        raise ModelError("Too few consecutive periods for this number of lags.")
    k = W.shape[1]
    B, Vs, out = [], [], []
    for iq, q in enumerate(taus):
        b, f, a, u, s = fit(c, J, S.id, y, W, q)
        e = y - W @ b
        al = np.zeros(S.N)
        if fe:
            al[np.unique(S.id[c])] = a / (1 - f.sum()) if abs(1 - f.sum()) > 1e-6 else a
            e = e - al[S.id]
        G = np.column_stack([W[c] - sum(f[j] * W[J[:, j]] for j in range(p)), np.column_stack([e[J[:, j]] for j in range(p)])])
        h = dband(u, q)
        d = kernel(u / h) / h
        if fe:
            w = np.maximum(np.bincount(s.id, d, s.N), 1e-12)
            G = G - (gsum(G * d[:, None], s.id, s.N) / w[:, None])[s.id]
        H = syminv((G * d[:, None]).T @ G)
        I = G * (q - (u < -1e-9 * u.std()))[:, None] @ H
        V = meat(I, I, s.id, S.t[c], vce, lags) if vce != "iid" else q * (1 - q) * H @ G.T @ G @ H
        if vce == "pcse":
            V = None
        z = np.r_[b, f]
        out.append(dict(tau=q, phi=f, u=u, e=e, alpha=al, root=np.abs(np.roots(np.r_[1, -f])).max(), rows=c, loss=rho(u, q).sum(), loss0=rho(plain_res(y[c], W[c], q, s if fe else None), q).sum()))
        B.append(z), Vs.append(V)
        if cb:
            cb((iq + 1) / len(taus))
    F = qdiag(list(names) + ([] if fe else ["Constant"]) + [f"AR({j})" for j in range(1, p + 1)], taus, np.array(B), Vs, S, f"AR({p}) errors")
    F.n = len(c)
    F.R1 = np.array([1 - o["loss"] / o["loss0"] for o in out])
    F.U = np.array([o["e"] for o in out])
    return F, out


def plain_res(y, W, q, s=None):
    if s is None:
        return y - W @ plain(y, W, q)
    a, b, _, _ = _fe(s, y, W, q)
    return y - a[s.id] - W @ b


# ------------------------------------------------------- expectiles and M-quantiles
def mquant(S, y, X, names, taus, loss="expectile", c=1.345, vce="cluster", reps=100, seed=1, pooled=False, cb=None):
    """Fixed effects expectiles (Newey and Powell 1987) and M-quantiles with the asymmetric Huber loss (Breckling and Chambers 1988), as in pqrfe: iterated weighted within regressions."""
    if not pooled:
        need(S, X)
    k = X.shape[1]
    W = const(X) if pooled else X

    def one(S, y, W, w, full=False):
        w = np.ones(len(y)) if w is None else w
        B, E, A, D = [], [], [], []
        for q in taus:
            r = y - (np.average(y, weights=w) if pooled else (np.bincount(S.id, y * w, S.N) / np.bincount(S.id, w, S.N))[S.id])
            b = None
            for _ in range(500):
                s = np.median(np.abs(r - np.median(r))) / .6745 if loss == "huber" else 1.
                h = np.where(r < 0, 1 - q, q) * (np.minimum(1, c * s / np.maximum(np.abs(r), 1e-300)) if loss == "huber" else 1.) * w
                if pooled:
                    n = np.linalg.solve((W * h[:, None]).T @ W, (W * h[:, None]).T @ y)
                    r = y - W @ n
                else:
                    M = wabsorb(np.column_stack([y, W]), [S.id], h)
                    n = np.linalg.solve((M[:, 1:] * h[:, None]).T @ M[:, 1:], (M[:, 1:] * h[:, None]).T @ M[:, 0])
                    r = M[:, 0] - M[:, 1:] @ n
                if b is not None and np.abs(n - b).max() < 1e-10 * (1 + np.abs(n).max()):
                    break
                b = n
            B.append(n), E.append(r), D.append((h, s))
            A.append(np.zeros(1) if pooled else gmean(y - W @ n - r, S.id, False))
        return (np.array(B), np.array(E), np.array(A), D) if full else np.array(B)
    b, E, A, D = one(S, y, W, None, True)
    nm = list(names) + (["Constant"] if pooled else [])
    F = QFit(nm, taus, b, U=E, n=S.n, N=S.N, alpha=A, label=("Expectile" if loss == "expectile" else "M-quantile, Huber loss") + (", pooled" if pooled else ", fixed effects"))
    if vce in ("boot", "wboot"):
        from .feqr import bootstrap
        F.draws = bootstrap(S, y, W, one, reps, seed, vce, cb)
        F.V = np.cov(F.draws.reshape(len(F.draws), -1).T).reshape(F.V.shape)
    else:
        I = []
        for e, (h, s), q in zip(E, D, taus):
            a = np.where(e < 0, 1 - q, q)
            d = a * (np.abs(e) <= c * s) if loss == "huber" else a          # derivative of the score
            Z = W if pooled else wabsorb(W, [S.id], np.maximum(d, 1e-8))
            I.append((Z * (h * e)[:, None]) @ syminv((Z * d[:, None]).T @ Z))
        I = np.hstack(I)
        F.V = meat(I, I, S.id, S.t, vce)
    F.vlab = vce
    F.R1 = np.array([1 - _lq(e, q, loss, c) / _lq(y - _center(y, q, loss, c), q, loss, c) for e, q in zip(E, taus)])
    return F


def _lq(e, q, loss, c):
    a = np.where(e < 0, 1 - q, q)
    if loss == "expectile":
        return (a * e * e).sum()
    s = np.median(np.abs(e - np.median(e))) / .6745
    return (a * np.where(np.abs(e) <= c * s, e * e / 2, c * s * (np.abs(e) - c * s / 2))).sum()


def _center(y, q, loss, c):
    m = np.median(y)
    for _ in range(300):
        r = y - m
        s = np.median(np.abs(r - np.median(r))) / .6745
        w = np.where(r < 0, 1 - q, q) * (np.minimum(1, c * s / np.maximum(np.abs(r), 1e-300)) if loss == "huber" else 1.)
        m, o = (w * y).sum() / w.sum(), m
        if abs(m - o) < 1e-12 * (1 + abs(m)):
            break
    return m


# ------------------------------------------------------ linear quantile mixed models
@jit
def _lqmm(r, z, g, N, tau, s, sd, x, lw, K, want):
    """Log-likelihood of the asymmetric Laplace model with normal random effects by quadrature; posterior means of the effects."""
    n, Q = len(r), x.shape[0]
    L = np.zeros((N, Q))
    for i in range(n):
        for j in range(Q):
            u = r[i]
            for k in range(K):
                u -= z[i, k] * sd[k] * x[j, k]
            L[g[i], j] -= u * (tau - (u < 0)) / s
    ll = n * np.log(tau * (1 - tau) / s)
    U = np.zeros((N, K))
    for i in range(N):
        m = -np.inf
        for j in range(Q):
            L[i, j] += lw[j]
            m = max(m, L[i, j])
        t = 0.
        for j in range(Q):
            w = np.exp(L[i, j] - m)
            t += w
            if want:
                for k in range(K):
                    U[i, k] += w * sd[k] * x[j, k]
        ll += m + np.log(t)
        for k in range(K):
            U[i, k] /= t
    return ll, U


def lqmm(S, y, X, names, taus, slope=None, nq=11, kind="normal", reps=50, seed=1, cb=None):
    """Linear quantile mixed model (Geraci and Bottai 2014): asymmetric Laplace errors, random intercept and, optionally, one random slope, integrated by quadrature.
    kind normal: Gauss-Hermite; laplace: robust random effects."""
    W = const(X)
    Z = np.column_stack([np.ones(S.n)] + ([X[:, slope]] if slope is not None else []))
    K = Z.shape[1]
    if kind == "normal":
        a, w = np.polynomial.hermite_e.hermegauss(nq)
        w = w / w.sum()
    else:
        a, w = np.polynomial.laguerre.laggauss((nq + 1) // 2)
        a, w = np.r_[-a[::-1], a] / np.sqrt(2), np.r_[w[::-1], w] / 2
    x = np.stack(np.meshgrid(*[a] * K, indexing="ij"), -1).reshape(-1, K)
    lw = np.log(np.maximum(np.prod(np.stack(np.meshgrid(*[w] * K, indexing="ij"), -1).reshape(-1, K), 1), 1e-300))

    def fit(S, y, W, Z, q, st=None):
        m, sc = W.mean(0), np.r_[W[:, :-1].std(0), 1.]
        m[-1] = 0
        Ws, ys = (W - m) / sc, y.std()
        v = y / ys
        if st is None:
            b = plain(v, Ws, q)
            r = v - Ws @ b
            st = np.r_[b, np.log(rho(r, q).mean()), np.full(K, np.log(max(gmean(r, S.id, False).std(), .05)))]
        g = np.asarray(S.id, np.int64)
        f = lambda t: -_lqmm(v - Ws @ t[:-1 - K], Z, g, S.N, q, np.exp(np.clip(t[-1 - K], -12, 6)), np.exp(np.clip(t[-K:], -12, 6)), x, lw, K, False)[0]
        o = minimize(f, st, method="BFGS", options=dict(gtol=1e-4 * np.sqrt(S.n), maxiter=200))
        o = minimize(f, o.x, method="Nelder-Mead", options=dict(initial_simplex=np.vstack([o.x, o.x + .02 * np.eye(len(o.x))]), maxiter=150 * len(o.x), xatol=1e-5, fatol=1e-6))
        t = o.x
        b = t[:-1 - K] / sc * ys
        b[-1] -= (b[:-1] * m[:-1]).sum()
        s, sd = np.exp(t[-1 - K]) * ys, np.exp(t[-K:]) * ys
        return b, s, sd, -o.fun - S.n * np.log(ys), t
    out, B, Vs = [], [], []
    r = np.random.default_rng(seed)
    ru = np.split(np.arange(S.n), np.cumsum(S.Ti)[:-1])
    for i, q in enumerate(taus):
        b, s, sd, ll, t = fit(S, y, W, Z, q)
        U = _lqmm(y - W @ b, Z, np.asarray(S.id, np.int64), S.N, q, s, sd, x, lw, K, True)[1]
        D = []
        for j in range(reps):
            d = [ru[u] for u in r.integers(0, S.N, S.N)]
            ix = np.concatenate(d)
            z = fit(Draw(np.repeat(np.arange(S.N), [len(u) for u in d]), S.t[ix]), y[ix], W[ix], Z[ix], q, t)
            D.append(np.r_[z[0], z[2]])
            if cb:
                cb((i + (j + 1) / reps) / len(taus))
        D = np.array(D)
        e = y - W @ b - (Z * U[S.id]).sum(1)
        out.append(dict(tau=q, scale=s, sd=sd, sdse=D[:, len(b):].std(0, ddof=1), ll=ll, aic=2 * (len(t)) - 2 * ll, bic=np.log(S.n) * len(t) - 2 * ll, u=U, e=e, icc=sd[0] ** 2 / (sd[0] ** 2 + s ** 2 * (1 - 2 * q + 2 * q * q) / (q * (1 - q)) ** 2)))
        B.append(b), Vs.append(np.cov(D[:, :len(b)].T))
    F = qdiag(list(names) + ["Constant"], taus, np.array(B), Vs, S, "Mixed effects (random intercept" + (" and slope)" if K == 2 else ")"), "Bootstrap of units")
    F.alpha, F.U = np.array([o["u"][:, 0] for o in out]), np.array([o["e"] for o in out])
    return F, out


# ---------------------------------------------------------------- finite mixtures
def lqmix(S, y, X, names, tau, G=2, kind="tc", starts=5, seed=1, cb=None, tol=1e-6, it=300):
    """Quantile regression with discrete random intercepts: groups of units constant over time (Alfo, Salvati and Ranalli 2017), or states that follow a hidden Markov chain
    (Farcomeni 2012; lqmix). EM algorithm: weighted quantile regressions in the M step."""
    n, k = X.shape
    r = np.random.default_rng(seed)
    st = np.r_[0, np.cumsum(S.Ti)]
    b0 = plain(y, const(X), tau)
    r0 = y - const(X) @ b0
    m = gmean(r0, S.id, False) if kind == "tc" else r0
    best = None

    def dens(b, a, s):
        E = (y - X @ b)[:, None] - a
        return np.log(tau * (1 - tau) / s) - E * (tau - (E < 0)) / s

    def mstep(P, s):
        ww = np.concatenate([P[:, g] for g in range(G)])
        keep = ww > 1e-10
        D = np.vstack([np.column_stack([X, np.tile(np.eye(G)[g], (n, 1))]) for g in range(G)])
        w = ww[keep]
        t = plain(np.tile(y, G)[keep] * w, D[keep] * w[:, None], tau)
        b, a = t[:k], t[k:]
        E = (y - X @ b)[:, None] - a
        return b, a, (P * E * (tau - (E < 0))).sum() / n
    for j in range(starts):
        a = b0[-1] + np.quantile(m, (np.arange(G) + .5) / G) * (1 if j == 0 else r.uniform(.5, 2)) + (0 if j == 0 else r.normal(size=G) * m.std() * .4)
        b, s, pi, Q, L0 = b0[:-1].copy(), rho(r0, tau).mean(), np.full(G, 1 / G), np.full((G, G), .1 / max(G - 1, 1)) + (.9 - .1 / max(G - 1, 1)) * np.eye(G), -np.inf
        Q = Q / Q.sum(1, keepdims=True)
        for _ in range(it):
            f = dens(b, a, s)
            if kind == "tc":
                l = np.log(pi) + gsum(f, S.id, S.N)
                mx = l.max(1, keepdims=True)
                p = np.exp(l - mx)
                L = (mx[:, 0] + np.log(p.sum(1))).sum()
                p /= p.sum(1, keepdims=True)
                P = p[S.id]
                pi = np.maximum(p.mean(0), 1e-10)
            else:
                P, xi, L = _fb(f, st, pi, Q)
                pi = np.maximum(P[st[:-1]].mean(0), 1e-10)
                Q = np.maximum(xi, 1e-10)
                Q = Q / Q.sum(1, keepdims=True)
                p = None
            pi = pi / pi.sum()
            b, a, s = mstep(P, s)
            if abs(L - L0) < tol * (1 + abs(L)):
                break
            L0 = L
        if best is None or L > best["ll"]:
            best = dict(ll=L, b=b, a=a, s=s, pi=pi, Q=Q, P=P, p=p)
        if cb:
            cb((j + 1) / starts)
    o = np.argsort(best["a"])
    for q in ("a", "pi"):
        best[q] = best[q][o]
    best["P"], best["Q"] = best["P"][:, o], best["Q"][np.ix_(o, o)]
    if best["p"] is not None:
        best["p"] = best["p"][:, o]
    q = k + G + 1 + (G - 1) + (G * (G - 1) if kind == "tv" else 0)
    e = y - X @ best["b"] - best["a"][best["P"].argmax(1)]
    best.update(npar=q, aic=2 * q - 2 * best["ll"], bic=np.log(S.N) * q - 2 * best["ll"], e=e, tau=tau, G=G, kind=kind, state=best["P"].argmax(1))
    return best


@jit
def _fb(f, st, pi, Q):
    """Forward and backward recursions over all units, with scaling."""
    n, G = f.shape
    P, X, L = np.empty((n, G)), np.zeros((G, G)), 0.
    A, B, c = np.empty((n, G)), np.empty((n, G)), np.empty(n)
    F = np.empty((n, G))
    for i in range(n):
        m = f[i].max()
        L += m
        for g in range(G):
            F[i, g] = np.exp(f[i, g] - m)
    for u in range(len(st) - 1):
        a, b = st[u], st[u + 1]
        for t in range(a, b):
            for g in range(G):
                v = pi[g] if t == a else 0.
                if t > a:
                    for h in range(G):
                        v += A[t - 1, h] * Q[h, g]
                A[t, g] = v * F[t, g]
            c[t] = A[t].sum() + 1e-300
            A[t] /= c[t]
            L += np.log(c[t])
        B[b - 1] = 1.
        for t in range(b - 2, a - 1, -1):
            for g in range(G):
                v = 0.
                for h in range(G):
                    v += Q[g, h] * F[t + 1, h] * B[t + 1, h]
                B[t, g] = v / c[t + 1]
        for t in range(a, b):
            s = 0.
            for g in range(G):
                P[t, g] = A[t, g] * B[t, g]
                s += P[t, g]
            P[t] /= s
            if t > a:
                for g in range(G):
                    for h in range(G):
                        X[g, h] += A[t - 1, g] * Q[g, h] * F[t, h] * B[t, h] / c[t]
    return P, X, L


# ------------------------------------------------------- unconditional quantiles
def rif(S, y, X, names, taus, per=False, vce="cluster", reps=0, seed=1, cb=None):
    """Recentred influence function regression with fixed effects (Firpo, Fortin and Lemieux 2009; xtrifreg): effects on the quantiles of the unconditional distribution of the outcome."""
    need(S, X, per)
    from scipy.stats import gaussian_kde

    def step(S, y, X, w=None):
        g = [S.id] + ([S.t] if per else [])
        s = min(y.std(ddof=1), np.subtract(*np.percentile(y, [75, 25])) / 1.349)
        h = .9 * s * len(y) ** -.2
        Q = np.quantile(y, taus)
        f = np.array([(NORM.pdf((y - q) / h)).mean() / h for q in Q])
        R = np.array([q + (t - (y <= q)) / d for q, t, d in zip(Q, taus, f)]).T
        M = absorb(np.column_stack([R, X]), g)
        m = len(taus)
        Z, Rw = M[:, m:], M[:, :m]
        A = syminv(Z.T @ Z)
        return A, Z, Rw, A @ Z.T @ Rw, Q, f
    A, Z, Rw, b, Q, f = step(S, y, X)
    E = (Rw - Z @ b).T
    F = QFit(names, taus, b.T, U=E, n=S.n, N=S.N, label="Unconditional quantiles (RIF)", vlab=vce, q=Q, f=f)
    if reps:
        from .feqr import bootstrap
        F.draws = bootstrap(S, y, X, lambda S, y, X, w: step(S, y, X)[3].T, reps, seed, "boot", cb)
        F.V = np.cov(F.draws.reshape(len(F.draws), -1).T).reshape(F.V.shape)
    else:
        I = np.hstack([(Z * e[:, None]) @ A for e in E])
        F.V = meat(I, I, S.id, S.t, vce)
    F.R1 = 1 - (E ** 2).sum(1) / (Rw ** 2).sum(0)
    return F


def rifpost(S, y, X, F, per=False):
    """Checks of the RIF regressions: functional form, serial correlation, dependence between units, fitted shares outside the unit interval."""
    from .base import cd
    from scipy import stats
    g = [S.id] + ([S.t] if per else [])
    out = []
    j = S.lagrow(1)
    a = j >= 0
    for i, t in enumerate(F.taus):
        R = F.q[i] + (t - (y <= F.q[i])) / F.f[i]
        fit = R - F.U[i]                                    # fitted value with the effects
        p = (fit - F.q[i]) * F.f[i] + 1 - t                 # implied share above the quantile
        h = (fit - fit.mean()) / max(fit.std(), 1e-12)
        M = absorb(np.column_stack([X, h ** 2, h ** 3, R]), g)
        Z, r = M[:, :-1], M[:, -1]
        A = np.linalg.pinv(Z.T @ Z, hermitian=True)
        b = A @ Z.T @ r
        s = gsum((Z * (r - Z @ b)[:, None]) @ A, S.id)
        V = s.T @ s * S.N / (S.N - 1)
        w = b[-2:] @ np.linalg.pinv(V[-2:, -2:], hermitian=True) @ b[-2:] / 2
        e = F.U[i]
        v = np.maximum(gmean(e ** 2, S.id, False), 1e-12)
        c = np.bincount(S.id[a], e[a] * e[j[a]], S.N) / np.maximum(np.bincount(S.id[a], minlength=S.N), 1) / v + 1 / S.Ti
        c = c[(gmean(e ** 2, S.id, False) > 1e-12) & (np.bincount(S.id[a], minlength=S.N) > 2)]
        z = c.mean() / (c.std(ddof=1) / np.sqrt(len(c)))
        q = cd(S.cube(e))
        out.append([float(t), w, stats.f.sf(w, 2, S.N - 1), z, 2 * NORM.sf(abs(z)), c.mean(), q[0], q[1], 100 * float(((p < 0) | (p > 1)).mean())])
    return out


# ------------------------------------------------------------- minimum distance
def mdqr(S, y, X, names, taus, kind="fe", W=None, wn=(), vce=True, cb=None, endog=()):
    """Minimum distance quantile regression (Melly and Pons 2025; mdqr, xtmdqr): quantile regressions unit by unit, then the fitted values on all regressors within units (fe),
    between units (be), pooled (ols) or by GLS (re). gw: efficient minimum distance of Galvao and Wang (2015). W: regressors constant over time.
    ht: Hausman and Taylor (1981), two-stage least squares. endog: names of the regressors related to the unit effects. Instruments: deviations of X from the unit means,
    unit means of the other X, and the other W."""
    k = X.shape[1]
    ru = np.split(np.arange(S.n), np.cumsum(S.Ti)[:-1])
    ok = [r for r in ru if len(r) > k + 2 and np.linalg.matrix_rank(const(X[r])) == k + 1]
    if len(ok) < k + 3:
        raise ModelError("Too few units have enough periods for a quantile regression of their own.")
    ix = np.concatenate(ok)
    s = Draw(S.id[ix], S.t[ix])
    ru = np.split(np.arange(s.n), np.cumsum(s.Ti)[:-1])
    y, X = y[ix], X[ix]
    W = None if W is None or kind in ("fe", "gw") else W[ix]
    Bi, Vi, B, Vs, out = [], [], [], [], []
    for iq, q in enumerate(taus):
        f, bi, vi = np.empty(s.n), [], []
        for r in ru:
            Z = const(X[r])
            b = plain(y[r], Z, q)
            f[r] = Z @ b
            bi.append(b)
            if kind == "gw":
                e = y[r] - f[r]
                h = dband(e, q)
                H = np.linalg.pinv(Z.T * (kernel(e / h) / h) @ Z)
                vi.append((q * (1 - q) * H @ Z.T @ Z @ H)[:k, :k])
        bi = np.array(bi)
        if kind == "gw":
            P = np.array([np.linalg.pinv(v) for v in vi])
            V = np.linalg.inv(P.sum(0))
            b, nm = V @ np.einsum("nij,nj->i", P, bi[:, :k]), list(names)
            d = bi[:, :k] - b
            H = np.einsum("ni,nij,nj->", d, P, d)
            out.append(dict(tau=q, bi=bi, hom=H, df=k * (len(ru) - 1)))
        else:
            D, nm = X, list(names)
            if W is not None:
                D, nm = np.column_stack([D, W]), nm + list(wn)
            if kind == "fe":
                M = absorb(np.column_stack([f, D]), [s.id])
                v, Z, g = M[:, 0], M[:, 1:], s.id
            elif kind == "be":
                M = gmean(np.column_stack([f, const(D)]), s.id, False)
                v, Z, g, nm = M[:, 0], M[:, 1:], np.arange(s.N), nm + ["Constant"]
            else:
                Z, v, g, nm = const(D), f, s.id, nm + ["Constant"]
                if kind == "re":                 # quasi-demeaning with the variance components of the fitted values
                    M = absorb(np.column_stack([f, X]), [s.id])
                    u = M[:, 0] - M[:, 1:] @ np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)[0]
                    se = u @ u / (s.n - s.N - k)
                    M = gmean(np.column_stack([f, Z]), s.id, False)
                    u = M[:, 0] - M[:, 1:] @ np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)[0]
                    su = max(u @ u / max(s.N - Z.shape[1], 1) - se * np.mean(1 / s.Ti), 0)
                    th = 1 - np.sqrt(se / (se + s.Ti * su))
                    v, Z = v - th[s.id] * gmean(v, s.id), Z - th[s.id][:, None] * gmean(Z, s.id)
            if kind == "ht":
                x1 = [j for j, n in enumerate(names) if n not in endog]
                w1 = [j for j, n in enumerate(wn) if n not in endog]
                w2 = len(wn) - len(w1)
                if len(x1) < w2:
                    raise ModelError("Hausman-Taylor needs at least as many unrelated regressors that change over time as related variables that are constant over time.")
                Q = np.column_stack([absorb(X, [s.id])] + ([gmean(X[:, x1], s.id)] if x1 else []) + ([W[:, w1]] if w1 else []) + [np.ones(s.n)])
                Q = Q / np.maximum(np.sqrt((Q ** 2).mean(0)), 1e-300)
                P = Q @ (syminv(Q.T @ Q) @ (Q.T @ Z))
                if np.linalg.matrix_rank(P / np.sqrt((Z ** 2).mean(0))) < Z.shape[1]:
                    raise ModelError("The Hausman-Taylor instruments do not identify all coefficients.")
                Z0, Z = Z, P
            A = syminv(Z.T @ Z)
            b = A @ Z.T @ v
            if kind == "ht":                     # test of the instruments that are not needed: two-step GMM with a covariance clustered by unit
                G = Q.T @ Z0
                Sg = gsum(Q * (v - Z0 @ b)[:, None], g)
                Wt = np.linalg.pinv(Sg.T @ Sg, hermitian=True)
                m2 = Q.T @ (v - Z0 @ np.linalg.solve(G.T @ Wt @ G, G.T @ Wt @ (Q.T @ v)))
                J = (float(m2 @ Wt @ m2), Q.shape[1] - Z.shape[1])
            I = gsum(Z * (v - (Z0 if kind == "ht" else Z) @ b)[:, None], g) @ A
            n_ = len(I)
            V = I.T @ I * n_ / (n_ - 1)
            out.append(dict(tau=q, bi=bi) | ({"J": J} if kind == "ht" else {}))
        B.append(b), Vs.append(V)
        if cb:
            cb((iq + 1) / len(taus))
    F = qdiag(nm, taus, np.array(B), Vs, s, {"fe": "Minimum distance, within", "be": "Minimum distance, between", "ols": "Minimum distance, pooled", "re": "Minimum distance, random effects", "ht": "Minimum distance, Hausman-Taylor", "gw": "Efficient minimum distance (Galvao and Wang)"}[kind], "Clustered by unit" if kind != "gw" else "Analytical")
    F.used = [int(S.id[ix][r[0]]) for r in ru]
    return F, out


# --------------------------------------------- distribution of the unit coefficients
def hetq(S, y, X, names, taus, reps=300, seed=1, level=95, minobs=0, first=None, cb=None):
    """Quantiles over the units of unit specific coefficients (Galvao, Juhl, Montes-Rojas and Olmo; xtheteroquant) with the bootstrap for random units (SQB) and for given units (CDQB).
    first: None for least squares in every unit, or the quantile of the first step regression."""
    W = const(X)
    k = W.shape[1]
    r = np.random.default_rng(seed)
    ru = np.split(np.arange(S.n), np.cumsum(S.Ti)[:-1])
    ru = [(i, u) for i, u in enumerate(ru) if len(u) >= max(k + 2, minobs) and np.linalg.matrix_rank(W[u]) == k]
    N = len(ru)
    if N < 10:
        raise ModelError("At least ten units with enough periods are needed.")
    est = (lambda y, W: np.linalg.lstsq(W, y, rcond=None)[0]) if first is None else (lambda y, W: plain(y, W, first))
    th = np.array([est(y[u], W[u]) for _, u in ru])
    q = lambda A: np.quantile(A, taus, axis=0, method="inverted_cdf")
    E = q(th)
    D = np.empty((reps, N, k))
    for b in range(reps):
        for i, (_, u) in enumerate(ru):
            for _ in range(5):
                ix = u[r.integers(0, len(u), len(u))]
                if np.linalg.matrix_rank(W[ix]) == k:
                    D[b, i] = est(y[ix], W[ix])
                    break
            else:
                D[b, i] = th[i]
        if cb:
            cb((b + 1) / reps)
    s = np.array([q(D[b, r.integers(0, N, N)]) for b in range(reps)])
    ph = np.clip(np.ceil(N * np.array([[np.mean(D[:, :, j] <= E[t, j]) for j in range(k)] for t in range(len(taus))])).astype(int) - 1, 0, N - 1)
    o = np.sort(D, 1)
    d = np.stack([o[:, ph[:, j], j] for j in range(k)], 2)
    a = (1 - level / 100) / 2
    ci = lambda Z: (np.quantile(Z, a, 0), np.quantile(Z, 1 - a, 0))
    nm = list(names) + ["Constant"]
    F = QFit(nm, taus, E, np.cov(s.reshape(reps, -1).T).reshape(len(taus) * k, -1), n=S.n, N=N, label="Distribution of the unit coefficients", vlab="Bootstrap, random units")
    return F, dict(th=th, ids=[i for i, _ in ru], sd=d.std(0, ddof=1), cs=ci(s), cd=ci(d), mg=th.mean(0), mgse=th.std(0, ddof=1) / np.sqrt(N), T=np.mean([len(u) for _, u in ru]))


# --------------------------------------------------------------- interactive effects
def ife(S, y, X, names, tau, r=None, rmax=4, unit=True, it=500, tol=1e-6, vce="cluster", b0=None):
    """Quantile regression with interactive effects: unit loadings times common factors that depend on the quantile (Ando and Bai 2020; Chen, Dolado and Gonzalo 2021). A majorising
    algorithm alternates weighted least squares for the slopes, the loadings and the factors. unit: unit effects next to the factors. r None: number of factors by the information criterion."""
    N, T, k = S.N, S.T, X.shape[1]
    M = np.zeros((N, T))
    M[S.id, S.t] = 1
    if min(S.Ti.min(), np.bincount(S.t).min()) < rmax + 3:
        raise ModelError("Every unit and every period needs more observations than the largest number of factors plus two.")
    Y, Xc = np.zeros((N, T)), np.zeros((N, T, k))
    Y[S.id, S.t], Xc[S.id, S.t] = y, X
    sc = y.std()

    def fit(r):
        a, b, _, _ = _fe(S, y, X, tau)
        b = b if b0 is None else b0
        L, F = np.zeros((N, r + 1)), np.ones((T, r + 1))
        L[:, 0] = a if unit else np.quantile(y - X @ b, tau)
        if r:
            R = (Y - Xc @ b - L[:, :1]) * M
            U, s, Vt = np.linalg.svd(R, full_matrices=False)
            L[:, 1:], F[:, 1:] = U[:, :r] * s[:r] / np.sqrt(T), Vt[:r].T * np.sqrt(T)
        o = np.inf
        eps = 1e-3 * sc
        for i in range(it):
            E = Y - Xc @ b - L @ F.T
            obj = (M * rho(E, tau)).sum()
            if i > 10 and o - obj < tol * obj:
                if eps < 1e-5 * sc:
                    break
                eps /= 10
            o = min(o, obj)
            w = M / (2 * (eps + np.abs(E)))
            Z = Y + (tau - .5) / np.maximum(w, 1e-300) * M                      # working outcome of the majoriser
            A = Z - L @ F.T
            wx = Xc * w[:, :, None]
            b = np.linalg.lstsq(np.einsum("ntk,ntl->kl", wx, Xc), np.einsum("ntk,nt->k", wx, A), rcond=None)[0]
            A = Z - Xc @ b
            if unit:
                G = np.einsum("nt,tk,tl->nkl", w, F, F) + 1e-10 * np.eye(r + 1)
                L = np.linalg.solve(G, np.einsum("nt,nt,tk->nk", w, A, F)[:, :, None])[:, :, 0]
            else:
                L[:, 0] = (w * (A - L[:, 1:] @ F[:, 1:].T)).sum() / w.sum()
                if r:
                    G = np.einsum("nt,tk,tl->nkl", w, F[:, 1:], F[:, 1:]) + 1e-10 * np.eye(r)
                    L[:, 1:] = np.linalg.solve(G, np.einsum("nt,nt,tk->nk", w, A - L[:, :1], F[:, 1:])[:, :, None])[:, :, 0]
            if r:
                A = A - L[:, :1]
                G = np.einsum("nt,nk,nl->tkl", w, L[:, 1:], L[:, 1:]) + 1e-10 * np.eye(r)
                F[:, 1:] = np.linalg.solve(G, np.einsum("nt,nt,nk->tk", w, A, L[:, 1:])[:, :, None])[:, :, 0]
        if r:                                       # normalise: F'F/T = I, loadings orthogonal
            C = L[:, 1:] @ F[:, 1:].T
            m = C.mean(1, keepdims=True) if unit else 0
            L[:, :1] = L[:, :1] + m if unit else L[:, :1]
            U, s, Vt = np.linalg.svd(C - m, full_matrices=False)
            L[:, 1:], F[:, 1:] = U[:, :r] * s[:r] / np.sqrt(T), Vt[:r].T * np.sqrt(T)
        E = Y - Xc @ b - L @ F.T
        return b, L, F, E, (M * rho(E, tau)).sum() / S.n
    H = {j: fit(j) for j in (range(rmax + 1) if r is None else [r])}
    pen = (N + T) / (N * T) * np.log(N * T / (N + T))
    s2 = H[max(H)][4]
    ic = {j: np.log(h[4]) + j * pen for j, h in H.items()}
    r = min(ic, key=ic.get)
    b, L, F, E, l = H[r]
    e = E[S.id, S.t]
    h = dband(e, tau)
    f = kernel(e / h) / h
    fm = np.zeros((N, T))
    fm[S.id, S.t] = f
    Zx = Xc.copy()                                 # regressors after density weighted projection on the loadings and the factors
    LL, FF = L[:, 1:], F if unit else F[:, 1:]
    for _ in range(200):
        d = 0.
        if FF.shape[1]:
            G = np.einsum("nt,tk,tl->nkl", fm, FF, FF) + 1e-10 * np.eye(FF.shape[1])
            C = np.linalg.solve(G, np.einsum("nt,ntj,tk->nkj", fm, Zx, FF))
            U = np.einsum("nkj,tk->ntj", C, FF)
            Zx = Zx - U
            d = np.abs(U).max()
        if r:
            G = np.einsum("nt,nk,nl->tkl", fm, LL, LL) + 1e-10 * np.eye(r)
            C = np.linalg.solve(G, np.einsum("nt,ntj,nk->tkj", fm, Zx, LL))
            U = np.einsum("tkj,nk->ntj", C, LL)
            Zx = Zx - U
            d = max(d, np.abs(U).max())
        if d < 1e-8 * max(np.abs(Xc).max(), 1e-300):
            break
    Z = Zx[S.id, S.t]
    A = syminv((Z * f[:, None]).T @ Z)
    I = Z * (tau - (e < 0))[:, None] @ A
    V = meat(I, I, S.id, S.t, vce) if vce != "iid" else tau * (1 - tau) * A @ Z.T @ Z @ A
    return dict(tau=tau, b=b, V=V, r=r, ic=ic, L=L, F=F, e=e, loss=l, share=np.linalg.svd(L[:, 1:] @ F[:, 1:].T, compute_uv=False)[:r] ** 2 if r else [])


def nuclear(S, y, X, tau, lam=1., it=2000, tol=1e-6):
    """Nuclear norm penalised quantile regression: min sum rho(y - X b - L) + penalty * ||L||_*, by alternating directions. Its singular values tell the number of factors."""
    if not S.balanced:
        raise ModelError("The nuclear norm step needs a balanced panel.")
    N, T, k = S.N, S.T, X.shape[1]
    Y, Xc = y.reshape(N, T), X.reshape(N, T, k)
    pen = lam * (np.sqrt(N) + np.sqrt(T)) * np.sqrt(tau * (1 - tau))
    P = np.linalg.pinv(X)
    m = 1 / y.std()
    L, E, U, b = np.zeros((N, T)), np.zeros((N, T)), np.zeros((N, T)), np.zeros(k)
    c = 0.
    for i in range(it):
        A = Y - L - E + U / m
        c = A.mean()
        b = P @ (A - c).ravel()
        fit = Xc @ b + c
        W, s, Vt = np.linalg.svd(Y - fit - E + U / m, full_matrices=False)
        s = np.maximum(s - pen / m, 0)
        L = (W * s) @ Vt
        A = Y - fit - L + U / m
        E1 = np.where(A > tau / m, A - tau / m, np.where(A < -(1 - tau) / m, A + (1 - tau) / m, 0))
        R = Y - fit - L - E1
        U = U + m * R
        d = m * np.linalg.norm(E1 - E)
        E = E1
        if np.linalg.norm(R) < tol * np.linalg.norm(Y) and d < tol * np.sqrt(N * T) * 10:
            break
    return dict(b=b, L=L, s=s, rank=int((s > 1e-6 * max(s.max(), 1e-300)).sum()), pen=pen, c=c)
