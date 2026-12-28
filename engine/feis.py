"""Fixed effects with individual-specific constants and slopes (FEIS): estimator, average and unit-specific slopes,
artificial regression tests and bootstrapped Hausman tests against fixed and random effects.

Developed by Dr Merwan Roudane.
"""
import numpy as np
from scipy import stats
from .base import ModelError, syminv, indep
from .lin import Res, absorb, code, crude, gmean, gsum
from .static import Sub, random, within, fit_r2
from .tests import rchi, rf

MODELS = {"feis": "FEIS", "fe": "Fixed effects", "re": "Random effects"}
PAIRS = {"feis_fe": ("feis", "fe"), "feis_re": ("feis", "re"), "fe_re": ("fe", "re")}


def _own(Q, A, W):
    """Coefficients of A on the unit's own columns W, unit by unit, and what is left of A."""
    out, C, P, rk = np.empty_like(A), np.zeros((Q.N, W.shape[1], A.shape[1])), np.zeros((Q.N,) + (W.shape[1],) * 2), np.zeros(Q.N, int)
    c = np.r_[0, np.cumsum(Q.Ti)]
    for i in range(Q.N):
        s = slice(c[i], c[i + 1])
        w = W[s]
        d = np.sqrt((w ** 2).sum(0))
        d = np.where(d > 0, d, 1)
        U, v, Vt = np.linalg.svd(w / d, full_matrices=False)
        ok = v > 1e-9 * v.max()
        rk[i] = ok.sum()
        G = (Vt[ok].T / v[ok]) @ U[:, ok].T / d[:, None]
        C[i] = G @ A[s]
        P[i] = G @ G.T
        out[s] = A[s] - U[:, ok] @ (U[:, ok].T @ A[s])
        if rk[i] < W.shape[1]:
            C[i] = np.nan
    n0, n1 = np.sqrt((A ** 2).sum(0)), np.sqrt((out ** 2).sum(0))
    out[:, n1 < 1e-9 * np.where(n0 > 0, n0, 1)] = 0
    return out, C, P, rk


def fit(S, y, X, Z, names, znames, const=True, period=False, vce="cluster", cl=None):
    """y on X with a constant and slopes of Z that differ over the units (Wooldridge 2010, ch. 11; Bruederl and Ludwig 2015)."""
    q = Z.shape[1] + bool(const)
    if not q:
        raise ModelError("Choose a variable with unit-specific slopes, or keep the unit constants.")
    o = S.Ti[S.id] > q
    if not o.any() or len(np.unique(S.id[o])) < 3:
        raise ModelError(f"Every unit needs at least {q + 1} periods. Fewer than three units have that many.")
    Q = Sub(S, o)
    y, X, Z = y[o], X[o], Z[o]
    cl = None if cl is None else cl[o]
    D = np.eye(Q.T)[Q.t][:, 1:] if period else np.empty((Q.n, 0))
    XX = np.column_stack([X, D])
    nm = list(names) + [f"Period {t}" for t in Q.ts[1:]] if period else list(names)
    W = np.column_stack([Z, np.ones(Q.n)]) if const else Z
    M, C, G, rk = _own(Q, np.column_stack([y, XX]), W)
    # columns that the unit-specific part explains completely are left out
    kp = indep(M[:, 1:], 1e-8)
    if not [j for j in kp if j < len(names)]:
        raise ModelError("Nothing is left of the regressors after the unit-specific slopes are removed.")
    H = M[:, 1:][:, kp]
    A = syminv(H.T @ H)
    b = A @ H.T @ M[:, 0]
    e = M[:, 0] - H @ b
    d = Q.n - int(rk.sum()) - len(kp)
    if d < 1:
        raise ModelError("There are too few periods for the unit-specific slopes.")
    s2 = float(e @ e) / d
    g = Q.id
    if vce == "iid":
        V, df = A * s2, d
    else:
        if cl is not None:
            if (np.abs(cl - gmean(cl, Q.id)) > 1e-9 * (1 + np.abs(cl))).any():
                raise ModelError("The cluster variable must be constant within every unit.")
            g = np.unique(cl, return_inverse=True)[1]
        nc = g.max() + 1
        V, df = A @ crude(H * e[:, None], g) @ A * nc / (nc - 1) * (Q.n - 1) / (Q.n - (q + len(kp) - 1)), nc - 1
    k = [i for i, j in enumerate(kp) if j < len(names)]
    r = Res([nm[kp[i]] for i in k], b[k], V[np.ix_(k, k)], df, n=Q.n, N=Q.N, S=Q, e=e, s2=s2, sigma_e=np.sqrt(s2), rss=float(e @ e), dfr=d)
    r.dropped = [names[j] for j in range(len(names)) if j not in kp]
    r.out_units = S.N - Q.N
    r.r2w = 1 - r.rss / float(M[:, 0] @ M[:, 0])
    r.q, r.rank, r.znames, r.const, r.period = q, rk, list(znames), const, period
    r.y, r.X, r.Z, r.D, r.xnames = y, X, Z, D, list(names)
    r.yt, r.Xt = M[:, 0], M[:, 1:1 + X.shape[1]]
    r.vce, r.g = vce, g
    # slopes of every unit, with the sampling error that comes from its own rows and from the common coefficients
    J = C[:, :, 1:][:, :, kp]
    B = C[:, :, 0] - J @ b
    r.wnames = list(znames) + (["Constant"] if const else [])
    r.B = B
    r.Bse = np.sqrt(np.maximum(np.stack([np.diag(G[i]) * s2 + np.einsum("aj,jk,ak->a", J[i], V, J[i]) for i in range(Q.N)]), 0))
    r.Bse[~np.isfinite(B)] = np.nan
    r.Cx = C[:, :, 1:1 + X.shape[1]]
    ok = np.isfinite(B).all(1)
    n = ok.sum()
    if n > 2:
        a = B[ok].mean(0)
        psi = B[ok] - a - gsum(H * e[:, None], Q.id)[ok] @ A @ J[ok].mean(0).T
        nv = np.array([(np.diag(G[i]) * s2) for i in np.where(ok)[0]]).mean(0)
        r.ape = Res(r.wnames, a, psi.T @ psi / (n * (n - 1)), n - 1)
        r.spread = dict(sd=B[ok].std(0, ddof=1), noise=np.sqrt(nv), net=np.sqrt(np.maximum(B[ok].var(0, ddof=1) - nv, 0)), pos=(B[ok] > 0).mean(0),
                        sig=np.mean(np.abs(B[ok] / r.Bse[ok]) > stats.t.isf(.025, d), 0), units=int(n))
    else:
        r.ape, r.spread = None, None
    r.ue = y - X @ np.array([b[kp.index(j)] if j in kp else 0. for j in range(X.shape[1])])
    return r


def rivals(r, how="sa"):
    """Fixed and random effects on the rows of the FEIS model, with the slope variables as common regressors."""
    F = np.column_stack([r.X, r.Z, r.D])
    nm = r.xnames + r.znames + [f"Period {j}" for j in range(r.D.shape[1])]
    k = len(r.xnames) + len(r.znames)
    out = {}
    for m, f in (("fe", lambda: within(r.S, r.y, F, nm, "iid" if r.vce == "iid" else "cluster")), ("re", lambda: random(r.S, r.y, F, nm, "iid" if r.vce == "iid" else "cluster", how))):
        a = f()
        j = [i for i, n in enumerate(a.names) if i < k or n == "Constant"]
        b = Res([a.names[i] for i in j], a.b[j], a.V[np.ix_(j, j)], a.df if np.ndim(a.df) == 0 else np.asarray(a.df)[j], n=a.n, r2=a.r2, full=a)
        out[m] = b
    return out


# ------------------------------------------------------------------ artificial regression tests
def art(r, keep=None, how="sa"):
    """Regression form of the Hausman test for three pairs of models (Arellano 1993; Ruettenauer and Ludwig 2023)."""
    S = r.S
    base = np.column_stack([r.X, r.Z, r.D])
    bn = r.xnames + r.znames + [f"Period {j}" for j in range(r.D.shape[1])]
    pr = np.column_stack([r.X, r.D]) - _own(S, np.column_stack([r.X, r.D]), np.column_stack([r.Z, np.ones(S.n)]) if r.const else r.Z)[0]
    pn = [f"{a}: predicted by the unit's own slope" for a in r.xnames] + [f"Period {j}: predicted" for j in range(r.D.shape[1])]
    me = gmean(np.column_stack([r.X, r.Z, r.D]), S.id)
    mn = [f"{a}: unit mean" for a in r.xnames + r.znames] + [f"Period {j}: unit mean" for j in range(r.D.shape[1])]
    v = "iid" if r.vce == "iid" else "cluster"
    kx = list(r.xnames) if keep is None else [a for a in r.xnames if a in keep]
    T, reg, by = [], {}, {}
    for key, parts, tested, h0 in (("feis_fe", [(base, bn), (pr, pn), (me, mn)], [f"{a}: predicted by the unit's own slope" for a in kx], "Fixed effects are consistent: slopes are unrelated to the regressors"),
                                   ("feis_re", [(base, bn), (pr, pn)], [f"{a}: predicted by the unit's own slope" for a in kx], "Random effects are consistent"),
                                   ("fe_re", [(base, bn), (me, mn)], [f"{a}: unit mean" for a in (kx + r.znames if keep is None else kx)], "Random effects are consistent, given common slopes")):
        F, fn = np.column_stack([p for p, _ in parts]), [n for _, q in parts for n in q]
        c = [j - 1 for j in indep(np.column_stack([np.ones(S.n), F]), 1e-8) if j]     # the constant comes first: a unit mean that never varies is left out
        a = random(S, r.y, F[:, c], [fn[j] for j in c], v, how)
        i = [a.names.index(n) for n in tested if n in a.names and np.isfinite(a.b[a.names.index(n)])]
        lab = f"{MODELS[PAIRS[key][0]]} against {MODELS[PAIRS[key][1]].lower()}"
        reg[key] = a
        if not i:
            T.append(rchi(lab, np.nan, 0, h0, "no variation to test"))
            continue
        s, k = a.wald(i)[:2]
        T.append(rchi(lab, s, k, h0))
        by[key] = [(a.names[j].split(":")[0], a.b[j], a.se[j]) for j in i]
    return T, reg, by


def homogeneity(r):
    """F test that the unit-specific slopes are equal, constants free; valid with independent errors of equal variance."""
    F = np.column_stack([r.X, r.D, r.Z])
    a = absorb(np.column_stack([r.y, F]), [r.S.id]) if r.const else np.column_stack([r.y, F])
    kp = indep(a[:, 1:], 1e-8)
    e = a[:, 0] - a[:, 1:][:, kp] @ np.linalg.lstsq(a[:, 1:][:, kp], a[:, 0], rcond=None)[0]
    q = (r.S.n - len(kp) - (r.S.N if r.const else 0)) - r.dfr
    if q < 1:
        return []
    return [rf("All units share the same slopes", (float(e @ e) - r.rss) / q / r.s2, q, r.dfr, f"Common slopes of {', '.join(r.znames)}", "needs independent errors with equal variance")]


# ------------------------------------------------------------------ bootstrap over units
class Units:
    """Cross products of every unit, so that a resample of units only changes the weights."""

    def __init__(self, r):
        S = r.S
        self.S, self.nx, self.kx = S, len(r.xnames), len(r.znames)
        out = lambda a: np.stack([gsum(a * a[:, j:j + 1], S.id) for j in range(a.shape[1])], 2)
        XD = np.column_stack([r.X, r.D])
        M = _own(S, np.column_stack([XD, r.y]), np.column_stack([r.Z, np.ones(S.n)]) if r.const else r.Z)[0]
        self.sc1 = self.scale(M)
        self.C1 = out(M / self.sc1)
        F = np.column_stack([r.X, r.Z, r.D, r.y])
        m = gmean(F, S.id, False)
        D = F - m[S.id]
        D[:, np.sqrt((D ** 2).sum(0)) < 1e-9 * np.sqrt((F ** 2).sum(0))] = 0
        self.sc2 = self.scale(D)
        self.C2 = out(D / self.sc2)
        self.m = np.column_stack([m[:, :-1] / self.sc2[:-1], np.ones(S.N), m[:, -1] / self.sc2[-1]])

    @staticmethod
    def scale(a):
        s = np.sqrt((a ** 2).mean(0))
        return np.where(s > 0, s, 1)

    @staticmethod
    def solve(C):
        """Coefficients of the last column on the others, collinear columns set to missing."""
        A, c = C[:-1, :-1], C[:-1, -1]
        keep, L = [], np.zeros((0, 0))
        d = np.diag(A)
        for j in range(len(A)):
            if d[j] <= 1e-10 * max(d.max(), 1e-300):
                continue
            t = keep + [j]
            s = np.sqrt(d[t])
            if np.linalg.eigvalsh(A[np.ix_(t, t)] / np.outer(s, s))[0] > 1e-10:
                keep = t
        b = np.full(len(A), np.nan)
        if keep:
            b[keep] = np.linalg.solve(A[np.ix_(keep, keep)], c[keep])
        z = np.nan_to_num(b)
        return b, max(float(C[-1, -1] - 2 * z @ c + z @ A @ z), 0.), len(keep)

    def fits(self, w, re=True):
        """Coefficients of the three models with unit weights w."""
        nx = self.nx
        b, _, _ = self.solve(np.tensordot(w, self.C1, 1))
        out = {"feis": b[:nx] * self.sc1[-1] / self.sc1[:nx]}
        C = np.tensordot(w, self.C2, 1)
        f, rss, k = self.solve(C)
        s = self.sc2[-1] / self.sc2[:-1]
        out["fe"] = (f * s)[:nx + self.kx]
        if re:
            Ti = self.S.Ti
            N, n = w.sum(), w @ Ti
            se2 = rss / (n - N - k)
            _, rb, kb = self.solve((self.m * w[:, None]).T @ self.m)
            su2 = max(rb / (N - kb) - se2 / (N / (w / Ti).sum()), 0.) if N > kb else 0.
            c2 = se2 / (Ti * su2 + se2)
            G = np.zeros((len(f) + 2,) * 2)
            i = np.r_[np.arange(len(f)), len(f) + 1]
            G[np.ix_(i, i)] = C
            G += (self.m * (w * c2 * Ti)[:, None]).T @ self.m
            out["re"] = self.solve(G)[0][:nx + self.kx] * s[:nx + self.kx]
        return out


def bsht(r, reps=200, seed=1, keep=None, cb=None):
    """Hausman tests whose covariance matrix comes from resampling whole units."""
    U = Units(r)
    rng = np.random.default_rng(seed)
    N, nm = r.S.N, r.xnames + r.znames
    full = U.fits(np.ones(N))
    mz = gmean(np.column_stack([r.X, r.Z]), r.S.id, False)
    flat = [n for j, n in enumerate(nm) if mz[:, j].std() <= 1e-9 * max(np.abs(mz[:, j]).max(), 1e-300)]     # equal unit means, as for a trend in a balanced panel: nothing to compare
    B = {m: np.full((reps, len(v)), np.nan) for m, v in full.items()}
    for a in range(reps):
        w = np.bincount(rng.integers(0, N, N), minlength=N).astype(float)
        try:
            for m, v in U.fits(w).items():
                B[m][a] = v
        except np.linalg.LinAlgError:
            pass
        if cb and a % 20 == 19:
            cb((a + 1) / reps)
    T, by = [], {}
    for key, (p, q) in PAIRS.items():
        c = [j for j, n in enumerate(nm) if j < len(full[p]) and j < len(full[q]) and (keep is None or n in keep) and not (key == "fe_re" and n in flat) and np.isfinite(full[p][j]) and np.isfinite(full[q][j])]
        d = full[p][c] - full[q][c]
        E = B[p][:, c] - B[q][:, c]
        E = E[np.isfinite(E).all(1)]
        lab = f"{MODELS[p]} against {MODELS[q].lower()}"
        h0 = {"feis_fe": "Fixed effects are consistent: slopes are unrelated to the regressors", "feis_re": "Random effects are consistent", "fe_re": "Random effects are consistent, given common slopes"}[key]
        if not c or len(E) < len(c) + 5:
            T.append(rchi(lab, np.nan, 0, h0, "too few usable samples"))
            continue
        V = np.atleast_2d(np.cov(E.T))
        P = np.linalg.pinv(V, hermitian=True)
        h = float(d @ P @ d)
        z = E - d                                 # differences centred on the estimate: their distribution when the models agree
        ph = (1 + (np.einsum("ni,ij,nj->n", z, P, z) >= h).sum()) / (len(E) + 1)
        T.append(rchi(lab, h, len(c), h0) | {"boot": float(ph), "used": len(E)})
        by[key] = dict(names=[nm[j] for j in c], p=full[p][c], q=full[q][c], d=d, se=np.sqrt(np.diag(V)), E=E)
    return T, by, B
