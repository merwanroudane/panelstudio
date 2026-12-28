"""Dynamic panels: generalized method of moments for every combination of transformations, and its tests.

Developed by Dr Merwan Roudane.
"""
import numpy as np
from scipy import stats, optimize
from .base import ModelError, indep, syminv
from .lin import Res

MODELS = {"diff": "First differences", "fod": "Forward orthogonal deviations", "mdev": "Deviations from unit means", "mean": "Unit means", "level": "Levels"}
WEIGHTS = {"full": "Full error structure", "independent": "No covariance between levels and the transformed equation", "separate": "Independent errors in every equation", "identity": "Identity matrix"}


def lagc(a, k=1):
    """Lag along the periods of an N x T array."""
    if k == 0:
        return a.copy()
    r = np.full_like(a, np.nan)
    if k > 0:
        r[:, k:] = a[:, :-k]
    else:
        r[:, :k] = a[:, -k:]
    return r


class Panel:
    """N x T arrays of the variables, missing values kept."""

    def __init__(self, df, cols):
        d = df[["_id", "_t"] + list(dict.fromkeys(cols))]
        self.ids, i = np.unique(d["_id"], return_inverse=True)
        t = d["_t"].to_numpy(float).astype(int)
        self.t0 = t.min()
        self.N, self.T = len(self.ids), int(t.max() - t.min() + 1)
        self.ts = np.arange(self.T) + self.t0
        self.v = {}
        for c in dict.fromkeys(cols):
            a = np.full((self.N, self.T), np.nan)
            a[i, t - self.t0] = d[c].to_numpy(float)
            self.v[c] = a

    def __getitem__(self, c):
        return self.v[c]


def pull(Z, ok, model, scale=True):
    """D_i' Z_i: instruments of a transformed equation written on the level rows, so that moments are sums of pull(Z) x level error."""
    N, T, q = Z.shape
    Z = np.where(np.isfinite(Z), Z, 0.)
    A = np.zeros_like(Z)
    if model == "level":
        return Z * ok[..., None]
    if model == "diff":
        o = np.zeros_like(ok)
        o[:, 1:] = ok[:, 1:] & ok[:, :-1]
        W = Z * o[..., None]
        A += W
        A[:, :-1] -= W[:, 1:]
        return A
    if model == "mdev":
        n = ok.sum(1)
        c = (np.sqrt(n / np.maximum(n - 1, 1)) if scale else 1.) * (n > 1)
        W = Z * ok[..., None]
        return (W - (W.sum(1) / np.maximum(n, 1)[:, None])[:, None]) * (ok * c[:, None])[..., None]
    if model == "mean":
        n = ok.sum(1)
        W = (Z * ok[..., None]).sum(1) / (np.sqrt(np.maximum(n, 1)) if scale else np.maximum(n, 1))[:, None]
        return W[:, None] * ok[..., None]
    f = ok[:, ::-1].cumsum(1)[:, ::-1] - ok        # later observations
    c = (np.sqrt(f / (f + 1.)) if scale else f / (f + 1.)) * ok
    W = Z * c[..., None]
    S = (W / np.maximum(f, 1)[..., None]).cumsum(1)
    A = W.copy()
    A[:, 1:] -= S[:, :-1]
    return A * ok[..., None]


def backward(z, scale=True):
    """Deviation from the mean of the unit's own past (Hayakawa 2009)."""
    o = np.isfinite(z)
    a = np.where(o, z, 0.)
    n = o.cumsum(1) - o
    m = (a.cumsum(1) - a) / np.maximum(n, 1)
    return np.where(o & (n > 0), (a - m) * (np.sqrt(n / (n + 1.)) if scale else n / (n + 1.)), np.where(o, 0., np.nan))


def rows(ok, m):
    """Rows of a transformed equation."""
    use = ok.copy()
    if m == "diff":
        use[:, 1:] = ok[:, 1:] & ok[:, :-1]
        use[:, 0] = False
    elif m == "fod":
        use = ok & ((ok[:, ::-1].cumsum(1)[:, ::-1] - ok) > 0)
    return use


def forward(a, ok, m):
    """The transformation itself, on N x T x k arrays."""
    if m == "level":
        return a * ok[..., None]
    if m == "diff":
        r = np.zeros_like(a)
        r[:, 1:] = a[:, 1:] - a[:, :-1]
        return r * rows(ok, m)[..., None]
    w = a * ok[..., None]
    if m in ("mdev", "mean"):
        n = np.maximum(ok.sum(1), 1)[:, None, None]
        q = w.sum(1, keepdims=True) / n
        return (w - q) * np.sqrt(n / np.maximum(n - 1, 1)) * ok[..., None] if m == "mdev" else q * np.sqrt(n) * ok[..., None]
    f = (ok[:, ::-1].cumsum(1)[:, ::-1] - ok)[..., None]
    q = w[:, ::-1].cumsum(1)[:, ::-1] - w
    return (w - q / np.maximum(f, 1)) * np.sqrt(f / (f + 1.)) * rows(ok, m)[..., None]


def instruments(P, block, ok):
    """Instrument columns of one block. block: var (N x T), kind gmm or iv, lags (a, b), collapse, diff, model."""
    z = block["z"]
    if block.get("diff"):
        z = z - lagc(z)
    if block.get("bodev"):                         # means of the past within the sample of the model
        z = np.where(ok, z, np.nan)
    N, T = z.shape
    m = block["model"]
    use = rows(ok, m)
    cols, names = [], []
    a, b = block.get("lags", (0, 0))
    if block.get("kind") == "iid":                 # linear moments of Ahn and Schmidt (1995) under equal variances
        w = np.where(use & np.isfinite(z), z, 0.)
        for t in range(1, T):
            o = use[:, t] & use[:, t - 1]
            if o.any():
                c = np.zeros((N, T))
                c[o, t - 1], c[o, t] = w[o, t - 1], -w[o, t]
                cols.append(c)
                names.append(f"{block['name']}, equal variances, period {P.ts[t]}")
        return ([sum(cols)], [f"{block['name']}, equal variances"]) if block.get("collapse") and cols else (cols, names)
    b = T - 1 if b is None else min(b, T - 1)
    if block.get("kind", "gmm") == "iv":
        for l in range(a, b + 1):
            w = lagc(z, l) if not block.get("bodev") else backward(lagc(z, l), block.get("scale", True))
            if block.get("sum"):                   # the regressor in the form of its own equation
                w = np.where(np.isfinite(w), w, 0)
            cols.append(w)
            names.append(f"{block['name']}, lag {l}" if l else block["name"])
        return cols, names
    for l in range(a, b + 1):
        w = lagc(z, l) if not block.get("bodev") else backward(lagc(z, l), block.get("scale", True))
        if block.get("collapse"):
            cols.append(w)
            names.append(f"{block['name']}, lag {l}")
        else:
            for t in range(T):
                if (np.isfinite(w[:, t]) & use[:, t]).any():
                    c = np.zeros((N, T))
                    c[:, t] = w[:, t]
                    cols.append(c)
                    names.append(f"{block['name']}, lag {l}, period {P.ts[t]}")
    return cols, names


class System:
    """Moments sum_i A_i'(y_i - X_i b) with A the instruments pulled back to levels."""

    def __init__(self, P, y, X, names, blocks, ratio=0., weights="full", pca=None, cluster=None, scale=True):
        self.P, self.names, self.scale = P, list(names), scale
        ok = np.isfinite(y)
        for x in X:
            ok &= np.isfinite(x)
        if any(b["model"] != "level" for b in blocks):
            ok &= ok.sum(1)[:, None] > 1
        if not ok.any():
            raise ModelError("No observation is complete once the lags are built.")
        self.ok = ok
        self.y = np.where(ok, y, 0.)
        self.X = np.where(ok[..., None], np.stack(X, -1), 0.)
        A, nm, own, raw = [], [], [], []
        eqs = list(dict.fromkeys(b["model"] for b in blocks))
        for j, b in enumerate(blocks):
            c, n = instruments(P, dict(b, scale=scale), ok)
            if not c:
                continue
            c = np.stack(c, -1)
            Q = pull(c, ok, b["model"], scale)
            nz = np.abs(Q).max((0, 1)) > 1e-12 * max(np.abs(Q).max(), 1e-300)
            if b["model"] != "level":              # a variable constant over time leaves only rounding noise
                nz &= np.sqrt((Q ** 2).sum((0, 1))) > 1e-8 * np.sqrt(np.nansum(c ** 2, (0, 1)))
            A.append(Q[..., nz])
            raw.append((b["model"], np.where(np.isfinite(c[..., nz]), c[..., nz], 0.) * rows(ok, b["model"])[..., None]))
            nm += [v for v, a in zip(n, nz) if a]
            own += [j] * int(nz.sum())
        if not A:
            raise ModelError("There are no instruments.")
        A, own = np.concatenate(A, -1), np.array(own)
        L = A.shape[-1]
        if L > 1500:
            raise ModelError(f"There are {L} instruments. Collapse them or limit the lags.")
        em = np.array([blocks[j]["model"] for j in own])
        self.eqs, self.raw = eqs, {}
        for m in eqs:                              # instruments as they enter each equation
            Q = np.concatenate([r if e == m else np.zeros_like(r) for e, r in raw], -1)
            self.raw[m] = Q[rows(ok, m)]
        self.pca = None
        a1 = A.sum(1)
        if weights == "identity":
            H0 = np.eye(L)
        elif weights == "separate":
            H0 = sum(Q.T @ Q for Q in self.raw.values()) + ratio * a1.T @ a1
        else:
            H0 = np.einsum("nti,ntj->ij", A, A) + ratio * a1.T @ a1
            if weights == "independent":
                lv = np.isin(em, ["level", "mean"])
                H0 = H0 * (lv[:, None] == lv)
        if pca is not None:                        # principal components of the lagged instruments (Mehrhoff 2009)
            s = np.array([blocks[j].get("kind", "gmm") == "gmm" for j in own])
            if s.sum() < 2:
                raise ModelError("Principal components need at least two lagged instruments.")
            Z = np.concatenate([Q[:, s] for Q in self.raw.values()])
            C = np.corrcoef(Z.T)
            w, V = np.linalg.eigh(C)
            w, V = w[::-1], V[:, ::-1]
            low = lambda B: float((np.tril(B, -1) ** 2).sum())
            Ci = np.linalg.pinv(C, hermitian=True, rcond=1e-11)
            dg = np.sqrt(np.maximum(np.diag(Ci), 1e-300))
            nc = min(pca, int((w > 1e-9).sum())) if pca else max(int((w > .999999).sum()), len(names) - int((~s).sum()))
            self.pca = dict(values=w, n=nc, of=int(s.sum()), kmo=1 / (1 + low(Ci / np.outer(dg, dg)) / low(C)), share=float(w[:nc].sum() / len(w)), names=[v for v, a in zip(nm, s) if a], vectors=V[:, :nc])
            R = np.zeros((L, nc + int((~s).sum())))
            R[s, :nc] = V[:, :nc]
            R[np.where(~s)[0], nc + np.arange(int((~s).sum()))] = 1
            A, H0 = A @ R, R.T @ H0 @ R
            self.raw = {m: Q @ R for m, Q in self.raw.items()}
            blocks = list(blocks) + [dict(name="Principal components", model=next((m for m in eqs if m != "level"), "level"), kind="gmm")]
            nm = [f"Component {i + 1}" for i in range(nc)] + [v for v, a in zip(nm, s) if not a]
            own = np.r_[np.full(nc, len(blocks) - 1), own[~s]]
            L = A.shape[-1]
        F = A.reshape(-1, L)
        sd = np.sqrt((F ** 2).sum(0))
        kp = _chol((F / sd).T @ (F / sd))
        self.A, self.nm, self.own, self.H = A[..., kp], [nm[i] for i in kp], own[kp], H0[np.ix_(kp, kp)]
        self.raw = {m: Q[:, kp] for m, Q in self.raw.items()}
        self.blocks, self.dropped = blocks, L - len(kp)
        self.L, self.k = len(kp), len(names)
        self.units = np.where(ok.any(1))[0]
        self.N, self.n = len(self.units), int(ok.sum())
        if self.L < self.k:
            raise ModelError(f"There are {self.L} independent instruments for {self.k} coefficients.")
        self.G = np.einsum("nti,ntk->ik", self.A, self.X)
        self.gy = np.einsum("nti,nt->i", self.A, self.y)
        self.cl = None
        if cluster is not None:                    # groups of whole units
            q = np.array([next((v for v, o in zip(a, b) if o and v == v), np.nan) for a, b in zip(cluster, ok)], float)
            u = self.units
            if any(len(set(a[o & np.isfinite(a)])) > 1 for a, o in zip(cluster[u], ok[u])):
                raise ModelError("The cluster variable must be constant within each unit.")
            if not np.isfinite(q[u]).all():
                raise ModelError("The cluster variable is missing for some units.")
            v, i = np.unique(q[u], return_inverse=True)
            if len(v) < 3:
                raise ModelError("There are fewer than three clusters.")
            self.cl = np.full(P.N, len(v))
            self.cl[u] = i
        self.C = self.N if self.cl is None else int(self.cl[self.units].max() + 1)
        self.Gi = self.grp(np.einsum("nti,ntk->nik", self.A, self.X))
        self.gyi = self.grp(np.einsum("nti,nt->ni", self.A, self.y))

    def grp(self, a):
        """Sum the contributions of the units over the clusters."""
        if self.cl is None:
            return a
        r = np.zeros((self.C + 1,) + a.shape[1:])
        np.add.at(r, self.cl, a)
        return r[:self.C]

    def g(self, b):
        return self.gyi - self.Gi @ b

    def e(self, b):
        return self.y - self.X @ b


def _chol(H, tol=1e-10):
    """Columns kept by a pivot-free elimination of a correlation matrix."""
    M = H.copy()
    n = len(M)
    kp = []
    for j in range(n):
        if M[j, j] > tol:
            kp.append(j)
            M[j:, j:] -= np.outer(M[j:, j], M[j, j:]) / M[j, j]
    return kp


def ginv(S):
    """Inverse of a weighting matrix; generalized when it has reduced rank."""
    d = np.sqrt(np.maximum(np.diag(S), 1e-300))
    w, Q = np.linalg.eigh(S / np.outer(d, d))
    o = w > max(w.max(), 0) * 1e-10
    B = Q[:, o] / d[:, None]
    return (B / w[o]) @ B.T, int(o.sum())


def solve(M, W):
    A = M.G.T @ W @ M.G
    d = np.sqrt(np.diag(A))
    if np.linalg.cond(A / np.outer(d, d)) > 1e13:
        raise ModelError("The instruments do not identify all the coefficients.")
    V = np.linalg.inv(A / np.outer(d, d)) / np.outer(d, d)
    return V @ (M.G.T @ W @ M.gy), V


def gmm(M, steps="two", vce="wc", small=False, center=False, nl=None, maxit=100, tol=1e-9, cb=None):
    """steps: one, two, iter or cue. vce: iid, robust, wc (Windmeijer 2005), dc (Hwang, Kang and Lee 2022). nl: extra nonlinear moments."""
    if nl:
        return _nonlinear(M, nl, steps, small, cb)
    w = M.grp(M.ok.sum(1).astype(float))[:, None]  # centred moments: each unit's mean in proportion to its rows
    w = (w > 0) / M.C if not M.scale else w / w.sum()
    mid = (lambda a: a - w * a.sum(0)) if center else (lambda a: a)
    S = lambda b: (lambda g: g.T @ g)(mid(M.g(b)))
    W1, _ = ginv(M.H)
    b1, V1 = solve(M, W1)
    g1 = M.g(b1)
    S1 = S(b1)
    N = M.C
    inf1 = g1 @ W1 @ M.G @ V1

    def dc1():                                     # one step: sampling error of the moments' slope and of the first weights
        q = W1 @ g1.sum(0)
        h = M.grp(np.einsum("nti,nt->ni", M.A, np.einsum("nti,i->nt", M.A, q)))
        return (g1 @ W1 @ M.G + np.einsum("nik,i->nk", M.Gi, q) - h @ W1 @ M.G) @ V1
    r = None
    s2, neff = sigma2(M, b1)
    hist = [b1]
    if steps == "one":
        b, W, g = b1, W1, g1
        psi = inf1
        if vce == "iid":
            V = V1 * s2
        elif vce == "dc":
            psi = dc1()
            V = psi.T @ psi
        else:
            V = psi.T @ psi
        W2, rk = ginv(S1)
        J = float(g.sum(0) @ W1 @ g.sum(0)) / s2
        H = np.nan
        if rk >= M.k:
            b2, _ = solve(M, W2)
            gg = M.g(b2).sum(0)
            H = float(gg @ W2 @ gg)
    else:
        W, rk = ginv(S1)
        if rk < M.k:
            raise ModelError(f"The {N} clusters are too few for {M.k} coefficients with more than one step. Use one step or cluster by unit.")
        b, V2 = solve(M, W)
        bp, gp, infp = b1, g1, inf1
        hist.append(b)
        if steps == "iter":
            for it in range(maxit):
                bp, gp = b, M.g(b)
                W, rk = ginv(S(b))
                b, V2 = solve(M, W)
                hist.append(b)
                if np.abs(b - bp).max() < tol * (1 + np.abs(b).max()):
                    break
        elif steps == "cue":
            sc = np.sqrt(np.diag(V2))
            f = lambda v: (lambda q: float(q @ ginv(S(v * sc))[0] @ q))(M.gy - M.G @ (v * sc))
            o = optimize.minimize(f, b / sc, method="BFGS", options=dict(gtol=1e-7, maxiter=400))
            o = optimize.minimize(f, o.x, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=300 * M.k))
            b = o.x * sc
            bp, gp = b, M.g(b)
            W, rk = ginv(S(b))
            V2 = np.linalg.inv(M.G.T @ W @ M.G)
        g = M.g(b)
        gb = W @ g.sum(0)
        J = float(M.g(b1).sum(0) @ W1 @ M.g(b1).sum(0)) / s2
        H = float(g.sum(0) @ gb)
        psi = g @ W @ M.G @ V2
        if steps == "cue":                         # curvature of the objective (Newey and Windmeijer 2009)
            f = lambda b: (lambda q: .5 * float(q @ ginv(S(b))[0] @ q))(M.gy - M.G @ b)
            h = 1e-4 * np.sqrt(np.diag(V2)) * 30
            I = np.diag(h)
            Hs = np.array([[f(b + I[i] + I[j]) - f(b + I[i] - I[j]) - f(b - I[i] + I[j]) + f(b - I[i] - I[j]) for j in range(M.k)] for i in range(M.k)]) / 4 / np.outer(h, h)
            Gt = M.G - np.column_stack([gp.T @ (M.Gi[:, :, k] @ gb) for k in range(M.k)])
            Hi = np.linalg.inv(Hs)
            V = Hi @ (Gt.T @ W @ Gt) @ Hi if vce in ("wc", "dc") and np.linalg.eigvalsh(Hs).min() > 0 else V2
        elif vce in ("wc", "dc"):
            # derivative of the estimator with respect to the coefficients behind the weights
            gc = mid(gp)
            h1 = gc @ gb
            D = np.zeros((M.k, M.k))
            for k in range(M.k):
                q = mid(M.Gi[:, :, k])
                D[:, k] = V2 @ M.G.T @ W @ (q.T @ h1 + gc.T @ (q @ gb))
            if vce == "wc":
                base = inf1 if steps == "two" else None
                if steps == "two":
                    V = V2 + D @ V2 + V2 @ D.T + D @ (inf1.T @ inf1) @ D.T
                    psi = psi + inf1 @ D.T
                else:
                    F = np.linalg.inv(np.eye(M.k) - D)
                    V = F @ V2 @ F.T
                    psi = psi @ F.T
            else:
                p1 = dc1()
                p2 = (g @ W @ M.G + np.einsum("nik,i->nk", M.Gi, gb) - h1[:, None] * (gp @ W @ M.G)) @ V2
                psi = p2 + p1 @ D.T if steps == "two" else p2 @ np.linalg.inv(np.eye(M.k) - D).T
                V = psi.T @ psi
        else:
            V = V2 if vce == "iid" else (psi.T @ psi)
    df = np.inf
    if small:
        V, df = V * N / (N - 1) * (M.n - 1) / (M.n - M.k), N - 1
    r = Res(M.names, b, V, df, n=M.n, dropped=[], N=M.N, L=M.L, W=W, J=J, H=H, C=M.C, rk=rk, q=rk - M.k, M=M, psi=psi, steps=steps, vce=vce, s2=s2, hist=np.array(hist))
    r.e = np.where(M.ok, M.e(b), np.nan)
    r.nl = None
    r.S = S
    return r


def sigma2(M, b):
    """Variance of the idiosyncratic error from differences (or from levels when only levels are used)."""
    e = np.where(M.ok, M.e(b), np.nan)
    if any(x["model"] != "level" for x in M.blocks):
        d = (e - lagc(e))
        o = np.isfinite(d)
        return float(np.nansum(d ** 2)) / 2 / max(o.sum(), 1), int(o.sum())
    return float(np.nansum(e ** 2)) / (M.n - M.k), M.n


def quad(M, kind, lag=1):
    """Nonlinear moments as products (sum P e)(sum Q e + D): lists of (P, Q, D, name).

    noserial and iid: Ahn and Schmidt (1995); predetermined: Chudik and Pesaran (2022).
    """
    ok = M.ok
    N, T = ok.shape
    last = T - 1 - np.argmax(ok[:, ::-1], 1)
    out, z = [], np.zeros(N)
    if kind == "iid":                              # the mean error is uncorrelated with every change
        n = np.maximum(ok.sum(1), 1)
        n = np.sqrt(n) if M.scale else n
        for t in range(1, T):
            o = ok[:, t] & ok[:, t - 1]
            if o.any():
                P, Q = np.where(o[:, None], ok / n[:, None], 0.), np.zeros((N, T))
                Q[o, t], Q[o, t - 1] = 1, -1
                out.append((P, Q, z, f"Mean error x change in {M.P.ts[t]}"))
        return out
    if kind == "predetermined":
        dy = np.nan_to_num(M.X[:, :, 0] - np.nan_to_num(lagc(M.X[:, :, 0])))
        for t in range(1, T - 1):
            o = ok[:, t] & ok[:, t - 1] & ok[:, t + 1]
            if o.any():
                P, Q = np.zeros((N, T)), np.zeros((N, T))
                P[o, t], P[o, t - 1] = 1, -1       # change at t against the change at t, the next one and the lagged outcome's
                Q[o, t + 1], Q[o, t - 1] = 1, -1
                out.append((P, Q, np.where(o, dy[:, t], 0.), f"Predetermined, change in {M.P.ts[t]}"))
        return out
    for t in range(1, T):                          # the level error of the last period is uncorrelated with earlier changes
        o = ok[:, t] & ok[:, t - 1] & (last >= t + lag)
        if o.any():
            P, Q = np.zeros((N, T)), np.zeros((N, T))
            P[np.where(o)[0], last[o]] = 1
            Q[o, t], Q[o, t - 1] = 1, -1
            out.append((P, Q, z, f"Last period x change in {M.P.ts[t]}"))
    return out


def _nonlinear(M, nl, steps, small, cb=None):
    q = quad(M, nl["kind"], nl.get("lag", 1))
    if not q:
        raise ModelError("The panel is too short for the nonlinear moments.")
    if nl.get("collapse"):
        half = {}
        for P, Q, D, n in q:
            half.setdefault(n.split(" x ")[0].split(",")[0], []).append((P, Q, D))
        q = [(v, k + " x changes, collapsed") for k, v in half.items()]
    else:
        q = [([(P, Q, D)], n) for P, Q, D, n in q]

    def mom(b):
        e = M.e(b)
        gi, Gi = [], []
        for L, _ in q:
            a = np.zeros(len(e))
            d = np.zeros((len(e), M.k))
            for P, Q, D in L:
                p, r = (P * e).sum(1), (Q * e).sum(1) + D
                a = a + p * r
                d = d - np.einsum("nt,ntk->nk", P, M.X) * r[:, None] - np.einsum("nt,ntk->nk", Q, M.X) * p[:, None]
            gi.append(M.grp(a)), Gi.append(M.grp(d))
        return np.column_stack([M.g(b)] + gi), np.concatenate([-M.Gi, np.stack(Gi, 1)], 1)
    r0 = gmm(M, "one", "robust")                   # the nonlinear moments enter from the second step on
    b = r0.b
    gi, _ = mom(b)
    W, rk = ginv(gi.T @ gi)

    def newton(b, W):
        f = lambda b: (lambda g: float(g @ W @ g))(mom(b)[0].sum(0))
        F = f(b)
        for _ in range(200):
            gi, Gi = mom(b)
            G, g = Gi.sum(0), gi.sum(0)
            s = -np.linalg.solve(G.T @ W @ G, G.T @ W @ g)
            h = 1.
            while f(b + h * s) > F and h > 1e-8:
                h /= 2
            n = b + h * s
            nF = f(n)
            done = np.abs(n - b).max() < 1e-10 * (1 + np.abs(b).max())
            b, F = (n, nF) if nF <= F else (b, F)
            if done or h <= 1e-8:
                break
        return b
    hist = [b]
    for it in range(1 if steps in ("one", "two") else 200):
        o, b = b, newton(b, W)
        hist.append(b)
        gi, _ = mom(b)
        if steps in ("one", "two") or np.abs(b - o).max() < 1e-9 * (1 + np.abs(b).max()):
            break
        W, rk = ginv(gi.T @ gi)
    gi, Gi = mom(b)
    G = Gi.sum(0)
    gb = W @ gi.sum(0)
    C2 = np.zeros((M.k, M.k))                      # curvature of the nonlinear moments
    for j, (L, _) in enumerate(q):
        for P, Q, _ in L:
            a, c = np.einsum("nt,ntk->nk", P, M.X), np.einsum("nt,ntk->nk", Q, M.X)
            C2 += gb[M.L + j] * (a.T @ c + c.T @ a)
    B0 = G.T @ W @ G
    Hi = np.linalg.inv(B0 + C2) if np.linalg.eigvalsh(B0 + C2).min() > 0 else np.linalg.inv(B0)
    V = Hi @ B0 @ Hi
    psi = -gi @ W @ G @ Hi
    gp, Gp = mom(hist[-2]) if steps in ("one", "two") else (gi, Gi)
    gb = W @ gi.sum(0)                             # correction for the estimated weights
    h1 = gp @ gb
    D = np.column_stack([Hi @ G.T @ W @ (Gp[:, :, k].T @ h1 + gp.T @ (Gp[:, :, k] @ gb)) for k in range(M.k)])
    if steps in ("one", "two"):
        V, psi = V + D @ Hi + Hi @ D.T + D @ r0.V @ D.T, psi + r0.psi @ D.T
    else:
        F = np.linalg.inv(np.eye(M.k) - D)
        V, psi = F @ V @ F.T, psi @ F.T
    H = float(gi.sum(0) @ W @ gi.sum(0))
    df = np.inf
    if small:
        V, df = V * M.C / (M.C - 1) * (M.n - 1) / (M.n - M.k), M.C - 1
    r = Res(M.names, b, V, df, n=M.n, dropped=[], N=M.N, L=M.L + len(q), W=W, J=np.nan, H=H, C=M.C, rk=rk, q=rk - M.k, M=M, psi=psi, steps=steps, vce="robust", s2=r0.s2, hist=np.array(hist))
    r.e = np.where(M.ok, M.e(b), np.nan)
    r.nl = [n for _, n in q]
    return r


# ----------------------------------------------------------------- tests
def abond(r, orders=(1, 2), of="diff"):
    """Arellano and Bond (1991) tests of autocorrelation in the differenced (or level) errors, with the estimation error of the coefficients."""
    X = np.where(r.M.ok[..., None], r.M.X, np.nan)
    e = r.e
    if of == "diff":
        e, X = e - lagc(e), X - np.stack([lagc(X[..., k]) for k in range(X.shape[-1])], -1)
    out = []
    for m in orders:
        w = lagc(e, m)
        o = np.isfinite(w) & np.isfinite(e)
        if not o.any():
            out.append((m, np.nan, np.nan))
            continue
        c = np.where(o, w, 0) * np.where(o, e, 0)
        d = np.einsum("nt,ntk->k", np.where(o, w, 0), np.where(o[..., None], X, 0))
        ri = r.M.grp(c.sum(1))
        v = float(ri @ ri) - 2 * float(d @ (r.psi.T @ ri)) + float(d @ (r.V if r.vce != "iid" else r.psi.T @ r.psi) @ d)
        z = ri.sum() / np.sqrt(v) if v > 0 else np.nan
        out.append((m, z, 2 * stats.norm.sf(abs(z))))
    return out


def overid(r):
    q = r.q
    H2 = np.nan
    if not r.nl and r.steps not in ("one", "cue"):  # weights updated once more
        g = r.M.g(r.b).sum(0)
        H2 = float(g @ ginv(r.S(r.b))[0] @ g)
    return dict(Updated=(H2, q, float(stats.chi2.sf(H2, q)) if q > 0 and np.isfinite(H2) else np.nan), Hansen=(r.H, q, float(stats.chi2.sf(r.H, q)) if q > 0 and np.isfinite(r.H) else np.nan), Sargan=(r.J, q, float(stats.chi2.sf(r.J, q)) if q > 0 and np.isfinite(r.J) else np.nan))


def diffhansen(r, groups=None):
    """Difference-in-Hansen tests for subsets of instruments, weights taken from the full model."""
    M = r.M
    if r.nl:
        return []
    S = np.linalg.pinv(r.W, hermitian=True) if r.steps != "one" else (lambda g: g.T @ g)(M.g(r.b))
    if groups is None:
        groups = [(f"{b['name']} ({MODELS[b['model']].lower()})", M.own == j) for j, b in enumerate(M.blocks) if (M.own == j).any()]
        for m in dict.fromkeys(b["model"] for b in M.blocks):
            s = np.isin(M.own, [j for j, b in enumerate(M.blocks) if b["model"] == m])
            if 0 < s.sum() < M.L:
                groups.append((f"All instruments for the equation in {MODELS[m].lower()}", s))
    out = []
    for n, s in groups:
        k = ~s
        if k.sum() < M.k:
            out.append((n, int(s.sum()), np.nan, None, np.nan, np.nan, None, np.nan))
            continue
        W, rk = ginv(S[np.ix_(k, k)])
        G, gy = M.G[k], M.gy[k]
        try:
            b = np.linalg.solve(G.T @ W @ G, G.T @ W @ gy)
        except np.linalg.LinAlgError:
            continue
        g = gy - G @ b
        J = float(g @ W @ g)
        q = rk - M.k
        d, dq = r.H - J, r.q - q
        out.append((n, int(s.sum()), J, q, float(stats.chi2.sf(J, q)) if q > 0 else np.nan, d, dq, float(stats.chi2.sf(max(d, 0), dq)) if dq > 0 else np.nan))
    return out


def meanstat(r):
    """Lagrange multiplier test of mean stationarity (Magazzini and Calzolari 2020): system GMM needs the effects to be uncorrelated with the first differences.
    Each lagged difference used in the equation in levels gets free moments, which follow the recursion of the model over time."""
    M = r.M
    lv = [j for j, b in enumerate(M.blocks) if b["model"] == "level" and b.get("diff") and b.get("kind", "gmm") == "gmm" and (M.own == j).any()]
    if not lv:
        raise ModelError("the test needs system GMM, with lagged differences as instruments in the equation in levels.")
    if M.pca:
        raise ModelError("the test needs the instruments themselves, not their principal components.")
    if r.steps == "one" or r.nl:
        raise ModelError("the test needs a linear model with two or more steps.")
    y = M.yname
    if y not in [M.blocks[j]["var"] for j in lv]:
        raise ModelError("the lagged differences of the outcome are not among the instruments of the equation in levels.")
    T = M.ok.shape[1]
    lag = lambda n, v: next((k for k in range(T) if lagged(v, k) == n), None)
    use = []                                       # column, variable, period of the difference, share of the units
    for j in lv:
        b = M.blocks[j]
        z = b["z"] - lagc(b["z"])
        lo, hi = b["lags"]
        for l in range(lo, (T - 1 if hi is None else min(hi, T - 1)) + 1):
            n = (np.isfinite(lagc(z, l)) & M.ok).sum(0)
            for c in np.where(M.own == j)[0]:
                a = f"{b['name']}, lag {l}"
                for t in range(l, T):
                    if n[t] and M.nm[c] == (a if b.get("collapse") else f"{a}, period {M.P.ts[t]}"):
                        use.append((c, b["var"], t - l, n[t]))
    rho = {lag(n, y): float(v) for n, v in zip(M.names, r.b) if lag(n, y)}
    p = max(rho)
    xv = [v for v in dict.fromkeys(b for _, b, _, _ in use) if v != y]
    beta = {v: {lag(n, v): float(c) for n, c in zip(M.names, r.b) if lag(n, v) is not None} for v in xv}
    par = {("y", s): i for i, s in enumerate(range(min(s for _, v, s, _ in use if v == y), T)[:p])}
    for v, s in sorted({(v, s) for _, v, s, _ in use if v != y}):
        par[v, s] = len(par)
    unit = np.eye(len(par))
    s0, psi = min(s for k, s in par if k == "y"), {}
    for s in range(s0, T):
        if ("y", s) in par:
            psi[s] = unit[par["y", s]]
        else:
            psi[s] = sum(a * psi.get(s - k, 0) for k, a in rho.items()) + sum((a * unit[par[v, s - k]] for v in xv for k, a in beta[v].items() if (v, s - k) in par), np.zeros(len(par)))
    D = np.zeros((M.L, len(par)))
    for c, v, s, n in use:
        D[c] += n * (psi[s] if v == y else unit[par[v, s]])
    sc = lambda A: A / np.maximum(np.sqrt((A ** 2).sum(0)), 1e-300)
    F = np.linalg.cholesky(r.W + 1e-14 * np.trace(r.W) / M.L * np.eye(M.L)).T
    A = F @ np.c_[sc(M.G), sc(D)]
    U, w, _ = np.linalg.svd(sc(A), full_matrices=False)
    k = int((w > 1e-7 * w[0]).sum())
    g = F @ (M.gy - M.G @ r.b)
    st = float(((U[:, :k].T @ g) ** 2).sum())
    df = k - M.k
    return dict(stat=st, df=df, p=float(stats.chi2.sf(st, df)) if df > 0 else np.nan, vars=[y] + xv, exact=not any(M.blocks[j].get("collapse") for j in lv))


def mmsc(r, by="units", hq=1.01):
    """Model and moment selection criteria of Andrews and Lu (2001)."""
    N = {"units": r.N, "clusters": r.C, "obs": r.n}[by]
    return dict(AIC=r.H - 2 * r.q, BIC=r.H - r.q * np.log(N), HQIC=r.H - 2 * hq * r.q * np.log(np.log(N)))


def hausman(a, b, names=None, nested=True):
    """Generalized Hausman test of two GMM estimates, neither of which has to be efficient (White 1982)."""
    nm = names or [n for n in a.names if n in b.names and n != "Constant" and not n.startswith("Period ")]
    i, j = [a.names.index(n) for n in nm], [b.names.index(n) for n in nm]
    if len(a.psi) != len(b.psi):
        raise ModelError("The two models use different units.")
    d = a.b[i] - b.b[j]
    p = a.psi[:, i] - b.psi[:, j]
    C = len(p) if a.M.cl is not None else a.N
    W, rk = ginv(p.T @ p)
    q = min(len(nm), abs(a.q - b.q)) if nested and a.q != b.q else len(nm)
    st = float(d @ W @ d)
    return st, q, float(stats.chi2.sf(st, q))


def nested(a, b):
    """Difference of two Hansen statistics, for models whose moments are nested."""
    if a.q == b.q:
        raise ModelError("The two models have the same number of overidentifying restrictions.")
    a, b = (a, b) if a.q > b.q else (b, a)
    d, q = a.H - b.H, a.q - b.q
    return d, q, float(stats.chi2.sf(max(d, 0), q))


def strength(r):
    """First stage of each equation: does the set of instruments move the transformed regressors? Clustered by unit."""
    from . import iv
    from .lin import Sample
    import pandas as pd
    M, out = r.M, []
    i, t = np.indices(M.ok.shape)
    for m in M.eqs:
        if m == "mean":
            continue
        o = rows(M.ok, m)
        X, y = forward(M.X, M.ok, m)[o], forward(M.y[..., None], M.ok, m)[o][:, 0]
        Z = M.raw[m]
        nz = np.abs(Z).max(0) > 0
        Z = Z[:, nz]
        k = [j for j in range(X.shape[1]) if X[:, j].std() > 1e-9 * max(np.abs(X[:, j]).max(), 1e-300)]
        fit = lambda a: a - Z @ np.linalg.lstsq(Z, a, rcond=None)[0]
        ex = [j for j in k if ((fit(X[:, j])) ** 2).sum() < 1e-12 * (X[:, j] ** 2).sum()]       # its own instrument
        en = [j for j in k if j not in ex and not M.names[j].startswith("Period ")]
        if not en:
            continue
        d = pd.DataFrame({"_id": i[o], "_t": t[o], "y": y})
        S = Sample(d, ["y"])
        u = np.lexsort((d["_t"], d["_id"]))
        try:
            D = iv.Data(S, y[u], X[u][:, en], X[u][:, ex], Z[u], "pool", ([M.names[j] for j in en], [M.names[j] for j in ex], [v for v, a in zip(M.nm, nz) if a]))
            if len(D.nz) > .9 * M.C:
                raise ModelError(f"{len(D.nz)} instruments for {M.C} units.")
            f, q = iv.first(D, "cluster"), iv.kp(D, "cluster")
        except (ModelError, np.linalg.LinAlgError) as e:
            out.append(dict(eq=MODELS[m], error=str(e)))
            continue
        out.append(dict(eq=MODELS[m], L=len(D.nz), kp=q["F"], lm=q["lm"], df=q["df"], lmp=q["lmp"], cd=q["cd"], first=[(a["name"], a["F"][0], a["pF"], a["r2"], a["shea"], (a.get("sw") or (np.nan, 0, 0, np.nan))[0]) for a in f]))
    return out


def parts(r):
    """Unit effects and idiosyncratic errors: mean residual of the unit, and the rest."""
    u = np.nanmean(np.where(np.isfinite(r.e).any(1)[:, None], r.e, 0), 1)
    return np.where(np.isfinite(r.e).any(1), u, np.nan), r.e - u[:, None]


def underid(r):
    """Test that the moments identify the coefficients: cluster-robust rank test of Kleibergen and Paap (2006) on the cross moments."""
    M = r.M
    A, X = M.A[M.ok], M.X[M.ok]
    n, m, L = len(A), M.k, M.L
    if L > M.C:
        return None
    Qz, Qx = A.T @ A, X.T @ X
    dz, dx = np.sqrt(np.diag(Qz)), np.sqrt(np.diag(Qx))
    iz, ix = np.linalg.inv(np.linalg.cholesky(Qz / np.outer(dz, dz))) / dz, np.linalg.inv(np.linalg.cholesky(Qx / np.outer(dx, dx))) / dx
    U, s, Vt = np.linalg.svd(iz @ M.G @ ix.T, full_matrices=True)
    V, K = Vt.T, m - 1
    u22, v22 = U[K:, K:], V[K:, K:]
    h = lambda B: (lambda w, q: q @ np.diag(np.sqrt(np.maximum(w, 0))) @ q.T)(*np.linalg.eigh(B @ B.T))
    a = U[:, K:] @ np.linalg.inv(u22) @ h(u22)
    b = (h(v22) @ np.linalg.inv(v22.T) @ V[:, K:].T)[0]
    li = np.einsum("nij,j->ni", M.Gi, ix.T @ b) @ iz.T @ a
    l = li.sum(0)
    C, rk = ginv(li.T @ li)
    st = float(l @ C @ l)
    return st, L - m + 1, float(stats.chi2.sf(st, L - m + 1))


def serial(r_e, X, psi, kind="pm", order=None, collapse=0, only=None, grp=None):
    """Portmanteau tests against autocorrelation of any order in the idiosyncratic error, robust to unit effects.

    pm: level errors against changes of other periods (Jochmans 2020); diff: Arellano-Bond in changes; sdiff: against longer differences.
    collapse 1 sums over the periods for each distance, 2 over the distances as well. only: the distances to use. grp: sums over clusters.
    """
    e = r_e
    N, T = e.shape
    ok = np.isfinite(e)
    f = np.where(ok, e, 0.)
    f = f - (f.sum() / ok.sum()) * ok
    X = np.where(ok[..., None], X, 0.)
    M = {}

    def add(key, a, b, o):
        """Moment sum a_t e x b_t e over units in o, with its derivative."""
        p, q = (a * f).sum(1) * o, (b * f).sum(1) * o
        d = -np.einsum("nt,ntk->nk", a * o[:, None], X) * q[:, None] - np.einsum("nt,ntk->nk", b * o[:, None], X) * p[:, None]
        if key in M:
            M[key] = (M[key][0] + p * q, M[key][1] + d)
        else:
            M[key] = (p * q, d)
    order = T if order is None else order
    one = lambda c: np.eye(T)[c] if np.isscalar(c) else np.eye(T)[c[0]] - np.eye(T)[c[1]]
    see = lambda *c: np.logical_and.reduce([ok[:, q] for q in c])
    for t in range(1, T):                          # the change at t against ...
        if kind == "pm":
            if t + 1 < T and not only:             # the next period
                o = see(t, t - 1, t + 1)
                if o.sum() > 1:
                    add(("f", t) if not collapse else "f" if collapse == 1 else 0, one(t + 1) * np.ones((N, 1)), one((t, t - 1)) * np.ones((N, 1)), o)
            c = [(l, (t - l,)) for l in range(2, min(order, t) + 1)]          # earlier levels
        elif kind == "diff":                       # earlier changes
            c = [(l, (t - l, t - l - 1)) for l in range(2, min(order, t - 1) + 1)]
        else:                                      # longer differences around t
            c = [(l, (t + 1, t + 1 - l)) for l in range(3, min(order + 1, t + 1) + 1)] if t + 1 < T else []
        for l, q in c:
            if only and l not in only:
                continue
            o = see(t, t - 1, *q)
            if o.sum() > 1:
                add((l, t) if not collapse else l if collapse == 1 else 0, one(q if len(q) == 2 else q[0]) * np.ones((N, 1)), one((t, t - 1)) * np.ones((N, 1)), o)
    if not M:
        raise ModelError("The panel is too short for this test.")
    g = np.column_stack([v[0] for v in M.values()])
    D = np.stack([v[1].sum(0) for v in M.values()])
    z = (g if grp is None else grp(g)) + psi @ D.T
    C, rk = ginv(z.T @ z)
    m = g.sum(0)
    st = float(m @ C @ m)
    return st, rk, float(stats.chi2.sf(st, rk)), len(M)


# ------------------------------------------------------------ model builder
def lagged(name, k):
    return f"{name} (lag {k})" if k > 0 else name


def model(df, y, x, ylags=1, xlags=None, blocks=(), teffects=False, constant=True, demean=False, steps="two", vce="wc", small=False, center=False, nl=None, ratio=0., tinst="level", cb=None, weights="full", pca=None, cluster=None, scale=True):
    """Set up and estimate. blocks: dicts with var, lags, collapse, diff, model, kind."""
    xlags = xlags or {}
    cols = [y] + list(x) + [b["var"] for b in blocks]
    if cluster is not None:
        G = Panel(df, [cluster])[cluster]
    P = Panel(df, cols)
    if demean:                                     # cross-section means removed period by period
        for c, a in P.v.items():
            n = np.isfinite(a).sum(0)
            P.v[c] = a - np.where(n > 0, np.nansum(a, 0) / np.maximum(n, 1), np.nan)
    if P.T < ylags + 2:
        raise ModelError("The panel has too few periods for this lag order.")
    X, nm = [], []
    for l in range(1, ylags + 1):
        X.append(lagc(P[y], l))
        nm.append(lagged(y, l))
    for v in x:
        a, b = xlags.get(v, (0, 0))
        for l in range(a, b + 1):
            X.append(lagc(P[v], l))
            nm.append(lagged(v, l))
    B = [dict(b, z=P[b["var"]], name=b.get("name") or b["var"]) for b in blocks]
    if nl and nl["kind"] == "iid":                 # the linear companions of these moments
        B.append(dict(z=lagc(P[y]), name=lagged(y, 1), kind="iid", model="diff", collapse=nl.get("collapse", False)))
    ok = np.isfinite(P[y])
    for a in X:
        ok &= np.isfinite(a)
    has = any(b["model"] == "level" for b in B)
    if teffects:
        per = [t for t in range(P.T) if ok[:, t].any()][1:]
        dm = [np.where(np.arange(P.T)[None] == t, 1., 0.) * np.ones((P.N, 1)) for t in per]
        X += dm
        nm += [f"Period {P.ts[t]}" for t in per]
        for d, t in zip(dm, per):
            B.append(dict(z=d, name=f"Period {P.ts[t]}", kind="iv", lags=(0, 0), model=tinst if has or tinst != "level" else "level", teff=True))
    if constant and (has or tinst == "level"):
        o = np.ones((P.N, P.T))
        X.append(o)
        nm.append("Constant")
        B.append(dict(z=o, name="Constant", kind="iv", lags=(0, 0), model="level", con=True))
    M = System(P, P[y], X, nm, B, ratio, weights, pca, G if cluster is not None else None, scale)
    M.yname, M.p = y, ylags
    M.teff = [i for i, v in enumerate(nm) if v.startswith("Period ") and teffects]
    r = gmm(M, steps, vce, small, center, nl, cb=cb)
    r.ylags = [i for i in range(ylags)]
    return r


def longrun(r):
    """Long-run coefficients and the speed of adjustment, delta method."""
    p = len(r.ylags)
    phi = float(np.sum(r.b[:p]))
    out = [("Sum of the autoregressive coefficients", phi, float(np.sqrt(np.ones(p) @ r.V[:p, :p] @ np.ones(p))))]
    base = {}
    for i, n in enumerate(r.names):
        if i in r.ylags or n == "Constant" or i in getattr(r.M, "teff", []):
            continue
        base.setdefault(n.split(" (lag ")[0], []).append(i)
    for v, ix in base.items():
        s = float(np.sum(r.b[ix]))
        g = np.zeros(len(r.b))
        g[ix] = 1 / (1 - phi)
        g[:p] = s / (1 - phi) ** 2
        out.append((v, s / (1 - phi), float(np.sqrt(g @ r.V @ g))))
    return out
