"""How much a coefficient depends on the choices of the researcher and on single units and periods."""
from itertools import combinations
import numpy as np
from . import static as sm
from .base import ModelError
from .lin import Sample, absorb, gmean

FE = {"pool": "Pooled", "fe": "Unit effects", "two": "Unit and period effects", "fd": "First differences"}


def est(S, y, X, names, m, vce="cluster"):
    return {"pool": lambda: sm.pooled(S, y, X, names, vce), "fe": lambda: sm.within(S, y, X, names, vce), "two": lambda: sm.within(S, y, X, names, vce, effects="two"), "fd": lambda: sm.fdiff(S, y, X, names, vce)}[m]()


class Rows:
    """A sample restricted to some rows."""

    def __new__(cls, df, cols, keep=None):
        return Sample(df if keep is None else df[keep], cols, True)


def specs(df, ys, main, controls, ms, vces=("cluster",), cap=1500, seed=1, cb=None):
    """Every combination of outcome, controls, effects and standard errors, on one common sample."""
    S = Sample(df, list(ys) + [main] + list(controls), True)
    sets = [c for r in range(len(controls) + 1) for c in combinations(controls, r)]
    A = [(y, c, m, v) for y in ys for c in sets for m in ms for v in vces]
    tot = len(A)
    if tot > cap:
        j = np.random.default_rng(seed).choice(tot, cap, False)
        A = [A[i] for i in sorted(j)]
    out = []
    for a, (y, c, m, v) in enumerate(A):
        try:
            r = est(S, S.y(y), S.X([main] + list(c)), [main] + list(c), m, v)
            if main in r.names and np.isfinite(r.b[r.names.index(main)]):
                j = r.names.index(main)
                out.append(dict(y=y, controls=c, model=m, vce=v, b=float(r.b[j]), se=float(r.se[j]), p=float(np.asarray(r.p)[j]), n=int(r.n)))
        except (ModelError, np.linalg.LinAlgError):
            pass
        if cb and a % 20 == 0:
            cb(a / len(A))
    if not out:
        raise ModelError(f"{main} cannot be estimated in any specification: it does not vary once the effects are removed.")
    return out, tot


def leave(df, y, X, main, m, by="_id", cb=None):
    """The coefficient without each unit or each period."""
    d = Sample(df, [y] + X, True)
    g = np.unique(d.ids if by == "_id" else d.ts)
    out = []
    for a, v in enumerate(g):
        try:
            S = Sample(df[df[by] != v], [y] + X, True)
            r = est(S, S.y(y), S.X(X), X, m)
            j = r.names.index(main)
            out.append((v, float(r.b[j]), float(r.se[j])))
        except (ModelError, np.linalg.LinAlgError, ValueError):
            pass
        if cb and a % 10 == 0:
            cb(a / len(g))
    return np.array(out, float).reshape(-1, 3)


def windows(df, y, X, main, m, w, expanding=False):
    """Estimates over a window of w periods that moves, or grows from the first period."""
    ts = np.arange(df._t.min(), df._t.max() + 1)
    out = []
    for a in range(len(ts) - w + 1):
        lo, hi = ts[0] if expanding else ts[a], ts[a + w - 1]
        try:
            S = Sample(df[df._t.between(lo, hi)], [y] + X, True)
            r = est(S, S.y(y), S.X(X), X, m)
            j = r.names.index(main)
            if np.isfinite(r.b[j]) and np.isfinite(r.se[j]):
                out.append((lo, hi, float(r.b[j]), float(r.se[j]), int(r.n)))
        except (ModelError, np.linalg.LinAlgError, ValueError):
            pass
    if not out:
        raise ModelError("No window has enough observations. Choose a longer window.")
    return np.array(out, float)


def groups(df, y, X, main, m, z, q=2):
    """Estimates by group. A variable constant over time splits the units by its values, any other by the quantiles of the unit means. The last row tests equal coefficients."""
    s = df.groupby("_id")[z].mean()
    v = s.dropna().unique()
    k = np.sort(v) if len(v) <= 8 else None
    if k is not None:
        code, lab = s.map({a: i for i, a in enumerate(k)}), [f"{z} = {a:g}" for a in k]
    else:
        e = np.unique(np.nanquantile(s, np.linspace(0, 1, q + 1)))
        code = s.apply(lambda a: np.nan if not np.isfinite(a) else min(int(np.searchsorted(e, a, "right")) - 1, len(e) - 2))
        lab = [f"{z}: {e[i]:.4g} to {e[i + 1]:.4g}" for i in range(len(e) - 1)]
    g = df._id.map(code)
    out = []
    for i, l in enumerate(lab):
        try:
            S = Sample(df[g == i], [y] + X, True)
            r = est(S, S.y(y), S.X(X), X, m)
            j = r.names.index(main)
            out.append((l, float(r.b[j]), float(r.se[j]), S.N, S.n))
        except (ModelError, np.linalg.LinAlgError, ValueError):
            continue
    if len(out) < 2:
        raise ModelError(f"{z} does not give two groups in which the model can be estimated.")
    b, s2 = np.array([a[1] for a in out]), np.array([a[2] for a in out]) ** 2
    from scipy.stats import chi2
    mu = (b / s2).sum() / (1 / s2).sum()
    st = float(((b - mu) ** 2 / s2).sum())
    return out, (st, len(out) - 1, float(chi2.sf(st, len(out) - 1)))


def _partial(S, y, X, j, m):
    """Outcome and regressor j after taking out the other regressors and the effects."""
    if m == "fd":
        q = S.lagrow(1)
        g = q >= 0
        y, X, i = y[g] - y[q[g]], X[g] - X[q[g]], S.id[g]
        A = np.column_stack([y, X])
        A = A - A.mean(0)
    else:
        i = S.id
        A = np.column_stack([y, X])
        A = A - A.mean(0) if m == "pool" else absorb(A, [S.id] + ([S.t] if m == "two" else []))
    o = np.delete(A[:, 1:], j, 1)
    h = (lambda v: v - o @ np.linalg.lstsq(o, v, rcond=None)[0]) if o.shape[1] else (lambda v: v)
    return h(A[:, 0]), h(A[:, 1 + j]), i


def placebo(S, y, X, j, m, reps=999, seed=1):
    """Permutation test: whole series of the regressor are given to other units. Balanced panels keep the calendar; otherwise signs of the units are drawn."""
    g = np.random.default_rng(seed)
    ry, rx, i = _partial(S, y, X, j, m)
    N = i.max() + 1

    def t(a):
        b = a @ ry / (a @ a)
        s = np.bincount(i, a * (ry - b * a), minlength=N)
        return b, b / np.sqrt((s @ s) / (a @ a) ** 2)
    b0, t0 = t(rx)
    c = np.bincount(i)
    bal = (c == c[0]).all() and len(S.ts) == S.T and S.balanced
    out = []
    M = rx.reshape(N, -1) if bal else None
    for _ in range(reps):
        out.append(t(M[g.permutation(N)].ravel() if bal else rx * np.where(g.random(N) < .5, -1., 1.)[i]))
    B = np.array(out)
    return dict(b=float(b0), t=float(t0), B=B[:, 0], T=B[:, 1], p=float((1 + (np.abs(B[:, 1]) >= abs(t0)).sum()) / (reps + 1)), how="series exchanged between units" if bal else "signs drawn for each unit")


def boot(S, y, X, j, m, reps=999, seed=1, level=95):
    """Bootstrap of whole units: distribution of the coefficient with percentile, basic and bias-corrected intervals."""
    from scipy.stats import norm
    g = np.random.default_rng(seed)
    if m == "fd":
        q = S.lagrow(1)
        k = q >= 0
        A, i = np.column_stack([y, X])[k] - np.column_stack([y, X])[q[k]], S.id[k]
        A = np.column_stack([A, np.ones(len(A))])
    elif m == "pool":
        A, i = np.column_stack([y, X, np.ones(len(y))]), S.id
    else:
        D = np.eye(S.T)[S.t][:, 1:] if m == "two" else np.zeros((len(y), 0))
        A, i = np.column_stack([y, X, D]), S.id
        A = A - gmean(A, i)
    N = S.N
    C = np.zeros((N, A.shape[1], A.shape[1]))
    for a in range(N):
        s = A[i == a]
        C[a] = s.T @ s

    def one(w):
        Q = np.tensordot(w, C, 1)
        return np.linalg.lstsq(Q[1:, 1:], Q[1:, 0], rcond=1e-11)[0][j]
    b0 = one(np.ones(N))
    B = np.array([one(np.bincount(g.integers(0, N, N), minlength=N).astype(float)) for _ in range(reps)])
    a = (100 - level) / 200
    z0 = norm.ppf(np.clip((B < b0).mean(), 1e-6, 1 - 1e-6))
    J = np.array([one(np.arange(N) != u) for u in range(N)])
    d = J.mean() - J
    ac = (d ** 3).sum() / (6 * max((d ** 2).sum(), 1e-300) ** 1.5)
    bca = [norm.cdf(z0 + (z0 + z) / (1 - ac * (z0 + z))) for z in (norm.ppf(a), norm.ppf(1 - a))]
    q = np.quantile
    return dict(b=float(b0), B=B, se=float(B.std(ddof=1)), bias=float(B.mean() - b0), ci={"Percentile": (q(B, a), q(B, 1 - a)), "Basic": (2 * b0 - q(B, 1 - a), 2 * b0 - q(B, a)), "Bias corrected and accelerated": (q(B, bca[0]), q(B, bca[1])), "Normal": (b0 + norm.ppf(a) * B.std(ddof=1), b0 - norm.ppf(a) * B.std(ddof=1))}, jack=J)


def oster(S, y, X, j, m, rmax=1.3):
    """Selection on omitted variables: bias-adjusted coefficient and the degree of selection that would remove the effect (Oster 2019), with the effects of the model taken out first."""
    if m == "fd":
        q = S.lagrow(1)
        g = q >= 0
        A = np.column_stack([y, X])
        A = A[g] - A[q[g]]
        A = A - A.mean(0)
    else:
        A = np.column_stack([y, X])
        A = A - A.mean(0) if m == "pool" else absorb(A, [S.id] + ([S.t] if m == "two" else []))
    Y, x, W = A[:, 0], A[:, 1 + j], np.delete(A[:, 1:], j, 1)
    if not W.shape[1]:
        raise ModelError("The test compares models with and without controls. Add at least one control.")
    n, vy, vx = len(Y), Y @ Y / len(Y), x @ x / len(Y)
    b0 = x @ Y / (x @ x)
    r0 = b0 ** 2 * vx / vy
    Q = np.column_stack([x, W])
    c = np.linalg.lstsq(Q, Y, rcond=None)[0]
    b1, r1 = c[0], 1 - ((Y - Q @ c) ** 2).sum() / n / vy
    e = x - W @ np.linalg.lstsq(W, x, rcond=None)[0]
    tx = e @ e / n
    R = min(1., rmax * r1)

    def delta(beta):
        d, a, r = b1 - beta, b0 - b1, (R - r1) * vy
        rr = (r1 - r0) * vy
        num = d * rr * tx + d * vx * tx * a ** 2 + 2 * d ** 2 * (tx * a * vx) + d ** 3 * (tx * vx - tx ** 2)
        den = r * a * vx + d * r * (vx - tx) + d ** 2 * (tx * a * vx) + d ** 3 * (tx * vx - tx ** 2)
        return num / den if den else np.inf
    # beta for proportional selection of one: root of the same cubic with delta = 1, closest to the controlled estimate
    a, vv = b0 - b1, (R - r1) * vy
    rr = (r1 - r0) * vy
    # with d = b1 - beta: num(d) - den(d) = 0
    P = [0., tx * a * vx, rr * tx + vx * tx * a ** 2 - vv * (vx - tx), -vv * a * vx]
    ro = np.roots(P[1:]) if abs(P[1]) > 1e-300 else np.array([-P[3] / P[2]])
    ro = ro[np.abs(ro.imag) < 1e-9].real
    ok = [d for d in ro if np.sign(d) == np.sign(a) or a == 0] or list(ro)
    beta = float(b1 - min(ok, key=abs)) if len(ok) else np.nan
    return dict(b0=float(b0), r0=float(r0), b1=float(b1), r1=float(r1), rmax=float(R), delta=float(delta(0.)), beta=beta)


def forecast(df, y, X, start, ms=("pool", "fe", "two", "fd")):
    """One-step forecasts: every period from start is predicted with estimates from the periods before it. The regressors of the period are known."""
    S = Sample(df, [y] + X, True)
    Y, Z = S.y(y), S.X(X)
    ts = [t for t in range(start, S.T)]
    out = {k: [] for k in ["Unit mean", "Last value"] + [FE[m] for m in ms]}
    act = []
    lag = S.lagrow(1)
    for t in ts:
        a, b = S.t < t, S.t == t
        seen = np.bincount(S.id[a], minlength=S.N)
        b &= (seen[S.id] >= 2) & (lag >= 0)
        if b.sum() < 2:
            continue
        i = S.id[b]
        mean = lambda v: np.bincount(S.id[a], v[a], minlength=S.N) / np.maximum(seen, 1)
        my, mz = mean(Y), np.column_stack([mean(Z[:, k]) for k in range(Z.shape[1])])
        act.append(np.column_stack([Y[b], i, np.full(b.sum(), t)]))
        out["Unit mean"].append(my[i]), out["Last value"].append(Y[lag[b]])
        ols = lambda u, V: np.linalg.lstsq(V, u, rcond=None)[0]
        for m in ms:
            if m == "pool":
                c = ols(Y[a], np.column_stack([np.ones(a.sum()), Z[a]]))
                f = c[0] + Z[b] @ c[1:]
            elif m == "fd":
                g = a & (lag >= 0)
                c = ols(Y[g] - Y[lag[g]], Z[g] - Z[lag[g]])
                f = Y[lag[b]] + (Z[b] - Z[lag[b]]) @ c
            else:
                A = absorb(np.column_stack([Y[a], Z[a]]), [np.unique(S.id[a], return_inverse=True)[1]] + ([S.t[a]] if m == "two" else []))
                c = ols(A[:, 0], A[:, 1:])
                f = my[i] + (Z[b] - mz[i]) @ c
                if m == "two":                     # the effect of the last period carries over
                    u = Y[a] - my[S.id[a]] - (Z[a] - mz[S.id[a]]) @ c
                    f = f + u[S.t[a] == t - 1].mean() if (S.t[a] == t - 1).any() else f
            out[FE[m]].append(f)
    if not act:
        raise ModelError("There are too few periods for forecasts. Start later, or use a longer panel.")
    A = np.concatenate(act)
    return A, {k: np.concatenate(v) for k, v in out.items()}
