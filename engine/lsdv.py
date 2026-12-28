"""Least squares with the dummy variables written out, and the tests on the dummies."""
import numpy as np
from scipy import stats
from .base import ModelError
from .lin import Res, indep, syminv, vcov

CODE = {"first": "Difference from the first category", "last": "Difference from the last category", "mean": "Difference from the average category", "none": "One intercept for each unit, no constant"}


def _rss(y, Z):
    """Residual sum of squares and rank."""
    k = indep(Z)
    W = Z[:, k]
    e = y - W @ np.linalg.lstsq(W, y, rcond=None)[0]
    return float(e @ e), len(k)


def _dum(g, G):
    D = np.zeros((len(g), G))
    D[np.arange(len(g)), g] = 1
    return D


def fit(S, y, X, names, ulab, tlab, periods=False, other=(), trends=False, slopes=(), code="first", vce="cluster", dvce=None, **k):
    """Regression with dummies for units and, on request, for periods and other categories, with unit trends and unit slopes.

    other: (name, codes, labels). dvce: covariance used for the dummies; clustering by unit says nothing about the unit dummies, so HC1 is the substitute.
    """
    n, N, kx = S.n, S.N, X.shape[1]
    blocks = [("unit", _dum(S.id, N), list(ulab))]
    if periods:
        blocks.append(("period", _dum(S.t, S.T)[:, 1:], list(tlab)))
    for nm, g, lb in other:
        blocks.append((nm, _dum(g, len(lb))[:, 1:], list(lb)))
    if trends:
        t = S.tt - S.tt.mean()
        blocks.append(("trend", _dum(S.id, N) * t[:, None], list(ulab)))
    for j in slopes:
        blocks.append((f"slope {j}", _dum(S.id, N)[:, 1:] * X[:, [j]], list(ulab)))
    q = sum(b[1].shape[1] for b in blocks) + kx
    if q >= n:
        raise ModelError(f"{q} parameters for {n} observations. Use fewer dummies: no unit trends or unit slopes.")
    if q > 2500 or n * q > 6e7:
        raise ModelError("There are too many dummies to write them out. The page Fixed, random, pooled gives the same slopes with the effects absorbed.")
    # unit dummies come first and the slopes last, so that a regressor explained by the dummies is the one that leaves
    main = [b for b in blocks if not b[0].startswith("slope") and b[0] != "trend"]
    rest = [b for b in blocks if b not in main]
    Z = np.column_stack([b[1] for b in main] + [X] + [b[1] for b in rest])
    pos, c = {}, 0
    for b in main:
        pos[b[0]] = np.arange(c, c + b[1].shape[1])
        c += b[1].shape[1]
    pos["x"] = np.arange(c, c + kx)
    c += kx
    for b in rest:
        pos[b[0]] = np.arange(c, c + b[1].shape[1])
        c += b[1].shape[1]
    kp = np.array(indep(Z))
    W = Z[:, kp]
    A = syminv(W.T @ W)
    b = A @ (W.T @ y)
    e = y - W @ b

    def full(V):
        o = np.full((c, c), np.nan)
        o[np.ix_(kp, kp)] = V
        return o
    V, df, sc = vcov(S, W, e, vce, A, extra=0, **k)
    dv = dvce or ("robust" if vce in ("cluster", "two", "hc2", "hc3") else vce)
    Vd, dd, _ = vcov(S, W, e, dv, A, extra=0, **({a: v for a, v in k.items() if a != "cl"} if dv == vce else {}))
    Bf, Vf, Vg = np.full(c, np.nan), full(V), full(Vd)
    Bf[kp] = b
    r = Res(names, Bf[pos["x"]], Vf[np.ix_(pos["x"], pos["x"])], df if np.ndim(df) == 0 else np.nan_to_num(_put(df, kp, c)[pos["x"]], nan=1.), n=n, e=e)
    if np.ndim(sc):
        r.scale = np.nan_to_num(_put(sc, kp, c)[pos["x"]], nan=1.)
    r.dropped = [names[j] for j in range(kx) if pos["x"][j] not in kp]
    r.rss, r.dfr = float(e @ e), n - len(kp)
    tss = float(((y - y.mean()) ** 2).sum())
    r.R2, r.R2a, r.rmse = 1 - r.rss / tss, 1 - r.rss / r.dfr / (tss / (n - 1)), float(np.sqrt(r.rss / r.dfr))
    r.npar, r.fit, r.vd, r.dfd = len(kp), y - e, dv, dd
    r.Wd = W

    d1 = float(df) if np.ndim(df) == 0 else float(r.dfr)
    r.Ddf = {}

    def group(p, lost, mode, Vg=Vg):
        """Reported dummies: map from the estimated parametrisation (first category at zero when lost)."""
        G = len(p) + lost
        T = np.zeros((G, len(p)))
        T[lost:] = np.eye(len(p))
        if mode == "mean":
            T = T - T.mean(0)
        elif mode in ("first", "last"):
            T = T - T[0 if mode == "first" else -1]
        a = T @ np.nan_to_num(Bf[p])
        s = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", T, np.nan_to_num(Vg[np.ix_(p, p)]), T), 0))
        return a, np.where(s > 1e-12, s, np.nan)
    D = {}
    a, s = group(pos["unit"], 0, "raw")
    D["level"] = (list(ulab), a, s)
    D["unit"] = (list(ulab),) + (group(pos["unit"], 0, code) if code != "none" else (a, s))
    for nm, _, lb in main[1:]:
        D[nm] = (lb,) + group(pos[nm], 1, "first" if code == "none" else code, Vf)      # clustering by unit is informative here
        r.Ddf[nm] = d1
    if trends:
        D["trend"] = (list(ulab), Bf[pos["trend"]], np.sqrt(np.diag(Vg)[pos["trend"]]))
    for j in slopes:
        p = pos[f"slope {j}"]
        T = np.column_stack([np.ones(N), np.vstack([np.zeros(N - 1), np.eye(N - 1)])])
        i = np.r_[pos["x"][j], p]
        D[f"slope {j}"] = (list(ulab), T @ Bf[i], np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", T, Vg[np.ix_(i, i)], T), 0)))
    r.D, r.Va, r.aa = D, Vg[np.ix_(pos["unit"], pos["unit"])], Bf[pos["unit"]]

    # ---- tests: each set of dummies given everything else
    one = np.ones((n, 1))
    out = []

    def test(label, drop, h0, add=None, wald=None):
        keep = np.setdiff1d(np.arange(c), np.concatenate([pos[d] for d in drop]))
        s0, k0 = _rss(y, np.column_stack([one, Z[:, keep]]) if "unit" in drop else Z[:, keep])
        m = len(kp) - k0
        if m <= 0:
            return
        F = (s0 - r.rss) / m / (r.rss / r.dfr)
        out.append(dict(test=label, stat=float(F), dist=f"F({m}, {r.dfr})", p=float(stats.f.sf(F, m, r.dfr)), h0=h0, note="", df=(m, r.dfr), rss0=s0))
        if wald is not None:
            p, L = wald
            g = np.isin(p, kp)
            if not g.all():
                return
            v = L @ Bf[p]
            own = drop[0] in ("unit", "trend") or drop[0].startswith("slope")
            Q, d2 = (Vg, dd) if own else (Vf, int(d1))
            if not own and len(v) >= d2:
                return
            w = float(v @ np.linalg.lstsq(L @ Q[np.ix_(p, p)] @ L.T, v, rcond=None)[0]) / len(v)
            out.append(dict(test=label + ", robust", stat=w, dist=f"F({len(v)}, {d2})", p=float(stats.f.sf(w, len(v), d2)), h0=h0, note="", df=(len(v), d2), rss0=np.nan))
    dif = lambda p: (p, np.column_stack([-np.ones(len(p) - 1), np.eye(len(p) - 1)]))
    rob = dv != "iid"
    zero = lambda p: (p, np.eye(len(p)))
    test("Unit dummies", ["unit"], "All units share one intercept", wald=dif(pos["unit"]) if rob else None)
    for nm, _, _ in main[1:]:
        test("Period dummies" if nm == "period" else f"Dummies of {nm}", [nm], "The dummies are zero", wald=zero(pos[nm]) if rob else None)
    if len(main) > 1:
        test("All intercept dummies", [b[0] for b in main], "One intercept for all rows")
    if trends:
        test("Unit trends", ["trend"], "No unit has a trend of its own", wald=zero(pos["trend"]) if rob else None)
    for j in slopes:
        test(f"Slope dummies of {names[j]}", [f"slope {j}"], f"{names[j]} has the same slope in all units", wald=zero(pos[f"slope {j}"]) if rob else None)
    if len(rest) and len(main):
        test("All dummies", [b[0] for b in blocks], "One regression for all rows")
    r.tests = out

    # ---- models built step by step
    L, cur, steps = [], [one, X], [("Pooled regression", None)]
    seq = [("+ unit dummies", main[0][1][:, 1:])] + [("+ period dummies" if a == "period" else f"+ dummies of {a}", d) for a, d, _ in main[1:]] + [("+ unit trends" if a == "trend" else f"+ slope dummies of {names[int(a[6:])]}", d) for a, d, _ in rest]
    s0, k0 = _rss(y, np.column_stack(cur))
    row = lambda nm, s, q: [nm, q, s, 1 - s / tss, 1 - s / (n - q) / (tss / (n - 1)), n * np.log(s / n) + 2 * q, n * np.log(s / n) + q * np.log(n)]
    L.append(row(steps[0][0], s0, k0) + [np.nan, np.nan])
    for nm, d in seq:
        cur.append(d)
        s, q = _rss(y, np.column_stack(cur))
        m = q - k0
        F = (s0 - s) / m / (s / (n - q)) if m else np.nan
        L.append(row(nm, s, q) + [F, float(stats.f.sf(F, m, n - q)) if m else np.nan])
        s0, k0 = s, q
    r.steps = L
    return r


def _put(v, kp, c):
    o = np.full(c, np.nan)
    o[kp] = v
    return o


def holm(p):
    """Holm's correction for many tests."""
    p = np.asarray(p, float)
    g = np.isfinite(p)
    q, o = p[g], np.full(len(p), np.nan)
    i = np.argsort(q)
    a = np.minimum(np.maximum.accumulate(q[i] * (len(q) - np.arange(len(q)))), 1)
    b = np.empty(len(q))
    b[i] = a
    o[g] = b
    return o


def shrink(a, s):
    """Intercepts pulled towards their mean in proportion to their noise (empirical Bayes)."""
    g = np.isfinite(s)
    t2 = max(a[g].var(ddof=1) - np.mean(s[g] ** 2), 0)
    w = np.where(g, t2 / (t2 + np.nan_to_num(s) ** 2) if t2 > 0 else 0, 1)
    return a.mean() + w * (a - a.mean()), w


def pair(r, i, j):
    """Difference between the intercepts of two units."""
    d = r.aa[i] - r.aa[j]
    s = float(np.sqrt(max(r.Va[i, i] + r.Va[j, j] - 2 * r.Va[i, j], 0)))
    return float(d), s, float(2 * stats.t.sf(abs(d / s), r.dfd))
