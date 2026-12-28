"""Homogeneity of slopes and intercepts by the analysis of covariance (Kuh 1963; Hsiao 2014, ch. 2)."""
import types
import numpy as np
from scipy.stats import chi2, f as F
from . import tests as ts
from .base import ModelError
from .lin import gmean

H0 = ["Same intercepts and same slopes", "Same slopes, own intercepts", "Same intercepts, given the same slopes"]


def homogeneity(S, y, X, names, level=.05):
    """F1, F2 and F3 with their robust versions, the sums of squares behind them, the decision, the unit regressions and what each unit adds to the difference between slopes."""
    k = X.shape[1]
    rows, _ = ts.hsiao(S, y, X, names)
    c = np.bincount(S.id)
    keep = np.where(c > k + 1)[0]
    N, n = len(keep), int(c[keep].sum())
    d0, d2 = n - N * (k + 1), n - N - k
    df = [((N - 1) * (k + 1), d0), ((N - 1) * k, d0), (N - 1, d2)]
    out = [dict(name=f"F{j + 1}", h0=H0[j], F=float(rows[j]["stat"]), d1=a, d2=b, crit=float(F.isf(level, a, b)), p=float(rows[j]["p"])) for j, (a, b) in enumerate(df)]
    u = ts.unitreg(S, y, X, names)
    g = np.isin(S.id, keep)
    i, yy, XX = np.unique(S.id[g], return_inverse=True)[1], y[g], X[g]
    dm = lambda a: a - gmean(a, i)
    b = np.linalg.lstsq(dm(XX), dm(yy), rcond=None)[0]
    e2 = dm(yy) - dm(XX) @ b
    Z = np.column_stack([np.ones(n), XX])
    bp = np.linalg.lstsq(Z, yy, rcond=None)[0]
    e1 = yy - np.einsum("ij,ij->i", Z, u["B"][i])
    # robust versions: HC1 with one small-sample factor for the regression with all interactions
    V = np.stack([(A := np.linalg.inv(Z[m].T @ Z[m])) @ (Z[m] * e1[m, None] ** 2).T @ Z[m] @ A for m in (i == a for a in range(N))]) * n / d0

    def wald(ix):
        w = np.linalg.inv(V[:, ix][:, :, ix])
        bb = u["B"][:, ix]
        h = bb - np.linalg.solve(w.sum(0), np.einsum("nij,nj->i", w, bb))
        return float(np.einsum("ni,nij,nj->", h, w, h))
    W = [wald(list(range(k + 1))), wald(list(range(1, k + 1)))] + [float(r["stat"]) for r in rows[5:6]]
    rob = [dict(name=f"F{j + 1}", h0=H0[j], F=q / df[j][0], d1=df[j][0], d2=df[j][1], crit=out[j]["crit"], p=float(F.sf(q / df[j][0], *df[j])), chi2=q, pchi=float(chi2.sf(q, df[j][0]))) for j, q in enumerate(W)]
    s1, s2 = np.bincount(i, e1 ** 2), np.bincount(i, e2 ** 2)
    mx = np.column_stack([np.bincount(i, v) for v in XX.T]) / np.bincount(i)[:, None]
    lo, hi = np.full((N, k), np.inf), np.full((N, k), -np.inf)
    np.minimum.at(lo, i, XX), np.maximum.at(hi, i, XX)
    return dict(tests=out, robust=rob, decision=decide(out, level), rdecision=decide(rob, level) if len(rob) == 3 else None, ancova=u["ancova"], N=N, n=n, k=k, units=keep, left=int(S.N - N),
                B=u["B"], se=u["se"], names=u["names"], common=b, pooled=bp, s1=s1, s2=s2, mx=mx, my=np.bincount(i, yy) / np.bincount(i), lo=lo, hi=hi)


def decide(t, level=.05):
    """Sequence of the tests: F1, then F2, then F3. Returns the outcome: pooled, slopes or intercepts."""
    if t[0]["p"] >= level:
        return "pooled"
    if t[1]["p"] < level:
        return "slopes"
    return "intercepts" if t[2]["p"] < level else "pooled"


def periods(S, y, X, names, level=.05):
    """The same tests with periods in the place of units: are intercepts and slopes the same in every period?"""
    if np.bincount(S.t).max() <= X.shape[1] + 1:
        raise ModelError("There are too few units in each period for a regression by period.")
    return homogeneity(types.SimpleNamespace(id=S.t, n=S.n, N=S.T), y, X, names, level)
