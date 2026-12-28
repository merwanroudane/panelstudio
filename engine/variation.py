"""Variation of a panel variable between units, within units and over time: decomposition, tests of heterogeneity, simple slopes."""
import warnings
import numpy as np
import pandas as pd
from scipy import stats


def parts(d, vs):
    """Unit means, period means and within values (deviation from the unit mean plus the overall mean, as in xtsum)."""
    B, P = d.groupby("_id")[vs].mean(), d.groupby("_t")[vs].mean()
    W = d[vs] - B.reindex(d._id).to_numpy() + d[vs].mean().to_numpy()
    return B, P, W


def codes(a):
    return np.unique(np.asarray(a), return_inverse=True)


def ssr(y, i, t):
    """Sums of squared residuals after: nothing but the mean, unit effects, period effects, both."""
    y = np.asarray(y, float) - np.mean(y)
    _, i = codes(i)
    _, t = codes(t)
    ni, nt = np.bincount(i), np.bincount(t)
    out = lambda e, g, n: e - (np.bincount(g, e) / n)[g]
    a, b = out(y, i, ni), out(y, t, nt)
    e = a.copy()
    s = y @ y
    for _ in range(5000):
        q = out(out(e, t, nt), i, ni)
        if ((q - e) ** 2).sum() <= 1e-22 * max(s, 1e-300):
            e = q
            break
        e = q
    return s, a @ a, b @ b, e @ e, len(ni), len(nt), len(y)


def twoway(y, i, t):
    """Shares of the variance and F tests of the unit effects and of the period effects, each given the other."""
    s, su, sp, sb, N, T, n = ssr(y, i, t)
    df = n - N - T + 1
    r = dict(share=(np.array([s - su, su - sb, sb]) / s if s > 0 else np.full(3, np.nan)), N=N, T=T, n=n, df=df)
    for k, a, m in (("unit", sp, N - 1), ("time", su, T - 1)):
        F = ((a - sb) / m) / (sb / df) if m > 0 and df > 0 and sb > 1e-12 * max(s, 1e-300) else np.nan
        r[k] = (F, m, df, float(stats.f.sf(F, m, df)) if np.isfinite(F) else np.nan)
    ms, mu = su / max(n - N, 1), (s - su) / max(N - 1, 1)              # intraclass correlation, one-way analysis of variance
    n0 = (n - (np.bincount(codes(i)[1]) ** 2).sum() / n) / max(N - 1, 1)
    r["icc"] = (mu - ms) / (mu + (n0 - 1) * ms) if mu + (n0 - 1) * ms > 0 else np.nan
    return r


def equal(d, v, by):
    """Tests of equal centre and equal spread over the groups of `by` (units or periods). Rows: test, statistic, degrees of freedom, p-value, null hypothesis."""
    L = [g.dropna().to_numpy() for _, g in d.groupby(by)[v]]
    L = [a for a in L if len(a) > 1]
    k, out = len(L), []
    if k < 2 or np.ptp(np.concatenate(L)) == 0:
        return out
    n = sum(map(len, L))
    H = ("Equal means", "Equal medians", "Equal distributions", "Equal variances")
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        q = stats.f_oneway(*L)
        out.append(["One-way F", float(q[0]), f"{k - 1}, {n - k}", float(q[1]), H[0]])
        s = np.array([a.var(ddof=1) for a in L])
        if (s > 0).all():
            m, w = np.array([a.mean() for a in L]), np.array([len(a) for a in L]) / s
            c = (w * m).sum() / w.sum()
            a = ((1 - w / w.sum()) ** 2 / (np.array([len(b) for b in L]) - 1)).sum()
            F, d2 = (w * (m - c) ** 2).sum() / (k - 1) / (1 + 2 * (k - 2) * a / (k * k - 1)), (k * k - 1) / (3 * a)
            out.append(["Welch, unequal variances", F, f"{k - 1}, {d2:.1f}", float(stats.f.sf(F, k - 1, d2)), H[0]])
        q = stats.kruskal(*L)
        out.append(["Kruskal-Wallis", float(q[0]), str(k - 1), float(q[1]), H[2]])
        try:
            q = stats.median_test(*L, correction=False)
            out.append(["Mood median test", float(q[0]), str(k - 1), float(q[1]), H[1]])
        except ValueError:
            pass
        q = stats.levene(*L, center="median")
        if np.isfinite(q[0]):
            out.append(["Brown-Forsythe", float(q[0]), f"{k - 1}, {n - k}", float(q[1]), H[3]])
    return out


def friedman(d, v, row="_id", col="_t"):
    """Friedman test of equal levels over the columns; each row is a block. Uses the complete rows."""
    w = d.pivot(index=row, columns=col, values=v).dropna(axis=1, how="all").dropna()
    if len(w) < 3 or w.shape[1] < 3:
        return None
    with np.errstate(all="ignore"):
        q = stats.friedmanchisquare(*w.to_numpy().T)
    return (float(q[0]), w.shape[1] - 1, float(q[1]), len(w)) if np.isfinite(q[0]) else None


def line(x, y, lost=0):
    """Slope of a straight line with its standard error; lost: degrees of freedom already used. Returns slope, s.e., intercept, R2, n."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    g = np.isfinite(x) & np.isfinite(y)
    x, y = x[g], y[g]
    n = len(x)
    if n < 3 or np.ptp(x) <= 1e-12 * max(1, abs(x).max()):
        return np.nan, np.nan, np.nan, np.nan, n
    a, b = x - x.mean(), y - y.mean()
    s = a @ a
    k = (a @ b) / s
    e = b - k * a
    df = n - 2 - lost
    return k, np.sqrt(e @ e / df / s) if df > 0 else np.nan, y.mean() - k * x.mean(), 1 - (e @ e) / (b @ b) if b @ b > 0 else np.nan, n


def views(d, y, x):
    """The same simple regression in four views of the data: name -> (x values, y values, lost degrees of freedom, unit codes)."""
    g = d[["_id", "_t", y, x]].dropna().sort_values(["_id", "_t"])
    B, _, W = parts(g, [y, x])
    k = ((g._id.diff() == 0) & (g._t.diff() == 1)).to_numpy()
    D = g[[y, x]].diff()[k]
    return {"Overall": (g[x], g[y], 0, g._id), "Between units": (B[x], B[y], 0, B.index), "Within units": (W[x], W[y], len(B) - 1, g._id), "First differences": (D[x], D[y], 0, g._id[k])}


def slopes(d, y, x, by):
    """One simple regression for each unit (by="_id") or for each period (by="_t")."""
    return pd.DataFrame([[k] + list(line(g[x], g[y])) for k, g in d.groupby(by)], columns=["k", "b", "se", "a", "r2", "n"])


def centre(d, v, by):
    """Mean with its standard error, median and quartiles of each unit or period."""
    g = d.groupby(by)[v]
    q = g.quantile([.25, .5, .75]).unstack()
    a = g.agg(["mean", "std", "count", "min", "max"])
    return a.assign(se=a["std"] / np.sqrt(a["count"]), q1=q[.25], median=q[.5], q3=q[.75])
