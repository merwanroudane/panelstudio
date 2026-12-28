"""The usual tests after least squares, for a pooled regression or one with dummy variables. Lags never cross from one unit to the next."""
import numpy as np
from scipy import stats
from .base import ModelError
from .lin import indep
from .tests import lagpair, normality, rchi, rf, row, rz


class Fit:
    """Least squares on the full matrix W (constant or all unit dummies included); X holds the regressors of interest."""

    def __init__(self, S, y, X, names, W=None):
        W = np.column_stack([X, np.ones(S.n)]) if W is None else W
        W = W[:, indep(W)]
        self.S, self.y, self.W, self.n, self.q = S, y, W, S.n, W.shape[1]
        g = [j for j in range(X.shape[1]) if np.ptp(X[:, j]) > 0]
        self.X, self.names = X[:, g], [names[j] for j in g]
        self.pooled = self.q == len(self.names) + 1
        self.Q = np.linalg.qr(W)[0]
        self.fit = self.Q @ (self.Q.T @ y)
        self.e = y - self.fit
        self.sse, self.df = float(self.e @ self.e), self.n - self.q
        if self.df < 3:
            raise ModelError("There are too few degrees of freedom for the tests.")
        self.s2 = self.sse / self.df
        self.h = np.minimum((self.Q ** 2).sum(1), 1 - 1e-10)
        self.t = self.e / np.sqrt(np.maximum((self.sse - self.e ** 2 / (1 - self.h)) / (self.df - 1), 1e-300) * (1 - self.h))

    def out(self, Z):
        return Z - self.Q @ (self.Q.T @ Z)

    def add(self, Z):
        """F test of added columns: F, m, df, n R² of the auxiliary regression."""
        s = np.sqrt((Z ** 2).sum(0))
        R = self.out(Z / np.where(s > 0, s, 1))
        k = [j for j in indep(R) if (R[:, j] ** 2).sum() > 1e-12]
        if not k:
            return None
        R = R[:, k]
        c = np.linalg.lstsq(R, self.e, rcond=None)[0]
        g = float(self.sse - ((self.e - R @ c) ** 2).sum())
        m, d = len(k), self.df - len(k)
        if d < 1:
            return None
        return g / m / ((self.sse - g) / d), m, d, self.n * g / self.sse


def _aux(v, Z):
    """Regression of v on a constant and Z: explained sum of squares, R², rank."""
    A = np.column_stack([np.ones(len(v)), (Z - Z.mean(0)) / np.maximum(Z.std(0), 1e-300)])
    k = indep(A)
    A = A[:, k]
    f = A @ np.linalg.lstsq(A, v, rcond=None)[0]
    t = float(((v - v.mean()) ** 2).sum())
    e = float(((f - v.mean()) ** 2).sum())
    return e, e / t, len(k) - 1


def hetero(F, lags=1):
    e, X, n, S = F.e, F.X, F.n, F.S
    g = e ** 2 / (F.sse / n)
    h0, out = "Constant variance", []
    for nm, Z in (("fitted values", F.fit[:, None]), ("regressors", X)):
        a, r2, k = _aux(g, Z)
        out += [rchi(f"Breusch-Pagan, Cook-Weisberg: {nm}", a / 2, k, h0, "Supposes normal errors"), rchi(f"Breusch-Pagan, Koenker: {nm}", n * r2, k, h0, "Without normality")]
    k = X.shape[1]
    Z = np.column_stack([X] + [X[:, i] * X[:, j] for i in range(k) for j in range(i, k)])
    if Z.shape[1] < n / 2:
        a, r2, m = _aux(e ** 2, Z)
        out.append(rchi("White, squares and products of the regressors", n * r2, m, h0))
    a, r2, m = _aux(e ** 2, np.column_stack([F.fit, F.fit ** 2]))
    out.append(rchi("White, fitted values and their square", n * r2, m, h0))
    a, r2, m = _aux(np.abs(e), X)
    out.append(rchi("Glejser, absolute residuals", n * r2, m, h0))
    a, r2, m = _aux(np.log(np.maximum(e ** 2, 1e-300)), X)
    out.append(rchi("Harvey, log of the squared residuals", a / (np.pi ** 2 / 2), m, h0, "Supposes normal errors"))
    if F.pooled:
        o, c = np.argsort(F.fit, kind="stable"), int(n * .4)
        if c > F.q + 2:
            s = []
            for i in (o[:c], o[-c:]):
                w = F.W[i]
                r = F.y[i] - w @ np.linalg.lstsq(w, F.y[i], rcond=None)[0]
                s.append(float(r @ r) / (c - F.q))
            f = s[1] / s[0]
            out.append(row("Goldfeld-Quandt, ordered by fitted values", f, f"F({c - F.q}, {c - F.q}), two-sided", float(min(1, 2 * min(stats.f.sf(f, c - F.q, c - F.q), stats.f.cdf(f, c - F.q, c - F.q)))), h0, "Middle 20% left out"))
    for nm, c, h in (("units", S.id, "The same variance in all units"), ("periods", S.t, "The same variance in all periods")):
        G = [e[c == i] for i in range(c.max() + 1)]
        G = [a for a in G if len(a) > 2 and a.std() > 0]
        if len(G) > 1:
            m = sum(map(len, G))
            out.append(rf(f"Brown-Forsythe over the {nm}", stats.levene(*G, center="median")[0], len(G) - 1, m - len(G), h))
            out.append(rchi(f"Bartlett over the {nm}", stats.bartlett(*G)[0], len(G) - 1, h, "Supposes normal errors"))
    for p in dict.fromkeys((1, lags)):
        L = [lagpair(e ** 2, S.id, S.tt, l) for l in range(1, p + 1)]
        M = np.full((n, p), np.nan)
        for j, a in enumerate(L):
            M[a[3], j] = a[1]
        g = np.isfinite(M).all(1)
        if g.sum() > 3 * p + 5:
            a, r2, m = _aux(e[g] ** 2, M[g])
            out.append(rchi(f"ARCH LM ({p}), inside the units", g.sum() * r2, m, "The variance does not depend on past shocks"))
    return out


def imtest(F):
    """Decomposition of the information matrix test (Cameron and Trivedi)."""
    n, e, s = F.n, F.e, F.sse / F.n
    k = F.X.shape[1]
    Z = np.column_stack([F.X] + [F.X[:, i] * F.X[:, j] for i in range(k) for j in range(i, k)])
    _, r2, m = _aux(e ** 2 - s, Z)
    v = e ** 3 - 3 * s * e
    A = np.column_stack([np.ones(n), F.X])
    f = A @ np.linalg.lstsq(A, v, rcond=None)[0]
    u = e ** 4 - 6 * s * e ** 2 + 3 * s ** 2
    a, b, c = n * r2, n * float(f @ f) / float(v @ v), n * u.mean() ** 2 / float((u ** 2).mean())
    return [rchi("Heteroskedasticity", a, m, "Constant variance"), rchi("Skewness", b, k, "Symmetric errors"), rchi("Kurtosis", c, 1, "Normal tails"), rchi("Total", a + b + c, m + k + 1, "The model is correctly specified")]


def _dw(F):
    """Durbin-Watson within the units, with the exact mean and variance for this design (normal approximation of its distribution)."""
    S, e = F.S, F.e
    a, b, _, i1 = lagpair(np.arange(F.n, dtype=float), S.id, S.tt)
    i0 = b.astype(int)
    D = lambda M: M[i1] - M[i0]
    d = float((D(e) ** 2).sum()) / F.sse
    g = np.bincount(i1, minlength=F.n) + np.bincount(i0, minlength=F.n)          # diagonal of A = D'D
    DQ = D(F.Q)
    AQ = np.zeros_like(F.Q)
    np.add.at(AQ, i1, DQ), np.add.at(AQ, i0, -DQ)
    B = F.Q.T @ AQ
    P = g.sum() - np.trace(B)
    q2 = (g ** 2).sum() + 2 * len(i1) - 2 * (AQ ** 2).sum() + (B * B.T).sum()
    m = P / F.df
    v = 2 * (q2 - P * m) / (F.df * (F.df + 2))
    return d, m, float(np.sqrt(v)), len(i1)


def serial(F, lags=2):
    S, e, out = F.S, F.e, []
    h0 = "No serial correlation"
    if len(lagpair(e, S.id, S.tt)[0]) < 10:
        raise ModelError("Too few pairs of consecutive periods.")
    d, m, s, _ = _dw(F)
    z = (d - m) / s
    out.append(row("Durbin-Watson inside the units", d, "standardised, two-sided", float(2 * stats.norm.sf(abs(z))), h0, f"Expected without correlation: {m:.3f}"))
    for p in dict.fromkeys((1, lags)):
        M = np.zeros((F.n, p))
        for l in range(1, p + 1):
            a = lagpair(e, S.id, S.tt, l)
            M[a[3], l - 1] = a[1]
        r = F.add(M)
        if r:
            out += [rchi(f"Breusch-Godfrey LM ({p})", r[3], r[1], h0 + (f" up to order {p}" if p > 1 else "")), rf(f"Breusch-Godfrey F ({p}), Durbin's alternative", r[0], r[1], r[2], h0 + (f" up to order {p}" if p > 1 else ""))]
    Q = 0.
    for l in range(1, lags + 1):
        a, b = lagpair(e, S.id, S.tt, l)[:2]
        if len(a) > 4:
            Q += (a @ b / F.sse) ** 2 * F.n ** 2 / len(a)
    out.append(rchi(f"Ljung-Box ({lags}), pooled over the units", Q, lags, h0 + f" up to order {lags}"))
    s = e > 0
    a, b, g, i1 = lagpair(s.astype(float), S.id, S.tt)
    p1 = s.mean()
    m, v = len(a) * 2 * p1 * (1 - p1), len(a) * 2 * p1 * (1 - p1) * (1 - 2 * p1 * (1 - p1))
    k = float((a != b).sum())
    out.append(rz("Runs of signs", (k - m) / np.sqrt(max(v, 1e-300)), "Signs follow in random order", note=f"{int(k)} changes of sign, {m:.0f} expected"))
    return out


def form(F):
    out, u = [], F.fit - F.fit.mean()
    u = u / u.std()
    h0 = "The linear form is right"
    for k in (2, 3, 4):
        r = F.add(np.column_stack([u ** j for j in range(2, k + 1)]))
        if r:
            out.append(rf(f"RESET, fitted values to the power {k}", r[0], r[1], r[2], h0))
    Z = (F.X - F.X.mean(0)) / F.X.std(0)
    for k, n in ((2, "squares of the regressors"), (4, "powers 2 to 4 of the regressors")):
        r = F.add(np.column_stack([Z ** j for j in range(2, k + 1)]))
        if r:
            out.append(rf(f"RESET, {n}", r[0], r[1], r[2], h0))
    if Z.shape[1] > 1:
        r = F.add(np.column_stack([Z[:, i] * Z[:, j] for i in range(Z.shape[1]) for j in range(i)]))
        if r:
            out.append(rf("Products of the regressors", r[0], r[1], r[2], "No interactions are missing"))
    A = np.column_stack([np.ones(F.n), u, u ** 2])
    P = np.linalg.inv(A.T @ A)
    b = P @ A.T @ F.y
    e = F.y - A @ b
    t = b[2] / np.sqrt(P[2, 2] * (e @ e) / (F.n - 3))
    out.append(row("Link test, square of the fitted values", float(t), f"t({F.n - 3})", float(2 * stats.t.sf(abs(t), F.n - 3)), h0))
    if F.pooled:
        o = np.argsort(F.h, kind="stable")[:int(np.ceil(F.n / 2))]
        w = F.W[o]
        r = F.y[o] - w @ np.linalg.lstsq(w, F.y[o], rcond=None)[0]
        s, d = float(r @ r), len(o) - F.q
        out.append(rf("Rainbow (Utts), central half of the rows", (F.sse - s) / (F.n - len(o)) / (s / d), F.n - len(o), d, h0))
    return out


def chow(F, trim=.15, at=None):
    """Chow tests of the slopes and the intercept at every date, and at a chosen last period of the first regime."""
    T = F.S.T
    c = []
    for t in range(max(1, int(np.ceil(trim * T))), min(T - 1, int(np.floor((1 - trim) * T))) + 1):
        d = (F.S.t >= t).astype(float)
        r = F.add(np.column_stack([d, F.X * d[:, None]]))
        if r:
            c.append((t, r[0], r[1], r[2], float(stats.f.sf(r[0], r[1], r[2]))))
    if not c:
        return [], []
    m = min(c, key=lambda a: abs(a[0] - T / 2)) if at is None else next((a for a in c if a[0] == at), None)
    if m is None:
        return [], c
    return [(m[0], rf("Chow test at " + ("the middle of the sample" if at is None else "the chosen date"), m[1], m[2], m[3], "The same coefficients before and after"))], c


def shape(F):
    from statsmodels.stats.diagnostic import lilliefors
    out, sk, ku = normality(F.e)
    k, p = lilliefors(F.e, pvalmethod="table")
    out.append(row("Lilliefors (Kolmogorov-Smirnov)", float(k), "Lilliefors", float(p), "Normal errors", "p-value between 0.001 and 0.2"))
    n = F.n
    if n <= 5000:
        m = stats.norm.ppf((np.arange(1, n + 1) - .375) / (n + .25))
        w = float(np.corrcoef(np.sort(F.e), m)[0, 1] ** 2)
        u, v = np.log(n), np.log(np.log(n))
        z = (np.log(1 - w) - (-1.2725 + 1.0521 * (v - u))) / (1.0308 - .26758 * (v + 2 / u))
        out.append(row("Shapiro-Francia", w, "W'", float(stats.norm.sf(z)), "Normal errors"))
    return out, sk, ku


def collinear(F):
    """VIF of each regressor given all other columns, dummies included, and among the regressors alone."""
    r = []
    P = np.linalg.pinv(F.W.T @ F.W, hermitian=True)
    X = F.X
    for j in range(X.shape[1]):
        k = next(i for i in range(F.q) if np.array_equal(F.W[:, i], X[:, j])) if any(np.array_equal(F.W[:, i], X[:, j]) for i in range(F.q)) else None
        t = float(((X[:, j] - X[:, j].mean()) ** 2).sum())
        o = np.delete(X, j, 1)
        r.append((F.names[j], t * P[k, k] if k is not None else np.inf, 1 / max(1 - _aux(X[:, j], o)[1], 1e-300) if o.shape[1] else 1.))
    A = np.column_stack([X, np.ones(F.n)])
    s = np.linalg.svd(A / np.sqrt((A ** 2).sum(0)), compute_uv=False)
    return r, float(s[0] / s[-1])


def influence(F):
    n, q = F.n, F.q
    r = F.e / np.sqrt(F.s2 * (1 - F.h))
    cook, dff = r ** 2 * F.h / (1 - F.h) / q, F.t * np.sqrt(F.h / (1 - F.h))
    p = np.minimum(1, 2 * stats.t.sf(np.abs(F.t), F.df - 1) * n)
    return dict(t=F.t, h=F.h, cook=cook, dffits=dff, bonf=p, lim=dict(h=2 * q / n, cook=4 / n, dffits=2 * np.sqrt(q / n)))
