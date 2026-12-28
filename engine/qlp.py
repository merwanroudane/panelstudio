"""Panel quantile local projections: responses of the conditional quantiles of an outcome at every horizon.

Developed by Dr Merwan Roudane. Jorda (2005) projections estimated by panel quantile regression, as in Adrian, Grinberg, Liang, Malik and Yu (2022) and in the
quantile projections by moments of Jorda, Kornejew, Schularick and Taylor (2022).
"""
import numpy as np
import pandas as pd
from . import feqr as fq
from .base import ModelError, NORM, CHI2
from .lin import Sample


def shifts(df, cols, ks):
    """Leads (negative k) and lags of the columns inside every unit; periods that are missing stay missing."""
    ix = pd.MultiIndex.from_arrays([df._id, df._t])
    out = {}
    for c in cols:
        s = pd.Series(df[c].to_numpy(float), index=ix)
        for k in ks:
            out[c, k] = s.reindex(pd.MultiIndex.from_arrays([df._id, df._t - k])).to_numpy()
    return out


class QLP:
    """est: fe (unit effects at every quantile), mm (quantiles via moments), koenker (effects common to the quantiles), canay, two (unit and period effects), pool.
    kind: level y(t+h), cum y(t+h) - y(t-1), diff y(t+h) - y(t+h-1). state: column with values in [0, 1], used at t-1. asym: increases and decreases of the impulse."""

    def __init__(self, df, y, x, controls, taus, H=8, p=2, kind="cum", est="mm", state=None, asym=False, vce="cluster", lags=None, current=True, common=False, reps=0, seed=1, lam=1., cb=None):
        self.y, self.x, self.taus, self.H, self.kind, self.est = y, x, [float(t) for t in taus], int(H), kind, est
        d = df[["_id", "_t"] + list(dict.fromkeys([y, x] + list(controls) + ([state] if state else [])))].sort_values(["_id", "_t"]).reset_index(drop=True)
        L = shifts(d, [y, x] + list(controls), range(-H, p + 2))
        if state:
            L[state, 1] = shifts(d, [state], [1])[state, 1]
            s = L[state, 1]
            if np.nanmin(s) < -1e-9 or np.nanmax(s) > 1 + 1e-9:
                raise ModelError("The state variable must be an indicator or a weight between 0 and 1.")
        D, nm = [], []
        z = L[x, 0]
        self.change = False
        if asym and (np.nanmin(z) >= 0 or np.nanmax(z) <= 0):                # a level has no signs: rises and falls are those of its changes
            z = L[x, 0] - L[x, 1]
            self.change = True
        imp = [(x, z)] if not asym else [(f"{x}, increase", np.where(np.isnan(z), np.nan, np.maximum(z, 0))), (f"{x}, decrease", np.where(np.isnan(z), np.nan, np.minimum(z, 0)))]
        R = []
        ch = kind != "level"
        g = lambda c, k: L[c, k] - L[c, k + 1] if ch else L[c, k]
        for k in range(1, p + 1):
            R += [(f"{'Δ' if ch else ''}{y}, lag {k}", g(y, k)), (f"{x}, lag {k}", L[x, k])]
        for c in controls:
            R += [(f"{c}{f', lag {k}' if k else ''}", L[c, k]) for k in range(0 if current else 1, p + 1)]
        if state:
            I = [(n + f", {state} = {v}", a * w) for n, a in imp for v, w in ((1, s), (0, 1 - s))]
            R = [(n + f", {state} = {v}", a * w) for n, a in R for v, w in ((1, s), (0, 1 - s))] + [(state, s)]
            imp = I
        self.imp = [n for n, _ in imp]
        self.names = self.imp + [n for n, _ in R]
        W = np.column_stack([a for _, a in imp + R])
        Y = np.column_stack([L[y, -h] if kind == "level" else L[y, -h] - (L[y, 1] if kind == "cum" else L[y, 1 - h]) for h in range(H + 1)])
        m, k = len(self.imp), W.shape[1]
        ok = np.isfinite(W).all(1)
        if common:
            ok &= np.isfinite(Y).all(1)
        self.F, self.n = [], []
        B, SE = np.empty((H + 1, len(taus), m)), np.empty((H + 1, len(taus), m))
        self.S = []
        data = pd.DataFrame(np.column_stack([Y, W]), columns=[f"y{h}" for h in range(H + 1)] + [f"x{j}" for j in range(k)])
        data.insert(0, "_t", d._t), data.insert(0, "_id", d._id)
        self.data, xs = data[ok], [f"x{j}" for j in range(k)]
        for h in range(H + 1):
            q = self.data[["_id", "_t", f"y{h}"] + xs].dropna()
            if len(q) < k + q._id.nunique() + 10:
                raise ModelError(f"Too few observations at horizon {h}. Use a shorter horizon or fewer lags.")
            S = Sample(q, [f"y{h}"] + xs)
            v = vce if vce != "nw" else "cs"
            F = fit(est, S, S.y(f"y{h}"), S.X(xs), self.names, self.taus, v, lam, h if lags is None else lags)
            B[h], SE[h] = F.b[:, :m], F.se[:, :m]
            self.F.append(F), self.n.append(S.n), self.S.append(S)
            if cb:
                cb((h + 1) / (H + 1) * (1 if not reps else .15))
        self.b, self.se = B, SE
        self.N = int(self.data._id.nunique())
        self.draws = None
        if reps:
            self._boot(reps, seed, xs, m, lam, cb)

    def _boot(self, reps, seed, xs, m, lam, cb):
        """Whole units are resampled; the same draw is used at all horizons and quantiles, so that joint tests and simultaneous bands are possible."""
        r = np.random.default_rng(seed)
        ids = self.data._id.to_numpy()
        u, st = np.unique(ids, return_index=True)
        ru = np.split(np.arange(len(ids)), st[1:])
        A, t = self.data[[f"y{h}" for h in range(self.H + 1)] + xs].to_numpy(), self.data._t.to_numpy()
        H1 = self.H + 1
        D = []
        for b in range(reps):
            p = r.integers(0, len(u), len(u))
            ix = np.concatenate([ru[j] for j in p])
            g = np.repeat(np.arange(len(u)), [len(ru[j]) for j in p])
            M, o = A[ix], np.empty((H1, len(self.taus), m))
            try:
                for h in range(H1):
                    ok = np.isfinite(M[:, h])
                    s = fq.Draw(g[ok], t[ix][ok])
                    s.balanced = False
                    o[h] = fit(self.est, s, M[ok, h], M[ok][:, H1:], self.names, self.taus, None, lam).b[:, :m]
                D.append(o)
            except (ModelError, np.linalg.LinAlgError, ValueError):
                pass
            if cb:
                cb(.15 + .85 * (b + 1) / reps)
        if len(D) < 20:
            raise ModelError("Too few bootstrap samples could be estimated.")
        self.draws = np.array(D)
        self.se = self.draws.std(0, ddof=1)

    def band(self, level=95):
        z = NORM.ppf(.5 + level / 200)
        return self.b - z * self.se, self.b + z * self.se

    def supt(self, level=95):
        """Simultaneous bands over the horizons for each quantile (Montiel Olea and Plagborg-Moller 2019)."""
        if self.draws is None:
            return None
        t = np.abs(self.draws - self.b) / self.se
        c = np.quantile(t.max(1), level / 100, axis=0)
        return self.b - c * self.se, self.b + c * self.se, c

    def tests(self, j=0):
        """Is the response the same at all quantiles, horizon by horizon; symmetric; zero."""
        out = []
        for h, F in enumerate(self.F):
            e = F.equal([j]) if len(self.taus) > 1 else (np.nan,) * 3
            s = F.symmetric([j]) or (np.nan,) * 3
            z = F.wald([F.pick(i, j) for i in range(F.m)])
            lo = F.wald([F.pick(0, j) - F.pick(F.m - 1, j)]) if F.m > 1 else (np.nan,) * 3
            out.append([h, *z, *e, *s, *lo])
        return np.array(out, float)

    def joint(self, j=0):
        """Tests over all horizons at once, from the bootstrap of whole units: no response, the same response at all quantiles."""
        if self.draws is None:
            return None
        b, d = self.b[:, :, j], self.draws[:, :, :, j]
        out = []
        for n, f in (("No response at any horizon and quantile", lambda v: v), ("The same response at all quantiles", lambda v: v - v.mean(-1, keepdims=True))):
            if n[0] == "T" and len(self.taus) < 2:
                continue
            a, z = f(b[None])[0], f(d) - f(b[None])
            s = z.std(0, ddof=1)
            s = np.where(s > 1e-12, s, np.inf)
            t, w = np.abs(a / s), np.abs(z / s)
            out.append((n, float(t.max()), (1 + (w.max((1, 2)) >= t.max()).sum()) / (len(w) + 1), float((t ** 2).mean()), (1 + ((w ** 2).mean((1, 2)) >= (t ** 2).mean()).sum()) / (len(w) + 1)))
        return out

    def statediff(self, asym=False):
        """Difference between the two states, or between the effect of an increase and of a decrease, at every horizon and quantile."""
        m = len(self.imp)
        if m < 2:
            return None
        P = [(0, 1)] if m == 2 else [(0, 1), (2, 3), (0, 2), (1, 3)]
        R = []
        for a, b in P:
            for h, F in enumerate(self.F):
                for i, t in enumerate(self.taus):
                    w = F.wald([F.pick(i, a) - F.pick(i, b)])
                    R.append([self.imp[a], self.imp[b], h, t, self.b[h, i, a] - self.b[h, i, b], w[0], w[2]])
        return R

    def path(self, unit=None):
        """Conditional quantiles of the outcome from the last period with data: the term structure of risk."""
        S = self.S
        xs = [c for c in self.data.columns if c[0] == "x"]
        d = self.data if unit is None else self.data[self.data._id == unit]
        if not len(d):
            raise ModelError("This unit has no complete row of regressors.")
        r = d[d._t == d._t.max()]
        w = r[xs].to_numpy().mean(0)
        Q = np.empty((self.H + 1, len(self.taus)))
        for h, F in enumerate(self.F):
            al = np.zeros(len(self.taus)) if F.alpha is None else F.alpha.mean(1) if unit is None or unit not in set(S[h].ids) else F.alpha[:, list(S[h].ids).index(unit)]
            b = F.b
            c = b[:, self.names.index("Constant")] if "Constant" in self.names else (b[:, -1] if b.shape[1] > len(self.names) else 0)
            Q[h] = b[:, :len(self.names)] @ w + al + c
        return np.sort(Q, 1), int(r._t.iloc[0])


def fit(est, S, y, X, names, taus, vce, lam=1., lags=0):
    """One panel quantile regression; vce None: coefficients only."""
    q = vce or "cluster"
    if vce is None and est in ("fe", "two"):
        b = np.array([fq._fe(S, y, X, t, per=est == "two")[1][:X.shape[1]] for t in taus])
        return fq.QFit(names, taus, b)
    if est in ("fe", "two"):
        return fq.dummies(S, y, X, names, taus, q, per=est == "two", **({"lags": lags} if q == "cs" else {}))
    if est == "mm":
        return fq.mmqr(S, y, X, names, taus, q)
    if est == "koenker":
        if vce is None:
            return fq.QFit(names, taus, fq.pfe(S, y, X, taus, lam)[1][:, :-1])
        return fq.koenker(S, y, X, names, taus, lam, vce=q)
    if est == "canay":
        if vce is None:
            return fq.QFit(names, taus, fq.canay(S, y, X, names, taus, vce="cluster").b[:, :-1])
        return fq.canay(S, y, X, names, taus, vce=q)
    return fq.pooled(S, y, X, names, taus, q)
