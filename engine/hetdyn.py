"""Heterogeneous dynamics: the distribution over units of the mean, the autocovariance and the autocorrelation (Okui and Yanagi 2019, 2020).
Each unit has its own mean, variance and persistence. Short series bias their distribution; the half-panel and the third-order jackknife remove the leading terms."""
import numpy as np
from scipy import stats
from .base import ModelError

METHODS = {"naive": "No correction", "hpj": "Half-panel jackknife", "toj": "Third-order jackknife"}
MOMENTS = ["Mean of the means", "Mean of the autocovariances", "Mean of the autocorrelations", "Variance of the means", "Variance of the autocovariances", "Variance of the autocorrelations",
           "Correlation of mean and autocovariance", "Correlation of mean and autocorrelation", "Correlation of autocovariance and autocorrelation"]


def acov(Y, k):
    D = Y - Y.mean(1, keepdims=True)
    T = Y.shape[1]
    return (D[:, :T - k] * D[:, k:]).sum(1) / (T - k)


def quantities(Y, kv=0, kr=1):
    """Mean, autocovariance of order kv and autocorrelation of order kr of each unit."""
    v = acov(Y, 0)
    if (v <= 1e-14 * max(float((Y ** 2).mean()), 1e-300)).any():
        raise ModelError("At least one unit does not vary over time in the full or in a split sample. Leave it out.")
    return np.c_[Y.mean(1), acov(Y, kv), acov(Y, kr) / v]


def splits(Y, kv, kr, method):
    """Quantities of the whole sample and of its parts, with the jackknife weight of each."""
    T = Y.shape[1]
    out = [(1., quantities(Y, kv, kr))]
    if method == "naive":
        return out
    need = max(kv, kr) + 2
    q = T // (2 if method == "hpj" else 3)
    if q < need:
        raise ModelError(f"{METHODS[method]}: {T} periods are too few. The parts need at least {need} periods each.")

    def parts(sizes, w):
        n = sum(len(s) for s in sizes)
        for s in sizes:
            a = 0
            for m in s:
                out.append((w / n, quantities(Y[:, a:a + m], kv, kr)))
                a += m
    h, r = T // 2, T % 2
    halves = [(h, h)] if not r else [(h, h + 1), (h + 1, h)]
    if method == "hpj":
        out[0] = (2., out[0][1])
        parts(halves, -1.)
        return out
    out[0] = (3.536, out[0][1])
    parts(halves, -4.072)
    q, r = T // 3, T % 3
    parts([(q, q, q)] if not r else [tuple(q + (i == j if r == 1 else i != j) for i in range(3)) for j in range(3)], 1.536)
    return out


def draws(N, B, seed):
    """How often each unit appears in each bootstrap sample of units."""
    return np.random.default_rng(seed).multinomial(N, np.full(N, 1 / N), size=B).astype(float)


def _mom(Q, W):
    """Nine moments for each row of weights."""
    N = len(Q)
    c = Q.mean(0)
    Z = Q - c
    m = W @ Z / N
    s = [(W @ (Z[:, i] * Z[:, j]) / N - m[:, i] * m[:, j]) * N / (N - 1) for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = [s[3] / np.sqrt(s[0] * s[1]), s[4] / np.sqrt(s[0] * s[2]), s[5] / np.sqrt(s[1] * s[2])]
    return np.column_stack([m + c] + s[:3] + r)


def moments(S, W, level=95):
    """Bias-corrected moments, bootstrap standard errors and intervals. S from splits, W from draws."""
    N = len(S[0][1])
    one = np.ones((1, N))
    est = sum(w * _mom(Q, one) for w, Q in S)[0]
    bt = sum(w * _mom(Q, W) for w, Q in S)
    a = (100 - level) / 200
    return dict(b=est, se=bt.std(0, ddof=1), lo=np.nanquantile(bt, a, 0), hi=np.nanquantile(bt, 1 - a, 0))


def grid(Q, n=101):
    return np.linspace(Q[:, 0].min(), Q[:, 0].max(), n) if Q.ndim > 1 else np.linspace(Q.min(), Q.max(), n)


def cdf(S, j, W, x, level=95):
    """Distribution function of quantity j on the grid x, monotone and between zero and one, with pointwise bootstrap intervals."""
    N = len(S[0][1])
    I = [(w, (Q[:, j][:, None] <= x).astype(float)) for w, Q in S]
    est = sum(w * i.mean(0) for w, i in I)
    bt = sum(w * (W @ i) / N for w, i in I)
    a = (100 - level) / 200
    f = lambda v: np.sort(np.clip(v, 0, 1))
    return dict(x=x, f=f(est), lo=f(np.quantile(bt, a, 0)), hi=f(np.quantile(bt, 1 - a, 0)))


def _inv(x, F, p):
    """Smallest point where a monotone step function reaches p."""
    return x[np.minimum(np.searchsorted(F, p - 1e-12), len(x) - 1)]


def quantiles(S, j, W, probs, level=95):
    """Quantiles over the units from the corrected distribution function, with bootstrap intervals."""
    N = len(S[0][1])
    x = np.unique(np.concatenate([Q[:, j] for _, Q in S]))
    if len(x) > 1500:
        x = np.quantile(x, np.linspace(0, 1, 1500))
    I = [(w, (Q[:, j][:, None] <= x).astype(float)) for w, Q in S]
    mono = lambda v: np.sort(np.clip(v, 0, 1), -1)
    probs = np.asarray(probs, float)
    est = _inv(x, mono(sum(w * i.mean(0) for w, i in I)), probs)
    bt = mono(sum(w * (W @ i) / N for w, i in I))
    B = np.array([_inv(x, v, probs) for v in bt])
    a = (100 - level) / 200
    return dict(p=probs, q=est, se=B.std(0, ddof=1), lo=np.quantile(B, a, 0), hi=np.quantile(B, 1 - a, 0))


def bandwidth(x):
    """Two-stage direct plug-in bandwidth of Sheather and Jones for the normal kernel."""
    n = len(x)
    iqr = np.subtract(*np.quantile(x, [.75, .25])) / 1.349
    sd = x.std(ddof=1)
    s = min(sd, iqr) if iqr > 0 else sd
    z = (x - x.mean()) / s

    def psi(r, g):
        t = 0.
        for a in range(0, n, 1000):
            u = (z[a:a + 1000, None] - z) / g
            h = {4: u ** 4 - 6 * u ** 2 + 3, 6: u ** 6 - 15 * u ** 4 + 45 * u ** 2 - 15}[r]
            t += float((h * np.exp(-u * u / 2)).sum())
        return t / np.sqrt(2 * np.pi) / (n * n * g ** (r + 1))
    p6 = psi(6, (2 * np.sqrt(2) ** 9 / (7 * n)) ** (1 / 9))
    p4 = psi(4, (-3 * np.sqrt(2 / np.pi) / (p6 * n)) ** (1 / 7))
    return float(s * (4 * np.pi) ** -.1 * (1 / (p4 * n)) ** .2)


def density(S, j, x, h=None, level=95):
    """Kernel density of quantity j over the units; the interval uses the asymptotic variance."""
    X = S[0][1][:, j]
    N = len(X)
    h = h or bandwidth(X)
    k = [(w, stats.norm.pdf((x[None] - Q[:, j][:, None]) / h) / h) for w, Q in S]
    est = np.maximum(sum(w * a.mean(0) for w, a in k), 0)
    v = sum(w * a for w, a in k).std(0, ddof=1) / np.sqrt(N)      # the units are independent: spread of their contributions
    z = stats.norm.ppf(.5 + level / 200)
    return dict(x=x, f=est, se=v, lo=np.maximum(est - z * v, 0), hi=est + z * v, h=h)


def wide(df, v, demean=False):
    """Complete units of variable v as a matrix; returns also their numbers and how many were left out."""
    A = df.pivot(index="_id", columns="_t", values=v)
    A = A.reindex(columns=range(int(df._t.min()), int(df._t.max()) + 1))
    ok = A.notna().all(axis=1)
    Y = A[ok].to_numpy(float)
    if len(Y) < 10:
        raise ModelError(f"{v}: only {len(Y)} units have a value in every period. The method needs complete series; balance the panel on the Data page.")
    if demean:
        Y = Y - Y.mean(0) + Y.mean()
    return Y, A.index[ok].to_numpy(), int((~ok).sum())
