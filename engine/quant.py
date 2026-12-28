"""Quantile regression pieces: bandwidths, coefficients, sandwich variances.

Developed by Dr Merwan Roudane.
"""
import numpy as np
from .base import NORM, ModelError, syminv
from .qreg import rq


def hs(n, tau, level=.95):
    """Hall and Sheather (1988) bandwidth."""
    z = NORM.ppf(tau)
    f = NORM.pdf(z)
    return min(n ** (-1 / 3) * NORM.ppf(.5 + level / 2) ** (2 / 3) * (1.5 * f ** 2 / (2 * z ** 2 + 1)) ** (1 / 3), .999 * min(tau, 1 - tau))


def qr(X, y, tau):
    s = np.sqrt((X ** 2).mean(0))
    s = np.where(s > 0, s, 1)
    m = max(np.std(y), 1e-12)
    return rq(np.ascontiguousarray(X / s), y / m, float(tau)) * m / s


def qvar(X, y, b, tau, vce="iid", cluster=None):
    """Covariance of one quantile regression: iid (fitted sparsity), kernel (Powell sandwich), cluster."""
    n = len(y)
    h = hs(n, tau)
    XX = X.T @ X
    if vce == "iid":
        s = X.mean(0) @ (qr(X, y, tau + h) - qr(X, y, tau - h)) / (2 * h)
        return tau * (1 - tau) * s ** 2 * syminv(XX)
    u = y - X @ b
    sc = min(u.std(), (np.quantile(u, .75) - np.quantile(u, .25)) / 1.34898) or u.std()
    c = max((NORM.ppf(tau + h) - NORM.ppf(tau - h)) * sc, 1e-10)
    D = syminv((X * NORM.pdf(u / c)[:, None] / c).T @ X)
    if cluster is None:
        return tau * (1 - tau) * D @ XX @ D
    g = X * (tau - (u < 0))[:, None]
    S = np.array([g[cluster == i].sum(0) for i in np.unique(cluster)])
    return D @ S.T @ S @ D * len(S) / (len(S) - 1)
