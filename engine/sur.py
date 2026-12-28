"""Mean group of seemingly unrelated regressions, with or without Fourier terms and cross-section averages.

Developed by Dr Merwan Roudane. Conventions of xtfmg and xtsurmg.
"""
import numpy as np
from .base import Fit, ModelError, cd, csmean, cube, fourier, mg, syminv


def fmg(df, y, xs, sur=False, k=0., csa=False, trend=False, iterate=False, cb=None):
    A, ids, t = cube(df, [y] + list(xs))
    T, N = A[y].shape
    C = [A[v] for v in xs]
    n = list(xs)
    kx = len(xs)
    if k:
        C += list(fourier(T, N, k))
        n += ["sin", "cos"]
    kf = len(C)
    if csa:
        C += [csmean(A[v]) for v in [y] + list(xs)]
    if trend:
        C.append(np.repeat(np.arange(1., T + 1)[:, None], N, 1))
    X = np.stack(C + [np.ones((T, N))], 2)
    Y = A[y]
    ok = np.isfinite(Y) & np.isfinite(X).all(2)
    p = X.shape[2]
    if sur:
        r = ok.any(1)
        X, Y, ok, t = X[r], Y[r], ok[r], t[r]
        if not ok.all():
            raise ModelError("The SUR estimators need a balanced panel for the chosen variables.")
        if len(Y) <= N:
            raise ModelError(f"The SUR estimators need more periods than units, because the error covariance between units must be estimated. The panel has {len(Y)} periods and {N} units.")
        if csa:
            raise ModelError("Cross-section averages and SUR weighting cannot be combined: the averages already make the residuals sum to almost zero over the units.")
    use = [i for i in range(N) if ok[:, i].sum() > p + 1]
    if len(use) < 2:
        raise ModelError(f"Each unit needs more than {p + 1} usable periods.")
    B, S, E = np.zeros((N, p)), np.zeros((N, p)), np.full(Y.shape, np.nan)
    for i in use:
        f = Fit(Y[ok[:, i], i], X[ok[:, i], i])
        B[i], S[i] = f.b, f.se()
        E[ok[:, i], i] = f.u
    Sig = None
    if sur:
        X2 = X.transpose(1, 0, 2)
        G = np.einsum("ita,jtb->ijab", X2, X2)
        g = np.einsum("ita,tj->ija", X2, Y)
        for it in range(200 if iterate else 1):
            Sig = E.T @ E / len(Y)
            if np.linalg.cond(Sig) > 1e14:
                raise ModelError("The error covariance between units is singular. The number of periods is too small for this number of units.")
            P = syminv(Sig)
            M = (P[:, :, None, None] * G).transpose(0, 2, 1, 3).reshape(N * p, N * p)
            Mi = syminv(M)
            new = (Mi @ np.einsum("ij,ija->ia", P, g).ravel()).reshape(N, p)
            d = np.abs(new - B).max()
            B, S = new, np.sqrt(np.diag(Mi)).reshape(N, p)
            E = Y - np.einsum("tia,ia->ti", X, B)
            if d < 1e-8:
                break
    Bk = B[use][:, :kf]
    b, V = mg(Bk)
    F = None
    if k:
        F = X[:, use, kx] * B[use, kx] + X[:, use, kx + 1] * B[use, kx + 1]
    R = None
    bp = None
    if Sig is not None:
        s = np.sqrt(np.diag(Sig))
        R = Sig / np.outer(s, s)
    return dict(names=n, b=b, V=V, se=np.sqrt(np.diag(V)), Bi=Bk, SEi=S[use][:, :kf], ids=ids[use], U=E, cd=cd(E), t=t, path=F, corr=R, n=int(ok[:, use].sum()), N=len(use), T=len(Y))
