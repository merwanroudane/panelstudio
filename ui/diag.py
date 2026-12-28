"""Diagnostic figures for panel data and panel residuals."""
import numpy as np
import plotly.graph_objects as go
from scipy import stats
from .colors import CAT
from .plots import INK, band, finish, grid, rgba

AX = dict(color="#8a7a5c", width=1.2, dash="dash")


def smooth(x, y, frac=.5):
    """Lowess curve, sorted by x."""
    from statsmodels.nonparametric.smoothers_lowess import lowess
    x, y = np.asarray(x, float), np.asarray(y, float)
    g = np.isfinite(x) & np.isfinite(y)
    x, y = x[g], y[g]
    if len(x) < 10 or np.ptp(x) == 0:
        return np.empty((0, 2))
    if len(x) > 4000:
        j = np.random.default_rng(0).choice(len(x), 4000, False)
        x, y = x[j], y[j]
    a = lowess(y, x, frac, 1, delta=.01 * np.ptp(x))
    return a[np.linspace(0, len(a) - 1, min(200, len(a))).astype(int)]


def dots(f, x, y, c, r, k, text=None, size=6, op=.5):
    if len(x) > 6000:                              # enough to see the cloud
        j = np.random.default_rng(0).choice(len(x), 6000, False)
        x, y, text = np.asarray(x)[j], np.asarray(y)[j], None if text is None else np.asarray(text)[j]
    f.add_scatter(x=x, y=y, mode="markers", marker=dict(size=size, color=c, opacity=op), text=text, showlegend=False, hovertemplate=("%{text}: " if text is not None else "") + "%{x:.4g}, %{y:.4g}<extra></extra>", row=r, col=k)


def cloud(items, ytitle="", nc=3, line=True, h=300, zero=False):
    """Small scatter plots with a smooth curve. items: (title, x, y, xtitle, text)."""
    nc = min(nc, len(items))
    nr = int(np.ceil(len(items) / nc))
    f = grid(nr, nc, [i[0] for i in items])
    for j, (_, x, y, xt, tx) in enumerate(items):
        r, k = j // nc + 1, j % nc + 1
        dots(f, x, y, CAT[j % 8], r, k, tx)
        if line:
            s = smooth(x, y)
            f.add_scatter(x=s[:, 0], y=s[:, 1], mode="lines", line=dict(color=INK, width=2.4), name="Smooth curve", showlegend=j == 0, hoverinfo="skip", row=r, col=k)
        if zero:
            f.add_hline(y=0, line=AX, row=r, col=k)
        f.update_xaxes(title_text=xt, row=r, col=k)
    f.update_yaxes(title_text=ytitle, col=1)
    return finish(f, 110 + h * nr, line, unified=False)


def acf(e, i, t, K):
    """Panel autocorrelations of residuals and the number of pairs."""
    e = np.asarray(e, float)
    key = np.asarray(i, np.int64) * 10 ** 6 + np.asarray(t)
    o = np.argsort(key)
    key, e = key[o], e[o]
    out = []
    for k in range(1, K + 1):
        j = np.searchsorted(key, key - k)
        g = (j < len(key)) & (key[np.minimum(j, len(key) - 1)] == key - k)
        out.append((np.corrcoef(e[g], e[j[g]])[0, 1] if g.sum() > 4 else np.nan, int(g.sum())))
    return np.array(out)


def qq(f, e, r, k):
    s = np.sort((e - e.mean()) / e.std(ddof=1))
    n = len(s)
    q = stats.norm.ppf((np.arange(1, n + 1) - .5) / n)
    if n > 3000:
        j = np.unique(np.r_[np.linspace(0, n - 1, 2500).astype(int), np.arange(100), np.arange(n - 100, n)])
        s, q = s[j], q[j]
    f.add_scatter(x=q, y=s, mode="markers", marker=dict(size=5, color=CAT[4], opacity=.65), showlegend=False, hovertemplate="%{x:.2f}, %{y:.2f}<extra></extra>", row=r, col=k)
    f.add_scatter(x=[q[0], q[-1]], y=[q[0], q[-1]], mode="lines", line=AX, showlegend=False, hoverinfo="skip", row=r, col=k)
    f.update_xaxes(title_text="Normal quantile", row=r, col=k)
    f.update_yaxes(title_text="Standardised residual", row=r, col=k)


def dashboard(fit, e, i, t, tlab):
    """Six views of the residuals: against the fit, squared, against the past, autocorrelations, normal quantiles, spread by period."""
    f = grid(2, 3, ["Residuals and fitted values", "Squared residuals and fitted values", "Residual and its first lag", "Autocorrelations", "Normal quantiles", "Spread by period"])
    for v, k, c in ((e, 1, 0), (e * e, 2, 1)):
        dots(f, fit, v, CAT[c], 1, k)
        s = smooth(fit, v)
        f.add_scatter(x=s[:, 0], y=s[:, 1], mode="lines", line=dict(color=INK, width=2.4), name="Smooth curve", showlegend=k == 1, hoverinfo="skip", row=1, col=k)
        f.update_xaxes(title_text="Fitted value", row=1, col=k)
    f.add_hline(y=0, line=AX, row=1, col=1)
    key = np.asarray(i, np.int64) * 10 ** 6 + np.asarray(t)
    o = np.argsort(key)
    j = np.searchsorted(key[o], key - 1)
    g = (j < len(key)) & (key[o][np.minimum(j, len(key) - 1)] == key - 1)
    a, b = e[o][j[g]], e[g]
    if g.sum() > 4:
        dots(f, a, b, CAT[2], 1, 3)
        s = np.polyfit(a, b, 1)
        z = np.array([a.min(), a.max()])
        f.add_scatter(x=z, y=np.polyval(s, z), mode="lines", line=dict(color=INK, width=2.2), showlegend=False, hoverinfo="skip", row=1, col=3)
    f.update_xaxes(title_text="Previous period", row=1, col=3)
    T = len(np.unique(t))
    r = acf(e, i, t, min(T - 2, 12)) if T > 2 else np.empty((0, 2))
    if len(r):
        x = np.arange(1, len(r) + 1)
        w = 1.96 / np.sqrt(np.maximum(r[:, 1], 1))
        band(f, x, -w, w, rgba("#8a7a5c", .2), "95% band without correlation", 2, 1, True)
        f.add_bar(x=x, y=r[:, 0], marker_color=CAT[3], width=.5, showlegend=False, hovertemplate="lag %{x}: %{y:.3f}<extra></extra>", row=2, col=1)
    f.update_xaxes(title_text="Lag", row=2, col=1)
    qq(f, e, 2, 2)
    u = np.unique(t)
    sd = np.array([e[t == v].std() for v in u])
    f.add_scatter(x=tlab(u), y=sd, mode="lines+markers", line=dict(color=CAT[5], width=2.2), showlegend=False, hovertemplate="%{x}: %{y:.4g}<extra></extra>", row=2, col=3)
    f.update_yaxes(rangemode="tozero", title_text="Standard deviation", row=2, col=3)
    return finish(f, 720, True, unified=False)


def pvals(rows, title="", level=.05):
    """All p-values of a set of tests on one line each."""
    g = [r for r in rows if np.isfinite(r["p"])]
    p = np.array([r["p"] for r in g])
    f = go.Figure(go.Scatter(x=np.maximum(p, 1e-6), y=[r["test"] + " " * j for j, r in enumerate(g)], mode="markers", marker=dict(size=11, color=[CAT[6] if a < level else CAT[4] for a in p], line=dict(color="#fff", width=1.5)),
                             hovertemplate="%{y}: p = %{x:.4f}<extra></extra>", showlegend=False))
    f.add_vline(x=level, line=dict(color=INK, dash="dash", width=1.4), annotation_text="5%", annotation_position="top")
    f.update_xaxes(type="log", title_text="p-value, logarithmic scale", range=[-6.2, .15], tickvals=[1e-6, 1e-4, .01, .05, .2, 1], ticktext=["<0.00001", "0.0001", "0.01", "0.05", "0.2", "1"])
    f.update_yaxes(autorange="reversed")
    return finish(f, 110 + 25 * len(g), unified=False)


def box(groups, names, ytitle="", h=400, xtitle=""):
    f = go.Figure()
    many = len(groups) > 60
    for j, (g, n) in enumerate(zip(groups, names)):
        f.add_box(y=g, name=str(n), marker=dict(color=CAT[j % 8], size=4), line=dict(width=1.3), showlegend=False, boxpoints=False if many else "outliers")
    f.update_yaxes(title_text=ytitle)
    f.update_xaxes(title_text=xtitle, type="category", showticklabels=not many)
    return finish(f, h, unified=False)


def density(f, x, c, name, r, k, show=True, fill=True):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3 or np.ptp(x) == 0:
        return
    if len(x) > 5000:
        x = np.quantile(x, np.linspace(0, 1, 5000))
    d = stats.gaussian_kde(x)
    h = d.factor * x.std(ddof=1)
    g = np.linspace(x.min() - 2 * h, x.max() + 2 * h, 160)
    f.add_scatter(x=g, y=d(g), mode="lines", line=dict(color=c, width=2.3), fill="tozeroy" if fill else None, fillcolor=rgba(c, .16), name=name, legendgroup=name, showlegend=show, hovertemplate="%{x:.4g}<extra>" + name + "</extra>", row=r, col=k)


def means(x, m, se, ytitle="", xtitle="", ref=None, line=True, z=1.96, h=380):
    """Group means with intervals."""
    f = go.Figure(go.Scatter(x=x, y=m, mode="lines+markers" if line else "markers", error_y=dict(type="data", array=z * np.nan_to_num(se), thickness=1.3, width=3), line=dict(color=CAT[0], width=1.8), marker=dict(size=7, color=CAT[1]), hovertemplate="%{x}: %{y:.4g}<extra></extra>", showlegend=False))
    if ref is not None:
        f.add_hline(y=ref, line=AX)
    f.update_yaxes(title_text=ytitle)
    f.update_xaxes(title_text=xtitle, type="category", showticklabels=len(x) <= 60)
    return finish(f, h, unified=False)
