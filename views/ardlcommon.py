"""Pieces shared by the model pages: variable choice, coefficient tables, unit estimates, multipliers and residual tests."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm
from engine import depend as dp, unitroot as ur
from engine.base import ModelError, cube
from ui import plots as pl
from ui.colors import CAT
from ui.kit import P
from ui.report import cell, coef_table, stars, pval

D = lambda t, d: f"<a href='https://doi.org/{d}' target='_blank'>{t}</a>"
DETS = {"c": "Constant", "t": "Constant and trend"}
LEV = [90, 95, 99]


def pick(o, x, c=None, nx=2, xhelp=None, mx=None, xlab="Long-run regressors", dep="Dependent variable"):
    """Dependent variable and regressors."""
    if len(x.vars) < 2:
        st.warning("This page needs at least two numeric variables.")
        st.stop()
    c = c or st.columns([1, 2.4])
    y = o.sel(c[0], "y", dep, x.vars)
    rest = [v for v in x.vars if v != y]
    xs = o.multi(c[1], "x", xlab, rest, rest[:nx], help=xhelp, mx=mx)
    if not xs:
        st.warning("Choose at least one regressor.")
        st.stop()
    return y, xs


def arr(df, y, xs):
    a, ids, t = cube(df, [y] + list(xs))
    return a[y], np.stack([a[v] for v in xs], 2), ids, t


def pc(s, p, d=3):
    """Statistic with stars and the p-value in parentheses."""
    if isinstance(p, str):
        return f"{cell(float(s), d)} ({p})"
    s = float(s)
    a = f"{s:.{d}f}" if abs(s) < 1e6 else cell(s, d)
    return f"{a}{stars(p)} ({pval(p)})" if np.isfinite(p) else a


def dec(p, a=.05, yes="Reject H0", no="Do not reject H0"):
    return "–" if not np.isfinite(p) else yes if p < a else no


def long(names, b, se, level=95, ci=None):
    b, se = np.asarray(b, float), np.asarray(se, float)
    z = norm.isf((1 - level / 100) / 2)
    with np.errstate(all="ignore"):
        t = np.where(se > 0, b / se, np.nan)
    p = 2 * norm.sf(abs(t))
    lo, hi = (b - z * se, b + z * se) if ci is None else np.asarray(ci, float).reshape(-1, 2).T
    return pd.DataFrame({"Regressor": names, "Coefficient": b, "Std. error": se, "z": t, "p-value": p, f"{level}% lower": lo, f"{level}% upper": hi, "": [stars(v) for v in p]})


def compare(R, est, title, note="", names=None):
    """Several estimators side by side. est: label -> (names, b, se)."""
    names = names or list(dict.fromkeys(n for v in est.values() for n in v[0]))
    B, S = np.full((len(est), len(names)), np.nan), np.full((len(est), len(names)), np.nan)
    for i, (n, b, s) in enumerate(est.values()):
        for a, u, v in zip(n, b, s):
            B[i, names.index(a)], S[i, names.index(a)] = u, v
    d, num = coef_table(B, S, list(est), names)
    if len(est) > len(names) and sum(map(len, est)) > 80:       # many long labels: one row for each estimator
        d = coef_table(B.T, S.T, names, list(est))[0].rename(columns={"Regressor": "Estimator"})
    R.table(d, title, (note + " " if note else "") + "Standard errors in parentheses. *** p<0.01, ** p<0.05, * p<0.10.", numbers=num)
    return B, S, names


def dots(B, S, est, names, z=1.96):
    """Estimates with intervals, one small figure for each regressor."""
    nc = min(3, len(names))
    nr = int(np.ceil(len(names) / nc))
    f = pl.grid(nr, nc, list(names))
    for j in range(len(names)):
        ro, co = j // nc + 1, j % nc + 1
        for i, e in enumerate(est):
            if np.isfinite(B[i, j]):
                f.add_scatter(x=[B[i, j]], y=[e], mode="markers", marker=dict(size=10, color=CAT[i % 8]), error_x=dict(type="data", array=[z * S[i, j]], color=CAT[i % 8], thickness=2, width=0),
                              showlegend=False, hovertemplate="%{y}: %{x:.4g}<extra></extra>", row=ro, col=co)
        f.add_vline(x=0, line=dict(color="#8a7a5c", width=1, dash="dot"), row=ro, col=co)
        f.update_yaxes(showticklabels=co == 1, categoryorder="array", categoryarray=list(est)[::-1], row=ro, col=co)
    return pl.finish(f, 90 + (70 + 26 * len(est)) * nr, unified=False)


def unit_tab(o, R, x, ids, names, Bi, SEi=None, b=None, se=None, title="Unit estimates", key="un"):
    """One coefficient over the units: figure, and the table of all coefficients."""
    un = [x.unit(i) for i in ids]
    k = st.selectbox("Coefficient", range(len(names)), format_func=lambda i: names[i], key=o.k(key), persist_state=P)
    s = SEi[:, k] if SEi is not None else None
    band = (b[k] - 1.96 * se[k], b[k] + 1.96 * se[k]) if b is not None and np.isfinite(se[k]) else None
    R.fig(pl.caterpillar(Bi[:, k], s, un, names[k], None if b is None else b[k], band), f"{names[k]}: estimates by {x.idv}",
          ("Dots: units" + (" with 95% intervals. " if s is not None else ". ")) + ("Line and band: panel estimate with its 95% interval." if b is not None else ""))
    d = {x.idv: un}
    for j, n in enumerate(names):
        d[n] = Bi[:, j]
        if SEi is not None:
            d[f"s.e. {n}"] = SEi[:, j]
    R.table(pd.DataFrame(d), title)


def mult_tab(R, M, asym, H, level, text="permanent one-unit increase"):
    """Cumulative dynamic multipliers; pairs of partial sums share a figure."""
    h = np.arange(H + 1)
    solo = [v for v in M if not v.endswith(("+", "−"))]
    if solo:
        R.fig(pl.panels(h, [M[v][0] for v in solo], solo, "Response", "Periods", [(M[v][1], M[v][2]) for v in solo]), "Cumulative dynamic multipliers", f"Response of the dependent variable to a {text}, with {level}% bands.")
    for v in asym:
        a, b = M[v + "+"], M[v + "−"]
        f = pl.lines(h, [a[0], b[0]], [f"{v} rises", f"{v} falls"], "Response", "Periods", [(a[1], a[2]), (b[1], b[2])], zero=True)
        f.add_scatter(x=h, y=a[0] + b[0], mode="lines", name="Asymmetry (sum of the two)", line=dict(color="#555", width=1.8, dash="dash"), hovertemplate="%{y:.4g}")
        R.fig(f, f"Asymmetric multipliers of {v}", f"Response to a one-unit rise and to a one-unit fall, with {level}% bands. The dashed line is zero when the effects are symmetric.")
    d = pd.DataFrame({"Period": np.repeat(h, len(M)), "Regressor": list(M) * (H + 1), "Multiplier": np.array([M[v][0] for v in M]).T.ravel(), "Lower": np.array([M[v][1] for v in M]).T.ravel(), "Upper": np.array([M[v][2] for v in M]).T.ravel()})
    R.table(d, "Numbers: cumulative dynamic multipliers", show=False)


def asym_table(R, A):
    if not A:
        return
    R.table(pd.DataFrame([[a[0], a[1], a[2], pc(a[3], a[5]), dec(a[5], yes="Asymmetric", no="Symmetric"), a[6], a[7], pc(a[8], a[10]), dec(a[10], yes="Asymmetric", no="Symmetric")] for a in A],
                         columns=["Variable", "Long run +", "Long run −", "Wald (p)", "Long run at 5%", "Short run +", "Short run −", "Wald (p) ", "Short run at 5%"]), "Tests of symmetry", "H0: the positive and the negative changes have the same coefficient.")


def post_tab(o, R, x, U, ids, t, k=None, stable=True):
    """Tests on the residuals of a model: dependence between units, serial correlation, normality, unit root."""
    un = [x.unit(i) for i in ids]
    g = np.isfinite(U).sum(0) >= 8
    E = U[:, g]
    un = [u for u, a in zip(un, g) if a]
    if E.shape[1] < 2:
        st.info("The residual tests need at least two units with eight periods.")
        return
    c = dp.csd(E, 1)
    a = guard(dp.exponent_res, E)[0]
    R.table(pd.DataFrame([[a, b, p, dec(p)] for a, b, p in c["rows"]], columns=["Test", "Statistic", "p-value", "At 5%"]), "Residual cross-section dependence",
            f"H0: no dependence between units (CD: weak dependence). Mean correlation {c['mean']:.3f}, mean absolute correlation {c['abs']:.3f}."
            + (f" Exponent of dependence α: {a['a']:.3f} (s.e. {a['se']:.3f}); 0.5 or less is weak dependence (Bailey, Kapetanios and Pesaran 2019)." if a and np.isfinite(a["a"]) else ""))
    F = E[np.isfinite(E).all(1)]
    if len(F) >= 15:
        try:
            u = ur.cips(F - F.mean(0), "c", 1)
            i = ur.ips(F - F.mean(0), "c", 1)
            R.table(pd.DataFrame([["CIPS", u["cips"], ur.cipsp(u, "c")], ["IPS", i["stat"], pval(i["p"])]], columns=["Test", "Statistic", "p-value"]), "Unit root in the residuals", "H0: the residuals have a unit root. One lag. The critical values are those of observed series, so read them as a guide.")
        except (ModelError, np.linalg.LinAlgError, ValueError):
            pass
    d = dp.unitdiag(E, 2)
    R.table(pd.DataFrame({x.idv: un, "Durbin-Watson": d[:, 0]} | {n: [pc(a, b) for a, b in zip(d[:, j], d[:, j + 1])] for n, j in (("Ljung-Box (2)", 1), ("ARCH (1)", 3), ("Jarque-Bera", 5))}), "Residual diagnostics by unit",
            "p-values in parentheses. Share of units that reject at 5%: " + ", ".join(f"{n} {100 * np.nanmean(d[:, j] < .05):.0f}%" for n, j in (("serial correlation", 2), ("ARCH", 4), ("normality", 6))) + ".")
    if stable and len(t) == len(E):
        a, P, Q = dp.stability(E)
        R.table(pd.DataFrame({x.idv: un, "CUSUM": [pc(*v) for v in a[:, :2]], "CUSUM of squares": [pc(*v) for v in a[:, 2:]], "At 5%": ["–" if not np.isfinite(v[1]) else "Unstable" if min(v[1], v[3]) < .05 else "Stable" for v in a]}), "Stability of the parameters by unit",
                "H0: constant parameters and variance. Residual-based tests of Ploberger and Krämer (1992); p-values in parentheses.")
        f = pl.grid(1, 2, ["CUSUM", "CUSUM of squares"])
        tx, m = x.time(t), 1.12 * max(1.5, np.nanmax(np.abs(np.stack([P, Q]))))
        f.update_yaxes(range=[-m, m])
        for j, H in enumerate((P, Q)):
            for i, u in enumerate(un):
                bad = a[i, 2 * j + 1] < .05
                f.add_scatter(x=tx, y=H[:, i], mode="lines", line=dict(color="#C75B00" if bad else "#B9AE98", width=2 if bad else 1), connectgaps=True, showlegend=False, name=u, hovertemplate=u + ": %{y:.3f}<extra></extra>", row=1, col=j + 1)
            for b in (-1.358, 1.358):
                f.add_hline(y=b, line=dict(color="#3A2E1C", width=1.3, dash="dash"), row=1, col=j + 1)
        R.fig(pl.finish(f, 380, unified=False), "Stability over time", "One line for each unit, with the 5% bounds. Units that cross them are dark orange.")
    R.fig(pl.heat(c["R"], un, un, "Correlation", -1, 1, text=len(un) <= 14, height=max(380, 22 * len(un) + 120)), "Residual correlations between units")
    R.fig(pl.hists([F[np.isfinite(F)] if len(F) else E[np.isfinite(E)]], ["All residuals"], "Residual"), "Distribution of the residuals")


def cdnote(cd):
    return f"{cell(float(cd[0]), 3)} (p{'' if cd[1] < .001 else ' = '}{pval(cd[1])})"


def warnings(R, w):
    for a in w:
        R.note(a, "warning")


def guard(f, *a, **k):
    """Result, or the message when the test cannot be computed."""
    try:
        return f(*a, **k), None
    except ModelError as e:
        return None, str(e)
    except (np.linalg.LinAlgError, ValueError, IndexError, ZeroDivisionError, FloatingPointError):
        return None, "The test could not be computed with these data and options."


def lagopts(o, c1, c2, pmax=1, key=""):
    m = o.sel(c1, "crit" + key, "Lag length", {"fixed": "Fixed", "AIC": "AIC", "BIC": "BIC", "tstat": "General to specific"})
    p = o.int(c2, "p" + key, "Lags" if m == "fixed" else "Largest lag", pmax if m == "fixed" else 4, 0, 24)
    return m, int(p)
