"""Pieces shared by the model pages: variable choice, covariance options, coefficient tables, tests and figures."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm
from engine import tests as ts
from engine.lin import HC, KERN, VCE, Sample, gmean
from engine.base import ModelError, cube
from ui import diag as dg, plots as pl
from ui.colors import CAT
from ui.kit import P
from ui.report import cell, coef_table, stars, pval

AX = lambda t, k: f"<a href='https://arxiv.org/abs/{k}' target='_blank'>{t}</a>"
D = lambda t, d: f"<a href='https://doi.org/{d}' target='_blank'>{t}</a>"
DETS = {"c": "Constant", "t": "Constant and trend"}
LEV = [90, 95, 99]


def pick(o, x, c=None, nx=2, xhelp=None, mx=None, xlab="Regressors", dep="Dependent variable"):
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


# ------------------------------------------------------------- static models
EFFECT = {"fe": "Unit effects", "two": "Unit and period effects", "pool": "No effects (pooled)", "re": "Random effects", "fd": "First differences"}


def vceopts(o, kinds=("cluster", "robust", "iid", "two", "time", "dk", "nw", "hc2", "hc3"), key="", default=0):
    """Covariance choice shared by the least squares pages; returns the arguments of vcov."""
    c = st.columns([1.6, 1, 1, 1])
    v = o.sel(c[0], "vce" + key, "Standard errors", {k: VCE[k] for k in kinds}, index=default)
    k = dict(vce=v)
    if v in ("dk", "nw"):
        k["kernel"] = o.sel(c[1], "kern" + key, "Kernel", KERN)
        a = o.tog(c[2], "auto" + key, "Automatic lags", True, help="4 (T/100)^(2/9), the usual rule.")
        l = o.int(c[3], "lagv" + key, "Lags", 2, 0, 50, off=a)
        k["lags"] = None if a else int(l)
    elif v == "robust":
        k["hc"] = o.sel(c[1], "hc" + key, "Correction", HC)
    return k


def vcenote(k):
    return VCE[k["vce"]] + (f", {k['hc']}" if k.get("hc") else "") + (f", {KERN[k['kernel']]} kernel" if k.get("kernel") else "") + " standard errors."


def coefs(r, level=95):
    """Coefficient table that uses the degrees of freedom of the model."""
    c = np.column_stack(r.ci(level))
    return pd.DataFrame({"Regressor": r.names, "Coefficient": r.b, "Std. error": r.se, "t" if np.all(np.isfinite(r.df)) else "z": r.tstat, "p-value": r.p, f"{level}% lower": c[:, 0], f"{level}% upper": c[:, 1], "": [stars(v) for v in r.p]})


def models(R, M, title, note="", foot=()):
    """Several models side by side, journal layout, with a footer. M: label -> Res; foot: list of (name, label -> text)."""
    nm = list(dict.fromkeys(n for r in M.values() for n in r.names))
    nm = [n for n in nm if n != "Constant"] + (["Constant"] if "Constant" in nm else [])
    rows, num = [], []
    for n in nm:
        a, b = [n], [""]
        for k, r in M.items():
            if n in r.names and np.isfinite(r.b[r.names.index(n)]):
                i = r.names.index(n)
                p = np.asarray(r.p)[i]
                a.append(cell(float(r.b[i])) + stars(p)), b.append(f"({cell(float(r.se[i]))})" if np.isfinite(r.se[i]) else "")
                num.append(dict(Model=k, Regressor=n, Coefficient=r.b[i], SE=r.se[i], p=p))
            else:
                a.append(""), b.append("")
        rows += [a, b]
    f = [("Observations", lambda r: str(int(r.n)) if hasattr(r, "n") else "–")]
    for g, h in f + list(foot):
        rows.append([g] + [h(r) if callable(h) else h.get(k, "–") for k, r in M.items()])
    R.table(pd.DataFrame(rows, columns=["Regressor"] + list(M)), title, (note + " " if note else "") + "Standard errors in parentheses. *** p<0.01, ** p<0.05, * p<0.10.", numbers=pd.DataFrame(num))
    k = max(M, key=lambda k: len(M[k].names))
    return nm, k


def dotsm(R, M, title, names=None, note="Dots: estimates. Lines: 95% intervals.", mx=9):
    """Estimates of several models, one small figure for each regressor."""
    nm = names or [n for n in dict.fromkeys(n for r in M.values() for n in r.names) if n != "Constant"][:mx]
    if not nm or len(M) < 1:
        return
    B, S = np.full((len(M), len(nm)), np.nan), np.full((len(M), len(nm)), np.nan)
    for i, r in enumerate(M.values()):
        for j, n in enumerate(nm):
            if n in r.names:
                q = r.names.index(n)
                B[i, j], S[i, j] = r.b[q], np.nan_to_num(r.se[q])
    R.fig(dots(B, S, list(M), nm), title, note)


def testtab(R, rows, title, note="", yes="Reject H0", no="Do not reject H0"):
    """Table of the test rows of engine.tests."""
    if not rows:
        return
    n = [r["note"] for r in rows]
    d = pd.DataFrame({"Test": [r["test"] for r in rows], "Statistic": [r["stat"] for r in rows], "Distribution": [r["dist"] for r in rows], "p-value": [r["p"] for r in rows], "At 5%": [dec(r["p"], yes=yes, no=no) for r in rows], "Null hypothesis": [r["h0"] for r in rows]})
    if any(n):
        d["Remark"] = n
    R.table(d, title, note)


def r2foot(M):
    g = lambda k: {a: cell(float(r.r2[k]), 3) for a, r in M.items() if isinstance(getattr(r, "r2", None), dict)}
    return [("R², within", g("within")), ("R², between", g("between")), ("R², overall", g("overall"))]


def rowdata(x, S, **c):
    """Rows of the sample with readable unit and period labels."""
    return pd.DataFrame({x.idv: [x.unit(S.ids[i]) for i in S.id], x.tv: [x.tlab(t) for t in S.tt]} | c)


def fitfig(R, S, y, ue, ylab):
    """Observed against fitted values, and the residuals over time."""
    f = pl.grid(1, 2, ["Observed and fitted", "Residuals by period"])
    e = ue - gmean(ue, S.id)
    fit = y - e
    f.add_scatter(x=fit, y=y, mode="markers", marker=dict(size=6, color=CAT[0], opacity=.55), showlegend=False, hovertemplate="fitted %{x:.4g}, observed %{y:.4g}<extra></extra>", row=1, col=1)
    a = [min(fit.min(), y.min()), max(fit.max(), y.max())]
    f.add_scatter(x=a, y=a, mode="lines", line=dict(color="#8a7a5c", dash="dash", width=1.4), showlegend=False, hoverinfo="skip", row=1, col=1)
    f.add_scatter(x=S.tt, y=e, mode="markers", marker=dict(size=6, color=CAT[1], opacity=.55), showlegend=False, hovertemplate="%{y:.4g}<extra></extra>", row=1, col=2)
    f.add_hline(y=0, line=dict(color="#8a7a5c", width=1), row=1, col=2)
    f.update_xaxes(title_text="Fitted, unit means included", row=1, col=1)
    f.update_xaxes(title_text="Period", row=1, col=2)
    f.update_yaxes(title_text=ylab, row=1, col=1)
    return pl.finish(f, 380, unified=False)


def verdict(rows):
    """One line for each family of tests: how many reject, the smallest p-value after the Bonferroni correction, and what follows."""
    out = []
    for k, (r, todo) in rows.items():
        p = [a["p"] for a in r or [] if np.isfinite(a["p"])]
        if p:
            m = min(1., min(p) * len(p))
            out.append([k, len(p), sum(a < .05 for a in p), m, todo if m < .05 else "Nothing to change"])
    return pd.DataFrame(out, columns=["Question", "Tests", "Reject at 5%", "Smallest p, Bonferroni", "What to do"])


def battery(R, x, S, y, X, names, model="fe", reps=0, seed=1, lags=2, which=("effects", "hetero", "serial", "dependence", "normal", "form")):
    """The usual tests after a static model."""
    msg = []

    def add(title, f, note="", **k):
        a, e = guard(f)
        if e:
            msg.append(f"{title}: {e}")
        elif a:
            testtab(R, a, title, note, **k)
    m = model if model in ("fe", "two", "pool", "re", "re2", "fd") else "fe"
    q, _ = guard(ts.resid, S, y, X, m)
    if q:
        e, W, i, t, _ = q
        yt = guard(lambda: y - gmean(y, S.id) if m in ("fe", "two") else y)[0]
        fit = yt - e if yt is not None and len(yt) == len(e) else W @ np.zeros(W.shape[1])
        if m == "fd":
            j = S.lagrow(1)
            fit = (y[j >= 0] - y[j[j >= 0]]) - e
        R.fig(dg.dashboard(fit, e, i, t, lambda v: [x.tlab(a) for a in v]), "Residuals at a glance", "Top left: a curve away from zero signals a missing square or interaction. Top middle: a slope signals heteroskedasticity. Top right and bottom left: correlation over time. Bottom middle: points off the line signal heavy tails.")
        if "form" in which and m != "fd":
            un = [x.unit(S.ids[a]) for a in i]
            R.fig(dg.cloud([(f"Against {n}", W[:, j], e, n + (", transformed" if m != "pool" else ""), un) for j, n in enumerate(names[:6]) if j < W.shape[1]], "Residual", zero=True), "Residuals against each regressor", "The curve should stay flat at zero when the relation is linear.")
        if "hetero" in which:
            un = np.unique(i)
            od = sorted(un, key=lambda a: -np.var(e[i == a]))
            R.fig(dg.box([e[i == a] for a in od], [x.unit(S.ids[a]) for a in od], "Residual", xtitle="Units, from the largest to the smallest variance"), "Residuals of each unit")
    if "effects" in which and m in ("re", "pool"):
        add("Are random effects needed?", lambda: [q for q in ts.effects_lm(S, y, X) if q["test"].startswith("Unit")], yes="Effects needed", no="Pooling accepted")
        if m == "pool":
            add("Poolability over units and periods", lambda: (lambda q: q["units"] + q["periods"])(ts.poolab(S, y, X, names)), "Roy-Zellner allows a random effect of each unit.", yes="Do not pool", no="Pooling accepted")
        add("Random effects or serial correlation?", lambda: ts.effects_serial(S, y, X), "Tests of xttest1. The adjusted versions separate the two causes.")
    if "effects" in which and m in ("re", "re2"):
        add("Fixed or random effects?", lambda: ts.hausman(S, y, X, names)[0], "The clustered Mundlak test is the main one. Details: page with the specification tests.", yes="Fixed effects", no="Random effects")
    if "effects" in which and m in ("two", "re2"):
        add("Are unit and period effects needed?", lambda: ts.effects_f(S, y, X) if m == "two" else ts.effects_lm(S, y, X), yes="Effects needed", no="Not needed")
    if "hetero" in which:
        add("Heteroskedasticity", lambda: ts.hetero(S, y, X, m, names))
        if m == "fe":
            add("Which standard errors do fixed effects need? Kezdi tests", lambda: ts.kezdi(S, y, X), "The robust variance is compared with simpler ones. If the third test does not reject, conventional errors are enough; if it rejects, cluster by unit.")
        if m == "re":
            add("Which part of the error is heteroskedastic?", lambda: ts.rehet(S, y, X), "Reject for e only: cluster by unit. Reject for u only: the variance of the unit effect depends on the regressors.")
    if "serial" in which:
        add("Serial correlation", lambda: ts.serial(S, y, X, m, lags))
    if "dependence" in which:
        a, e = guard(ts.dependence, S, y, X, m, names)
        if a:
            testtab(R, a[0], "Dependence between the units", f"Mean correlation {a[3]['mean']:.3f}, mean absolute correlation {a[3]['absmean']:.3f}, {a[3]['pairs']} pairs.")
            un = [x.unit(i) for i in S.ids]
            if len(un) <= 60:
                R.fig(pl.heat(a[1], un, un, "Correlation", -1, 1, text=len(un) <= 14, height=max(380, 20 * len(un) + 120)), "Correlations of the residuals between units")
        elif e:
            msg.append(f"Dependence between the units: {e}")
    if "normal" in which:
        a, e = guard(lambda: ts.normality(ts.resid(S, y, X, m)[0]))
        if a:
            testtab(R, a[0], "Normality of the residuals", f"Skewness {a[1]:.3f}, kurtosis {a[2]:.3f}.")
            R.fig(pl.hists([ts.resid(S, y, X, m)[0]], ["Residuals"], "Residual"), "Distribution of the residuals")
        if m == "re":
            from .errnorm import show
            q, e = guard(ts.ecnorm, S, y, X, "re", 199, seed)
            if q:
                show(R, x, S, q, brief=True)
            else:
                msg.append(f"Normality of the unit effect: {e}")
    if "form" in which:
        add("Functional form", lambda: ts.form(S, y, X, m, reps, seed))
        add("Functional form: Fourier versions of RESET and White's test", lambda: ts.fourier(S, y, X, m), "Tests of resetxt (DeBenedictis and Giles 1998), computed on the data after the transformation of the model. The clustered versions stay valid with serial correlation.")
    warnings(R, msg)


def smp(x, cols, singles=True):
    return Sample(x.df, list(cols), singles)


def groupcards(R, S, r=None, extra=None):
    d = {"Units": S.N, "Periods": S.T, "Observations": S.n, "Panel": "balanced" if S.balanced else f"unbalanced, {S.Ti.min()} to {S.Ti.max()} periods"}
    R.cards(d | (extra or {}))
