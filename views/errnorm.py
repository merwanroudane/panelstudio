"""Normality of the two parts of the error after random effects: the unit effect and the remainder."""
import numpy as np
import pandas as pd
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats
from engine import static as sm, tests as ts
from ui import diag as dg, plots as pl
from ui.colors import CAT
from ui.kit import Opt, header, panel, report, run
from .common import D, LEV, groupcards, guard, models, pick, r2foot, smp, testtab, warnings

COEF = {"re": "Random effects", "ols": "Pooled OLS", "fe": "Fixed effects"}
HOW = {"coefficient": "Third and fourth moments", "standardised": "Standardised skewness and kurtosis"}
SHORT = ["Skewness of e", "Excess kurtosis of e", "Skewness of u", "Excess kurtosis of u"]


def shapes(q):
    """Density and normal quantiles of both parts."""
    f = make_subplots(2, 2, subplot_titles=["Error e: density", "Error e: normal quantiles", "Unit effect u: density", "Unit effect u: normal quantiles"], vertical_spacing=.17, horizontal_spacing=.1)
    for r, (v, c, n) in enumerate(((q["e"], CAT[0], "Error e"), (q["u"], CAT[1], "Unit effect u")), 1):
        s = v.std(ddof=1)
        g = np.linspace(-4 * s, 4 * s, 160)
        dg.density(f, v, c, n, r, 1)
        f.add_scatter(x=g, y=stats.norm.pdf(g, 0, s), mode="lines", line=dg.AX, name="Normal with the same variance", legendgroup="n", showlegend=r == 1, hoverinfo="skip", row=r, col=1)
        dg.qq(f, v, r, 2)
    return dg.finish(f, 640, unified=False)


def draws(q):
    """Bootstrap distribution of the four standardised measures."""
    f = make_subplots(1, 4, subplot_titles=SHORT, horizontal_spacing=.05)
    for k in range(4):
        dg.density(f, q["B"][:, 4 + k], CAT[k // 2], SHORT[k], 1, k + 1, show=False)
        f.add_vline(x=0, line=dict(color=dg.INK, dash="dash", width=1.4), row=1, col=k + 1)
    f.update_yaxes(showticklabels=False)
    return dg.finish(f, 320, unified=False)


def show(R, x, S, q, how="coefficient", level=95, brief=False):
    has = q["u2"] > 0
    k = 4 if has else 2
    if not has:
        warnings(R, ["The estimated variance of the unit effect is zero, so only the error e can be tested."])
    R.cards({"σ of the unit effect u": float(np.sqrt(max(q["u2"], 0))), "σ of the error e": float(np.sqrt(q["s2"])), "Share of variance due to units, ρ": float(max(q["u2"], 0) / (max(q["u2"], 0) + q["s2"])), "Bootstrap replications": q["reps"]})
    testtab(R, ts.ecrows(q, how), "Normality of the unit effect and of the error", "Skewness and kurtosis are corrected for the number of periods. Standard errors come from a bootstrap that draws whole units and runs the regression again.", yes="Not normal", no="Normality accepted")
    c, s = (q["c"], q["sc"]) if how == "coefficient" else (q["z"], q["sz"])
    a = 0 if how == "coefficient" else 4
    t = c / s
    R.table(pd.DataFrame({"Measure": ts.ECN[:k], "Estimate": c[:k], "Bootstrap std. error": s[:k], "z": t[:k], "p-value": 2 * stats.norm.sf(np.abs(t[:k])), f"{level}% lower": q["ci"][0, a:a + k], f"{level}% upper": q["ci"][1, a:a + k]}), HOW[how], "Limits are percentiles of the bootstrap.", digits=4 if np.abs(c[:k]).min() > .01 else 6)
    R.fig(shapes(q), "Shape of the two parts", "The unit effect is shown by the mean residual of each unit, which still holds the average error of that unit. With few periods it looks more normal than u itself; the tests correct for this.")
    if brief:
        return
    R.table(pd.DataFrame({"Measure": SHORT[:k], "Estimate": q["z"][:k], "Bootstrap std. error": q["sz"][:k], f"{level}% lower": q["ci"][0, 4:4 + k], f"{level}% upper": q["ci"][1, 4:4 + k], "Normal distribution": 0.}), "Standardised skewness and excess kurtosis", "Free of the unit of measurement, so they can be compared between models and samples.")
    if has:
        R.fig(draws(q), "Bootstrap distribution of the standardised measures", "Dashed line: the normal distribution. A distribution that lies on one side of it signals a departure.")
    else:
        return
    if q["inf"] is not None:
        d = q["inf"]
        un = [x.unit(i) for i in S.ids]
        o = np.argsort(-np.abs(np.nan_to_num(d) / q["sz"]).max(1))[:20]
        T = pd.DataFrame(d[o], columns=SHORT)
        T.insert(0, x.idv, [un[i] for i in o])
        R.table(T, "Units that drive the result", "Change of each standardised measure caused by the unit: with the unit minus without it. The 20 most influential units.")
        o = o[:15][::-1]
        f = make_subplots(1, 4, subplot_titles=SHORT, shared_yaxes=True, horizontal_spacing=.03)
        for j in range(4):
            f.add_scatter(x=d[o, j], y=[un[i] for i in o], mode="markers", marker=dict(size=9, color=CAT[j // 2]), showlegend=False, hovertemplate="%{y}: %{x:.3f}<extra></extra>", row=1, col=j + 1)
            f.add_vline(x=0, line=dict(color=dg.INK, dash="dash", width=1.2), row=1, col=j + 1)
        f.update_yaxes(type="category")
        R.fig(dg.finish(f, 460, unified=False), "Units that drive the result", "Change of each measure caused by the unit. One unit far from zero can create a rejection alone: check its data.")


def page_ecnorm():
    x = panel()
    o = Opt("ecn", x)
    header("Normality after random effects", "ssid_chart", "A random-effects model has two errors, the effect of the unit and the remainder. These tests show which of the two departs from the normal distribution, and whether by asymmetry or by heavy tails.",
           ", ".join([D("Galvao, Montes-Rojas, Sosa-Escudero and Wang (2013)", "10.1016/j.jmva.2013.07.002"), D("Alejo, Galvao, Montes-Rojas and Sosa-Escudero (2015)", "10.1177/1536867X1501500314")]), "xtsktest")
    with st.container(border=True, key="opt_ecn"):
        y, xs = pick(o, x, nx=3, xlab="Regressors")
        c = st.columns([1.3, 1.7, 1, 1, 1])
        ms = o.multi(c[0], "ms", "Residuals of", list(COEF), ["re"], names=COEF)
        how = o.sel(c[1], "how", "Statistics", HOW)
        rp = int(o.int(c[2], "reps", "Replications", 499, 49, 9999, step=100))
        sd = int(o.int(c[3], "seed", "Random seed", 1, 0))
        lv = o.sel(c[4], "lev", "Confidence level, %", LEV, index=1)
    if not ms:
        st.warning("Choose at least one model.")
        st.stop()

    def go(cb):
        S = smp(x, [y] + xs)
        Y, X = S.y(y), S.X(xs)
        E = {"re": sm.random, "ols": sm.pooled, "fe": sm.within}
        M, Q = {}, {}
        for i, m in enumerate(ms):
            M[COEF[m]] = E[m](S, Y, X, xs)
            Q[COEF[m]] = ts.ecnorm(S, Y, X, m, rp, sd, int(lv))
            cb((i + 1) / len(ms))
        return dict(S=S, M=M, Q=Q)
    r = run(o, go, "Run the tests")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, Q = z["S"], z["Q"]
    R = report(o, r, "Normality after random effects")
    groupcards(R, S)
    t = st.tabs(list(Q) + ["Model"], key=o.k("tabs"))
    for a, (m, q) in zip(t, Q.items()):
        with a:
            if len(Q) > 1:
                R.note(f"Residuals of: {m}")
            show(R, x, S, q, V["how"], int(V["lev"]))
    with t[-1]:
        models(R, z["M"], f"Models behind the tests: {V['y']}", "Conventional standard errors.", r2foot(z["M"]))
    st.markdown("""
| Not normal | What it means, what to do |
|---|---|
| The error e | Estimates stay consistent. Use clustered or bootstrap standard errors, and look for outliers |
| The unit effect u | Predicted unit effects and maximum likelihood rest on a normal u. Prefer fixed effects or GLS with clustered errors |
| Skewness only | Try logs, or ask whether the units form distinct groups |
| Heavy tails only | Try robust or quantile regression |""")
    R.export()
