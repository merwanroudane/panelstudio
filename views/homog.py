"""Homogeneity of slopes and intercepts: the F tests of Hsiao, their robust versions and the figures behind the decision."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import homog as hm
from ui import plots as pl
from ui.kit import Opt, P, header, panel, report, run
from .common import CAT, D, groupcards, guard, pick, smp, unit_tab, warnings

SAY = {"pooled": ("One regression for all units", "Neither intercepts nor slopes differ. Pooled OLS is enough."),
       "intercepts": ("Same slopes, own intercepts", "Slopes are equal and intercepts differ. Use a model with unit effects: fixed or random."),
       "slopes": ("Own slopes for the units", "Slopes differ between units. Use the mean group, random coefficients or CCE; a common slope is only an average.")}
SAYT = {"pooled": "Intercepts and slopes are the same in every period.", "intercepts": "Slopes are the same in every period and intercepts differ: add period effects.", "slopes": "Slopes change over the periods: look at the page on structural breaks."}


def _tests(t, lv, chi=False):
    d = pd.DataFrame({"Test": [a["name"] for a in t], "Null hypothesis": [a["h0"] for a in t], "F": [a["F"] for a in t], "df 1": [a["d1"] for a in t], "df 2": [a["d2"] for a in t],
                      f"Critical value {lv:.0%}": [a["crit"] for a in t], "p-value": [a["p"] for a in t], "Decision": ["Reject" if a["p"] < lv else "Do not reject" for a in t]})
    if chi:
        d.insert(7, "Wald χ²", [a["chi2"] for a in t])
        d.insert(8, "p (χ²)", [a["pchi"] for a in t])
    return d


def _steps(t, lv):
    """The sequence of decisions, with the steps that are not needed marked as such."""
    out, stop = [], False
    for j, q in enumerate(("Are all intercepts and slopes the same?", "Are the slopes the same?", "Are the intercepts the same?")):
        a = t[j]
        if stop:
            out.append([f"Step {j + 1}", q, "", "Not needed"])
            continue
        r = a["p"] < lv
        w = [("No: go to step 2", "Yes: one regression for all units"), ("No: the slopes differ", "Yes: go to step 3"), ("No: unit effects are needed", "Yes: one regression for all units")][j][0 if r else 1]
        out.append([f"Step {j + 1}", q, f"{a['name']} = {a['F']:.4g}, p " + ("< 0.001" if a["p"] < .001 else f"= {a['p']:.3f}"), w])
        stop = (j == 0 and not r) or (j == 1 and r)
    return pd.DataFrame(out, columns=["Step", "Question", "Result", "Answer"])


def _bars(t, rob, lv):
    """F statistics in units of their critical value."""
    f = go.Figure()
    nm = {"F1": "F1: intercepts and slopes", "F2": "F2: slopes", "F3": "F3: intercepts"}
    v = []
    for j, (a, n) in enumerate(((t, "Standard"), (rob, "Robust"))):
        if a:
            r = [b["F"] / b["crit"] for b in a]
            v += r
            f.add_bar(x=[nm[b["name"]] for b in a], y=r, name=n, marker=dict(color=[pl.main()[0], CAT[3]][j], line=dict(color="white", width=1)), customdata=[[b["F"], b["crit"]] for b in a],
                      hovertemplate="F = %{customdata[0]:.4g}, critical value %{customdata[1]:.4g}")
    f.add_hline(y=1, line=dict(color="#c0392b", width=2, dash="dash"))
    log = max(v) > 20
    f.update_layout(barmode="group", bargap=.35)
    f.update_yaxes(title_text="F divided by its critical value" + (" (log scale)" if log else ""), **(dict(type="log", dtick=1) if log else {}))
    return pl.finish(f, 360, True)


def _lines(z, j, x, y):
    """The three models as lines in the plane of the dependent variable and one regressor."""
    f = pl.grid(1, 3, ["Own intercepts and slopes", "Own intercepts, same slope", "One regression"])
    L, _, L2 = pl.main()
    N, lo, hi, mx, my = z["N"], z["lo"][:, j], z["hi"][:, j], z["mx"][:, j], z["my"]
    for c, b in ((1, z["B"][:, j + 1]), (2, np.full(N, z["common"][j]))):
        xx = np.column_stack([lo, hi, np.full(N, np.nan)]).ravel()
        yy = np.column_stack([my + b * (lo - mx), my + b * (hi - mx), np.full(N, np.nan)]).ravel()
        f.add_scatter(x=xx, y=yy, mode="lines", line=dict(color=L2, width=1.5), opacity=.75, connectgaps=False, row=1, col=c, hoverinfo="skip")
    a, e = lo.min(), hi.max()
    p = z["pooled"]
    rest = p[0] + sum(p[i + 1] * z["mx"][:, i].mean() for i in range(z["k"]) if i != j)
    f.add_scatter(x=mx, y=my, mode="markers", marker=dict(size=6, color=L2, opacity=.6), row=1, col=3, hovertemplate="%{x:.4g}, %{y:.4g}<extra></extra>")
    f.add_scatter(x=[a, e], y=[rest + p[j + 1] * a, rest + p[j + 1] * e], mode="lines", line=dict(color=L, width=3), row=1, col=3)
    f.update_yaxes(matches="y")
    f.update_xaxes(title_text=x)
    f.update_yaxes(title_text=y, row=1, col=1)
    return pl.finish(f, 380, unified=False)


def page_homog():
    x = panel()
    o = Opt("homog", x)
    header("Homogeneity of slopes and intercepts", "balance", "The test of Hsiao, from the analysis of covariance of Kuh. Three F tests in sequence say whether one regression holds for all units, whether only the intercepts differ, or whether the slopes differ too.",
           "Kuh (1963), " + D("Hsiao (2014, ch. 2)", "10.1017/CBO9781139839327"), "xtpretest, hsiao robust")
    with st.container(border=True, key="opt_homog"):
        y, xs = pick(o, x, nx=3)
        c = st.columns(3)
        lv = int(o.sel(c[0], "level", "Significance level", {"5": "5%", "1": "1%", "10": "10%"})) / 100
        tm = o.tog(c[1], "time", "The same tests over periods", True, help="Regressions period by period: do intercepts and slopes change over time?")

    def go_(cb):
        S = smp(x, [y] + xs)
        Y, X = S.y(y), S.X(xs)
        z = hm.homogeneity(S, Y, X, xs, lv)
        cb(.6)
        return dict(S=S, z=z, t=guard(hm.periods, S, Y, X, xs, lv) if tm else (None, None))
    r = run(o, go_, "Run the tests")
    if not r:
        return
    S, z, (w, msg) = r["out"]["S"], r["out"]["z"], r["out"]["t"]
    y, xs, lv = r["val"]["y"], r["val"]["x"], int(r["val"]["level"]) / 100
    R = report(o, r, "Homogeneity of slopes and intercepts")
    groupcards(R, S, extra={"Decision": SAY[z["decision"]][0]})
    if z["left"]:
        R.note(f"{z['left']} units have too few periods for a regression of their own and are left out of the tests.", "warning")
    if S.T <= 2 * (z["k"] + 1):
        R.note("The unit regressions use few periods. The F tests are then weak, and the robust versions reject too often.", "warning")
    t = st.tabs(["Decision", "Three models", "Units", "Periods"], key=o.k("tabs"))
    with t[0]:
        R.note(SAY[z["decision"]][1], "info")
        R.table(_tests(z["tests"], lv), "Tests of homogeneity (Hsiao)", "Each unit has its own regression under the alternative of F1 and F2; own intercepts and common slopes under the alternative of F3.")
        R.table(_steps(z["tests"], lv), "Sequence of decisions")
        R.fig(_bars(z["tests"], z["robust"], lv), "F statistics against their critical values", "Dashed line: the critical value. A bar above it rejects the hypothesis.")
        if z["robust"]:
            R.table(_tests(z["robust"], lv, True), "Robust versions of the tests", "Wald tests with heteroskedasticity-consistent covariance (HC1), as F and as chi-squared statistics.")
            if z["rdecision"] and z["rdecision"] != z["decision"]:
                R.note("The robust tests lead to another decision: " + SAY[z["rdecision"]][1], "warning")
        if len(z["robust"]) < 3:
            st.caption("The robust version of F3 is left out with more than 400 units.")
    with t[1]:
        a = z["ancova"]
        R.table(pd.DataFrame([[n, s, d, s / d] for n, s, d in a], columns=["Model", "Residual sum of squares", "Degrees of freedom", "Mean square"]), "Analysis of covariance", "The F tests compare these three sums of squares.")
        j = st.selectbox("Regressor", range(len(xs)), format_func=lambda i: xs[i], key=o.k("line"), persist_state=P)
        R.fig(_lines(z, j, xs[j], y), f"{y} and {xs[j]}: the three models", "Lines of the units over their own range, with the other regressors at the means of the unit. Dots: means of the units.")
        q = pd.DataFrame({"Regressor": ["Constant"] + xs, "One regression": z["pooled"], "Same slopes": [np.nan] + list(z["common"]), "Mean of the units": z["B"].mean(0), "Median of the units": np.median(z["B"], 0), "Std. deviation over units": z["B"].std(0, ddof=1)})
        R.table(q, "Coefficients under the three models", "Large gaps between the columns are the sign that the units do not share one regression.")
    with t[2]:
        ids = S.ids[z["units"]]
        s = z["s2"] - z["s1"]
        i = np.argsort(-s)[:25]
        R.fig(pl.bars([x.unit(ids[k]) for k in i], [100 * s[i] / s.sum()], "Share of the difference, %"), "Units behind the difference between slopes", "Part of each unit in the sum of squares that F2 tests" + (", 25 largest." if z["N"] > 25 else "."))
        unit_tab(o, R, x, ids, z["names"], z["B"], z["se"], z["B"].mean(0), z["B"].std(0, ddof=1) / np.sqrt(z["N"]), title="Intercept and slopes by unit")
    with t[3]:
        if w:
            R.note(SAYT[w["decision"]], "info")
            R.table(_tests(w["tests"], lv), "Tests of homogeneity over periods", "One regression in each period under the alternative.")
            q = 1.96
            R.fig(pl.panels(x.time(S.ts[w["units"]]), list(w["B"].T), w["names"], "Estimate", "", [(b - q * e, b + q * e) for b, e in zip(w["B"].T, w["se"].T)], zero=False), "Intercept and slopes period by period", "Regressions over the units in each period, with 95% intervals.")
        elif msg:
            warnings(R, [msg])
        else:
            st.info("Switch on the tests over periods to see this part.")
    R.export()
    c = st.columns(2)
    c[0].page_link(st.session_state["pages"]["slopes"], label="Next: Swamy and Delta tests of the slopes", icon=":material/arrow_forward:")
    c[1].page_link(st.session_state["pages"]["effects"], label="Fixed or random effects", icon=":material/arrow_forward:")
