"""Pooled regression, and the usual regression diagnostics shared with the dummy variable page."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from engine import oldiag as od, static as sm, tests as ts
from ui import diag as dg, plots as pl
from ui.kit import Opt, P, header, panel, report, run
from .common import CAT, D, LEV, cell, coefs, dotsm, groupcards, guard, models, pick, pval, rowdata, smp, testtab, vcenote, vceopts, verdict, warnings
from .withbet import poolshow


def compute(S, y, X, names, W=None, lags=2, at=None, model="pool", plain=True):
    """All diagnostics; model is the name used by the panel tests (pool, fe, two)."""
    F = od.Fit(S, y, X, names, W)
    z = dict(F=F)
    for k, f in (("het", lambda: od.hetero(F, lags)), ("im", lambda: od.imtest(F)), ("ser", lambda: od.serial(F, lags)), ("form", lambda: od.form(F)), ("four", lambda: ts.fourier(S, y, X, model)), ("norm", lambda: od.shape(F)), ("chow", lambda: od.chow(F, .15, at)), ("vif", lambda: od.collinear(F)), ("inf", lambda: od.influence(F)),
                 ("dep", lambda: ts.dependence(S, y, X, model, names)), ("pser", lambda: ts.serial(S, y, X, model, lags))) + ((("eff", lambda: ts.effects_f(S, y, X)), ("lm", lambda: ts.effects_lm(S, y, X)), ("hs", lambda: ts.hsiao(S, y, X, names)), ("pl", lambda: ts.poolab(S, y, X, names))) if model == "pool" else ()):
        z[k] = guard(f)
    z["model"], z["plain"] = model, plain
    return z


def show(R, x, o, z, key=""):
    F, S, pool = z["F"], z["F"].S, z["model"] == "pool"
    g = lambda k: z[k][0] if k in z else None
    dw = [a for a in g("ser") or [] if a["test"].startswith("Durbin")]
    ps = [a for a in g("pser") or [] if any(b in a["test"] for b in (("Baltagi-Li", "Robust LM", "Wooldridge (Dr") if pool else ("Born", "Wooldridge, within", "Inoue", "Wooldridge (Dr")))]
    old = [a for a in g("ser") or [] if a not in dw]
    ser = dw + (old if pool else []) + ps
    form, norm, het = g("form") or [], g("norm")[0] if g("norm") else [], g("het") or []
    ch = [a for _, a in g("chow")[0]] if g("chow") else []
    dep = g("dep")[0] if g("dep") else []
    fam = {}
    if pool:
        fam["Are unit or period effects missing?"] = ((g("eff") or [])[:3] + [a for a in g("lm") or [] if a["test"].endswith("Breusch-Pagan")], "Pooled OLS is not enough: use dummies, fixed or random effects")
    fam |= {"Is the variance constant?": (het, "Robust or clustered errors, logs, or feasible GLS"), "Are the errors free of serial correlation?": (ser, "Clustered errors, an AR(1) model, or a lagged outcome"), "Are the units independent?": (dep, "Driscoll-Kraay errors, period dummies or common factors"),
            "Is the linear form right?": (form, "Squares, products or logs of the regressors"), "Are the errors normal?": (norm, "Little harm in large samples; check outliers and use the bootstrap in small ones"), "Are the coefficients stable over time?": (ch, "Look for breaks, or let the slopes change over time")}
    e = F.e
    R.fig(dg.dashboard(F.fit, e, S.id, S.tt, lambda v: [x.tlab(a) for a in v]), "Residuals at a glance", "Curves in the first panel point to a wrong form, slopes in the second to unequal variances, a line in the third to serial correlation, and bent tails in the fifth to errors that are not normal.")
    R.table(verdict(fam), "Summary of the diagnostics", "The smallest p-value of each group is multiplied by the number of its tests. Read the tables below before changing the model.", 4)
    A = [a for v, _ in fam.values() for a in v]
    t = st.tabs((["Pooling"] if pool else []) + ["Variance", "Serial correlation", "Units", "Form", "Normality", "Stability", "Collinearity", "Influence", "All p-values"], key=o.k("dg" + key))
    if pool:
        with t[0]:
            testtab(R, g("eff"), "F tests: does one intercept describe all rows?", yes="Effects needed", no="Pooling accepted")
            testtab(R, g("lm"), "Lagrange multiplier tests of random effects", yes="Effects needed", no="Pooling accepted")
            if g("hs"):
                testtab(R, g("hs")[0], "One regression for all units? (Hsiao)", yes="Units differ", no="Pooling accepted")
            if g("pl"):
                poolshow(R, x, S, g("pl"), True)
            u = pd.DataFrame({"i": S.id, "e": e}).groupby("i").e.agg(["mean", "std", "count"]).sort_values("mean")
            R.fig(dg.means([x.unit(S.ids[i]) for i in u.index], u["mean"], u["std"] / np.sqrt(u["count"]), "Mean residual", "Units", ref=0, line=False), "Mean residual of each unit", "95% intervals. Under pooling the means scatter around zero; long runs above and below are missing unit effects.")
        t = t[1:]
    with t[0]:
        testtab(R, het, "Constant variance", "Without normality, trust the Koenker version and White's test.", yes="Unequal variance", no="Constant variance")
        testtab(R, g("im"), "Information matrix test, in three parts", yes="Rejected", no="Not rejected")
        un = np.array([x.unit(S.ids[a]) for a in S.id])
        R.fig(dg.cloud([(f"Against {n}", F.X[:, j], e ** 2, n, un) for j, n in enumerate(F.names[:6])], "Squared residual"), "Squared residuals against each regressor", "A rising or falling curve shows where the variance changes.")
        v = pd.Series(e).groupby(S.id).std().sort_values(ascending=False)
        R.fig(pl.caterpillar(v.to_numpy()[:40], None, [x.unit(S.ids[i]) for i in v.index[:40]], "Std. deviation", float(e.std()), xtitle="Standard deviation of the residual"), "Units with the largest error variance", "Vertical line: all rows. Up to 40 units.")
    with t[1]:
        testtab(R, ser, "Serial correlation inside the units", "Lags never cross from one unit to the next." + ("" if pool else " These versions allow for the correlation that the unit dummies themselves create in the residuals."), yes="Serial correlation", no="Not rejected")
        if not pool and old:
            testtab(R, old, "Textbook versions", f"Only for long panels. With unit dummies and few periods (here {int(np.median(S.Ti))}) these tests reject far too often, even when the errors are independent.", yes="Rejected", no="Not rejected")
        r = dg.acf(e, S.id, S.tt, min(S.T - 2, 12)) if S.T > 3 else []
        if len(r):
            R.table(pd.DataFrame([[i + 1, a, int(n)] for i, (a, n) in enumerate(r)], columns=["Lag", "Autocorrelation", "Pairs"]), "Autocorrelations of the residuals")
    with t[2]:
        testtab(R, dep, "Dependence between the units", yes="Dependent", no="Not rejected")
        warnings(R, [z["dep"][1]] if z["dep"][1] else [])
        if g("dep"):
            a, un = g("dep")[1], [x.unit(i) for i in S.ids]
            if len(un) <= 60 and np.ndim(a) == 2 and len(a) == len(un):
                R.fig(pl.heat(a, un, un, "Correlation", -1, 1, text=len(un) <= 14, height=max(380, 20 * len(un) + 120)), "Correlations of the residuals between units")
    with t[3]:
        testtab(R, form, "Functional form", yes="Not linear", no="Linear form holds")
        if g("four"):
            testtab(R, g("four"), "Functional form: Fourier and White versions", "Shehata's resetxt: squares, products, sines and cosines of the fitted values and the regressors.", yes="Not linear", no="Linear form holds")
        un = np.array([x.unit(S.ids[a]) for a in S.id])
        B = np.linalg.lstsq(F.W, F.y, rcond=None)[0]
        it = []
        for j, n in enumerate(F.names[:6]):
            c = [i for i in range(F.q) if np.array_equal(F.W[:, i], F.X[:, j])]
            if c:
                it.append((n, F.X[:, j], e + B[c[0]] * (F.X[:, j] - F.X[:, j].mean()), n, un))
        if it:
            R.fig(dg.cloud(it, "Component plus residual"), "Component-plus-residual plots", "The curve should follow a straight line. A bend suggests the transformation that the regressor needs.")
    with t[4]:
        if norm:
            testtab(R, norm, "Normality of the residuals", f"Skewness {g('norm')[1]:.3f}, kurtosis {g('norm')[2]:.3f}. With many rows, tiny departures are rejected as well.", yes="Not normal", no="Normal")
        f = pl.grid(1, 2, ["Density", "Normal quantiles"])
        dg.density(f, e, CAT[0], "Residuals", 1, 1)
        q = np.linspace(e.min(), e.max(), 160)
        f.add_scatter(x=q, y=stats.norm.pdf(q, 0, e.std()), mode="lines", name="Normal", line=dict(color=pl.INK, width=2, dash="dash"), hoverinfo="skip", row=1, col=1)
        dg.qq(f, e, 1, 2)
        R.fig(pl.finish(f, 380, True, unified=False), "Residuals and the normal distribution")
    with t[5]:
        c = g("chow")
        if c and c[1]:
            testtab(R, ch, "Chow test", "The slopes, and the intercept where the dummies allow it, may differ before and after. Supposes independent errors with one variance.", yes="Break", no="Stable")
            c = c[1]
            f = pl.lines([x.tlab(S.ts[a[0]]) for a in c], [[a[1] for a in c], [float(stats.f.ppf(.95, a[2], a[3])) for a in c]], ["F statistic", "Critical value, 5%, one known date"], "F statistic", "First period of the second regime", markers=True)
            R.fig(f, "Chow test at each date", "The critical value holds for a date chosen in advance. To search for the date, use the page Structural breaks.")
        else:
            st.info(z["chow"][1] or "Too few periods for this test, or the chosen date is too close to an end.")
        st.page_link(st.session_state["pages"]["breaks"], label="Breaks at unknown dates", icon=":material/arrow_forward:")
    with t[6]:
        if g("vif"):
            r, c = g("vif")
            R.table(pd.DataFrame(r, columns=["Regressor", "VIF, all columns of the model", "VIF among the regressors"]).drop(columns=[] if not pool else ["VIF among the regressors"]), "Variance inflation factors", f"Condition number of the regressors: {c:.1f}." + ("" if pool else " The first VIF is high when a regressor hardly changes inside the units; that is the price of the dummies and no reason to drop a regressor."))
            R.fig(pl.bars([a[0] for a in r], [[a[1] for a in r]] + ([] if pool else [[a[2] for a in r]]), "VIF", names=["All columns", "Regressors only"][:1 if pool else 2]).add_hline(y=10, line=dg.AX), "Variance inflation factors", "Dashed line: 10.")
    with t[7]:
        q = g("inf")
        if q:
            L = q["lim"]
            R.cards({"|t| above 2": f"{(np.abs(q['t']) > 2).mean():.1%}", "High leverage": int((q["h"] > L["h"]).sum()), "Cook's distance above 4/n": int((q["cook"] > L["cook"]).sum()), "Outliers after Bonferroni, 5%": int((q["bonf"] < .05).sum())})
            d = rowdata(x, S, **{"Studentized residual": q["t"], "Leverage": q["h"], "Cook's distance": q["cook"], "DFFITS": q["dffits"], "Bonferroni p-value": q["bonf"]})
            R.table(d.iloc[np.argsort(-q["cook"])[:20]], "Rows with the largest Cook's distance", f"Usual limits: leverage {L['h']:.3f}, Cook {L['cook']:.4f}, |DFFITS| {L['dffits']:.3f}.")
            f = pl.grid(1, 1, None)
            dg.dots(f, q["h"], q["t"], CAT[0], 1, 1, [f"{x.unit(S.ids[i])}, {x.tlab(a)}" for i, a in zip(S.id, S.tt)], 7)
            for v in (-2, 2):
                f.add_hline(y=v, line=dg.AX)
            f.add_vline(x=L["h"], line=dg.AX)
            f.update_xaxes(title_text="Leverage"), f.update_yaxes(title_text="Studentized residual")
            R.fig(pl.finish(f, 420, unified=False), "Residuals against leverage", "Dashed lines: the usual limits. Points far to the right and far from zero pull the estimates.")
    with t[8]:
        if A:
            R.fig(dg.pvals(A), "All p-values", "Left of the dashed line: rejected at 5%.")
    warnings(R, [f"{n}: {z[k][1]}" for k, n in (("het", "Variance"), ("im", "Information matrix"), ("ser", "Serial correlation"), ("form", "Form"), ("norm", "Normality"), ("pser", "Panel serial correlation")) if z[k][1]])


def page_pooled():
    x = panel()
    o = Opt("pool", x)
    header("Pooled regression", "table_rows", "One regression for all units and periods, with the full set of regression diagnostics. It is the starting point: the tests show whether effects, other errors or another form are needed.",
           ", ".join([D("Breusch and Pagan (1979)", "10.2307/1911963"), D("White (1980)", "10.2307/1912934"), D("Koenker (1981)", "10.1016/0304-4076(81)90062-2")]), "regress, estat hettest, imtest, ovtest, vif, linktest, swilk, sktest; R: lm, lmtest")
    with st.container(border=True, key="opt_pool"):
        y, xs = pick(o, x, nx=3, xlab="Regressors")
        k = vceopts(o)
        c = st.columns(4)
        lv = o.sel(c[0], "lev", "Confidence level, %", LEV, index=1)
        lg = int(o.int(c[1], "lags", "Lags in the serial correlation tests", 2, 1, 6))
        T = np.unique(x.df._t)
        at = o.sel(c[2], "at", "Chow test: second regime starts in", {None: "The middle of the sample"} | {int(a): x.tlab(a) for a in T[1:]})

    def go(cb):
        S = smp(x, [y] + xs)
        Y, X = S.y(y), S.X(xs)
        r = sm.pooled(S, Y, X, xs, **k)
        cb(.2)
        V = {}
        for v, n in (("iid", "Classical"), ("robust", "Robust (HC1)"), ("cluster", "By unit"), ("hc3", "By unit, HC3"), ("two", "By unit and period"), ("dk", "Driscoll-Kraay")):
            q = guard(sm.pooled, S, Y, X, xs, v)[0]
            if q:
                V[n] = q
        j = None if at is None or at not in S.ts else int(np.where(S.ts == at)[0][0])
        return dict(S=S, y=Y, X=X, r=r, V=V, dg=compute(S, Y, X, xs, None, lg, j))
    r = run(o, go, "Estimate and test")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, q, F = z["S"], z["r"], z["dg"]["F"]
    R = report(o, r, "Pooled regression")
    tss = float(((z["y"] - z["y"].mean()) ** 2).sum())
    m = F.q - 1
    R2 = 1 - F.sse / tss
    W = q.wald()
    groupcards(R, S, extra={"R²": R2, "Adjusted R²": 1 - (1 - R2) * (F.n - 1) / F.df, "Root mean squared error": float(np.sqrt(F.s2)), "Joint F test": f"{W[0]:.2f} (p {pval(W[3])})"})
    t = st.tabs(["Estimates", "Diagnostic tests"], key=o.k("tabs"))
    with t[0]:
        d = coefs(q, V["lev"])
        s = dict(zip(xs, z["X"].std(0, ddof=1)))
        d.insert(3, "Standardised", [float(b) * s[n] / z["y"].std(ddof=1) if n in s else np.nan for n, b in zip(q.names, q.b)])
        R.table(d, f"Pooled regression of {V['y']}", vcenote({a: V.get(b) for a, b in (("vce", "vce"), ("hc", "hc"), ("kernel", "kern")) if V.get(b)}))
        f = (tss - F.sse) / m / F.s2
        R.table(pd.DataFrame([["Model", tss - F.sse, m, (tss - F.sse) / m, f, float(stats.f.sf(f, m, F.df))], ["Residual", F.sse, F.df, F.s2, np.nan, np.nan], ["Total", tss, F.n - 1, tss / (F.n - 1), np.nan, np.nan]], columns=["Source", "Sum of squares", "Degrees of freedom", "Mean square", "F", "p-value"]), "Analysis of variance", "The F test here supposes independent errors with one variance.")
        models(R, z["V"], "The same estimates with other standard errors", "Large differences between the columns are themselves a sign of unequal variances or dependence.")
        dotsm(R, z["V"], "Intervals under each kind of standard error")
        ll = -F.n / 2 * (np.log(2 * np.pi * F.sse / F.n) + 1)
        R.table(pd.DataFrame([[a, float(b)] for a, b in ts.criteria(ll, F.q, F.n, F.sse).items()], columns=["Criterion", "Value"]), "Model selection criteria")
    with t[1]:
        show(R, x, o, z["dg"])
    R.export()
