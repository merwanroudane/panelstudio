"""Tests that come before a panel quantile model, and panel quantile causality."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import depend as dp, feqr as fq, qtests as qt, unitroot as ur
from engine.base import CHI2, ModelError
from engine.lin import Sample
from ui import diag as dg, plots as pl
from ui.colors import CAT
from ui.kit import P, report, run
from ui.report import cell, pval, stars
from .common import D, dec, groupcards, guard, pick, testtab, unit_tab, warnings
from .qcom import NINE, STAR, coeftab, pretab, pretests, process, sample, surface, taus, tl
from .qmodels import R04, box, start


def cubes(x, yn, xs, need=8):
    S, y, X = sample(x, yn, xs)
    if not S.balanced:
        raise ModelError("These tests need a balanced panel. The data page can balance it.")
    if S.T < need:
        raise ModelError(f"At least {need} periods are needed.")
    return S, S.cube(y), np.stack([S.cube(X[:, j]) for j in range(X.shape[1])], 2) if X.shape[1] else None


def page_need():
    x, o = start("need", "Do the data need quantiles?", "help_center", "All checks that come before a panel quantile model, in one run: shape of the outcome, effects that change over the distribution, unit effects, dependence, slopes and unit roots.",
                 [R04, D("Machado and Santos Silva (2000)", "10.1016/S0304-4076(00)00016-6")], "xtqrpretest, xtcsdq, xtqsh, xtpqroot")
    with box(o):
        yn, xs = pick(o, x, nx=3)
        ts = taus(o, st, "0.1 0.25 0.5 0.75 0.9")

    def go_(cb):
        S, y, X = sample(x, yn, xs)
        return dict(S=S, y=y, X=X, pre=pretests(x, yn, xs, ts, cb), sh={v: qt.shape(S.y(v)) for v in [yn] + xs}, F=fq.dummies(S, y, X, xs, sorted(set(ts) | {.5})))
    r = run(o, go_, "Run all checks")
    if not r:
        return
    R, z = report(o, r, "Checks before a panel quantile model"), r["out"]
    S, vs = z["S"], [r["val"]["y"]] + r["val"]["x"]
    groupcards(R, S)
    t = st.tabs(["Checks", "Shape of the variables", "First look at the quantiles", "What next?"], key=o.k("tabs"))
    with t[0]:
        pretab(R, z["pre"])
    with t[1]:
        q = z["sh"]
        ks = [k for k in next(iter(q.values())) if np.isscalar(next(iter(q.values()))[k])]
        nm = {"n": "Obs.", "mean": "Mean", "sd": "S.d.", "skew": "Skewness", "kurt": "Kurtosis", "jb": "Jarque-Bera", "pjb": "p-value", "p": "p-value", "bowley": "Quantile skewness", "moors": "Tail weight", "median": "Median", "dp": "K²", "pdp": "p-value ", "sf": "W (S-F)", "psf": "p-value  "}
        R.table(pd.DataFrame([[v] + [q[v][k] for k in ks] for v in q], columns=["Variable"] + [nm.get(k, k) for k in ks]), "Shape of the distributions", "Tail weight: Moors, 1.23 for a normal variable. K²: D’Agostino and Pearson; W: Shapiro and Francia. A normal variable has skewness 0 and kurtosis 3. Skewed or heavy-tailed outcomes are the usual reason for quantile regression.")
        R.fig(pl.hists([S.y(v) for v in vs], vs), "Histograms")
        nc = min(3, len(vs))
        nr = int(np.ceil(len(vs) / nc))
        f = pl.grid(nr, nc, vs)
        for j, v in enumerate(vs):
            dg.qq(f, S.y(v), j // nc + 1, j % nc + 1)
        R.fig(pl.finish(f, 90 + 260 * nr, unified=False), "Normal quantile plots")
    with t[2]:
        F = z["F"]
        coeftab(R, F, f"Unit effects at every quantile: {vs[0]}")
        process(R, F)
        nc = min(3, len(vs) - 1)
        nr = int(np.ceil((len(vs) - 1) / nc))
        f = pl.grid(nr, nc, vs[1:])
        for j, v in enumerate(vs[1:]):
            a, b = z["X"][:, j], z["y"]
            g = np.linspace(*np.percentile(a, [1, 99]), 40)
            f.add_scatter(x=a[::max(1, len(a) // 1500)], y=b[::max(1, len(a) // 1500)], mode="markers", marker=dict(size=4, color="#c9b98f", opacity=.5), showlegend=False, hoverinfo="skip", row=j // nc + 1, col=j % nc + 1)
            for i, (tq, c) in enumerate(((.1, CAT[4]), (.5, CAT[0]), (.9, CAT[1]))):
                bb = guard(lambda: fq.plain(b, np.column_stack([a, a * a, np.ones(len(a))]), tq))[0]
                if bb is not None:
                    f.add_scatter(x=g, y=bb[0] * g + bb[1] * g * g + bb[2], mode="lines", name=tl(tq), legendgroup=str(tq), showlegend=j == 0, line=dict(color=c, width=2.4), hovertemplate="%{y:.3g}", row=j // nc + 1, col=j % nc + 1)
        R.fig(pl.finish(f, 110 + 270 * nr, True, unified=False), "Pooled quantile curves", "Quadratic quantile regressions of the outcome on one regressor. Lines that fan out show an effect on dispersion.")
    with t[3]:
        st.markdown("""
| What the checks say | Where to go |
|---|---|
| Effects change over the quantiles, unit effects only shift the level | Quantiles via moments; Koenker (2004); Canay |
| Unit effects also change the spread | Unit effects at every quantile, with the jackknife when periods are few |
| Units depend on each other | Period effects, shocks; Interactive effects; Quantile ARDL with cross-section averages |
| Slopes differ between units | Quantiles of the unit slopes; Latent groups of slopes; mean-group long run |
| Unit roots in levels | Quantile ARDL and the quantile CCE models |
| A regressor reacts to the outcome | Instrumental variables |
| The past of the outcome matters | Dynamic panels; Local projections; Quantile VAR |
| Curves bend or jump | Kinks; Thresholds; Breaks over time |""")
    R.export()


def page_csd():
    x, o = start("qcsd", "Dependence between units at quantiles", "lan", "Do the units still move together after the quantile regression, and in which part of the distribution?",
                 ["Demetrescu, Hosseinkouchack and Rodrigues (2023)"], "xtcsdq")
    with box(o):
        yn, xs = pick(o, x, nx=2)
        c = st.columns([2, 1.4])
        ts = taus(o, c[0])
        k = o.sel(c[1], "kind", "Quantile regression", {"fe": "Common slopes, unit effects", "unit": "One regression for each unit"})

    def go_(cb):
        S, Y, Z = cubes(x, yn, xs)
        a = dp.csdq(Y, Z, ts, k)
        cb(.6)
        U, C = {}, {}
        for q in ts:
            F = fq.dummies(S, S.y(yn), S.X(xs), xs, [q])
            E = S.cube(q - (F.U[0] < 0))
            U[q] = np.corrcoef(E.T)
        return dict(S=S, a=a, C=U, two={v: guard(dp.csdq, Y, Z, ts, v)[0] for v in ("fe", "unit")})
    r = run(o, go_, "Test")
    if not r:
        return
    R, z = report(o, r, "Dependence between units at quantiles"), r["out"]
    a, S = z["a"]["table"], z["S"]
    groupcards(R, S, extra={"All quantiles, corrected": f"{z['a']['joint'][2]:.2f} (p = {pval(z['a']['joint'][3])})"})
    R.table(pd.DataFrame([[tl(q[0]), q[1], q[2], q[3], q[4], dec(q[4], yes="Dependence", no="None found")] for q in a] + [["All quantiles", *z["a"]["joint"], dec(z["a"]["joint"][3], yes="Dependence", no="None found")]], columns=["Quantile", "T", "p-value", "T, corrected", "p-value ", "At 5%"]),
            "Tests of no dependence", "One-sided normal tests on the squared correlations of the quantile residuals. The correction removes the bias from few periods.")
    f = pl.lines(a[:, 0], [a[:, 1], a[:, 3], np.full(len(a), 1.645)], ["T", "T, corrected", "5% value"], "Statistic", "Quantile", markers=True)
    R.fig(f, "The statistics over the quantiles")
    g = {k: v for k, v in z["two"].items() if v}
    if len(g) == 2:
        R.fig(pl.lines(a[:, 0], [g["fe"]["table"][:, 3], g["unit"]["table"][:, 3]], ["Common slopes", "Unit slopes"], "T, corrected", "Quantile", markers=True), "Is it dependence, or slopes that differ?", "Slopes that differ between units can look like dependence. Dependence that stays with unit slopes is real.")
    q = st.selectbox("Correlations at quantile", list(z["C"]), len(z["C"]) // 2, format_func=tl, key=o.k("cq"), persist_state=P)
    C = z["C"][q]
    un = [r["ctx"].unit(i) for i in S.ids]
    R.fig(pl.heat(C, un, un, "Correlation", -1, 1, text=S.N <= 14, height=max(420, min(850, 13 * S.N + 120))), f"Correlation of the quantile scores between units, {tl(q)}")
    m = [np.nanmean(np.abs(v[np.triu_indices(len(v), 1)])) for v in z["C"].values()]
    w = [np.nanmean(v[np.triu_indices(len(v), 1)]) for v in z["C"].values()]
    R.fig(pl.lines(list(z["C"]), [w, m], ["Mean correlation", "Mean absolute correlation"], "Correlation", "Quantile", markers=True), "Strength of the dependence over the quantiles", "Dependence in the tails only points to common crises or booms.")
    A = np.where(np.eye(S.N) > 0, np.nan, C)
    o_ = np.argsort(-np.nan_to_num(np.abs(np.triu(np.nan_to_num(A), 1))).ravel())[:15]
    R.table(pd.DataFrame([[un[i // S.N], un[i % S.N], C[i // S.N, i % S.N]] for i in o_], columns=["Unit", "Unit ", "Correlation"]), "The pairs with the strongest links")
    R.export()


def page_hom():
    x, o = start("qhom", "Slope homogeneity at quantiles", "compare_arrows", "Do all units share the same slopes, at each quantile?", [D("Galvao, Juhl, Montes-Rojas and Olmo (2018)", "10.1093/jjfinec/nbx016")], "xtqsh")
    with box(o):
        yn, xs = pick(o, x, nx=2)
        c = st.columns([2, 1.4])
        ts = taus(o, c[0], "0.1 0.25 0.5 0.75 0.9")
        h = o.sel(c[1], "hac", "Covariance in each unit", {0: "Independent errors", "bartlett": "Robust to autocorrelation"})

    def go_(cb):
        S, Y, Z = cubes(x, yn, xs, 2 * (len(xs) + 3))
        q = dp.qslope(Y, Z, ts, h, mean=True)
        return dict(S=S, r=q[:-1], mean=q[-1], F=fq.dummies(S, S.y(yn), S.X(xs), xs, ts))
    r = run(o, go_, "Test")
    if not r:
        return
    R, z = report(o, r, "Slope homogeneity at quantiles"), r["out"]
    xs = r["val"]["x"]
    A, S = z["r"], z["S"]
    groupcards(R, S)
    R.table(pd.DataFrame([[tl(a["tau"]), a["S"], a["pS"], a["D"], a["pD"], dec(a["pD"], yes="Slopes differ", no="Same slopes")] for a in A + [z["mean"]]], columns=["Quantile", "Swamy S", "p-value", "Standardised D", "p-value ", "At 5%"]), "All slopes together", "S follows χ² with many periods, D the normal law with many units and periods.")
    if S.T < 40:
        R.note(f"With {S.T} periods the unit covariances are imprecise and both tests reject too often. Read p-values near the limit with caution.", "warning")
    R.table(pd.DataFrame([[n, tl(a["tau"]), a["b"][j], a["se"][j], a["Sj"][j], a["pSj"][j]] for j, n in enumerate(xs) for a in A], columns=["Regressor", "Quantile", "Weighted mean slope", "Std. error", "S", "p-value"]), "Each slope alone")
    R.fig(pl.heat(np.array([[-np.log10(max(a["pSj"][j], 1e-6)) for a in A] for j in range(len(xs))]), [f"{a['tau']:g}" for a in A], xs, "Minus log10 p", 0, 6, fmt=".1f", xtitle="Quantile"), "Where do the slopes differ?", "Above 1.3 the equality of that slope is rejected at 5%.")
    t = [a["tau"] for a in A]
    f = pl.grid(1, min(3, len(xs)), xs[:3])
    for j in range(min(3, len(xs))):
        for q, c, n in ((10, CAT[4], "10% of the units"), (50, CAT[0], "Median unit"), (90, CAT[1], "90% of the units")):
            f.add_scatter(x=t, y=[np.percentile(a["Bi"][:, j], q) for a in A], mode="lines+markers", name=n, legendgroup=n, showlegend=j == 0, line=dict(color=c, width=2.3), hovertemplate="%{y:.3g}", row=1, col=j + 1)
        f.add_scatter(x=t, y=z["F"].b[:, j], mode="lines", name="Common slope", legendgroup="c", showlegend=j == 0, line=dict(color="#6f624c", dash="dash"), hovertemplate="%{y:.3g}", row=1, col=j + 1)
    f.update_xaxes(title_text="Quantile")
    R.fig(pl.finish(f, 400, True), "Spread of the unit slopes over the quantiles")
    i = st.selectbox("Unit slopes at quantile", range(len(A)), len(A) // 2, format_func=lambda i: tl(A[i]["tau"]), key=o.k("uq"), persist_state=P)
    unit_tab(o, R, r["ctx"], list(S.ids), xs, A[i]["Bi"], None, A[i]["b"], A[i]["se"], f"Slopes unit by unit, {tl(A[i]['tau'])}")
    R.export()


def page_ur():
    x, o = start("qur", "Unit roots at quantiles", "trending_flat", "A shock may last for ever in one part of the distribution and fade in another. Panel unit root tests at every quantile, for units that depend on each other, in levels and in differences.",
                 [D("Yang, Wei and Cai (2022)", "10.1016/j.econlet.2022.110809"), D("Corakci and Omay (2023)", "10.1016/j.renene.2023.01.119")], "xtpqroot")
    with box(o):
        c = st.columns([2.4, 1.6])
        vs = o.multi(c[0], "v", "Variables", x.vars, x.vars[:3])
        ts = taus(o, c[1], "0.1 0.25 0.5 0.75 0.9")
        c = st.columns(5)
        d = o.sel(c[0], "d", "Deterministic part", {"c": "Constant", "ct": "Constant and trend"})
        p = int(o.int(c[1], "p", "Lags", 1, 0, 6))
        rp = int(o.int(c[2], "reps", "Simulations", 100, 50, 5000, step=50))
        tf = o.tog(c[3], "tfr", "Smooth breaks test", True, help="Average t statistic after a smooth transition and Fourier terms, with a bootstrap that keeps the dependence between units.")
        md = o.sel(c[4], "m", "Smooth trend", {1: "Level shift", 2: "Trend, level shift", 3: "Trend, level and slope shift"}, index=1, off=not tf)
    if not vs:
        return st.warning("Choose a variable.")

    def go_(cb):
        out, msg = {}, []
        for i, v in enumerate(vs):
            S = Sample(x.df, [v], True)
            if not S.balanced:
                raise ModelError(f"{v}: these tests need a balanced panel. The data page can balance it.")
            Y = S.cube(S.y(v))
            for lab, W in (("Level", Y), ("First difference", np.diff(Y, axis=0))):
                a, e = guard(ur.qcips, W, ts, d if lab == "Level" else "c", p, rp)
                b, e2 = guard(qt.tfr, W, md, 2., min(p + 1, 2), min(rp, 99)) if tf else (None, None)
                msg += [f"{v}, {lab.lower()}: {q}" for q in dict.fromkeys(q for q in (e, e2) if q)]
                out[v, lab] = (a, b)
                cb((i + (.5 if lab == "Level" else 1)) / len(vs))
            ids = S.ids
        return dict(o=out, msg=msg, ids=ids, N=S.N, T=S.T, S=S)
    r = run(o, go_, "Test")
    if not r:
        return
    R, z = report(o, r, "Panel unit roots at quantiles"), r["out"]
    A = z["o"]
    R.cards({"Units": z["N"], "Periods": z["T"], "Simulations": rp})
    warnings(R, z["msg"])
    ok = {k: v[0] for k, v in A.items() if v[0]}
    if ok:
        q = next(iter(ok.values()))
        R.table(pd.DataFrame([[v, l] + [f"{s:.3f}{stars(p_)} ({pval(p_)})" for s, p_ in zip(a["stat"], a["p"])] for (v, l), a in ok.items()], columns=["Variable", "Series"] + [tl(t) for t in q["taus"]]), "Quantile CIPS", "Mean of the t statistics of the unit quantile regressions with cross-section averages; simulated p-values in parentheses. H0: unit root. " + STAR,
                numbers=pd.DataFrame([dict(Variable=v, Series=l, Quantile=t, Statistic=s, p=p_, cv1=c[0], cv5=c[1], cv10=c[2]) for (v, l), a in ok.items() for t, s, p_, c in zip(a["taus"], a["stat"], a["p"], a["cv"])]))
        R.table(pd.DataFrame([[tl(t)] + list(c) for t, c in zip(q["taus"], q["cv"])], columns=["Quantile", "1%", "5%", "10%"]), "Critical values", f"Simulated for {z['N']} units and {z['T']} periods.")
        rows = []
        for v in r["val"]["v"]:
            a, b = ok.get((v, "Level")), ok.get((v, "First difference"))
            if a and b:
                rows.append([v] + ["I(0)" if i < .05 else "I(1)" if j < .05 else "unclear" for i, j in zip(a["p"], b["p"])])
        if rows:
            R.table(pd.DataFrame(rows, columns=["Variable"] + [tl(t) for t in q["taus"]]), "Order of integration at each quantile", "I(0): unit root rejected in levels at 5%. I(1): rejected only in differences.")
    b = {k: v[1] for k, v in A.items() if v[1]}
    if b:
        R.table(pd.DataFrame([[v, l, a["stat"], a["p"], *a["cv"], dec(a["p"], yes="Stationary around a smooth trend", no="Unit root")] for (v, l), a in b.items()], columns=["Variable", "Series", "Mean t", "p-value", "1%", "5%", "10%", "At 5%"]), "Test with smooth breaks and Fourier terms", "Sieve bootstrap that keeps the dependence between units.")
    if ok:
        k = st.selectbox("Series", list(ok), format_func=lambda k: f"{k[0]}, {k[1].lower()}", key=o.k("sr"), persist_state=P)
        a = ok[k]
        f = pl.grid(1, 2, ["Statistic and critical values", "Persistence over the quantiles"])
        f.add_scatter(x=a["taus"], y=a["stat"], mode="lines+markers", name="Quantile CIPS", line=dict(color=CAT[0], width=2.4), row=1, col=1)
        for j, (n, c) in enumerate((("1%", CAT[1]), ("5%", CAT[3]), ("10%", CAT[4]))):
            f.add_scatter(x=a["taus"], y=a["cv"][:, j], mode="lines", name=n, line=dict(color=c, width=1.6, dash="dash"), row=1, col=1)
        h = np.percentile(a["rho"], [10, 50, 90], axis=0)
        pl.band(f, a["taus"], h[0], h[2], CAT[0], "80% of the units", 1, 2, True)
        f.add_scatter(x=a["taus"], y=h[1], mode="lines+markers", name="Median unit", line=dict(color=CAT[2], width=2.4), row=1, col=2)
        f.add_hline(y=1, line=dict(color="#8a7a5c", dash="dash"), row=1, col=2)
        f.update_xaxes(title_text="Quantile")
        R.fig(pl.finish(f, 420, True, unified=False), f"{k[0]}, {k[1].lower()}", "Persistence of one: shocks stay for ever.")
        un = [r["ctx"].unit(i) for i in z["ids"]]
        R.fig(pl.heat(a["pi"].T, un, [f"{t:g}" for t in a["taus"]], "p-value", 0, .2, text=False, height=300, ytitle="Quantile"), "p-values of each unit", "Dark cells reject the unit root; colours stop at 0.2.")
        H = {f"Root, τ = {t:g}": a["rho"][:, i] for i, t in enumerate(a["taus"])} | {f"p-value, τ = {t:g}": a["pi"][:, i] for i, t in enumerate(a["taus"])}
        s = A[k][1]
        if s:
            H |= {"Smooth breaks, t": s["ti"], "Smooth breaks, p": s["pi"], "Fourier frequency": s["k"]}
        R.table(pd.DataFrame({r["ctx"].idv: un} | H), "Results of each unit")
    R.export()


def page_cause():
    x, o = start("qcau", "Causality at quantiles", "double_arrow", "Does the past of one variable help to predict the quantiles of another? In both directions, for rises and falls, and unit by unit.",
                 [D("Chuang, Kuan and Lin (2009)", "10.1016/j.jbankfin.2009.02.013"), D("Troster (2018)", "10.1080/07474938.2016.1172400"), D("Koenker and Machado (1999)", "10.1080/01621459.1999.10473882")], "xtpcaus")
    with box(o):
        c = st.columns([1.2, 1.6, 1.8])
        yn = o.sel(c[0], "y", "Variable", x.vars)
        xs = o.multi(c[1], "x", "With", [v for v in x.vars if v != yn], [v for v in x.vars if v != yn][:2], mx=6)
        ts = taus(o, c[2], "0.1 0.25 0.5 0.75 0.9")
        c = st.columns(5)
        p = int(o.int(c[0], "p", "Lags", 2, 1, 8))
        cr = o.sel(c[1], "cr", "Choice of the lags", {"": "As given", "BIC": "BIC, up to that number", "AIC": "AIC, up to that number"}, index=1)
        dif = o.sel(c[2], "tr", "Series", {"l": "Levels", "d": "First differences"}, help="Use differences for variables with a unit root.")
        asy = o.sel(c[3], "asy", "Cause", {"": "The variable", "s": "Rises and falls apart"}, help="Cumulated positive and negative changes, as in the asymmetric causality tests.")
        rp = int(o.int(c[4], "reps", "Bootstrap", 99, 19, 5000, step=50))
        o.tog(st, "pre", "Tests before", True, help="Unit roots at quantiles decide between levels and differences; dependence between units decides whether the bootstrap is needed.")
    if not xs:
        return st.warning("Choose at least one other variable.")

    def go_(cb):
        S = Sample(x.df, [yn] + xs, True)
        if not S.balanced:
            raise ModelError("The causality tests need a balanced panel. The data page can balance it.")
        f = lambda v: (np.diff(S.cube(S.y(v)), axis=0) if dif == "d" else S.cube(S.y(v)))
        part = lambda A: {"": A} if not asy else (lambda e: {"+": np.vstack([np.zeros(A.shape[1]), np.cumsum(np.maximum(e, 0), 0)]), "-": np.vstack([np.zeros(A.shape[1]), np.cumsum(np.minimum(e, 0), 0)])})(np.diff(A, axis=0))
        J = [(a, b) for v in xs for a, b in ((v, yn), (yn, v))]
        res, n = {}, 0
        for a, b in J:
            for s, A in part(f(a)).items():
                B = f(b)
                res[a + (f" ({s})" if s else ""), b] = (dp.pqc(B, A, ts, p, cr or None, rp, cb=lambda q: cb((n + q) / (len(J) * (2 if asy else 1)))), unitcause(B, A, ts, p))
                n += 1
        return dict(S=S, r=res, pre=pretests(x, yn, xs, ts) if o.val["pre"] else None)
    r = run(o, go_, "Test")
    if not r:
        return
    R, z = report(o, r, "Panel quantile causality"), r["out"]
    A = z["r"]
    groupcards(R, z["S"])
    T = next(iter(A.values()))[0]["table"][:, 0]
    t_ = st.tabs(["Causality", "Unit by unit", "Before the model"], key=o.k("tabs"))
    with t_[0]:
        R.table(pd.DataFrame([[f"{a} → {b}", v["K"]] + [f"{w:.2f}{stars(q)} ({pval(q)})" for w, q in zip(v["table"][:, 3], v["table"][:, 5])] + [v["sup"]] + [{0: "1%", 1: "5%", 2: "10%"}.get(next((i for i in range(3) if v["sup"] > v["cv"][i]), 9), "not significant")] for (a, b), (v, _) in A.items()],
                             columns=["Direction", "Lags"] + [tl(t) for t in T] + ["Largest", "Significant at"]), "Causality at each quantile", "Wald statistics; bootstrap p-values in parentheses. The largest statistic over the quantiles is compared with the critical values of the sup-Wald test. H0: no causality. " + STAR,
                numbers=pd.DataFrame([dict(Cause=a, Outcome=b, Quantile=q[0], Sum=q[1], SE=q[2], Wald=q[3], p_chi2=q[4], p_boot=q[5]) for (a, b), (v, _) in A.items() for q in v["table"]]))
        R.fig(pl.heat(np.array([[max(q, 1e-3) for q in v["table"][:, 5]] for v, _ in A.values()]), [f"{t:g}" for t in T], [f"{a} → {b}" for a, b in A], "p-value", 0, .2, xtitle="Quantile", height=140 + 42 * len(A)), "Map of the p-values", "Dark cells reject no causality; colours stop at 0.2.")
        nm = list(A)
        f = pl.panels(T, [A[k][0]["table"][:, 1] for k in nm], [f"{a} → {b}" for a, b in nm], "Sum of the lag coefficients", "Quantile", [(A[k][0]["table"][:, 1] - 1.96 * A[k][0]["table"][:, 2], A[k][0]["table"][:, 1] + 1.96 * A[k][0]["table"][:, 2]) for k in nm], nc=2)
        R.fig(f, "Sign of the effect: sum of the lag coefficients", "Bands: 95%. An effect that turns from negative to positive over the quantiles is hidden in a test at the mean.")
    with t_[1]:
        k = st.selectbox("Direction", nm, format_func=lambda k: f"{k[0]} → {k[1]}", key=o.k("dir"), persist_state=P)
        U = A[k][1]
        un = [r["ctx"].unit(i) for i in z["S"].ids]
        R.table(pd.DataFrame([[tl(t), U["Z"][i], U["pZ"][i], 100 * np.nanmean(U["p"][:, i] < .05), U["fisher"][i], U["pf"][i]] for i, t in enumerate(T)], columns=["Quantile", "Standardised mean of the unit statistics", "p-value", "Units that reject at 5%, %", "Fisher", "p-value "]), f"With different coefficients in each unit: {k[0]} → {k[1]}", "Averages of the unit Wald statistics, as in Dumitrescu and Hurlin (2012), at each quantile. χ² p-values of the units; large with few periods.")
        R.fig(pl.heat(U["p"].T, un, [f"{t:g}" for t in T], "p-value", 0, .2, text=False, height=300, ytitle="Quantile"), "p-values of each unit")
        R.table(pd.DataFrame({r["ctx"].idv: un} | {f"p-value, τ = {t:g}": U["p"][:, i] for i, t in enumerate(T)}), "Units")
    with t_[2]:
        pretab(R, z["pre"])
        if z["pre"] and dif == "l":
            R.note("If a variable has a unit root at some quantiles, repeat the tests in first differences and compare.")
    R.export()


def unitcause(Y, X, ts, p):
    """Unit by unit quantile Granger tests, and their panel average."""
    from engine.quant import qr, qvar
    T, N = Y.shape
    W = np.full((N, len(ts)), np.nan)
    for i in range(N):
        Z = np.column_stack([X[p - l:T - l, i] for l in range(1, p + 1)] + [Y[p - l:T - l, i] for l in range(1, p + 1)] + [np.ones(T - p)])
        a = Y[p:, i]
        if len(a) < 2 * Z.shape[1] + 2:
            continue
        for j, q in enumerate(ts):
            try:
                b = qr(Z, a, q)
                V = qvar(Z, a, b, q)[:p, :p]
                W[i, j] = b[:p] @ np.linalg.pinv(V, hermitian=True) @ b[:p]
            except (np.linalg.LinAlgError, ValueError):
                pass
    pv = CHI2.sf(W, p)
    n = np.isfinite(W).sum(0)
    from scipy.stats import norm
    with np.errstate(all="ignore"):
        Z = np.sqrt(n / (2 * p)) * (np.nanmean(W, 0) - p) if n.any() else np.full(len(ts), np.nan)
        f = -2 * np.nansum(np.log(np.maximum(pv, 1e-300)), 0)
    return dict(W=W, p=pv, Z=Z, pZ=2 * norm.sf(np.abs(Z)), fisher=f, pf=CHI2.sf(f, 2 * np.maximum(n, 1)))
