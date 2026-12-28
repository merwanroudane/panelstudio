"""Least squares with dummy variables."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from engine import dynx as dx, lsdv as ls, static as sm
from engine.base import ModelError
from ui import diag as dg, plots as pl
from ui.kit import Opt, P, advanced, header, panel, report, run
from . import classic
from .common import CAT, D, LEV, cell, coefs, dotsm, groupcards, guard, models, pick, pval, smp, stars, testtab, vcenote, vceopts, warnings


def page_lsdv():
    x = panel()
    o = Opt("lsdv", x)
    header("Dummy variables (LSDV)", "splitscreen", "Fixed effects with every dummy written out: the intercept of each unit, period dummies, unit trends and unit slopes, with the F tests that decide whether the dummies are needed.",
           ", ".join([D("Suits (1984)", "10.2307/1924713"), D("Everaert and Pozzi (2007)", "10.1016/j.jedc.2006.04.006"), D("Kiviet (1995)", "10.1016/0304-4076(94)01643-E")]), "areg, regress i.id, testparm, xi, xtreg fe; xtbcfe and xtlsdvc for the bias correction; R: lm with factor()")
    with st.container(border=True, key="opt_lsdv"):
        y, xs = pick(o, x, nx=3, xlab="Regressors")
        c = st.columns(4)
        pe = o.tog(c[0], "pe", "Period dummies", True)
        tr = o.tog(c[1], "tr", "Unit trends", help="A linear trend of its own for each unit.")
        sl = o.multi(c[2], "sl", "Slope dummies for", xs, help="The slope of these regressors differs between units: dummies multiplied by the regressor.")
        ca = [v for v in x.vars if v != y and v not in xs and x.df[v].nunique() <= 60 and np.allclose(x.df[v].dropna() % 1, 0)]
        ot = o.multi(c[3], "ot", "Other dummies", ca, help="Categories coded with whole numbers, for example region by year. Categories that never change inside a unit are already covered by the unit dummies.")
        c = st.columns([1.6, 1, 2])
        co = o.sel(c[0], "code", "Dummies measured as", ls.CODE)
        lv = o.sel(c[1], "lev", "Confidence level, %", LEV, index=1)
        k = vceopts(o)
        with advanced("Lagged outcome and bias correction"):
            c = st.columns(4)
            dy = o.tog(c[0], "dy", "Add the lagged outcome", help="LSDV is then biased when there are few periods. The page adds the bias-corrected versions.")
            bc = o.multi(c[1], "bc", "Corrections", {"bcfe": "Bootstrap (Everaert-Pozzi 2007)", "ab": "Analytical (Kiviet 1995, Bruno 2005)"}, ["bcfe", "ab"])
            rp = int(o.int(c[2], "reps", "Bootstrap replications", 100, 50, 2000, step=50, off=not dy))
            sc = o.sel(c[3], "sch", "Resampling", dx.SCHEMES, index=1, off=not dy)

    def go(cb):
        df, xx = x.df, list(xs)
        if dy:
            g = x.df[["_id", "_t", y]].copy()
            g["_t"] += 1
            nl = f"L1.{y}"
            df = x.df.merge(g.rename(columns={y: nl}), on=["_id", "_t"], how="left")
            xx = [nl] + xx
        from engine.lin import Sample
        S = Sample(df, [y] + xx + ot, True)
        Y, X = S.y(y), S.X(xx)
        oth = []
        for v in ot:
            u, g = np.unique(S.y(v), return_inverse=True)
            if len(u) > 1:
                oth.append((v, g, [f"{a:g}" for a in u]))
        r = ls.fit(S, Y, X, xx, [x.unit(i) for i in S.ids], [x.tlab(t) for t in S.ts], pe, oth, tr, [xx.index(v) for v in sl], co, **k)
        cb(.3)
        dgn = classic.compute(S, Y, X, xx, r.Wd, 2, None, "two" if pe else "fe", not (tr or sl or oth))
        cb(.4)
        M = {"LSDV": r}
        plain = not (tr or sl or oth)
        if plain:
            q = guard(sm.within, S, Y, X, xx, effects="two" if pe else "id", **k)[0]
            if q:
                M["Deviations from means"] = q
        q = guard(sm.pooled, S, Y, X, xx, **k)[0]
        if q:
            M["Pooled, no dummies"] = q
        B, msg = {}, []
        if dy:
            Q = dx.Prep(x.df, y, xs, 1, None, pe)
            B["LSDV"] = dx.lsdv(Q)
            for i, e in enumerate(bc):
                q, m = guard(lambda: dx.bcfe(Q, sc, max(rp, 100), min(rp, 100), 1) if e == "bcfe" else dx.lsdvc(x.df, y, xs, "ab", 3, rp, 1, None, pe))
                if q:
                    B[{"bcfe": "Bootstrap correction (2007)", "ab": "Analytical correction (LSDVC)"}[e]] = q
                else:
                    msg.append(m)
                cb(.4 + .6 * (i + 1) / len(bc))
        return dict(S=S, y=Y, r=r, M=M, B=B, msg=msg, dg=dgn)
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, q, M = z["S"], z["r"], z["M"]
    R = report(o, r, "Least squares with dummy variables")
    warnings(R, z["msg"] + ([f"{', '.join(q.dropped)}: explained by the dummies, so no coefficient can be estimated."] if q.dropped else []))
    groupcards(R, S, extra={"Parameters": q.npar, "R² with the dummies": q.R2, "Adjusted R²": q.R2a, "Root mean squared error": q.rmse})
    t = st.tabs(["Estimates", "Tests of the dummies", "Unit dummies", "Other dummies", "Compare two units", "Diagnostic tests"] + (["Bias correction"] if z["B"] else []), key=o.k("tabs"))
    with t[0]:
        R.table(coefs(q, V["lev"]), f"Model of {V['y']} with dummy variables", vcenote({a: V.get(b) for a, b in (("vce", "vce"), ("hc", "hc"), ("kernel", "kern")) if V.get(b)}))
        f = {a: f"{b.R2:.3f}" if a == "LSDV" else "" for a, b in M.items()}
        models(R, M, "With and without dummies", "The slopes of LSDV and of the deviations from means are the same. Clustered errors differ slightly because areg and regress count the dummies as parameters and xtreg does not." if "Deviations from means" in M else "", [("R², dummies included", {a: v or "–" for a, v in f.items()})])
        dotsm(R, M, "What the dummies change")
    with t[1]:
        testtab(R, q.tests, "Tests of the dummy variables", "Each set is tested given everything else in the model. The first version compares residual sums of squares; the robust version uses the chosen covariance" + (", and for unit dummies one that is robust to heteroskedasticity." if q.vd == "robust" else "."), yes="Dummies needed", no="Not needed")
        R.table(pd.DataFrame(q.steps, columns=["Model", "Parameters", "Residual sum of squares", "R²", "Adjusted R²", "AIC", "BIC", "F of the step", "p-value"]), "Dummies added step by step", "The F statistic compares each model with the one above it.")
        w = [a for a in q.tests if "robust" not in a["test"]]
        f = pl.bars([a["test"] for a in w], [[a["stat"] for a in w], [float(stats.f.ppf(.95, *a["df"])) for a in w]], "F statistic", names=["Statistic", "Critical value, 5%"])
        f.update_yaxes(type="log", title_text="F statistic, logarithmic scale")
        R.fig(f, "F statistics against their critical values")
        R.fig(pl.bars([a[0] for a in q.steps], [[a[3] for a in q.steps], [a[4] for a in q.steps]], "Share of the variance", names=["R²", "Adjusted R²"]), "Fit as dummies are added")

    def dummies(lb, a, s, title, n=None):
        p = 2 * stats.t.sf(np.abs(a / s), q.Ddf.get(n, q.dfd))
        d = pd.DataFrame({"Category": lb, "Coefficient": a, "Std. error": s, "t": a / s, "p-value": p, "Holm p-value": ls.holm(p), "": [stars(v) if np.isfinite(v) else "reference" for v in p]})
        R.table(d, title, "Holm p-values allow for the number of dummies." + (" Standard errors robust to heteroskedasticity: clustering by unit cannot measure the noise of a dummy that belongs to one cluster." if n is None and q.vd == "robust" and V["vce"] != "robust" else ""))
        return d
    with t[2]:
        lb, a, s = q.D["unit"]
        dummies(lb, a, s, f"Unit dummies: {ls.CODE[V['code']].lower()}")
        l0, a0, s0 = q.D["level"]
        sh, w = ls.shrink(a0, s0)
        g = np.argsort(a0)
        R.fig(dg.means([l0[i] for i in g], a0[g], s0[g], "Intercept", "Units", ref=a0.mean(), line=False), "Intercept of each unit", "95% intervals. Dashed line: average intercept.")
        n1 = (np.abs(a0 - a0.mean()) / np.maximum(np.nan_to_num(s0), 1e-300) > 1.96).sum()
        R.cards({"Lowest intercept": f"{l0[g[0]]}: {cell(a0[g[0]])}", "Highest intercept": f"{l0[g[-1]]}: {cell(a0[g[-1]])}", "Std. deviation": float(a0.std(ddof=1)), "Far from the average at 5%": f"{int(n1)} of {len(a0)}"})
        R.table(pd.DataFrame({x.idv: l0, "Intercept": a0, "Std. error": s0, "Shrunken intercept": sh, "Weight of the unit's own data": w}).sort_values("Intercept", ascending=False), "Intercepts and shrunken intercepts", "Shrinking pulls noisy intercepts towards the average (empirical Bayes). Useful for rankings when units have few periods.")
        for n, ti in [("trend", "Trend of each unit")] + [(f"slope {j}", f"Slope of {q.names[j]} in each unit") for j in range(len(q.names))]:
            if n in q.D:
                l_, a_, s_ = q.D[n]
                dummies(l_, a_, s_, ti)
                R.fig(pl.caterpillar(a_, s_, l_, ti, float(np.nanmean(a_)), xtitle="Coefficient"), f"{ti}, with 95% intervals")
    with t[3]:
        nn = [n for n in q.D if n not in ("unit", "level", "trend") and not n.startswith("slope")]
        for n in nn:
            lb, a, s = q.D[n]
            ti = "Period dummies" if n == "period" else f"Dummies of {n}"
            dummies(lb, a, s, ti, n)
            R.fig(dg.means(lb, a, s, "Coefficient", ref=0, line=n == "period"), f"{ti}, with 95% intervals")
        if not nn:
            st.info("Switch on the period dummies or add other dummies above.")
    with t[4]:
        c = st.columns(2)
        L = q.D["unit"][0]
        i = c[0].selectbox("First unit", range(len(L)), format_func=lambda a: L[a], key=o.k("pi"), persist_state=P)
        j = c[1].selectbox("Second unit", range(len(L)), index=1, format_func=lambda a: L[a], key=o.k("pj"), persist_state=P)
        if i == j:
            st.info("Choose two different units.")
        else:
            d, s, p = ls.pair(q, i, j)
            R.cards({"Difference of the intercepts": d, "Std. error": s, "t": d / s, "p-value": pval(p)})
            f = pl.grid(1, 1, None)
            for a, u in enumerate((i, j)):
                g = S.id == u
                f.add_scatter(x=x.time(S.tt[g]), y=z["y"][g], mode="lines+markers", name=L[u], line=dict(color=CAT[a], width=2.2), hovertemplate="%{y:.4g}")
                f.add_scatter(x=x.time(S.tt[g]), y=q.fit[g], mode="lines", name=f"{L[u]}, fitted", line=dict(color=CAT[a], width=1.8, dash="dash"), hovertemplate="%{y:.4g}")
            f.update_yaxes(title_text=V["y"])
            R.fig(pl.finish(f, 380, True), f"{V['y']} in the two units")
    with t[5]:
        if not z["dg"]["plain"]:
            st.caption("The tests of serial correlation by Born and Breitung and of dependence between units use the model with unit (and period) dummies only; all others use the full model.")
        classic.show(R, x, o, z["dg"])
    if z["B"]:
        with t[6]:
            B = z["B"]
            models(R, B, "LSDV with the lagged outcome, before and after the correction", "The bias of LSDV falls with the number of periods, not with the number of units. The corrections suppose strictly exogenous regressors.")
            dotsm(R, B, "Effect of the correction")
            k0 = next((k for k in B if k.startswith("Bootstrap")), None)
            if k0 and getattr(B[k0], "boot", None) is not None:
                b = np.asarray(B[k0].boot)
                f = pl.hists([b[:, 0]], ["Bootstrap estimates"], f"Coefficient of L1.{V['y']}")
                f.add_vline(x=float(B["LSDV"].b[0]), line=dict(color=CAT[3], width=2.4), annotation_text="LSDV")
                f.add_vline(x=float(B[k0].b[0]), line=dict(color=pl.INK, width=2.4), annotation_text="Corrected")
                R.fig(f, "Bootstrap distribution of the lagged outcome's coefficient")
            st.page_link(st.session_state["pages"]["bias"], label="More bias corrections", icon=":material/arrow_forward:")
    R.export()
