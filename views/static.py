"""Static panel models: pooled, between, fixed and random effects, error structures, time-invariant regressors, coefficients that vary."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import static as sm, tests as ts
from engine.base import ModelError
from engine.lin import absorb, fedof, gmean, wild
from ui import plots as pl
from ui.kit import Opt, P, advanced, header, panel, report, run
from ui.report import cell
from . import insight, withbet
from .common import (CAT, D, LEV, battery, coefs, dec, dotsm, fitfig, groupcards, guard, models, pc, pick, pval, r2foot, rowdata, smp, testtab, unit_tab, vcenote, vceopts, warnings)

EST = {"pool": "Pooled OLS", "be": "Between", "fe": "Fixed effects", "two": "Two-way fixed effects", "fd": "First differences", "re": "Random effects", "mle": "Random effects, ML", "re2": "Two-way random effects", "cre": "Correlated random effects", "fegls": "Fixed effects GLS (FEGLS)", "gglsp": "Pooled general GLS"}
COMP = {k: v for k, v in sm.RE.items() if k != "mle"}


def yn(b):
    return "yes" if b else "no"


def page_linear():
    x = panel()
    o = Opt("lin", x)
    header("Fixed, random and pooled models", "stacked_line_chart", "The classical estimators of a static panel, side by side: pooled, between, fixed effects with one or two ways, first differences and random effects.",
           ", ".join([D("Mundlak (1978)", "10.2307/1913646"), D("Swamy and Arora (1972)", "10.2307/1909405"), D("Driscoll and Kraay (1998)", "10.1162/003465398557825"), D("Cameron, Gelbach and Miller (2008)", "10.1162/rest.90.3.414")]), "xtreg, reghdfe, xtscc, xthybrid; R plm: plm, pggls")
    with st.container(border=True, key="opt_lin"):
        y, xs = pick(o, x, nx=3, xlab="Regressors")
        es = o.multi(st, "est", "Estimators", list(EST), ["pool", "fe", "two", "re"], names=EST)
        k = vceopts(o)
        with advanced():
            c = st.columns(3)
            how = o.sel(c[0], "how", "Variance components of the random effects", COMP)
            wt = o.sel(c[1], "wt", "Weights", [None] + x.vars, help="Analytic weights: the variance of the error is proportional to the inverse of this variable. Pooled and fixed effects only.")
            cl = o.sel(c[2], "cl", "Cluster on another variable", [None] + x.vars, help="Used with standard errors clustered by unit. Pooled, fixed effects and differences only.")
            c = st.columns([1.6, 1, 1])
            ab = o.multi(c[0], "abs", "Absorb these variables as further effects", [v for v in x.vars if v != y and v not in xs], help="Each distinct value gets its own effect, for example industry × year codes. Fixed effects only.")
            tr = o.tog(c[1], "tr", "Unit-specific trends", help="Adds a linear trend for each unit to the fixed-effects models.")
            lv = o.sel(c[2], "lev", "Confidence level, %", LEV, index=1)
            c = st.columns(4)
            wb = o.tog(c[0], "wb", "Wild cluster bootstrap", help="p-values and intervals that stay reliable with few clusters. Pooled and fixed effects.")
            rp = o.int(c[1], "reps", "Replications", 999, 99, 9999, step=100, off=not wb)
            ww = o.sel(c[2], "ww", "Bootstrap weights", {"rademacher": "Rademacher", "webb": "Webb, for fewer than 12 clusters"}, off=not wb)
            sd = o.int(c[3], "seed", "Random seed", 1, 0)
    if not es:
        st.warning("Choose at least one estimator.")
        st.stop()

    def go(cb):
        S = smp(x, [y] + xs + [v for v in (wt, cl) if v] + ab)
        Y, X, nm = S.y(y), S.X(xs), list(xs)
        w = S.y(wt) if wt else None
        if w is not None and (w <= 0).any():
            raise ModelError("Weights must be positive.")
        kk = dict(k)
        if cl and k["vce"] == "cluster":
            kk["cl"] = np.unique(S.y(cl), return_inverse=True)[1]
        T = np.zeros((S.n, 0))
        if tr:
            tt = S.tt - S.tt.mean()
            T = (S.id[:, None] == np.arange(S.N)) * tt[:, None]
        M, msg, W = {}, [], {}
        for i, e in enumerate(es):
            def f():
                if e == "pool":
                    return sm.pooled(S, Y, X, nm, w=w, **kk)
                if e in ("fe", "two"):
                    g = [S.id] + ([S.t] if e == "two" else []) + [np.unique(S.y(v), return_inverse=True)[1] for v in ab]
                    if not tr:
                        return sm.within(S, Y, X, nm, groups=g, w=w, **kk)
                    Q = np.column_stack([X, T[:, :-1] if e == "two" else T])
                    r = sm.within(S, Y, Q, nm + [f"trend {i}" for i in range(Q.shape[1] - len(nm))], groups=g, w=w, **kk)
                    r.ue = r.ue + Q[:, len(nm):] @ np.nan_to_num(r.b[len(nm):])
                    r.names, r.b, r.V, r.scale = nm, r.b[:len(nm)], r.V[:len(nm), :len(nm)], r.scale[:len(nm)]
                    r.dropped = [d for d in r.dropped if d in nm]
                    return r
                if e == "be":
                    return sm.between(S, Y, X, nm, k["vce"] if k["vce"] in ("iid", "robust") else "robust")
                if e == "fd":
                    return sm.fdiff(S, Y, X, nm, **{a: b for a, b in kk.items() if a != "cl"})
                if e in ("fegls", "gglsp"):        # unrestricted covariance over time, pggls in plm
                    return sm.ggls(S, Y, X, nm, "within" if e == "fegls" else "pooling", vce="conv" if k["vce"] == "iid" else "cluster")
                if e == "re2":
                    return sm.random2(S, Y, X, nm, how if how in ("sa", "wh", "am") else "sa")
                if e == "cre":
                    return sm.cre(S, Y, X, nm, how=how, **k)
                return sm.random(S, Y, X, nm, how="mle" if e == "mle" else how, **k)
            r, m = guard(f)
            if r is None:
                msg.append(f"{EST[e]}: {m}")
                continue
            M[EST[e]] = r
            if getattr(r, "dropped", None):
                msg.append(f"{EST[e]}: {', '.join(r.dropped)} cannot be estimated, because {'it does' if len(r.dropped) == 1 else 'they do'} not vary once the effects are removed.")
            if wb and e in ("pool", "fe", "two") and w is None and not tr:
                q = [j for j, n in enumerate(r.names) if n in nm and np.isfinite(r.b[j])]
                W[EST[e]] = [(r.names[j], r.b[j], wild(S, r.W, r.Y, r.e, r.b[r.kp], r.A, list(r.kp).index(j), int(rp), int(sd), ww, kk.get("cl"))) for j in q]
            cb((i + 1) / len(es))
        if not M:
            raise ModelError(" ".join(msg))
        return dict(S=S, y=Y, X=X, M=M, msg=msg, W=W)
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, M, y, xs = z["S"], z["M"], V["y"], V["x"]
    R = report(o, r, "Static panel models")
    warnings(R, z["msg"])
    groupcards(R, S)
    lab = {v: a for a, v in EST.items()}
    foot = [("Unit effects", {k: {"pool": "no", "be": "–", "fd": "removed", "re": "random", "mle": "random", "re2": "random", "cre": "correlated"}.get(lab[k], "fixed") for k in M}),
            ("Period effects", {k: {"two": "fixed", "re2": "random"}.get(lab[k], "no") for k in M})] + r2foot(M) + [
            ("Joint test, p-value", {k: pval(guard(q.wald)[0][3]) if guard(q.wald)[0] else "–" for k, q in M.items()}),
            ("Share of variance due to units, ρ", {k: cell(float(q.rho), 3) if hasattr(q, "rho") else "–" for k, q in M.items()})]
    t = st.tabs(["Estimates", "One model in detail", "Specification tests", "Residual tests", "Elasticities", "What drives the result", "Precision", "Within and between", "Poolability"], key=o.k("tabs"))
    with t[0]:
        models(R, M, f"Panel models of {y}", vcenote({a: V.get(b) for a, b in (("vce", "vce"), ("hc", "hc"), ("kernel", "kern")) if V.get(b)}), foot)
        dotsm(R, M, "Estimates by model", [n for n in xs][:9])
        for k, w in z["W"].items():
            R.table(pd.DataFrame([[n, b, q["t"], q["p"], q["lo"], q["hi"]] for n, b, q in w], columns=["Regressor", "Coefficient", "t", "p-value", "95% lower", "95% upper"]), f"Wild cluster bootstrap: {k}", f"{V['reps']} replications, {V['ww'].capitalize()} weights, null hypothesis imposed.")
    with t[1]:
        k = st.selectbox("Model", list(M), index=min(1, len(M) - 1), key=o.k("one"), persist_state=P)
        q = M[k]
        R.table(coefs(q, V["lev"]), k)
        c = {"σ of the unit effect": getattr(q, "sigma_u", None), "σ of the error": getattr(q, "sigma_e", None), "ρ": getattr(q, "rho", None), "Correlation of effects and fitted values": getattr(q, "corr", None), "Log likelihood": getattr(q, "ll", None)}
        c = {a: float(b) for a, b in c.items() if b is not None}
        if c:
            R.cards(c)
        if hasattr(q, "Feff"):
            R.note(f"F test that all effects are zero: F({q.Feff[1]}, {q.Feff[2]}) = {q.Feff[0]:.3f}, p {'' if q.Feff[3] < .001 else '= '}{pval(q.Feff[3])}. It assumes independent errors with one variance.")
        if hasattr(q, "lr"):
            R.note(f"Likelihood ratio test of no unit effect: {q.lr[0]:.3f}, p {'' if q.lr[1] < .001 else '= '}{pval(q.lr[1])}.")
        if hasattr(q, "mundlak"):
            R.note(f"Mundlak test: χ²({q.mundlak[1]}) = {q.mundlak[0]:.3f}, p {'' if q.mundlak[2] < .001 else '= '}{pval(q.mundlak[2])}. H0: the unit effects are uncorrelated with the regressors.")
        if hasattr(q, "ue") and len(q.ue) == S.n:
            R.fig(fitfig(R, S, z["y"], q.ue, y), f"Fit of the model: {k}")
        if hasattr(q, "a") and len(q.a) == S.N:
            R.fig(pl.caterpillar(q.a - q.a.mean(), None, [x.unit(i) for i in S.ids], "Effect", xtitle="Unit effect, deviation from the mean"), f"Unit effects: {k}")
    with t[2]:
        testtab(R, guard(ts.effects_f, S, z["y"], z["X"])[0], "Are effects needed? F tests")
        testtab(R, guard(ts.effects_lm, S, z["y"], z["X"])[0], "Are random effects needed? Lagrange multiplier tests")
        h, e = guard(ts.hausman, S, z["y"], z["X"], xs)
        if h:
            withbet.feorre(R, x, S, h)
        else:
            warnings(R, [e])
    with t[3]:
        m = st.selectbox("Residuals of", ["Fixed effects", "Random effects", "Two-way fixed effects", "Two-way random effects", "Pooled OLS", "First differences"], key=o.k("rm"), persist_state=P)
        battery(R, x, S, z["y"], z["X"], xs, {"Fixed effects": "fe", "Random effects": "re", "Two-way fixed effects": "two", "Two-way random effects": "re2", "Pooled OLS": "pool", "First differences": "fd"}[m])
    with t[4]:
        k = st.selectbox("Model for the elasticities", list(M), index=min(1, len(M) - 1), key=o.k("el"), persist_state=P)
        q = M[k]
        i = [q.names.index(n) for n in xs if n in q.names]
        mx, my, sx, sy = z["X"].mean(0), z["y"].mean(), z["X"].std(0, ddof=1), z["y"].std(ddof=1)
        R.table(pd.DataFrame([[n, q.b[a], q.b[a] * mx[j] / my, q.se[a] * abs(mx[j] / my), q.b[a] * sx[j] / sy, q.p[a]] for a, (j, n) in zip(i, [(j, n) for j, n in enumerate(xs) if n in q.names])],
                             columns=["Regressor", "Marginal effect", "Elasticity at the means", "Std. error", "Standardised coefficient", "p-value"]), f"Marginal effects and elasticities: {k}", "Elasticities use the sample means and only make sense for variables in levels. When the variables are in logs, the marginal effect is already an elasticity.")
        c = ts.criteria(-S.n / 2 * (np.log(2 * np.pi * float(q.rss) / q.n) + 1), int(q.n - q.dfr) if hasattr(q, "dfr") else len(q.b), int(q.n), float(q.rss)) if hasattr(q, "rss") else None
        if c:
            R.table(pd.DataFrame([[a, float(b)] for a, b in c.items()], columns=["Criterion", "Value"]), f"Model selection criteria: {k}", "Smaller is better, for models of the same outcome and sample.")
    with t[5]:
        g = st.segmented_control("Effects removed", ["Units", "Units and periods", "None"], default="Units", key=o.k("exm"), required=True, persist_state=P)
        insight.explain(R, x, o, S, z["y"], z["X"], xs, {"Units": "fe", "Units and periods": "two", "None": "pool"}[g], y)
    with t[6]:
        k = st.selectbox("Model for the precision", list(M), index=min(1, len(M) - 1), key=o.k("prm"), persist_state=P)
        insight.precision(R, o, M[k])
    with t[7]:
        withbet.withbet(R, x, S, z["y"], z["X"], xs, y)
    with t[8]:
        q, e = guard(ts.poolab, S, z["y"], z["X"], xs)
        withbet.poolshow(R, x, S, q) if q else warnings(R, [e])
    R.export()


# ==================================================================== errors
GLSM = {"gls": "Feasible GLS", "pcse": "OLS or Prais-Winsten with panel-corrected errors (Beck-Katz)", "ar1": "Fixed or random effects with AR(1) errors", "gg": "Fixed effects GLS (FEGLS) and general GLS", "dk": "Driscoll-Kraay errors", "wls": "Weighted least squares with a variance function", "rehet": "Random effects with a variance equation"}


def page_errors():
    x = panel()
    o = Opt("err", x)
    header("GLS, PCSE, Driscoll-Kraay, AR(1)", "tune", "Models for errors that are heteroskedastic, autocorrelated, or dependent between units.",
           ", ".join([D("Beck and Katz (1995)", "10.2307/2082979"), D("Driscoll and Kraay (1998)", "10.1162/003465398557825"), D("Baltagi and Wu (1999)", "10.1017/S0266466699156020")]), "xtgls, xtpcse, xtregar, xtscc; R plm: pggls, vcovSCC")
    with st.container(border=True, key="opt_err"):
        y, xs = pick(o, x, nx=3, xlab="Regressors")
        m = o.sel(st, "m", "Method", GLSM)
        c, k = st.columns(4), {}
        if m == "gls":
            k["panels"] = o.sel(c[0], "pan", "Error variance", {"hetero": "One variance for each unit", "corr": "Correlated between units", "iid": "Same for all"})
            k["ar"] = o.sel(c[1], "ar", "Autocorrelation", {"none": "None", "ar1": "Common AR(1)", "psar1": "AR(1) of each unit"})
            k["iters"] = 200 if o.tog(c[2], "it", "Iterate to convergence") else 1
        elif m == "pcse":
            k["panels"] = o.sel(c[0], "pan2", "Error variance", {"corr": "Correlated between units", "hetero": "One variance for each unit"})
            k["ar"] = o.sel(c[1], "ar2", "Autocorrelation", {"none": "None", "ar1": "Common AR(1), Prais-Winsten", "psar1": "AR(1) of each unit, Prais-Winsten"})
            k["method"] = "pcse"
        elif m == "ar1":
            k["model"] = o.sel(c[0], "mod", "Effects", {"fe": "Fixed", "re": "Random"})
            k["rhotype"] = o.sel(c[1], "rt", "Autocorrelation from", {"dw": "Durbin-Watson", "regress": "Regression on the lag", "tscorr": "Sample autocorrelation"})
        elif m == "gg":
            k["model"] = o.sel(c[0], "mod2", "Model", {"within": "Fixed effects GLS", "pooling": "Pooled general GLS", "fd": "First-difference GLS"})
            k["effect"] = o.sel(c[1], "gef", "Unrestricted covariance", {"id": "Over time, shared by the units", "time": "Between units, shared by the periods"}, help="The first needs more units than periods. The second needs more periods than units; its fixed effects are period effects.")
            k["period"] = o.tog(c[2], "gte", "Period dummies", off=k["effect"] == "time")
            k["vce"] = o.sel(c[3], "gv", "Standard errors", {"conv": "Conventional GLS", "cluster": "Robust, clustered"}, help="Robust errors stay valid when the units do not share one covariance.")
        elif m == "dk":
            k["eff"] = o.sel(c[0], "eff", "Effects", {"fe": "Fixed", "two": "Two-way fixed", "pool": "None (pooled)", "re": "Random"})
            a = o.tog(c[1], "auto", "Automatic lags", True)
            k["lags"] = o.int(c[2], "lags", "Lags", 2, 0, 50, off=a)
            k["lags"] = None if a else int(k["lags"])
            k["kernel"] = o.sel(c[3], "ker", "Kernel", {"bartlett": "Bartlett (Newey-West)", "parzen": "Parzen", "qs": "Quadratic spectral"})
        elif m == "wls":
            k["kind"] = o.sel(c[0], "kind", "Variance proportional to", sm.WEIGHTS)
            k["z"] = o.sel(c[1], "z", "Variable", x.vars, off=k["kind"] not in ("x", "xi", "x2", "xi2"))
            k["eff"] = o.sel(c[2], "eff2", "Effects", {"fe": "Fixed", "two": "Two-way fixed", "pool": "None (pooled)"})
            k["vce"] = o.sel(c[3], "wv", "Standard errors", {"cluster": "Clustered by unit", "robust": "Heteroskedasticity robust", "iid": "Conventional"})
        else:
            k["h"] = o.multi(c[0], "h", "Variables in the variance equation", [v for v in x.vars if v != y], xs[:1])

    def go(cb):
        kk = dict(k)
        S = smp(x, [y] + xs + ([k["z"]] if m == "wls" else []) + (k["h"] if m == "rehet" else []))
        Y, X, nm = S.y(y), S.X(xs), list(xs)
        fit = lambda e, **a: sm.pooled(S, Y, X, nm, **a) if e == "pool" else sm.random(S, Y, X, nm, **a) if e == "re" else sm.within(S, Y, X, nm, effects="two" if e == "two" else "id", **a)
        if m in ("gls", "pcse"):
            r, b = sm.fgls(S, Y, X, nm, **kk), sm.pooled(S, Y, X, nm)
        elif m == "ar1":
            r, b = sm.ar1(S, Y, X, nm, **kk), fit(k["model"])
        elif m == "gg":
            r, b = sm.ggls(S, Y, X, nm, **kk), (fit("two" if k["period"] or k["effect"] == "time" else "fe")) if k["model"] == "within" else sm.pooled(S, Y, X, nm) if k["model"] == "pooling" else sm.fdiff(S, Y, X, nm)
        elif m == "dk":
            r, b = fit(k["eff"], vce="dk", lags=k["lags"], kernel=k["kernel"]), fit(k["eff"])
        elif m == "wls":
            w = sm.weights(S, Y, X, k["kind"], S.y(k["z"]) if k["kind"] in ("x", "xi", "x2", "xi2") else None)
            r, b = fit(k["eff"], vce=k["vce"], w=w), fit(k["eff"], vce=k["vce"])
        else:
            if not k["h"]:
                raise ModelError("Choose at least one variable for the variance equation.")
            r, b = sm.rehet(S, Y, X, S.X(k["h"]), nm, list(k["h"])), sm.random(S, Y, X, nm, how="mle")
        return dict(S=S, y=Y, X=X, r=r, b=b)
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, q, xs = z["S"], z["r"], V["x"]
    R = report(o, r, "Models for non-spherical errors")
    groupcards(R, S)
    t = st.tabs(["Estimates", "Errors", "Tests"], key=o.k("tabs"))
    n = GLSM[V["m"]].split(" with")[0] if V["m"] != "dk" else "Driscoll-Kraay errors"
    with t[0]:
        M = {n: q, "Same model, clustered errors" if V["m"] != "rehet" else "One variance": z["b"]}
        models(R, M, f"{GLSM[V['m']]}: {V['y']}", "The second column is the reference without the correction.", r2foot(M))
        dotsm(R, M, "Effect of the correction", xs[:9])
        R.table(coefs(q), n)
    with t[1]:
        un = [x.unit(i) for i in S.ids]
        if getattr(q, "sig", None) is not None and np.ndim(q.sig) >= 1:
            s = np.sqrt(np.diag(q.sig)) if np.ndim(q.sig) == 2 else np.sqrt(q.sig)
            d = pd.DataFrame({x.idv: un, "Std. deviation of the error": s})
            if getattr(q, "rho_i", None) is not None:
                d["Autocorrelation"] = np.broadcast_to(q.rho_i, len(un))
            R.fig(pl.caterpillar(s, None, un, "σ", xtitle="Standard deviation of the error"), "Error variance by unit")
            R.table(d, "Errors by unit")
        if hasattr(q, "rho_ar"):
            R.cards({"Autocorrelation ρ": float(q.rho_ar), "Durbin-Watson (Bhargava et al.)": float(q.dw), "σ of the error": float(q.sigma_e)})
        if hasattr(q, "Om"):
            lb = [(x.unit if getattr(q, "over", "time") == "units" else x.tlab)(a) for a in q.tt]
            R.fig(pl.heat(q.Om / np.sqrt(np.outer(np.diag(q.Om), np.diag(q.Om))), lb, lb, "Correlation", -1, 1, text=len(q.Om) <= 14), "Estimated correlation of the errors " + ("between units" if getattr(q, "over", "time") == "units" else "over time"))
            R.table(pd.DataFrame(q.Om, columns=lb).assign(**{" ": lb})[[" "] + lb], "Estimated covariance of the errors", show=len(lb) <= 20)
        if hasattr(q, "var"):
            R.table(coefs(q.var), "Equation of the log variance", f"Likelihood ratio test of one common variance: {q.het[0]:.3f}, p {'' if q.het[3] < .001 else '= '}{pval(q.het[3])}.")
        if hasattr(q, "ue") and len(q.ue) == S.n:
            R.fig(fitfig(R, S, z["y"], q.ue, V["y"]), "Fit of the model")
    with t[2]:
        st.caption("Tests on the uncorrected model. They show which correction the data ask for.")
        battery(R, x, S, z["y"], z["X"], xs, "pool" if V["m"] in ("gls", "pcse") or k.get("eff") == "pool" else "fe", which=("hetero", "serial", "dependence"))
    R.export()


# ============================================================ time-invariant
TI = {"cre": "Correlated random effects (Mundlak)", "hyb": "Within-between hybrid", "ht": "Hausman-Taylor", "am": "Amemiya-MaCurdy", "bms": "Breusch-Mizon-Schmidt", "fef": "Fixed effects filtered (FEF)", "fefiv": "FEF with instruments", "fevd": "Fixed effects vector decomposition (FEVD)", "re": "Random effects"}


def page_invariant():
    x = panel()
    o = Opt("tiv", x)
    header("Regressors constant over time", "push_pin", "Fixed effects cannot estimate the effect of a variable that never changes inside the units. These estimators can, each under its own assumption.",
           ", ".join([D("Hausman and Taylor (1981)", "10.2307/1911406"), D("Amemiya and MaCurdy (1986)", "10.2307/1912840"), D("Pesaran and Zhou (2018)", "10.1080/07474938.2016.1222225"), D("Plümper and Troeger (2007)", "10.1093/pan/mpm002")]), "xthtaylor, xtreg cre, estat mundlak, xthybrid, xtfef, xtfevd")
    const = [v for v in x.vars if x.unit_const(v)]
    if not const:
        st.info("No variable in this data set is constant inside every unit. The page still runs the correlated random effects and the hybrid model.")
    with st.container(border=True, key="opt_tiv"):
        c = st.columns([1, 2, 1.6])
        vv = [v for v in x.vars if v not in const]
        y = o.sel(c[0], "y", "Dependent variable", vv)
        xs = o.multi(c[1], "x", "Regressors that vary over time", [v for v in vv if v != y], [v for v in vv if v != y][:3])
        zs = o.multi(c[2], "z", "Regressors constant over time", const, const[:2])
        es = o.multi(st, "est", "Estimators", list(TI), ["cre", "ht", "fef"] if zs else ["cre", "hyb"], names=TI)
        c = st.columns(3)
        e1 = o.multi(c[0], "endx", "Varying regressors correlated with the unit effect", xs, xs[:1], help="Used by Hausman-Taylor, Amemiya-MaCurdy and Breusch-Mizon-Schmidt. The other varying regressors serve as instruments.")
        e2 = o.multi(c[1], "endz", "Constant regressors correlated with the unit effect", zs, zs[-1:] if len(zs) > 1 else [], help="Their number cannot exceed the number of exogenous varying regressors.")
        iv = o.multi(c[2], "iv", "Instruments for them in FEF-IV", [v for v in const if v not in zs], help="Variables constant over time.")
        k = vceopts(o, ("cluster", "robust", "iid"))
    if not xs or not es:
        st.warning("Choose at least one regressor that varies over time and one estimator.")
        st.stop()

    def go(cb):
        S = smp(x, [y] + xs + zs + iv)
        Y, M, msg = S.y(y), {}, []
        x1, x2, z1, z2 = [v for v in xs if v not in e1], list(e1), [v for v in zs if v not in e2], list(e2)
        for e in es:
            def f():
                if e in ("cre", "hyb"):
                    return sm.cre(S, Y, S.X(xs + zs), xs + zs, hybrid=e == "hyb", **k)
                if e == "re":
                    return sm.random(S, Y, S.X(xs + zs), xs + zs, **k)
                if not zs:
                    raise ModelError("Choose a regressor that is constant over time.")
                if e in ("ht", "am", "bms"):
                    return sm.hausman_taylor(S, Y, S.X(x1), S.X(x2), S.X(z1), S.X(z2), x1 + x2 + z1 + z2, how=e, vce=k["vce"])
                if e == "fefiv":
                    if not e2 or not iv:
                        raise ModelError("Mark the correlated constant regressors and give at least as many instruments.")
                    return sm.fef(S, Y, S.X(xs), S.X(zs), xs, zs, "iv", IV=S.X(z1 + iv), vce=k["vce"] if k["vce"] != "iid" else "cluster")
                return sm.fef(S, Y, S.X(xs), S.X(zs), xs, zs, e, vce=k["vce"] if k["vce"] != "iid" else "cluster")
            r, m = guard(f)
            if r is None:
                msg.append(f"{TI[e]}: {m}")
            else:
                M[TI[e]] = r
        if not M:
            raise ModelError(" ".join(msg))
        return dict(S=S, y=Y, M=M, msg=msg)
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, M = z["S"], z["M"]
    R = report(o, r, "Time-invariant regressors")
    warnings(R, z["msg"])
    groupcards(R, S)
    ov = {k: f"{q.over[0]:.3f} ({pval(q.over[2])})" for k, q in M.items() if getattr(q, "over", None)}
    mu = {k: f"{q.mundlak[0]:.3f} ({pval(q.mundlak[2])})" for k, q in M.items() if hasattr(q, "mundlak")}
    models(R, M, f"Models of {V['y']} with regressors constant over time", "", ([("Mundlak test (p)", mu)] if mu else []) + ([("Sargan test (p)", ov)] if ov else []) + r2foot(M))
    dotsm(R, M, "Regressors constant over time" if V["z"] else "Estimates by model", list(V["z"]) or None)
    for k, q in M.items():
        if getattr(q, "each", None):
            R.table(pd.DataFrame(q.each, columns=["Regressor", "Within effect", "Between effect", "χ²(1)", "p-value"]), "Within against between effects", "H0: the two effects are equal, which is what random effects assume.")
        if getattr(q, "naive", None) is not None:
            R.table(pd.DataFrame({"Regressor": q.names, "Coefficient": q.b, "Std. error": q.se, "Third-stage OLS std. error": q.naive[:len(q.b)]}), "FEVD: corrected and uncorrected standard errors", f"Coefficient of the unexplained unit effect: {q.h[0]:.4f}. The errors of the third stage ignore the first two and are far too small.")
    k = st.selectbox("Details of", list(M), key=o.k("det"), persist_state=P)
    R.table(coefs(M[k]), k)
    R.export()


# ============================================================ heterogeneous
HET = {"swamy": "Swamy random coefficients", "mg": "Mean group", "crc": "Correlated random coefficients", "tvcu": "Fixed coefficients over units and periods (Hsiao)"}


def page_random():
    x = panel()
    o = Opt("rc", x)
    header("Random and unit-specific coefficients", "scatter_plot", "Slopes that differ from unit to unit, or from period to period: Swamy's model, its predictions for every unit, and the tests of equal coefficients.",
           ", ".join([D("Swamy (1970)", "10.2307/1913012"), D("Wooldridge (2005)", "10.1162/0034653053970320"), "Hsiao (2014, ch. 6)"]), "xtrc, xtrchh2, xtfixedcoeftvcu, xtmg")
    with st.container(border=True, key="opt_rc"):
        y, xs = pick(o, x, nx=2, xlab="Regressors")
        es = o.multi(st, "est", "Models", list(HET), ["swamy", "mg"], names=HET)
        rob = o.multi(st, "hom", "Tests of equal coefficients", ["Hsiao F tests", "Swamy"], ["Hsiao F tests", "Swamy"])

    def go(cb):
        S = smp(x, [y] + xs)
        Y, X, M, msg = S.y(y), S.X(xs), {}, []
        sw, e0 = guard(sm.swamy, S, Y, X, xs)
        for i, e in enumerate(es):
            def f():
                if e in ("swamy", "mg"):
                    if sw is None:
                        raise ModelError(e0)
                    if e == "mg":
                        sw.mg.n = sw.n
                    return sw if e == "swamy" else sw.mg
                if e == "crc":
                    return sm.crc(S, Y, X, xs)
                return sm.tvcu(S, Y, X, xs)
            r, m = guard(f)
            if r is None:
                msg.append(f"{HET[e]}: {m}")
            else:
                M[HET[e]] = r
            cb((i + 1) / len(es))
        M["Fixed effects, common slopes"] = sm.within(S, Y, X, xs)
        return dict(S=S, y=Y, X=X, M=M, msg=msg, sw=sw, h=guard(ts.hsiao, S, Y, X, xs)[0] if "Hsiao F tests" in rob else None)
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, M, xs, sw = z["S"], z["M"], V["x"], z["sw"]
    R = report(o, r, "Coefficients that differ")
    warnings(R, z["msg"])
    groupcards(R, S)
    t = st.tabs(["Estimates", "Units", "Periods", "Tests"], key=o.k("tabs"))
    with t[0]:
        models(R, M, f"Models of {V['y']} with heterogeneous coefficients", "", r2foot(M))
        dotsm(R, M, "Average coefficients by model", xs[:9])
        if sw is not None:
            nm = sw.names
            s = np.sqrt(np.maximum(np.diag(sw.D), 0))
            R.table(pd.DataFrame({"Coefficient": nm, "Mean": sw.b, "Std. deviation over units": s, "Share of units with a positive slope, %": [100 * float((sw.blup[:, j] > 0).mean()) for j in range(len(nm))]}), "Spread of the coefficients over the units", "From the Swamy model." if sw.pd else "From the Swamy model. The unbiased estimate of the covariance of the coefficients was not positive definite, so the version without the correction for sampling error was used.")
    with t[1]:
        if sw is not None:
            pr = st.segmented_control("Coefficients", ["Best linear unbiased predictions", "Separate regressions"], default="Best linear unbiased predictions", key=o.k("bl"), required=True, persist_state=P)
            B, Q = (sw.blup, sw.Vp) if pr.startswith("Best") else (sw.Bi, sw.Vi)
            with np.errstate(all="ignore"):
                se = np.sqrt(np.stack([np.diag(a) for a in Q]))
            unit_tab(o, R, x, S.ids[sw.g], sw.names, B, se, sw.b, sw.se, f"Coefficients by unit: {pr.lower()}")
        q = M.get(HET["tvcu"])
        if q is not None:
            R.table(pd.DataFrame({x.idv: [x.unit(i) for i in S.ids]} | {n: q.alpha[j] for j, n in enumerate(q.names)}), "Hsiao's model: deviation of each unit from the average coefficient")
    with t[2]:
        if q is not None:
            R.fig(pl.panels(x.time(S.ts), list(q.lam), q.names, "Deviation", "", [(q.lam[j] - 1.96 * q.sl[j], q.lam[j] + 1.96 * q.sl[j]) for j in range(len(q.names))]), "Hsiao's model: deviation of each period from the average coefficient", "Bands: 95%.")
        else:
            st.info("Add Hsiao's model with fixed coefficients over units and periods to see this figure.")
    with t[3]:
        if sw is not None and "Swamy" in V["hom"]:
            testtab(R, [ts.rchi("Swamy: coefficients equal over the units", sw.test[0], sw.test[1], "All units share one regression")], "Swamy test")
        if z["h"]:
            testtab(R, z["h"][0], "Homogeneity of intercepts and slopes (Hsiao)")
        if q is not None:
            testtab(R, [ts.rf(a, *b[:3]) for a, b in q.tests.items()], "Tests in the model with fixed coefficients over units and periods")
        c = M.get(HET["crc"])
        if c is not None:
            testtab(R, [ts.rchi("Interactions with the unit means", c.het[0], c.het[1], "Slopes do not depend on the unit means")], "Correlated random coefficients")
    R.export()


# ============================================================ other within
OTH = {"spj": "Split-panel jackknife", "ife": "Interactive fixed effects (Bai)", "fmb": "Fama-MacBeth"}


def page_other():
    x = panel()
    o = Opt("oth", x)
    header("Jackknife, common factors, Fama-MacBeth", "content_cut", "Fixed effects corrected for the bias of short panels, effects that interact with common shocks, and averages of period-by-period regressions.",
           ", ".join([D("Dhaene and Jochmans (2015)", "10.1093/restud/rdv007"), D("Bai (2009)", "10.3982/ECTA6135"), D("Fama and MacBeth (1973)", "10.1086/260061")]), "xtspj, regife, xtfmb")
    with st.container(border=True, key="opt_oth"):
        y, xs = pick(o, x, nx=3, xlab="Regressors")
        es = o.multi(st, "est", "Models", list(OTH), list(OTH), names=OTH)
        c = st.columns(4)
        ef = o.sel(c[0], "eff", "Effects", {"id": "Unit", "two": "Unit and period"})
        nf = o.int(c[1], "r", "Number of factors", 1, 1, 8, off="ife" not in es)
        au = o.tog(c[2], "ic", "Choose the number by a criterion", off="ife" not in es, help="Bai and Ng type criterion IC2, up to five factors.")
        nw = o.int(c[3], "nw", "Lags in the Fama-MacBeth errors", 0, 0, 24, off="fmb" not in es)

    def go(cb):
        S = smp(x, [y] + xs, "spj" not in es or True)
        Y, X, M, msg, ic, rr = S.y(y), S.X(xs), {}, [], None, int(nf)
        if "ife" in es:
            ic, e = guard(sm.factor_ic, S, Y, X, xs, 5, ef)
            if e:
                msg.append(e)
            elif au:
                rr = max(1, int(np.argmin(ic[:, 2])))
        for i, e in enumerate(es):
            r, m = guard(lambda: sm.jackknife(S, Y, X, xs, "two" if ef == "two" else "id") if e == "spj" else sm.ife(S, Y, X, xs, rr, "two" if ef == "two" else "id") if e == "ife" else sm.famamacbeth(S, Y, X, xs, int(nw)))
            if r is None:
                msg.append(f"{OTH[e]}: {m}")
            else:
                M[OTH[e] + (f", {rr} factor{'s' if rr > 1 else ''}" if e == "ife" else "")] = r
            cb((i + 1) / len(es))
        M["Fixed effects"] = sm.within(S, Y, X, xs, effects="two" if ef == "two" else "id")
        return dict(S=S, y=Y, X=X, M=M, msg=msg, ic=ic)
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, M, xs = z["S"], z["M"], V["x"]
    R = report(o, r, "Jackknife, factors and Fama-MacBeth")
    warnings(R, z["msg"])
    groupcards(R, S)
    models(R, M, f"Models of {V['y']}", "Clustered by unit; Fama-MacBeth: spread over the periods.", r2foot(M))
    dotsm(R, M, "Estimates by model", xs[:9])
    for k, q in M.items():
        if k.startswith("Split"):
            R.table(pd.DataFrame({"Regressor": q.names, "Fixed effects": q.fe.b, "First half": q.halves[0], "Second half": q.halves[1], "Estimated bias": q.bias, "Corrected": q.b}), "Split-panel jackknife: the parts", "Corrected = twice the full estimate minus the mean of the two halves.")
        elif k.startswith("Inter"):
            R.fig(pl.panels(x.time(S.ts), [q.F[:, j] for j in range(q.F.shape[1])], [f"Factor {j + 1}" for j in range(q.F.shape[1])], "Factor"), "Estimated common factors")
            R.fig(pl.heat(q.L, [f"Factor {j + 1}" for j in range(q.L.shape[1])], [x.unit(i) for i in S.ids], "Loading", mid=0, height=max(340, 20 * S.N + 120)), "Loadings of the units")
        elif k.startswith("Fama"):
            R.fig(pl.panels(x.time(q.tt), list(q.Bt.T), q.names, "Coefficient"), "Coefficients of the period regressions")
    if z["ic"] is not None:
        R.table(pd.DataFrame(np.column_stack([np.arange(len(z["ic"])), z["ic"][:, -3:]]), columns=["Factors", "IC1", "IC2", "IC3"]).astype({"Factors": int}), "Number of factors: information criteria", "The smallest value of a column is the suggested number.")
    R.export()
