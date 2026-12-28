"""Endogenous regressors: instrumental variables with panel effects, tests of the instruments, and methods without outside instruments."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import iv, static as sm, tests as ts
from engine.base import ModelError
from engine.lin import KERN
from ui import plots as pl
from ui.kit import Opt, P, advanced, header, panel, report, run
from ui.report import cell
from . import insight
from .common import CAT, D, LEV, coefs, dec, dotsm, groupcards, guard, models, pc, pval, r2foot, smp, testtab, vceopts, warnings

REIV = {"g2": ("re", "g2"), "ec": ("ec", "ec"), "nosa": ("nosa", "g2")}


def choose(o, x, need=True):
    c = st.columns([1, 1.3, 1.7])
    y = o.sel(c[0], "y", "Dependent variable", x.vars)
    rest = [v for v in x.vars if v != y]
    n = o.multi(c[1], "endo", "Endogenous regressors", rest, rest[2:3] or rest[:1], help="Regressors that may react to the outcome or to omitted shocks.")
    w = [v for v in rest if v not in n]
    e = o.multi(c[2], "exo", "Exogenous regressors", w, w[:2])
    c = st.columns([2.4, 1.2, 1.2])
    z = o.multi(c[0], "z" if need else "zo", "Outside instruments", [v for v in w if v not in e], [v for v in w if v not in e][:1] if need else [], help="Variables that move the endogenous regressors and affect the outcome only through them.")
    a = o.int(c[1], "l1", "Lags of the endogenous regressors as instruments: from", 0, 0, 10, help="Zero: none. Valid when the errors are not autocorrelated.")
    b = o.int(c[2], "l2", "to", max(int(a), 0), int(a), 12, off=not a)
    if not n:
        st.warning("Choose at least one endogenous regressor.")
        st.stop()
    return y, n, e, z, int(a), int(b)


def data(x, y, n, e, z, a, b):
    d = x.df[["_id", "_t"] + [y] + n + e + z].sort_values(["_id", "_t"]).copy()
    zz = list(z)
    if a:
        k = d.set_index(["_id", "_t"])
        for v in n:
            for l in range(a, b + 1):
                nm = f"{v} (lag {l})"
                d[nm] = k[v].reindex(pd.MultiIndex.from_arrays([d._id, d._t - l])).to_numpy()
                zz.append(nm)
    from engine.lin import Sample
    return Sample(d, [y] + n + e + zz), zz


def page_iv():
    x = panel()
    o = Opt("iv", x)
    header("Instrumental variables", "swap_calls", "Endogenous regressors in panels with fixed, random or no effects. Estimators, tests of the instruments and inference that survives weak instruments, on one page.",
           ", ".join([D("Baltagi (1981)", "10.1016/0304-4076(81)90026-9"), D("Kleibergen and Paap (2006)", "10.1016/j.jeconom.2005.02.011"), D("Montiel Olea and Pflueger (2013)", "10.1080/00401706.2013.806694"), D("Sanderson and Windmeijer (2016)", "10.1016/j.jeconom.2015.06.004")]), "xtivreg, xtivreg2, ivreghdfe, cfregress, dmexogxt, estat weakrobust, weakivtest")
    with st.container(border=True, key="opt_iv"):
        y, n, e, z, a, b = choose(o, x)
        c = st.columns([1.2, 2.2])
        ef = o.sel(c[0], "eff", "Effects", iv.EFF)
        re = ef in ("re", "ec", "nosa")
        es = o.multi(c[1], "est", "Estimators", list(iv.EST), ["2sls", "liml", "gmm"], names=iv.EST, help="Random effects: only two-stage least squares applies.") if not re else ["2sls"]
        k = vceopts(o, ("cluster", "robust", "iid", "two", "dk", "nw") if not re else ("iid", "cluster", "robust"))
        with advanced():
            c = st.columns(4)
            ct = o.multi(c[0], "ct", "Instruments under suspicion", z + e, help="Difference-in-Hansen test that these variables are exogenous.")
            en = o.multi(c[1], "en", "Regressors in the endogeneity test (empty: all)", n)
            wk = o.tog(c[2], "weak", "Confidence sets robust to weak instruments", len(n) == 1, off=len(n) != 1, help="Anderson-Rubin, Kleibergen and CLR sets for one endogenous regressor.")
            rp = o.int(c[3], "reps", "Bootstrap for the control function", 199, 20, 5000, step=100)
            jv = o.tog(st, "jive", "Add the jackknife IV estimator for many instruments", off=len(n) != 1)

    def go(cb):
        S, zz = data(x, y, n, e, z, a, b)
        if not zz:
            raise ModelError("Choose at least one instrument.")
        Y, X2, X1, Z = S.y(y), S.X(n), S.X(e), S.X(zz)
        msg, M = [], {}
        kk = {q: v for q, v in k.items() if q in ("lags", "kernel")}
        v = k["vce"]
        out = dict(S=S, zz=zz)
        base = {"fe": "fe", "two": "two", "fd": "fd", "be": "be", "pool": "pool"}.get(ef, "pool")
        Dt = iv.Data(S, Y, X2, X1, Z, base, (n, e, zz))
        if re:
            r, m = guard(iv.reiv, S, Y, X2, X1, Z, n + e, "ec" if ef == "ec" else "g2", v, ef == "nosa")
            if r is None:
                raise ModelError(m)
            M[iv.EFF[ef]] = r
            W = iv.Data(S, Y, X2, X1, Z, "fe", (n, e, zz)) if not any(x.unit_const(q) for q in n) else Dt
            q, m = guard(iv.fit, W, "2sls", v if v != "iid" else "iid")
            if q:
                M["Unit effects (within) 2SLS"] = q
            Dt = W
        for i, s in enumerate([] if re else es):
            r, m = guard(iv.controlfun, Dt, int(rp), 1) if s == "cf" else guard(iv.fit, Dt, s, v, **kk)
            if r is None:
                msg.append(f"{iv.EST[s]}: {m}")
            else:
                M[iv.EST[s]] = r
            cb(.6 * (i + 1) / len(es))
        if not M:
            raise ModelError(" ".join(msg) or "Choose at least one estimator.")
        if jv:
            r, m = guard(iv.fejiv, S, Y, X2[:, 0], X1, Z, n[0])
            if r:
                M["Jackknife IV"] = r
            else:
                msg.append(f"Jackknife IV: {m}")
        o_, _ = guard(lambda: {"fe": sm.within, "two": lambda *q: sm.within(*q, effects="two"), "fd": sm.fdiff, "be": sm.between}.get(base if not re else "re", sm.random if re else sm.pooled)(S, Y, np.column_stack([X2, X1]), n + e))
        if o_:
            M["Without instruments"] = o_
        r0 = guard(iv.fit, Dt, "2sls", v, **kk)[0]
        out |= dict(M=M, L=Dt.Z.shape[1], first=guard(iv.first, Dt, v, **kk), kp=guard(iv.kp, Dt, v, **kk), sy=iv.stockyogo(Dt.Z.shape[1], len(n)), endog=guard(iv.endog, Dt, v, [n.index(q) for q in en] or None, **kk), dm=guard(iv.davidson_mackinnon, Dt, v if v in ("iid", "cluster", "robust") else "cluster", None))
        out["c"] = guard(iv.cstat, Dt, ct, v, **kk) if ct else (None, None)
        out["ws"] = guard(iv.weakstats, Dt, np.zeros(len(n)), v, **kk)
        out["set"] = guard(iv.weaksets, Dt, r0, v, 95, **kk) if wk and r0 is not None else (None, None)
        out["msg"], out["nz"] = msg, Dt.nz
        cb(1.)
        return out
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, M, n = z["S"], z["M"], V["endo"]
    R = report(o, r, "Instrumental variables")
    warnings(R, z["msg"])
    F = z["kp"][0]["F"] if z["kp"][0] else np.nan
    groupcards(R, S, extra={"Instruments": len(z["nz"]), "Overidentifying restrictions": len(z["nz"]) - len(n), "Kleibergen-Paap F" if V["vce"] != "iid" else "Cragg-Donald F": float(F if V["vce"] != "iid" else z["kp"][0]["cd"]) if z["kp"][0] else "–"})
    t = st.tabs(["Estimates", "First stage", "Validity", "Endogeneity", "Weak-instrument inference", "Figures", "Precision"], key=o.k("tabs"))
    with t[0]:
        ov = {k: f"{q.over[0]:.3f} ({pval(q.over[2])})" for k, q in M.items() if getattr(q, "over", None) and q.over[1] > 0}
        models(R, M, f"Endogenous regressors: model of {V['y']}", "", ([("Overidentification (p)", ov)] if ov else []))
        dotsm(R, M, "Estimates with and without instruments", (n + V["exo"])[:9])
        k = st.selectbox("Details of", list(M), key=o.k("det"), persist_state=P)
        R.table(coefs(M[k]), k)
    with t[1]:
        q, e = z["first"]
        if q:
            rows = []
            for f in q:
                rows.append([f["name"], f["F"][0], f"{f['F'][1]}, {f['F'][2]}", f["pF"], f["r2"], float(f["shea"]), float(f["eff"][0]) if f.get("eff") else np.nan, f"{f['eff'][1][10]:.2f}" if f.get("eff") else "–"] + ([float(f["sw"][0]) if f.get("sw") else np.nan] if len(q) > 1 else []))
            R.table(pd.DataFrame(rows, columns=["Endogenous regressor", "F of the instruments", "Degrees of freedom", "p-value", "Partial R²", "Shea R²", "Effective F", "5% critical value, 10% bias"] + (["Sanderson-Windmeijer F"] if len(q) > 1 else [])), "Strength of the instruments", "Effective F: Montiel Olea and Pflueger, for one endogenous regressor. Below its critical value the bias of 2SLS may exceed 10% of the worst case.")
            for f in q:
                R.table(coefs(f["fit"]), f"First stage: {f['name']}")
        else:
            st.info(e)
        q = z["kp"][0]
        if q:
            R.table(pd.DataFrame([["Underidentification: Kleibergen-Paap LM", q["lm"], f"χ²({q['df']})", q["lmp"]], ["Underidentification: Anderson canonical correlations", q["anderson"], f"χ²({q['df']})", q["anderson_p"]], ["Weak identification: Kleibergen-Paap F", q["F"], "–", np.nan], ["Weak identification: Cragg-Donald F", q["cd"], "–", np.nan]], columns=["Test", "Statistic", "Distribution", "p-value"]), "Identification", "H0 of the first two: the instruments do not identify the coefficients.")
        if z["sy"]:
            nm = {"ivsize": "2SLS size", "fullrel": "Fuller relative bias", "fullmax": "Fuller maximum bias", "limlsize": "LIML size", "ivbias": "2SLS relative bias"}
            import re as rx
            rows = [[nm.get(rx.match(r"[a-z]+", k)[0], k), rx.search(r"\d+$", k)[0] + "%", v] for k, v in z["sy"].items()]
            R.table(pd.DataFrame(rows, columns=["Criterion", "Tolerated", "Critical value"]), "Stock and Yogo critical values", "For the Cragg-Donald F with errors that are independent and have one variance. With other errors they are only a rough guide.")
    with t[2]:
        rows = [ts.rchi(f"{q.over[3]}: {k}", q.over[0], q.over[1], "All instruments are exogenous") for k, q in M.items() if getattr(q, "over", None) and q.over[1] > 0]
        if rows:
            testtab(R, rows, "Overidentifying restrictions", yes="Instruments rejected", no="Not rejected")
        else:
            st.info("The model is exactly identified, so the exogeneity of the instruments cannot be tested.")
        if z["c"][0]:
            q = z["c"][0]
            testtab(R, [ts.rchi("Difference in Hansen", q[0], q[1], ", ".join(V["ct"]) + (" is" if len(V["ct"]) == 1 else " are") + " exogenous")], "Instruments under suspicion")
        elif z["c"][1]:
            st.info(z["c"][1])
    with t[3]:
        rows = []
        if z["endog"][0]:
            q = z["endog"][0]
            rows.append(ts.rchi("Difference in Hansen (robust Durbin-Wu-Hausman)", q[0], q[1], "The regressors are exogenous"))
        if z["dm"][0]:
            q = z["dm"][0]
            rows.append(dict(test="Davidson-MacKinnon: added first-stage residuals", stat=q["F"], dist=f"F({q['q']}, {q['df']:.0f})", p=q["p"], h0="The regressors are exogenous", note=""))
        for k, q in M.items():
            if getattr(q, "endo", None):
                rows.append(ts.rchi("Control function residuals, bootstrap", q.endo[0], q.endo[1], "The regressors are exogenous"))
        testtab(R, rows, "Tests of endogeneity", yes="Endogenous", no="Exogeneity not rejected")
        warnings(R, [m for m in (z["endog"][1], z["dm"][1]) if m])
    with t[4]:
        q = z["ws"][0]
        if q:
            rows = [dict(test={"AR": "Anderson-Rubin", "K": "Kleibergen K (score)", "J": "Kleibergen J", "CLR": "Conditional likelihood ratio"}[a], stat=float(v[0]), dist=f"χ²({v[1]})" if v[1] else "conditional", p=float(v[2]), h0="The endogenous regressors have no effect", note="") for a, v in q.items() if np.isfinite(v[2])]
            testtab(R, rows, "Joint tests robust to weak instruments", yes="Effect present", no="No effect not rejected")
        q, e = z["set"]
        if q:
            f = lambda s: " ∪ ".join(f"[{a:.4g}, {b:.4g}]" if np.isfinite([a, b]).all() else f"[{'−∞' if not np.isfinite(a) else f'{a:.4g}'}, {'∞' if not np.isfinite(b) else f'{b:.4g}'}]" for a, b in s) or "empty"
            R.table(pd.DataFrame([[{"AR": "Anderson-Rubin", "K": "Kleibergen K", "CLR": "Conditional likelihood ratio", "Wald": "Wald (not robust)"}[a], f(s)] for a, s in q["sets"].items()], columns=["Method", "95% confidence set"]), f"Confidence sets for {n[0]}")
            fg = pl.lines(q["grid"], [q["p"][a] for a in q["p"]], [{"AR": "Anderson-Rubin", "K": "Kleibergen K", "CLR": "CLR", "Wald": "Wald"}[a] for a in q["p"]], "p-value", f"Coefficient of {n[0]}")
            fg.add_hline(y=.05, line=dict(color="#555", dash="dash", width=1.4))
            R.fig(fg, "p-value of each postulated coefficient", "Values above the dashed line belong to the 95% confidence set.")
        elif e:
            st.info(e)
    with t[5]:
        insight.ivfigs(R, x, o, S, S.y(V["y"]), S.X(n), S.X(V["exo"]), S.X(z["zz"]), n, z["zz"], V["y"])
    with t[6]:
        k = st.selectbox("Model for the precision", list(M), key=o.k("prm"), persist_state=P)
        insight.precision(R, o, M[k])
    R.export()


NO = {"lewbel": "Instruments from heteroskedasticity (Lewbel)", "kinky": "Kinky least squares (Kiviet)", "plaus": "Plausibly exogenous instruments (Conley, Hansen and Rossi)"}


def page_noiv():
    x = panel()
    o = Opt("noiv", x)
    header("Doubtful or missing instruments", "help_center", "What can be said without good instruments: instruments built from heteroskedastic errors, bounds on the endogeneity itself, and instruments that are only nearly valid.",
           ", ".join([D("Lewbel (2012)", "10.1080/07350015.2012.643126"), D("Kiviet (2020)", "10.1016/j.jeconom.2020.04.018"), D("Conley, Hansen and Rossi (2012)", "10.1162/REST_a_00139")]), "ivreg2h, kinkyreg, plausexog")
    with st.container(border=True, key="opt_noiv"):
        m = o.sel(st, "m", "Method", NO)
        y, n, e, z, a, b = choose(o, x, m == "plaus")
        c = st.columns(4)
        ef = o.sel(c[0], "eff", "Effects", {k: iv.EFF[k] for k in ("fe", "two", "fd", "pool")} if m != "lewbel" else {k: iv.EFF[k] for k in ("fe", "two", "pool")})
        v = o.sel(c[1], "vce", "Standard errors", {"cluster": "Clustered by unit", "robust": "Heteroskedasticity robust", "iid": "Conventional"}, off=m == "kinky")
        k = {}
        if m == "kinky":
            k["r"] = o.num(c[2], "r1", "Correlation with the error: from", -.6, -.95, .95, step=.05), o.num(c[3], "r2", "to", .6, -.95, .95, step=.05)
        elif m == "plaus":
            k["lo"] = o.num(c[2], "lo", "Direct effect of the instruments: from", -.05, step=.01, fmt="%.4f", help="On the outcome, in its units, for each instrument.")
            k["hi"] = o.num(c[3], "hi", "to", .05, step=.01, fmt="%.4f")
        else:
            k["est"] = o.sel(c[2], "est", "Estimator", {"2sls": "Two-stage least squares", "gmm": "Two-step GMM", "liml": "LIML"})
            k["out"] = o.tog(c[3], "useout", "Add the outside instruments", bool(z), off=not z)

    def go(cb):
        S, zz = data(x, y, n, e, z, a, b)
        Y, X2, X1, Z = S.y(y), S.X(n), S.X(e), S.X(zz)
        out = dict(S=S)
        if m == "lewbel":
            use = k["out"] and len(zz)
            G, nm, bp = iv.lewbel(S, Y, X2, X1, n, e, ef, Z if use else None, zz if use else ())
            Dt = iv.Data(S, Y, X2, X1, G, ef, (n, e, nm))
            M = {"Constructed instruments" + (" and outside ones" if use else ""): iv.fit(Dt, k["est"], v)}
            out |= dict(bp=bp, kp=guard(iv.kp, Dt, v)[0], first=guard(iv.first, Dt, v)[0])
            if len(zz):
                q = guard(lambda: iv.fit(iv.Data(S, Y, X2, X1, Z, ef, (n, e, zz)), k["est"], v))[0]
                if q:
                    M["Outside instruments only"] = q
            M["Without instruments"] = sm.within(S, Y, np.column_stack([X2, X1]), n + e, v, "two" if ef == "two" else "id") if ef != "pool" else sm.pooled(S, Y, np.column_stack([X2, X1]), n + e, v)
            return out | dict(M=M)
        if m == "kinky":
            if len(n) != 1:
                raise ModelError("Kinky least squares takes one endogenous regressor here.")
            if k["r"][0] >= k["r"][1]:
                raise ModelError("The first correlation must be below the second.")
            Dt = iv.Data(S, Y, X2, X1, Z, ef, (n, e, zz), False)
            out["k"] = iv.kinky(Dt, np.linspace(*k["r"], 41))
            if len(Dt.nz):
                out["iv"] = guard(iv.fit, Dt, "2sls", "cluster")[0]
            return out
        if not zz:
            raise ModelError("Choose at least one instrument.")
        if k["lo"] > k["hi"]:
            raise ModelError("The lower limit is above the upper limit.")
        Dt = iv.Data(S, Y, X2, X1, Z, ef, (n, e, zz))
        q = iv.fit(Dt, "2sls", v)
        return out | dict(fit=q, p=iv.plausible(Dt, q, k["lo"], k["hi"], vce=v), scan=[(d, iv.plausible(Dt, q, -d, d, vce=v)) for d in np.linspace(0, max(abs(k["lo"]), abs(k["hi"])), 13)])
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, n, m = z["S"], V["endo"], V["m"]
    R = report(o, r, NO[m])
    groupcards(R, S)
    if m == "lewbel":
        M = z["M"]
        ov = {k: f"{q.over[0]:.3f} ({pval(q.over[2])})" for k, q in M.items() if getattr(q, "over", None) and q.over[1] > 0}
        models(R, M, f"Model of {V['y']}", "", ([("Hansen test (p)", ov)] if ov else []) + ([("Kleibergen-Paap F", {list(M)[0]: f"{z['kp']['F']:.2f}"})] if z["kp"] else []))
        dotsm(R, M, "Estimates by set of instruments")
        testtab(R, [ts.rchi(f"Breusch-Pagan, first stage of {a}", b, c, "Constant variance: the method is not identified") for a, b, c, d in z["bp"]], "Is there enough heteroskedasticity?", "The constructed instruments are strong only when the first-stage errors are heteroskedastic.", yes="Identified", no="Not identified")
    elif m == "kinky":
        q = z["k"]
        f = pl.lines(q["rho"], [q["b"]], ["Estimate"], f"Coefficient of {n[0]}", "Postulated correlation between the regressor and the error", bands=[(q["lo"], q["hi"])], zero=True)
        if z.get("iv") is not None:
            b, s = z["iv"].b[0], z["iv"].se[0]
            f.add_hline(y=b, line=dict(color=pl.main()[2], dash="dash", width=2))
        f.add_vline(x=0, line=dict(color="#8a7a5c", dash="dot", width=1.3))
        R.fig(f, f"Coefficient of {n[0]} for every degree of endogeneity", "Band: 95%. At zero the estimate is least squares." + (" Dashed line: two-stage least squares with your instruments." if z.get("iv") is not None else ""))
        i = np.arange(0, len(q["rho"]), 4)
        d = pd.DataFrame({"Correlation": q["rho"][i], "Coefficient": q["b"][i], "Std. error": q["se"][i], "95% lower": q["lo"][i], "95% upper": q["hi"][i]})
        R.table(d, f"Kinky least squares: {n[0]}")
        s = np.sign(q["lo"]) == np.sign(q["hi"])
        g = q["rho"][s & (q["b"] > 0)], q["rho"][s & (q["b"] < 0)]
        R.note(" ".join([f"The effect is significantly positive for correlations between {g[0].min():.2f} and {g[0].max():.2f}." if len(g[0]) else "The effect is never significantly positive in this range.", f"It is significantly negative between {g[1].min():.2f} and {g[1].max():.2f}." if len(g[1]) else "It is never significantly negative in this range."]))
        if len(q["names"]) > 1:
            R.fig(pl.panels(q["rho"], list(q["B"][1:]), q["names"][1:], "Coefficient", "Postulated correlation", [(q["B"][j] - 1.96 * q["SE"][j], q["B"][j] + 1.96 * q["SE"][j]) for j in range(1, len(q["names"]))]), "Other regressors")
    else:
        q, p = z["fit"], z["p"]
        lo, hi = q.ci()
        R.table(pd.DataFrame({"Regressor": q.names, "2SLS": q.b, "95% lower": lo, "95% upper": hi, "Union, lower": p["lo"], "Union, upper": p["hi"], "Local to zero, lower": p["ltz"][2], "Local to zero, upper": p["ltz"][3]}), "Intervals when the instruments are nearly valid", f"The direct effect of each instrument on {V['y']} lies between {V['lo']:g} and {V['hi']:g}. Union: all values in the range. Local to zero: a normal distribution centred on zero with the range as its spread.")
        d = np.array([a for a, _ in z["scan"]])
        A = np.array([[w["lo"][0], w["hi"][0]] for _, w in z["scan"]])
        R.fig(pl.lines(d, [np.full(len(d), q.b[0])], ["2SLS"], f"Coefficient of {n[0]}", "Largest direct effect of the instruments (both signs)", bands=[(A[:, 0], A[:, 1])], zero=True), f"How much invalidity can {n[0]} bear?", "The effect stays significant as long as the band excludes zero.")
    R.export()
