"""Granger causality and residual diagnostics."""
import itertools
import numpy as np
import pandas as pd
import streamlit as st
from engine import depend as dp
from engine.base import ModelError, cube
from ui import plots as pl
from ui.kit import Opt, P, advanced, header, panel, report, run
from ui.report import cell
from .ardlcommon import D, arr, dec, guard, pc, pick, post_tab, warnings

CM = {"dh": "Dumitrescu-Hurlin", "jks": "Half-panel jackknife (Juodis, Karavias and Sarafidis)", "ty": "Bootstrap Fisher (Emirmahmutoglu and Köse)", "fty": "Fourier Toda-Yamamoto", "panic": "Common factors removed (Nazlioglu and Karul)", "konya": "SUR Wald by unit (Kónya)", "pqc": "Quantile causality"}


def page_cause():
    x = panel()
    o = Opt("cause", x)
    header("Granger causality", "conversion_path", "Do the past values of one variable help to predict another? Seven panel tests, in every direction between the variables.",
           ", ".join([D("Dumitrescu and Hurlin (2012)", "10.1016/j.econmod.2012.02.014"), D("Juodis, Karavias and Sarafidis (2021)", "10.1007/s00181-020-01970-9"), D("Emirmahmutoglu and Köse (2011)", "10.1016/j.econmod.2010.10.018"), D("Kónya (2006)", "10.1016/j.econmod.2006.04.008")]), "xtgcause, xtfdh, xtgrangert, xtpgc, xtpcaus")
    with st.container(border=True, key="opt_cause"):
        c = st.columns([2.4, 1.8])
        v = o.multi(c[0], "vars", "Variables", x.vars, x.vars[:3], mx=6)
        m = o.sel(c[1], "m", "Test", CM)
        c = st.columns(5)
        ty = m in ("ty", "fty", "panic")
        tf = o.sel(c[0], "tf" + str(ty), "Use the variables in", {"lev": "Levels", "dif": "First differences"}, index=0 if ty else 1, help="Toda-Yamamoto type tests add lags and work in levels. The others need stationary series.")
        L = int(o.int(c[1], "L", "Largest lag" if m != "jks" else "Largest lag", 2, 1, 8))
        cr = o.sel(c[2], "cr", "Lag choice", {"BIC": "BIC", "AIC": "AIC", "": "Fixed at the largest"} if not ty and m != "konya" else ["BIC", "AIC"])
        rp = int(o.int(c[3], "reps", "Bootstrap replications", 499 if m != "pqc" else 99, 0, 10000, step=100, off=m == "jks"))
        sd = int(o.int(c[4], "seed", "Random seed", 1, 0))
        k, dm, tau, c = 0., 1, [], st.columns(4)
        if m == "dh":
            k = o.num(c[0], "k", "Fourier frequency (0: none)", 0., 0., 5., step=.1)
        if ty:
            dm = int(o.int(c[0], "dm", "Extra lags (order of integration)", 1, 0, 2))
        if m == "panic":
            km = int(o.int(c[1], "km", "Largest number of factors", 5, 1, 12))
            how = o.sel(c[2], "how", "Remove common factors with", {"panic": "Principal components", "ca": "Cross-section averages"})
        if m == "pqc":
            tau = o.nums(st, "taus", "Quantiles", "0.1 0.25 0.5 0.75 0.9", lo=0, hi=1)
        if m == "jks":
            het = o.tog(c[0], "het", "Robust to different error variances", True)
    if len(v) < 2:
        st.warning("Choose at least two variables.")
        st.stop()

    def go(cb):
        A, ids, t = cube(x.df, v)
        Z = np.stack([np.diff(A[n], axis=0) if tf == "dif" else A[n] for n in v], 2)
        Z = Z[np.isfinite(Z).any((1, 2))]
        nf = None
        if m == "panic":
            Z, nf = dp.defactor(Z, how, km)
        O, msg, prs = {}, [], list(itertools.permutations(range(len(v)), 2))
        for i, (a, b) in enumerate(prs):              # a causes b
            f = lambda q, i=i: cb((i + q) / len(prs))
            y, z = Z[:, :, b], Z[:, :, a]
            G = {"dh": lambda: dp.dh(y, z, L, k, cr or None, rp, sd, f), "jks": lambda: dp.jks(y, z[:, :, None], L, bool(cr), het) if m == "jks" else None, "ty": lambda: dp.ty(Z, b, a, L, dm, cr, boot=rp, seed=sd, cb=f), "fty": lambda: dp.ty(Z, b, a, L, dm, cr, "auto", boot=rp, seed=sd, cb=f),
                 "panic": lambda: dp.ty(Z, b, a, L, dm, cr, boot=rp, seed=sd, cb=f), "konya": lambda: dp.konya(y, z, L, cr, max(rp, 99), sd, f), "pqc": lambda: dp.pqc(y, z, tau, L, cr or None, rp, sd, f)}
            q, e = guard(G[m])
            if q:
                O[a, b] = q
            else:
                msg.append(f"{v[a]} → {v[b]}: {e}")
            cb((i + 1) / len(prs))
        if not O:
            raise ModelError(msg[0])
        return dict(O=O, msg=msg, ids=ids, nf=nf)
    r = run(o, go, "Run the test")
    if not r:
        return
    z, w = r["out"], r["val"]
    v, m, O = w["vars"], w["m"], z["O"]
    un = [x.unit(i) for i in z["ids"]]
    R = report(o, r, f"Granger causality: {CM[m]}")
    warnings(R, z["msg"])
    N = {k: f"{v[k[0]]} → {v[k[1]]}" for k in O}
    A = np.full((len(v), len(v)), np.nan)
    if m == "dh":
        bt = any("pb" in q for q in O.values())
        R.table(pd.DataFrame([[N[k], q["K"], q["W"], pc(q["z"], q["p"]), pc(q["zt"], q["pt"])] + ([q["pb"]] if bt else []) + [dec(q["pb"] if bt else q["pt"], yes="Causality", no="No causality")] for k, q in O.items()],
                             columns=["Direction", "Lags", "Mean Wald", "Z", "Z tilde"] + (["Bootstrap p"] if bt else []) + ["At 5%"]), "Dumitrescu-Hurlin test", "H0: no causality in any unit. p-values in parentheses." + (" The conclusion uses the bootstrap, which keeps the dependence between units." if bt else ""))
        P_ = {k: (q["pb"] if bt else q["pt"]) for k, q in O.items()}
        S = {k: q["units"][:, 1] for k, q in O.items()}
        U = {k: (q["units"][:, 0], q["up"]) for k, q in O.items()}
    elif m == "jks":
        R.table(pd.DataFrame([[N[k], q["K"], q["W"], q["df"], q["p"], q["sum"][0], q["sumse"][0], dec(q["p"], yes="Causality", no="No causality")] for k, q in O.items()], columns=["Direction", "Lags", "HPJ Wald", "df", "p-value", "Sum of coefficients", "Std. error", "At 5%"]), "Half-panel jackknife Wald test", "H0: no causality in any unit. The estimator is corrected for the bias of short panels.")
        P_, S, U = {k: q["p"] for k, q in O.items()}, {k: q["sum"] for k, q in O.items()}, None
    elif m in ("ty", "fty", "panic"):
        bt = any("pb" in q for q in O.values())
        R.table(pd.DataFrame([[N[k], pc(q["F"], q["p"]), pc(q["Pm"], q["pm"])] + ([q["pb"], *q["cv"]] if bt else []) + [dec(q["pb"] if bt else q["p"], yes="Causality", no="No causality")] for k, q in O.items()],
                             columns=["Direction", "Fisher", "Standardised (Pm)"] + (["Bootstrap p", "10% cv", "5% cv", "1% cv"] if bt else []) + ["At 5%"]), "Fisher test of the unit Wald tests", "H0: no causality in any unit. Asymptotic p-values in parentheses." + (f" Common factors removed: {z['nf']}." if m == "panic" else ""))
        P_ = {k: (q["pb"] if bt else q["p"]) for k, q in O.items()}
        S = {k: q["units"][:, 4] for k, q in O.items()}
        U = {k: (q["units"][:, 2], q["ub"] if bt else q["units"][:, 3], q["units"][:, 0], q["units"][:, 1]) for k, q in O.items()}
    elif m == "konya":
        R.table(pd.DataFrame([[N[k], q["K"], int((q["p"] < .05).sum()), ", ".join(u for u, a in zip(un, q["p"]) if a < .05) or "none"] for k, q in O.items()], columns=["Direction", "Lags", "Units with causality at 5%", "Units"]), "SUR Wald tests by unit", "Bootstrap critical values for each unit.")
        P_ = {k: float(np.min(q["p"]) * 0 + (0 if (q["p"] < .05).mean() >= .5 else 1)) for k, q in O.items()}
        S = {k: q["sum"] for k, q in O.items()}
        U = {k: (q["W"], q["p"]) for k, q in O.items()}
    else:
        R.table(pd.DataFrame([[N[k], f"{a[0]:g}", a[1], a[2], pc(a[3], a[4]), a[5], dec(a[5] if np.isfinite(a[5]) else a[4], yes="Causality", no="No causality")] for k, q in O.items() for a in q["table"]], columns=["Direction", "Quantile", "Sum of coefficients", "Std. error", "Wald (p)", "Bootstrap p", "At 5%"]), "Causality at each quantile", "H0: no causality at this quantile.")
        R.table(pd.DataFrame([[N[k], q["K"], q["sup"], *q["cv"][::-1], dec(0. if q["sup"] > q["cv"][1] else 1., yes="Causality", no="No causality")] for k, q in O.items()], columns=["Direction", "Lags", "Sup-Wald", "10% cv", "5% cv", "1% cv", "At 5%"]), "Causality over all quantiles")
        k = st.selectbox("Direction", list(O), format_func=lambda k: N[k], key=o.k("dq"), persist_state=P)
        t = O[k]["table"]
        R.fig(pl.qcoef(t[:, 0], [t[:, 1]], [t[:, 2]], ["Sum of the lag coefficients"], 1.96), f"{N[k]}: effect over quantiles", "95% bands.")
        P_ = {k: (0. if q["sup"] > q["cv"][1] else 1.) for k, q in O.items()}
        S = {k: q["table"][:, 1] for k, q in O.items()}
        U = None
    for (a, b), p in P_.items():
        A[b, a] = np.nanmean(S[a, b]) if p < .05 else 0
    if np.nansum(abs(np.nan_to_num(A))) > 0:
        R.fig(pl.network(np.nan_to_num(A), v, True), "Directions significant at 5%", "Arrow: causality." + (" Here: in at least half of the units." if m == "konya" else "") + " The colour gives the sign of the sum of the lag coefficients.")
    else:
        R.note("No direction is significant at 5%.")
    if U:
        k = st.selectbox("Units of", list(O), format_func=lambda k: N[k], key=o.k("du"), persist_state=P)
        u = U[k]
        d = {x.idv: un, "Wald": u[0], "p-value": u[1], "At 5%": [dec(p, yes="Causality", no="–") for p in u[1]]}
        if len(u) > 2:
            d |= {"Lags": u[2].astype(int)} | ({"Fourier frequency": u[3]} if m == "fty" else {})
        R.table(pd.DataFrame(d), f"{N[k]}: results by unit")
        R.fig(pl.bars(un, [u[0]], "Wald statistic"), f"{N[k]}: Wald statistics by unit")
    R.export()


def page_diag():
    x = panel()
    o = Opt("adiag", x)
    header("Regression diagnostics", "fact_check", "Heteroskedasticity, serial correlation, normality, functional form, collinearity and breaks for the static long-run regression. Each ARDL page also tests its own residuals.",
           ", ".join([D("Born and Breitung (2016)", "10.1080/07474938.2014.976524"), D("Drukker (2003)", "10.1177/1536867X0300300206"), D("Lin, Li and Sun (2014)", "10.1016/j.jeconom.2013.08.014")]), "xttestpanel, xtserial, xttest3")
    with st.container(border=True, key="opt_adiag"):
        y, xs = pick(o, x)
        c = st.columns(4)
        m = o.sel(c[0], "m", "Residuals of", {"fe": "Fixed effects", "twoway": "Two-way fixed effects", "pooled": "Pooled OLS", "mg": "Unit regressions (MG)", "cce": "Unit regressions with averages (CCE)"})
        L = int(o.int(c[1], "L", "Lags of the serial-correlation test", 2, 1, 8))
        rp = int(o.int(c[2], "reps", "Wild bootstrap of the kernel test", 199, 0, 2000, step=100))
        tr = o.num(c[3], "trim", "Trimming of the break test", .15, .05, .3, step=.01)

    def go(cb):
        Y, X, ids, t = arr(x.df, y, xs)
        d = dp.diag(Y, X, m, L, rp)
        d["br"] = guard(dp.breaks, Y, X, tr)[0]
        return d | dict(ids=ids, t=t)
    r = run(o, go, "Run the diagnostics")
    if not r:
        return
    z = r["out"]
    R = report(o, r, "Regression diagnostics")
    R.cards({"Residual autocorrelation, lag 1": z["rho"], "Mean VIF": float(np.mean(z["vif"]))})
    t = st.tabs(["Tests", "Breaks by unit", "Residuals"], key=o.k("tabs"))
    with t[0]:
        R.table(pd.DataFrame([[a[0], a[1], a[2], "–" if a[3] != a[3] else int(a[3]), a[4], dec(a[4])] for a in z["rows"]], columns=["Aspect", "Test", "Statistic", "df", "p-value", "At 5%"]), "Diagnostic tests", "H0: the regression has no problem of this kind.")
        R.table(pd.DataFrame({"Regressor": r["val"]["x"], "VIF": z["vif"], "Tolerance": 1 / z["vif"]}), "Collinearity", "A VIF above 10 is a warning sign.")
    with t[1]:
        b = z["br"]
        if b is not None:
            un = [x.unit(i) for i in z["ids"]]
            R.table(pd.DataFrame({x.idv: un, "Sup-Wald": b[:, 0], "Break": [x.tlab(int(z["t"][int(j)])) if np.isfinite(j) else "–" for j in b[:, 1]], "At 5%": ["Break" if a > 8.68 else "No break" for a in b[:, 0]]}), "Level break in each unit", "Largest Wald statistic over the possible dates. Critical values 7.12 (10%), 8.68 (5%) and 12.16 (1%). When many units break, use the Fourier or the break models.")
            f = pl.caterpillar(b[:, 0], None, un, "Sup-Wald", xtitle="Sup-Wald statistic")
            f.add_vline(x=8.68, line=dict(color="#c0392b", dash="dash", width=1.6))
            R.fig(f, "Sup-Wald statistics by unit", "Red line: 5% critical value.")
    with t[2]:
        g = np.isfinite(z["E"]).any(0)
        post_tab(o, R, x, z["E"][:, g], np.asarray(z["ids"])[g], z["t"])
    R.export()
