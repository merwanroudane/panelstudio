"""Tests before the model: the guide, effects, dependence, slopes, unit roots, collinearity, outliers."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import depend as dp, influence as fl, static as sm, tests as ts, unitroot as ur
from engine.base import ModelError, cube
from ui import diag as dg, plots as pl
from ui.kit import Opt, P, advanced, header, panel, report, run
from ui.report import cell
from .common import CAT, DETS, D, arr, coefs, dec, dots, groupcards, guard, lagopts, models, pc, pick, pval, rowdata, smp, testtab, unit_tab, verdict, warnings
from .units import csdtab, exptab, unitcorr
from .withbet import feorre, poolshow

RES = {"none": "The variables themselves", "fe": "Residuals of fixed effects", "twoway": "Residuals of two-way fixed effects", "pooled": "Residuals of pooled OLS", "mg": "Residuals of unit regressions (MG)", "cce": "Residuals of unit regressions with averages (CCE)"}


def seed(o, c, reps, lab="Bootstrap replications", key="reps", lo=0):
    a = o.int(c[0], key, lab, reps, lo, 20000, step=50)
    return int(a), int(o.int(c[1], "seed", "Random seed", 1, 0))


# =============================================================== dependence
def page_csd():
    x = panel()
    o = Opt("csd", x)
    header("Cross-section dependence", "hub", "Do shocks reach several units at once? If they do, ordinary standard errors are too small and estimators with common factors or Driscoll-Kraay errors are safer.",
           ", ".join([D("Pesaran (2015)", "10.1080/07474938.2014.956623"), D("Juodis and Reese (2022)", "10.1080/07350015.2021.1906687"), D("Bailey, Kapetanios and Pesaran (2016)", "10.1002/jae.2476")]), "xtcd2, xtcse2, xtcsdq, xttestpanel csd")
    with st.container(border=True, key="opt_csd"):
        c = st.columns([1.4, 2.6])
        m = o.sel(c[0], "on", "Apply the tests to", RES)
        if m == "none":
            v = o.multi(c[1], "vars", "Variables", x.vars, x.vars[:4])
            y, xs = None, []
            if not v:
                st.warning("Choose at least one variable.")
                st.stop()
        else:
            c = st.columns([1, 2.4])
            y, xs = pick(o, x, c)
            v = []
        c = st.columns(4)
        k = o.int(c[0], "r", "Principal components in CD*", 1 if m != "none" else 4, 1, 10)
        rp = o.int(c[1], "reps", "Draws of the random weights (CDw)", 30, 1, 1000)
        sd = o.int(c[2], "seed", "Random seed", 1, 0)
        sz = o.sel(c[3], "size", "Size used in the exponent, %", [1, 5, 10], index=2)
        q = o.tog(st, "quant", "Add the tests for quantile regressions") if m != "none" else False
        taus = o.nums(st, "taus", "Quantiles", "0.1 0.25 0.5 0.75 0.9", lo=0, hi=1) if q else []

    def go(cb):
        if m == "none":
            A, ids, t = cube(x.df, v)
            E = A
        else:
            Y, X, ids, t = arr(x.df, y, xs)
            E = {f"Residuals of {y}": dp.resid(Y, X, m)}
        out = {}
        for n, e in E.items():
            e = e[np.isfinite(e).any(1)]
            a = guard(dp.exponent, e, sz / 100)[0]
            out[n] = dict(t=dp.csd(e, k, int(rp), int(sd)), a=a, r=guard(dp.exponent_res, e, sz / 100)[0] if m != "none" else None)
        return dict(o=out, ids=ids, q=dp.csdq(Y, X, taus) if q else None)
    r = run(o, go, "Run the tests")
    if not r:
        return
    z = r["out"]
    un = [x.unit(i) for i in z["ids"]]
    R = report(o, r, "Cross-section dependence")
    N = list(z["o"])
    csdtab(R, {n: z["o"][n]["t"] for n in N}, "Tests of cross-section dependence", "p-values in parentheses. H0 of LM and scaled LM: no dependence. H0 of the CD tests: weak dependence. LM tests over-reject when N is large relative to T.")
    a = {n: z["o"][n]["a"] for n in N if z["o"][n]["a"]}
    if a:
        exptab(R, a)
    a = {n: z["o"][n]["r"] for n in N if z["o"][n]["r"]}
    if a:
        R.table(pd.DataFrame([[n, w["a"], w["se"], w["a"] - 1.96 * w["se"], w["a"] + 1.96 * w["se"]] for n, w in a.items()], columns=["Series", "Exponent α", "Std. error", "95% lower", "95% upper"]),
                "Exponent of dependence for residuals", "Bailey, Kapetanios and Pesaran (2019), from the significant pairwise correlations. The standard error leaves out one unit at a time.")
    if z["q"]:
        q = z["q"]
        T = pd.DataFrame(q["table"], columns=["Quantile", "T", "p (T)", "T corrected", "p (corrected)", "Density at 0"])
        R.table(T, "Dependence in panel quantile regressions", f"Demetrescu, Hosseinkouchack and Rodrigues (2023). Mean over quantiles: {q['joint'][0]:.3f} (p = {q['joint'][1]:.3f}); corrected {q['joint'][2]:.3f} (p = {q['joint'][3]:.3f}).")
    n = st.selectbox("Correlations of", N, key=o.k("sh"), persist_state=P)
    unitcorr(R, z["o"][n]["t"]["R"], un, n, st.toggle("Put similar units together", False, key=o.k("so"), persist_state=P))
    R.export()
    st.page_link(st.session_state["pages"]["slopes"], label="Next: slope homogeneity", icon=":material/arrow_forward:")


# =================================================================== slopes
def page_slopes():
    x = panel()
    o = Opt("slopes", x)
    header("Slope homogeneity", "stacked_line_chart", "Are the coefficients equal in all units? If yes, pooled estimators such as fixed effects are the precise choice. If not, look at random coefficients and the mean group.",
           ", ".join([D("Pesaran and Yamagata (2008)", "10.1016/j.jeconom.2007.05.010"), D("Blomquist and Westerlund (2013)", "10.1016/j.econlet.2013.09.012"), D("Bersvendsen and Ditzen (2021)", "10.1177/1536867X211000004")]), "xthst, xtbhst, xtqsh")
    with st.container(border=True, key="opt_slopes"):
        y, xs = pick(o, x)
        c = st.columns(4)
        dy = o.int(c[0], "ly", "Lags of the dependent variable", 0, 0, 8, help="Adds lags of the dependent variable to the regressors (dynamic panel).")
        cs = o.tog(c[1], "csa", "Cross-section averages", help="Takes the averages of all variables out first.")
        cl = o.int(c[2], "cl", "Lags of the averages", 0, 0, 8, off=not cs)
        bt = o.int(c[3], "reps", "Block bootstrap replications", 199, 0, 5000, step=100)
        c = st.columns(4)
        kr = o.sel(c[0], "kern", "Kernel of the HAC version", {"bartlett": "Bartlett", "qs": "Quadratic spectral", "truncated": "Truncated"})
        au = o.tog(c[1], "auto", "Automatic bandwidth", True)
        bw = o.int(c[2], "bw", "Bandwidth", 3, 0, 50, off=au)
        wh = o.tog(c[3], "white", "Prewhitening")
        c = st.columns([2.6, 1.4])
        nt = o.multi(c[0], "part", "Regressors left out of the test", xs, help="Their slopes may differ between units; only the other slopes are tested.")
        ar = o.tog(c[1], "ar", "Autoregressive version", bool(dy), off=not dy, help="Degrees of freedom for a model with lags of the dependent variable.")
        taus = o.nums(st, "taus", "Quantiles for the quantile version", "0.25 0.5 0.75", lo=0, hi=1)

    def go(cb):
        Y, X, ids, t = arr(x.df, y, xs)
        nm = list(xs)
        if dy:
            L = [np.vstack([np.full((j, Y.shape[1]), np.nan), Y[:-j]]) for j in range(1, int(dy) + 1)]
            X, nm = np.concatenate([np.stack(L, 2), X], 2), [f"L{j}.{y}" for j in range(1, int(dy) + 1)] + nm
        A = np.column_stack([np.nanmean(Y, 1)] + [np.nanmean(X[:, :, nm.index(v)], 1) for v in xs]) if cs else None
        pt = [nm.index(v) for v in nt]
        a = dp.delta(Y, X, A, int(cl), boot=0, part=pt, ar=bool(ar and dy))
        b, e = guard(dp.delta, Y, X, A, int(cl), boot=int(bt), cb=cb, part=pt, ar=bool(ar and dy)) if bt else (None, None)
        nm = [v for v in nm if v not in nt]
        h, e2 = guard(dp.delta, Y, X, A, int(cl), part=pt, hac=True, kernel=kr, bw=None if au else int(bw), white=wh)
        q, e3 = guard(dp.qslope, Y, np.delete(X, pt, 2), taus)
        return dict(a=a, b=b, h=h, q=q, nm=nm, ids=ids, msg=[m for m in (e, e2, e3) if m])
    r = run(o, go, "Run the tests")
    if not r:
        return
    z = r["out"]
    R = report(o, r, "Slope homogeneity")
    warnings(R, z["msg"])
    rows = (z["b"] or z["a"])["rows"] + (z["h"]["rows"] if z["h"] else [])
    R.table(pd.DataFrame([[a[0], a[1], a[2], a[3] if len(a) > 3 else np.nan, dec(a[3] if len(a) > 3 else a[2], yes="Slopes differ", no="Slopes equal")] for a in rows], columns=["Test", "Statistic", "p-value", "Bootstrap p-value", "At 5%"]), "Tests of slope homogeneity", "H0: all units have the same slopes." + (f" Block length {z['b']['block']}." if z["b"] else "") + (f" Mean bandwidth of the HAC version {z['h']['bw']:.2f}." if z["h"] else ""))
    if z["q"]:
        R.table(pd.DataFrame([[a["tau"], a["S"], a["pS"], a["D"], a["pD"], dec(a["pD"], yes="Slopes differ", no="Slopes equal")] for a in z["q"]], columns=["Quantile", "Swamy S", "p (S)", "Standardised D", "p (D)", "At 5%"]), "Slope homogeneity at each quantile", "Galvao, Juhl, Montes-Rojas and Olmo (2017).")
    unit_tab(o, R, x, z["ids"], z["nm"], z["a"]["bi"], title="Slopes by unit")
    R.export()
    st.page_link(st.session_state["pages"]["unitroot"], label="Next: unit roots", icon=":material/arrow_forward:")


# =============================================================== unit roots
def page_unitroot():
    x = panel()
    o = Opt("ur", x)
    header("Unit roots", "show_chart", "Static regressions and GMM assume stationary variables; ARDL accepts I(0) and I(1), but not I(2); a VAR needs stationary variables or cointegration. First-generation tests assume independent units; CIPS, PANIC and Moon-Perron allow common factors.",
           ", ".join([D("Im, Pesaran and Shin (2003)", "10.1016/S0304-4076(03)00092-7"), D("Pesaran (2007)", "10.1002/jae.951"), D("Bai and Ng (2004)", "10.1111/j.1468-0262.2004.00528.x")]), "xtunitroot, xtcips, xtcipsm, xtpanic, xtpqroot, xtmunitroot, xtmixedroot, xtboundpanico")
    with st.container(border=True, key="opt_ur"):
        v = o.multi(st, "vars", "Variables", x.vars, x.vars[:4])
        ts = o.multi(st, "tests", "Tests", list(ur.ALL), ["LLC", "IPS", "ADF", "Hadri", "CIPS", "PANIC"], names={k: a[0] for k, a in ur.ALL.items()})
        c = st.columns(5)
        d = o.sel(c[0], "det", "Deterministic terms", {"both": "Constant, and with trend"} | DETS)
        cr, p = lagopts(o, c[1], c[2])
        km = o.int(c[3], "kmax", "Largest number of factors", 5, 1, 12)
        df = o.tog(c[4], "diff", "First differences too", True)
    if not v or not ts:
        st.warning("Choose at least one variable and one test.")
        st.stop()

    def go(cb):
        A, ids, t = cube(x.df, v)
        rows, U = [], {}
        ds = ["c", "t"] if d == "both" else [d]
        todo = [(n, f, dd) for n in v for f in ([0, 1] if df else [0]) for dd in ds]
        for i, (n, f, dd) in enumerate(todo):
            Y = np.diff(A[n], axis=0) if f else A[n]
            Y = Y[np.isfinite(Y).any(1)]
            for k in ts:
                a, e = guard(ur.one, Y, k, dd, p, cr, int(km))
                rows.append([n, f, dd, k, *(a if a else (np.nan, np.nan)), e])
            if not f:
                U[n, dd] = guard(ur.cips, Y, dd, p, cr)[0]
            cb((i + 1) / len(todo))
        return dict(rows=rows, U=U, ids=ids, ds=ds)
    r = run(o, go, "Run the tests")
    if not r:
        return
    z = r["out"]
    v, ts = r["val"]["vars"], r["val"]["tests"]
    R = report(o, r, "Panel unit-root tests")
    msg = {e for *_, e in z["rows"] if e}
    warnings(R, sorted(msg))
    pv = lambda p: float(p.replace("<", "").replace(">", "").strip()) - (1e-6 if "<" in p else 0) if isinstance(p, str) else p
    for dd in z["ds"]:
        T = {(n, f, k): (s, p) for n, f, e, k, s, p, _ in z["rows"] if e == dd}
        fs = sorted({f for _, f, _ in T})
        d = pd.DataFrame([[n, "First difference" if f else "Level"] + [pc(*T[n, f, k]) if np.isfinite(T[n, f, k][0]) else "–" for k in ts] for n in v for f in fs], columns=["Variable", "Series"] + ts)
        R.table(d, f"Unit-root tests: {ur.DET[dd].lower()}", "p-values in parentheses. " + " ".join(f"{k}: {ur.ALL[k][0]}." for k in ts) + (" H0 of Hadri: stationarity; of the others: a unit root." if "Hadri" in ts else " H0: a unit root."))
        if len(fs) == 2:
            S = []
            for n in v:
                rej = [[(pv(T[n, f, k][1]) < .05) != (ur.ALL[k][1] == "Stationarity") for k in ts if np.isfinite(T[n, f, k][0])] for f in (0, 1)]
                a, b = [np.mean(q) if q else np.nan for q in rej]
                S.append([n, f"{100 * a:.0f}%", f"{100 * b:.0f}%", "I(0)" if a > .5 else "I(1)" if b > .5 else "check for I(2)"])
            R.table(pd.DataFrame(S, columns=["Variable", "Tests that support stationarity: level", "First difference", "Order suggested by the majority"]), f"Order of integration: {ur.DET[dd].lower()}", "At 5%. A count of the tests above, not a test of its own. When the units are dependent, give more weight to CIPS and PANIC.")
    k = [a for a, b in z["U"].items() if b]
    if k:
        a = st.selectbox("CADF statistics by unit", k, format_func=lambda a: f"{a[0]}, {ur.DET[a[1]].lower()}", key=o.k("cu"), persist_state=P)
        q = z["U"][a]
        un = [x.unit(i) for i in z["ids"]][:len(q["t"])]
        R.fig(pl.caterpillar(q["t"], None, un, "CADF", q["cips"], xtitle="CADF t statistic"), f"CADF statistics of {a[0]} by unit", "Line: CIPS, the mean over units. Critical values of CIPS: " + ", ".join(f"{100 * l:g}%: {c:.2f}" for l, c in q["cv"].items()) + ".")
    R.export()
    c = st.columns(2)
    c[0].page_link(st.session_state["pages"]["urbreak"], label="Unit roots with breaks", icon=":material/arrow_forward:")
    c[1].page_link(st.session_state["pages"]["coint"], label="Variables of order one: cointegration", icon=":material/arrow_forward:")


URB = {"lm": "LM tests with 0, 1 or 2 breaks per unit", "pkpss": "Stationarity test with several breaks per unit", "fpanic": "PANIC with Fourier terms (smooth breaks)", "qcips": "Quantile CIPS", "fixedT": "Fixed-T tests (short panels)", "missing": "Short panels with missing values and a common break", "mixed": "Share of units with a unit root"}


def page_urbreak():
    x = panel()
    o = Opt("urb", x)
    header("Unit roots: breaks, Fourier, quantiles", "query_stats", "Tests for series with sudden or smooth breaks, for the tails of the distribution, for short panels, and for panels in which only some units have a unit root.",
           ", ".join([D("Im, Lee and Tieslau (2005)", "10.1111/j.1468-0084.2005.00125.x"), D("Carrion-i-Silvestre et al. (2005)", "10.1111/j.1368-423X.2005.00158.x"), D("Yang, Wei and Cai (2022)", "10.1016/j.econlet.2022.110809")]), "xtlmbreak, xturcoint, xtpkpss, xtfpanic")
    with st.container(border=True, key="opt_urb"):
        c = st.columns([1.6, 2.4])
        t = o.sel(c[0], "test", "Test", URB)
        v = o.multi(c[1], "vars", "Variables", x.vars, x.vars[:3])
        k, c = {}, st.columns(4)
        if t == "lm":
            k["model"] = o.sel(c[0], "model", "Break in", {"level": "Level", "trend": "Level and trend"})
            k["nb"] = o.sel(c[1], "nb", "Breaks per unit", [0, 1, 2], index=1)
            k["pmax"], k["trim"] = int(o.int(c[2], "pmax", "Largest lag", 4, 0, 12)), o.num(c[3], "trim", "Trimming", .1, .05, .3, step=.01)
        elif t == "pkpss":
            k["model"] = o.sel(c[0], "model2", "Model", {"constbreak": "Constant with breaks", "trendbreak": "Constant and trend with breaks", "const": "Constant, no breaks", "trend": "Constant and trend, no breaks"})
            k["mmax"], k["trim"] = int(o.int(c[1], "mmax", "Largest number of breaks", 5, 1, 8)), o.num(c[2], "trim", "Trimming", .1, .05, .3, step=.01)
        elif t == "fpanic":
            k["m"], k["kmax"], k["pmax"] = int(o.int(c[0], "m", "Cumulative frequencies", 1, 1, 5)), int(o.int(c[1], "kmax", "Largest number of factors", 5, 1, 12)), int(o.int(c[2], "pmax", "Largest lag", 4, 0, 12))
        elif t == "qcips":
            k["taus"] = o.nums(c[0], "taus", "Quantiles", "0.1 0.25 0.5 0.75 0.9", lo=0, hi=1)
            k["d"], k["p"] = o.sel(c[1], "det", "Deterministic terms", DETS), int(o.int(c[2], "pq", "Lags", 1, 0, 8))
            k["reps"] = int(o.int(c[3], "reps", "Simulations", 200, 50, 5000, step=50))
        elif t == "fixedT":
            k["d"] = o.sel(c[0], "det", "Deterministic terms", DETS)
        elif t == "missing":
            k["model"] = o.sel(c[0], "mm", "Model", {"c": "Constant", "t": "Constant and trend", "cb": "Constant with a break", "tb": "Trend with a break"})
            k["fill"] = o.sel(c[1], "fill", "Missing values", {"gap": "Keep the gaps", "previous": "Previous value", "linear": "Straight line"})
            k["reps"] = int(o.int(c[2], "reps", "Bootstrap replications", 199, 49, 5000, step=50))
            if k["model"] in ("cb", "tb") and not o.tog(c[3], "ub", "Unknown break date", True):
                a, b = int(x.df._t.min()), int(x.df._t.max())
                k["brk"] = int(o.sel(c[3], "brk", "Break after", {i - a: x.tlab(i) for i in range(a + 2, b - 1)}))
        else:
            k["est"] = o.sel(c[0], "est", "Correction", {"A": "Version A", "B": "Version B", "C": "Version C"})
            k["pmax"], k["demean"] = int(o.int(c[1], "pmax", "Largest lag", 4, 0, 12)), o.tog(c[2], "dem", "Remove period means")
    if not v:
        st.stop()

    def go(cb):
        A, ids, tt = cube(x.df, v)
        out, msg = {}, []
        for i, n in enumerate(v):
            Y = A[n] if t == "missing" else A[n][np.isfinite(A[n]).any(1)]
            kw = dict(k)
            if t in ("qcips", "missing"):
                kw["cb"] = lambda a, i=i: cb((i + a) / len(v))
            out[n], e = guard(getattr(ur, t), Y, **kw)
            msg += [f"{n}: {e}"] if e else []
            cb((i + 1) / len(v))
        return dict(o={a: b for a, b in out.items() if b}, msg=msg, ids=ids, t=tt, A={n: A[n] for n in v})
    r = run(o, go, "Run the test")
    if not r:
        return
    z, t = r["out"], r["val"]["test"]
    warnings(R := report(o, r, URB[t]), z["msg"])
    V = list(z["o"])
    if not V:
        return
    un = [x.unit(i) for i in z["ids"]]
    tl = lambda j: x.tlab(int(z["t"][int(j)])) if 0 <= int(j) < len(z["t"]) else "–"
    if t == "lm":
        R.table(pd.DataFrame([[n, a["lmbar"], a["stat"], a["p"], dec(a["p"], yes="Stationary", no="Unit root")] for n, a in z["o"].items()], columns=["Variable", "Mean LM", "Panel LM", "p-value", "At 5%"]), "Panel LM test", "H0: a unit root in every unit.")
    elif t == "pkpss":
        R.table(pd.DataFrame([[n, *a["hom"], *a["het"], dec(a["het"][1], yes="Unit root", no="Stationary")] for n, a in z["o"].items()], columns=["Variable", "Homogeneous", "p-value", "Heterogeneous", "p-value ", "At 5%"]), "Panel stationarity test", "H0: every unit is stationary around its broken trend. Variances equal or different over units.")
    elif t == "fpanic":
        R.table(pd.DataFrame([[n, a["k"], *a["P"], *a["Pm"], dec(a["Pm"][1], yes="Stationary", no="Unit root")] for n, a in z["o"].items()], columns=["Variable", "Factors", "P", "p-value", "Pm", "p-value ", "At 5%"]), "PANIC with Fourier terms", "H0: a unit root in the idiosyncratic part of every unit.")
    elif t == "qcips":
        q = next(iter(z["o"].values()))["taus"]
        R.table(pd.DataFrame([[n] + [pc(s, p) for s, p in zip(a["stat"], a["p"])] for n, a in z["o"].items()], columns=["Variable"] + [f"τ = {a:g}" for a in q]), "Quantile CIPS", "Simulated p-values in parentheses. H0: a unit root at this quantile.")
    elif t == "fixedT":
        R.table(pd.DataFrame([[n, pc(*a["stationary"]), pc(*a["unit"])] for n, a in z["o"].items()], columns=["Variable", "H0: stationarity", "H0: unit root"]), "Tests with exact moments for fixed T", "p-values in parentheses.")
    elif t == "missing":
        R.table(pd.DataFrame([[n, a["rho"], a["bias"], a["stat"], a["p"], a["miss"], "–" if a["brk"] is None else tl(a["brk"]), dec(a["p"], yes="Stationary", no="Unit root")] for n, a in z["o"].items()], columns=["Variable", "Autoregressive coef.", "Bias", "Statistic", "p-value", "Missing values", "Break", "At 5%"]), "Fixed-T test with missing values", "H0: a unit root.")
    else:
        R.table(pd.DataFrame([[n, a["theta"], a["se"], f"{100 * a['star']:.0f}%", f"{100 * a['ba']:.0f}%", pc(*a["one"]), pc(*a["zero"])] for n, a in z["o"].items()], columns=["Variable", "θ (share)", "Std. error", "Share, naive", "Share, bias adjusted", "H0: all units", "H0: 1% of units"]), "Share of units with a unit root", "Ng (2008); Westerlund (2016). p-values in parentheses.")
    n = st.selectbox("Details of", V, key=o.k("dv"), persist_state=P)
    a = z["o"][n]
    tx = x.time(z["t"])
    if t == "lm":
        R.table(pd.DataFrame({x.idv: un, "LM": a["t"], "Lags": a["lags"], "Break dates": [", ".join(tl(j) for j in b) or "none" for b in a["breaks"]]}), f"{n}: unit results")
        R.fig(pl.caterpillar(a["t"], None, un, "LM", a["lmbar"], xtitle="LM statistic"), f"{n}: LM statistics by unit")
    elif t in ("pkpss", "fpanic"):
        if t == "pkpss":
            R.table(pd.DataFrame({x.idv: un, "KPSS": a["k"], "Breaks": [len(b) for b in a["breaks"]], "Break dates": [", ".join(tl(j) for j in b) or "none" for b in a["breaks"]]}), f"{n}: unit results")
        else:
            R.table(pd.DataFrame({x.idv: un, "ADF": a["t"], "Lags": a["lags"], "p-value": a["pi"]}), f"{n}: unit results")
        s = st.multiselect("Units in the figure", range(len(un)), list(range(min(6, len(un)))), format_func=lambda i: un[i], key=o.k("fu"), persist_state=P, max_selections=12)
        if s:
            f = pl.panels(tx[-len(a["Y"]):], [a["Y"][:, i] for i in s], [un[i] for i in s], zero=False)
            nc = min(3, len(s))
            for j, i in enumerate(s):
                f.add_scatter(x=tx[-len(a["Y"]):], y=a["fit"][:, i], mode="lines", line=dict(color=pl.main()[2], width=2, dash="dash"), showlegend=False, hovertemplate="fitted %{y:.4g}<extra></extra>", row=j // nc + 1, col=j % nc + 1)
            R.fig(f, f"{n}: series and fitted deterministic part")
    elif t == "qcips":
        R.fig(pl.panels(a["taus"], [a["stat"]], ["Quantile CIPS"], xtitle="Quantile", bands=[(a["cv"][:, 1], a["cv"][:, 2])], zero=False), f"{n}: statistic over quantiles", "Band: between the 5% and the 10% critical value. Below the band: a unit root is rejected at 5%.")
        R.table(pd.DataFrame(np.column_stack([a["S"]]), columns=[f"τ = {q:g}" for q in a["taus"]]).assign(**{x.idv: un})[[x.idv] + [f"τ = {q:g}" for q in a["taus"]]], f"{n}: statistics by unit")
    elif t == "mixed":
        R.table(pd.DataFrame({x.idv: un, "Autoregressive coefficient": a["root"], "Lags": a["lags"]}), f"{n}: unit results")
        R.fig(pl.lines(tx[-len(a["V"]):], [a["V"]], ["Variance"], "Cross-section variance"), f"{n}: variance over units by period", "It grows with a trend when some units have a unit root.")
    R.export()


# ================================================================== effects
def page_effects():
    x = panel()
    o = Opt("eff", x)
    header("Pooled, fixed or random effects?", "rule", "One way or two? One regression for all units? Are the effects related to the regressors? The full set of tests that decides the form of a static model.",
           ", ".join([D("Breusch and Pagan (1980)", "10.2307/2297111"), D("Hausman (1978)", "10.2307/1913827"), D("Mundlak (1978)", "10.2307/1913646"), D("Honda (1985)", "10.2307/2297739"), D("Angrist and Newey (1991)", "10.1080/07350015.1991.10509857")]), "xtpretest, xttest0, xttest1, hausman, xtoverid, rhausman, xttestpanel hausman, estat mundlak, resetxt; R plm: plmtest, pFtest, phtest, pooltest, piest")
    with st.container(border=True, key="opt_eff"):
        y, xs = pick(o, x, nx=3, xlab="Regressors")
        c = st.columns(4)
        bt = o.int(c[0], "reps", "Bootstrap replications of the Hausman test", 199, 0, 5000, step=100, help="Resamples whole units. Zero leaves the bootstrap version out.")
        sd = o.int(c[1], "seed", "Random seed", 1, 0)
        fm = o.int(c[2], "freps", "Bootstrap replications of the form test", 0, 0, 2000, step=50, help="Kernel test of the linear form with a wild bootstrap. Slow for large samples.")
        lg = o.int(c[3], "lags", "Lags in the serial correlation tests", 2, 1, 8)

    def go(cb):
        S = smp(x, [y] + xs)
        Y, X = S.y(y), S.X(xs)
        J = [("f", ts.effects_f, ()), ("lm", ts.effects_lm, ()), ("ser", ts.effects_serial, ()), ("hs", ts.hsiao, (xs,)), ("pl", ts.poolab, (xs,)), ("ha", ts.hausman, (xs, int(bt), int(sd))), ("ch", ts.chamberlain, (xs,)), ("het", ts.hetero, ("fe", xs)), ("rh", ts.rehet, ()), ("sc", ts.serial, ("fe", int(lg))),
             ("fo", ts.form, ("fe", int(fm), int(sd))), ("fu", ts.fourier, ("fe",)), ("re", ts.recomp, (199, int(sd))), ("un", ts.unitreg, (xs,)), ("cd", ts.dependence, ("fe", xs)), ("two", lambda S, Y, X: sm.within(S, Y, X, xs, effects="two"), ())]
        out = {}
        for i, (k, f, a) in enumerate(J):
            out[k] = guard(f, S, Y, X, *a)
            cb((i + 1) / len(J))
        return dict(S=S, o=out)
    r = run(o, go, "Run the tests")
    if not r:
        return
    z, xs = r["out"]["o"], r["val"]["x"]
    S = r["out"]["S"]
    R = report(o, r, "Specification tests of the static model")
    groupcards(R, S, extra={"Balance (Ahrens-Pincus)": f"{ts.balance(S.Ti, np.bincount(S.t), S.T)[0]:.3f}"})
    g = lambda k: z[k][0]
    P1 = {q["test"]: q["p"] for q in (g("f") or []) + (g("lm") or [])}
    t = st.tabs(["Effects", "Fixed or random", "Poolability", "Units one by one", "Errors", "Form", "Summary"], key=o.k("tabs"))
    with t[0]:
        testtab(R, g("f"), "F tests of fixed effects", yes="Effects needed", no="Not needed")
        testtab(R, g("lm"), "Lagrange multiplier tests of random effects", yes="Effects needed", no="Not needed")
        testtab(R, g("ser"), "Random effects and serial correlation, separately and jointly", "The adjusted versions stay valid when the other departure is present.")
        w = g("two")
        if w:
            u = w.ue
            A = pd.DataFrame({"i": S.id, "t": S.tt, "u": u - u.mean()})
            ai, at = A.groupby("i").u.agg(["mean", "std", "count"]).sort_values("mean"), A.groupby("t").u.agg(["mean", "std", "count"])
            R.fig(dg.means([x.unit(S.ids[i]) for i in ai.index], ai["mean"], ai["std"] / np.sqrt(ai["count"]), "Effect", "Units", ref=0, line=False), "Unit effects", "Mean of what the regressors do not explain, with 95% intervals. Intervals far from zero support unit effects.")
            R.fig(dg.means([x.tlab(i) for i in at.index], at["mean"], at["std"] / np.sqrt(at["count"]), "Effect", ref=0), "Period effects", "Common movement that the regressors do not explain, with 95% intervals.")
    with t[1]:
        if g("ha"):
            feorre(R, x, S, g("ha"))
        else:
            warnings(R, [z["ha"][1]])
        if g("ch"):
            testtab(R, g("ch"), "Restrictions of the fixed-effects model (Chamberlain; Angrist and Newey)", yes="Restrictions rejected", no="Restrictions hold")
        else:
            st.caption("Chamberlain and Angrist-Newey tests: " + str(z["ch"][1]))
    with t[2]:
        if g("hs"):
            testtab(R, g("hs")[0], "Homogeneity of intercepts and slopes (Hsiao)", yes="Units differ", no="Homogeneous")
        else:
            warnings(R, [z["hs"][1]])
        u = g("un")
        if u:
            n = [f"{a}" for a, _, _ in u["ancova"]]
            R.table(pd.DataFrame([[a, b, c, b / c] for a, b, c in u["ancova"]], columns=["Model", "Residual sum of squares", "Degrees of freedom", "Mean square"]), "Analysis of covariance", "The F tests compare these three sums of squares.")
            s = [v[1] for v in u["ancova"]]
            df = [v[2] for v in u["ancova"]]
            F = [((s[2] - s[0]) / (df[2] - df[0])) / (s[0] / df[0]), ((s[1] - s[0]) / (df[1] - df[0])) / (s[0] / df[0]), ((s[2] - s[1]) / (df[2] - df[1])) / (s[1] / df[1])]
            f = pl.bars(["F1: same intercepts and slopes", "F2: same slopes", "F3: same intercepts, given same slopes"], [F, u["crit"]], "F statistic", names=["Statistic", "Critical value, 5%"])
            f.update_yaxes(type="log", title_text="F statistic, logarithmic scale")
            R.fig(f, "F tests against their critical values", "A statistic above its critical value rejects the hypothesis.")
            if F[0] < u["crit"][0]:
                d = "One regression describes all units. Pooled OLS is enough."
            elif F[1] > u["crit"][1]:
                d = "The slopes differ between units. Look at random coefficients, the mean group, or groups of units; one common slope is an average at best."
            else:
                d = "The slopes are the same and the intercepts differ. This is the case for fixed or random effects."
            R.note(f"Steps of the decision: F1 = {F[0]:.2f} (critical {u['crit'][0]:.2f}), F2 = {F[1]:.2f} ({u['crit'][1]:.2f}), F3 = {F[2]:.2f} ({u['crit'][2]:.2f}). {d}")
        else:
            warnings(R, [z["un"][1]])
        if g("pl"):
            poolshow(R, x, S, g("pl"), True)
        else:
            warnings(R, [z["pl"][1]])
    with t[3]:
        u = g("un")
        if u:
            B, nm = u["B"], u["names"]
            q = lambda v: [v.mean(), np.median(v), v.std(ddof=1), np.subtract(*np.percentile(v, [75, 25])), float(pd.Series(v).skew()), float(pd.Series(v).kurt() + 3), v.min(), v.max(), 100 * (v > 0).mean()]
            R.table(pd.DataFrame([[n] + q(B[:, j]) for j, n in enumerate(nm)], columns=["Regressor", "Mean", "Median", "Std. deviation", "Interquartile range", "Skewness", "Kurtosis", "Minimum", "Maximum", "Positive, %"]), "Coefficients of the unit regressions", f"{len(B)} units with enough periods, least squares for each.")
            sr = u["true"] / np.maximum(u["between"], 1e-300)
            R.table(pd.DataFrame({"Regressor": nm, "Variance over units": u["between"], "Sampling noise": u["noise"], "True differences": u["true"], "Signal ratio": sr, "Strength": ["high" if a >= .8 else "moderate" if a >= .5 else "low" for a in sr]}), "How much of the spread is real", "The spread of the estimates mixes true differences with estimation error. Signal ratio: share of true differences; high from 0.8, moderate from 0.5.")
            testtab(R, [u["swamy"]], "Swamy test of equal slopes", yes="Slopes differ", no="Same slopes")
            k = min(3, len(nm))
            f = pl.grid(int(np.ceil(len(nm) / k)), k, nm)
            for j in range(len(nm)):
                dg.density(f, B[:, j], CAT[j % 8], nm[j], j // k + 1, j % k + 1, False)
                f.add_vline(x=B[:, j].mean(), line=dg.AX, row=j // k + 1, col=j % k + 1)
            R.fig(pl.finish(f, 90 + 250 * int(np.ceil(len(nm) / k)), unified=False), "Distribution of the coefficients over units", "Dashed line: mean.")
            un = [x.unit(S.ids[a]) for a in u["units"]]
            j = st.selectbox("Coefficient", range(len(nm)), index=min(1, len(nm) - 1), format_func=lambda i: nm[i], key=o.k("uc"), persist_state=P)
            R.fig(pl.caterpillar(B[:, j], u["se"][:, j], un, nm[j], B[:, j].mean(), xtitle="Coefficient"), f"{nm[j]}: coefficient of each unit", "Lines: 95% intervals. Vertical line: mean.")
            d = pd.DataFrame({x.idv: un})
            for i, n in enumerate(nm):
                d[n], d[f"SE {n}"] = B[:, i], u["se"][:, i]
            R.table(d.assign(**{"R²": u["r2"]}), "Regression of each unit")
        else:
            warnings(R, [z["un"][1]])
    with t[6]:
        V = verdict({"Do the units differ in level?": (g("f"), "Unit (or period) effects are needed"), "Are the effects correlated with the regressors?": (g("ha")[0] if g("ha") else [], "Fixed effects, or correlated random effects"), "Do the slopes differ?": ([a for a in (g("hs")[0] if g("hs") else []) if "slopes" in a["test"].lower() and "intercepts" not in a["test"].lower()], "Random coefficients or mean group"),
                     "Is the variance unequal?": (g("het"), "Robust or clustered errors"), "Are the errors correlated over time?": (g("sc"), "Clustered or HAC errors, AR(1) model, or a dynamic model"), "Are the units dependent?": (g("cd")[0] if g("cd") else [], "Driscoll-Kraay errors, period effects or common factors"), "Is the linear form wrong?": (g("fo"), "Squares, interactions, thresholds or logs")})
        R.table(V, "Verdict on each question", "The smallest p-value of the group is multiplied by the number of its tests, so that many tests do not produce a rejection by chance.", 4)
        A = (g("f") or []) + (g("lm") or []) + (g("ha")[0] if g("ha") else []) + (g("hs")[0] if g("hs") else []) + (g("het") or []) + (g("sc") or []) + (g("cd")[0] if g("cd") else []) + (g("fo") or [])
        if A:
            R.fig(dg.pvals(A), "All p-values", "Left of the dashed line: rejected at 5%.")
    with t[4]:
        testtab(R, g("cd")[0] if g("cd") else [], "Dependence between the units")
        for k, n in (("het", "Heteroskedasticity"), ("rh", "Heteroskedasticity of each error component"), ("sc", "Serial correlation"), ("re", "Skewness and kurtosis of the error components")):
            testtab(R, g(k)[0] if k == "re" and isinstance(g(k), tuple) else g(k), n)
    with t[5]:
        testtab(R, g("fo"), "Functional form", yes="Not linear", no="Linear form holds")
        if g("fu"):
            testtab(R, g("fu"), "Functional form: Fourier and White versions", "Shehata's resetxt: squares, products, sines and cosines of the fitted values and the regressors.", yes="Not linear", no="Linear form holds")
    msg = [f"{n}: {z[k][1]}" for k, n in (("het", "Heteroskedasticity"), ("sc", "Serial correlation"), ("fo", "Functional form"), ("fu", "Functional form, Fourier"), ("re", "Error components")) if z[k][1]]
    warnings(R, msg)
    R.export()


# ============================================================= collinearity
def page_collin():
    x = panel()
    o = Opt("col", x)
    header("Multicollinearity", "join_inner", "Do the regressors carry separate information once the unit effects are removed? Correlations in the raw data can hide or exaggerate the problem.",
           ", ".join([D("Farrar and Glauber (1967)", "10.2307/1937887"), D("Belsley, Kuh and Welsch (1980)", "10.1002/0471725153")]), "xttestpanel vif, coldiag2, fgtest, theilr2")
    with st.container(border=True, key="opt_col"):
        y, xs = pick(o, x, nx=4, xlab="Regressors")
        c = st.columns([1.4, 1, 2])
        m = o.sel(c[0], "m", "Data", {"fe": "Within units (unit effects removed)", "two": "Within units and periods", "pool": "Pooled"})
        k = o.num(c[1], "cut", "VIF regarded as high", 10., 2., 100., step=1.)

    def go(cb):
        if len(xs) < 2:
            raise ModelError("Choose at least two regressors.")
        S = smp(x, [y] + xs)
        X = S.X(xs)
        return dict(S=S, a=ts.collinear(S, X, xs, m), th=guard(ts.theil, S, S.y(y), X, m)[0])
    r = run(o, go, "Diagnose")
    if not r:
        return
    z, xs = r["out"], r["val"]["x"]
    a = z["a"]
    R = report(o, r, "Multicollinearity")
    groupcards(R, z["S"], extra={"Condition number": float(np.max(a["cond"])), "Largest VIF": float(np.nanmax(a["vif"])), "Determinant of the correlations": float(a["det"])})
    R.table(pd.DataFrame({"Regressor": xs, "VIF": a["vif"], "Tolerance": 1 / np.array(a["vif"]), "VIF, pooled data": a["raw"], "Robust VIF": a["rvif"], "Share of variation within units": a["within"], "F": [q[1] for q in a["f"]], "p-value": [q[4] for q in a["f"]], "": ["high" if v > r["val"]["cut"] else "" for v in a["vif"]]}), "Variance inflation factors",
            "F: Farrar-Glauber test that the regressor is unrelated to the others. A small within share means that fixed effects have little variation to work with.")
    f = pl.bars(xs, [a["vif"], a["raw"], a["rvif"]], "VIF", names=["Chosen data", "Pooled data", "Robust to outliers"])
    f.add_hline(y=r["val"]["cut"], line=dg.AX, annotation_text="Limit", annotation_position="top right")
    R.fig(f, "Variance inflation factors", "Dashed line: the limit chosen above.")
    hv = [q for q in a["rows"] if q["test"] == "Haitovsky"]
    testtab(R, [q for q in a["rows"] if q not in hv], "Tests of orthogonal regressors", yes="Collinear", no="Orthogonal")
    testtab(R, hv, "Test of a singular correlation matrix", "Here a rejection is good news: the correlation matrix is not singular.", yes="Not singular", no="Close to singular")
    c = st.columns(2)
    with c[0]:
        R.fig(pl.heat(a["corr"], xs, xs, "Correlation", -1, 1), "Correlations of the regressors")
    with c[1]:
        R.fig(pl.heat(a["partial"], xs, xs, "Partial correlation", -1, 1), "Partial correlations")
    d = pd.DataFrame(np.column_stack([a["cond"], a["share"]]), columns=["Condition index"] + a["cols"])
    R.table(d, "Condition indices and variance shares (Belsley, Kuh and Welsch)", "An index above 30 with two or more shares above 0.5 in its row marks a harmful near dependency.", 3)
    if z["th"]:
        f, inc, e = z["th"]
        R.table(pd.DataFrame([[n, float(v)] for n, v in zip(xs, inc)] + [["R² of the full model", f], ["Theil's multicollinearity effect", e]], columns=["Item", "Value"]), "Theil's measure", "Incremental contribution of each regressor to R². The effect is near zero when the regressors are unrelated.")
    R.note("Ridge and lasso are on the page Ridge, lasso, double selection.")
    R.export()


# ================================================================= outliers
def page_outliers():
    x = panel()
    o = Opt("out", x)
    header("Outliers and influence", "ads_click", "Which rows and which units drive the result? Studentized residuals, leverage, Cook's distance, units left out one at a time, and pairs of units that hide each other.",
           ", ".join([D("Cook (1977)", "10.1080/00401706.1977.10489493"), D("Verardi and Croux (2009)", "10.1177/1536867X0900900306"), D("Gumedze et al. (2010)", "10.1016/j.csda.2010.03.019"), "Coleman and Bryan (2000)"]), "xtinfluence, xtlvr2plot, xtoutliers, xtvsom, xtlossf")
    with st.container(border=True, key="opt_out"):
        y, xs = pick(o, x, nx=3, xlab="Regressors")
        c = st.columns(4)
        m = o.sel(c[0], "m", "Model", {"fe": "Fixed effects", "two": "Two-way fixed effects", "pool": "Pooled OLS"})
        al = o.sel(c[1], "alpha", "Level of the outlier tests, %", [5, 1, 10])
        jt = o.tog(c[2], "joint", "Pairs of units", True, help="Joint and conditional influence. Up to 400 units.")
        vs = o.tog(c[3], "vsom", "Variance shift model", True, help="Keeps outlying rows with a smaller weight instead of deleting them.")
        with advanced("Outlying changes of one variable"):
            c = st.columns(5)
            lv = o.sel(c[0], "lv", "Variable", x.vars)
            ru = o.sel(c[1], "rule", "Rule", {"tukey": "Quartiles plus c times the range", "quantile": "Quantile c of the losses"})
            cc = o.num(c[2], "c", "c", 1.5 if ru == "tukey" else .95, .5, 10. if ru == "tukey" else .999, step=.05)
            q = o.num(c[3], "q", "Exponent q", -.5, -1., 0., step=.1, help="The loss is |change| × |base|^q: −1 gives relative changes, 0 absolute ones.")
            sg = o.tog(c[4], "sg", "Signed losses")

    def go(cb):
        S = smp(x, [y] + xs)
        Y, X = S.y(y), S.X(xs)
        out = dict(S=S, y=Y, X=X, ob=fl.observations(S, Y, X, xs, m), un=fl.units(S, Y, X, xs, m), lev=fl.leverage_plot(S, Y, X))
        cb(.4)
        out["jt"] = guard(fl.joint, S, Y, X) if jt else (None, None)
        cb(.7)
        out["vs"] = guard(fl.vsom, S, Y, X, xs, m, al / 100) if vs else (None, None)
        L = smp(x, [lv])
        out["ls"], out["L"], out["lvx"] = guard(fl.loss, L, L.y(lv), None, q, ru, cc, sg), L, lv
        return out
    r = run(o, go, "Diagnose")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, a, u, xs = z["S"], z["ob"], z["un"], V["x"]
    un = [x.unit(i) for i in S.ids]
    R = report(o, r, "Outliers and influence")
    L = a["limits"]
    flags = {"|t| > 2": np.abs(a["t"]) > L["student"], "Leverage": a["h"] > L["leverage"], "Cook": a["cook"] > L["cook"], "DFFITS": np.abs(a["dffits"]) > L["dffits"], "Bonferroni": a["bonf"] < V["alpha"] / 100}
    groupcards(R, S, extra={f"Rows: {k}": int(v.sum()) for k, v in flags.items()})
    t = st.tabs(["Rows", "Units", "Pairs of units", "Variance shift", "Changes of a variable"], key=o.k("tabs"))
    lab = np.array([f"{un[i]}, {x.tlab(q)}" for i, q in zip(S.id, S.tt)])
    with t[0]:
        c = sum(v.astype(int) for v in flags.values())
        k = np.argsort(-a["cook"])[:25]
        d = rowdata(x, S, **{"Studentized residual": a["t"], "Leverage": a["h"], "Cook's distance": a["cook"], "DFFITS": a["dffits"], "COVRATIO": a["cov"], "Bonferroni p-value": a["bonf"], "Flags": c})
        for j, n in enumerate(a["names"]):
            d[f"DFBETA {n}"] = a["dfbeta"][:, j]
        R.table(d.iloc[k], "Rows with the largest Cook's distance", f"Usual limits: |t| 2, leverage {L['leverage']:.3f}, Cook {L['cook']:.4f}, |DFFITS| {L['dffits']:.3f}, |DFBETA| {L['dfbeta']:.3f}. Cook's distance, DFFITS and COVRATIO measure the change of the slopes when the row is left out. The Bonferroni p-value tests the largest residual.")
        f = pl.lines([], [[]], [""], "Studentized residual", "Leverage")
        f.data = []
        b = c >= 2
        for g, col, n, s in ((~b, CAT[0], "Ordinary rows", 6), (b, CAT[3], "Two flags or more", 9)):
            f.add_scatter(x=a["h"][g], y=a["t"][g], mode="markers", name=n, marker=dict(size=s, color=col, opacity=.6 if s == 6 else .9), text=lab[g], hovertemplate="%{text}<br>leverage %{x:.3f}, residual %{y:.2f}<extra></extra>")
        for v in (-2, 2):
            f.add_hline(y=v, line=dict(color="#8a7a5c", dash="dash", width=1.2))
        f.add_vline(x=L["leverage"], line=dict(color="#8a7a5c", dash="dash", width=1.2))
        R.fig(pl.finish(f, 430, True, unified=False), "Residuals against leverage", "Dashed lines: the usual limits.")
        R.table(d, "Numbers: influence of every row", show=False)
    with t[1]:
        q = z["lev"]
        bad = (q["lev"] > q["clev"]) & (q["res"] > q["cres"])
        kind = np.where(bad, "bad leverage", np.where(q["lev"] > q["clev"], "good leverage", np.where(q["res"] > q["cres"], "vertical outlier", "ordinary")))
        f = pl.lines([], [[]], [""], "Mean leverage", "Mean normalised squared residual")
        f.data = []
        for i, n in enumerate(["ordinary", "vertical outlier", "good leverage", "bad leverage"]):
            g = kind == n
            if g.any():
                f.add_scatter(x=q["res"][g], y=q["lev"][g], mode="markers+text" if n != "ordinary" and g.sum() <= 15 else "markers", text=np.array(un)[g], textposition="top center", name=n.capitalize(), marker=dict(size=10, color=[CAT[0], CAT[1], CAT[2], CAT[3]][i], line=dict(color="white", width=1)), hovertemplate="%{text}<br>residual %{x:.4f}, leverage %{y:.4f}<extra></extra>")
        f.add_vline(x=q["cres"], line=dict(color="#8a7a5c", dash="dash", width=1.2))
        f.add_hline(y=q["clev"], line=dict(color="#8a7a5c", dash="dash", width=1.2))
        R.fig(pl.finish(f, 450, True, unified=False), "Units: leverage against squared residual", "Within transformation. Dashed lines: twice the mean.")
        d = pd.DataFrame({x.idv: un, "Kind": kind, "Cook's distance of the unit": u["D"], "Mean leverage": u["lev"]})
        for j, n in enumerate(u["names"]):
            d[f"{n} without the unit"] = u["B"][:, j]
        R.table(d.sort_values("Cook's distance of the unit", ascending=False), "Units left out one at a time", f"All units: " + ", ".join(f"{n} {b:.4f}" for n, b in zip(u["names"], u["b"])) + ".")
        j = st.selectbox("Coefficient", range(len(u["names"])), format_func=lambda i: u["names"][i], key=o.k("cf"), persist_state=P)
        R.fig(pl.caterpillar(u["B"][:, j], None, [f"without {n}" for n in un], u["names"][j], u["b"][j], (u["b"][j] - 1.96 * u["se"][j], u["b"][j] + 1.96 * u["se"][j]), xtitle="Estimate").update_traces(hovertemplate="%{y}: %{x:.4g}<extra></extra>"), f"{u['names'][j]}: estimate without each unit", "Line and band: all units, 95% interval.")
    with t[2]:
        q, e = z["jt"]
        if q:
            k = st.selectbox("Measure", ["C: joint influence of the pair", "K: joint over individual influence", "Conditional influence of the second unit", "M: conditional over individual influence"], key=o.k("jm"), persist_state=P)
            A = q[{"C": "C", "K": "K", "Co": "cC", "M": "M"}["Co" if k.startswith("Con") else k[0]]]
            R.fig(pl.heat(A, un, un, "", text=len(un) <= 14, height=max(420, 18 * len(un) + 120) if len(un) <= 60 else 760), f"Pairs of units. {k}", "Row: first unit. Column: second unit. The diagonal of C and of the conditional measure holds the influence of the unit alone or zero.")
            i, j = np.triu_indices(len(un), 1)
            g = np.argsort(-q["C"][i, j])[:15]
            R.table(pd.DataFrame({"First unit": [un[a] for a in i[g]], "Second unit": [un[a] for a in j[g]], "Joint C": q["C"][i, j][g], "First alone": np.diag(q["C"])[i[g]], "Second alone": np.diag(q["C"])[j[g]], "Second given first removed": q["cC"][i, j][g]}), "Pairs with the largest joint influence", f"Limits for C: 4/N = {q['limC']:.3f}; median of F = {q['limF']:.3f}. A unit whose conditional influence is far above its own influence was masked by the other.")
        else:
            st.info(e or "Switch on the pairs of units above.")
    with t[3]:
        q, e = z["vs"]
        if q:
            models(R, {"All rows equal": q["base"], "Variance shift": q["fit"]}, "Least squares and the variance shift outlier model", f"{int(q['out'].sum())} rows exceed the simulated limit {np.sqrt(q['cut']):.2f} for the largest |t| and get a smaller weight.")
            g = q["out"]
            if g.any():
                R.table(rowdata(x, S, **{"|t|": np.sqrt(q["t2"]), "Variance inflation": q["psi"], "Weight": q["w"]})[g], "Rows with inflated variance")
        else:
            st.info(e or "Switch on the variance shift model above.")
    with t[4]:
        q, e = z["ls"]
        if q:
            LS, g = z["L"], np.nan_to_num(q["out"]).astype(bool)
            R.table(rowdata(x, LS, **{"Value": LS.y(z["lvx"]), "Previous value": q["base"], "Loss": q["loss"]})[g], f"Outlying changes of {z['lvx']}", f"Limit {q['hi']:.4f}. {int(g.sum())} of {int(np.isfinite(q['loss']).sum())} changes.")
            R.fig(pl.hists([q["loss"]], ["Losses"], "Loss"), f"Distribution of the losses: {z['lvx']}")
        else:
            st.info(e)
    R.export()


# ==================================================================== guide
def page_guide():
    x = panel()
    o = Opt("guide", x)
    header("Which static or dynamic model?", "alt_route", "Runs the main pre-tests on your variables and points to the page that fits the results. The advice follows fixed rules, shown below; theory and the question of the study come first.", "")
    with st.container(border=True, key="opt_guide"):
        y, xs = pick(o, x, nx=3, xlab="Regressors")
        su = o.multi(st, "endo", "Regressors that may react to the outcome", xs, help="Leave it empty when you see no reason for reverse causality or omitted shocks.")

    def go(cb):
        S = smp(x, [y] + xs)
        Y, X = S.y(y), S.X(xs)
        out = dict(S=S, f=guard(ts.effects_f, S, Y, X)[0], ha=guard(ts.hausman, S, Y, X, xs)[0], he=guard(ts.hetero, S, Y, X, "fe", xs)[0], se=guard(ts.serial, S, Y, X, "fe", 2)[0], cd=guard(ts.dependence, S, Y, X, "fe", xs)[0], hs=guard(ts.hsiao, S, Y, X, xs)[0], vif=guard(ts.collinear, S, X, xs, "fe")[0] if len(xs) > 1 else None, ob=fl.observations(S, Y, X, xs))
        cb(.6)
        from engine import dynx
        out["dy"] = guard(lambda: dynx.lsdv(dynx.Prep(x.df, y, xs, 1)))[0]
        A, _, _ = cube(x.df, [y] + xs)
        out["ur"] = {n: guard(ur.ips, a[np.isfinite(a).any(1)], "c", 1)[0] for n, a in A.items()}
        return out
    r = run(o, go, "Test and advise")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, y, xs = z["S"], V["y"], V["x"]
    pg = st.session_state["pages"]
    R = report(o, r, "Pre-tests and advice")
    pp = lambda L, *w: next((q["p"] for q in L or [] if all(a.lower() in q["test"].lower() for a in w)), np.nan)
    pf, pt = pp(z["f"], "unit effects"), next((q["p"] for q in z["f"] or [] if "period" in q["test"].lower()), np.nan)
    ph = next((q["p"] for q in (z["ha"][0] if z["ha"] else []) if q["test"].startswith("Mundlak test, clustered")), np.nan)
    ph = ph if np.isfinite(ph) else pp(z["ha"][0] if z["ha"] else [], "hausman")
    phe, pse, pcd = pp(z["he"], "wald"), pp(z["se"], "wooldridge"), pp(z["cd"][0] if z["cd"] else [], "pesaran cd")
    psl = next((q["p"] for q in (z["hs"][0] if z["hs"] else []) if "slopes" in q["test"].lower() and "intercepts" not in q["test"].lower()), np.nan)
    rho, T, N = float(z["dy"].b[0]) if z["dy"] else np.nan, int(np.median(S.Ti)), S.N
    nout = int((z["ob"]["bonf"] < .05).sum())
    vm = float(np.nanmax(z["vif"]["vif"])) if z["vif"] else np.nan
    const = [v for v in xs if x.unit_const(v)]
    A = []
    if not pf < .05:
        A.append(("Main model", "The units show no effect of their own: pooled OLS with clustered errors is enough.", "linear"))
    elif ph < .05:
        A.append(("Main model", "The units differ and their effects are correlated with the regressors: fixed effects" + (", with period effects too." if pt < .05 else "."), "linear"))
    else:
        A.append(("Main model", "The units differ and the Hausman test does not reject: random effects" + (", with period effects." if pt < .05 else ".") + " Report fixed effects next to them.", "linear"))
    if const:
        A.append(("Constant regressors", f"{', '.join(const)} never change inside the units. Fixed effects drop them; use correlated random effects, Hausman-Taylor or FEF.", "invariant"))
    if V["endo"]:
        A.append(("Endogeneity", f"{', '.join(V['endo'])} may react to the outcome: use instruments, or GMM with internal instruments.", "iv"))
    if rho > .3:
        A.append(("Dynamics", f"The lagged outcome matters (coefficient {rho:.2f}, itself biased downwards): estimate a dynamic model." + (" With few periods use GMM or a bias correction." if T < 25 else ""), "gmm"))
    if pcd < .05 or (pse < .05 and phe < .05 and T >= 10):
        A.append(("Standard errors", ("The units are dependent" if pcd < .05 else "The errors are heteroskedastic and autocorrelated") + ": use Driscoll-Kraay errors" + (", or PCSE and GLS, since there are more periods than units." if T > N else "."), "errors"))
    elif phe < .05 or pse < .05:
        A.append(("Standard errors", "Heteroskedasticity or serial correlation: cluster the errors by unit.", "linear"))
    if psl < .05:
        A.append(("Slopes", "The slopes differ between units: compare with random coefficients, the mean group and fixed effects with individual slopes.", "random"))
    if vm > 10:
        A.append(("Collinearity", f"The largest VIF is {vm:.1f}: look at the diagnosis, then ridge or lasso.", "collin"))
    if nout:
        A.append(("Outliers", f"{nout} row{'s are' if nout > 1 else ' is'} outlying at 5% after the Bonferroni correction: inspect them and add a robust estimate.", "outliers"))
    nst = [n for n, q in z["ur"].items() if q and q["p"] > .05]
    if nst and T >= 20:
        A.append(("Unit roots", f"{', '.join(nst)} may have a unit root. With this many periods, test the order of integration before a static regression.", "unitroot"))
    R.cards({"Units": N, "Median periods": T, "Unit effects": f"p {pval(pf)}", "Fixed or random": f"p {pval(ph)}", "Pesaran CD": f"p {pval(pcd)}", "Lagged outcome": cell(rho, 2)})
    st.markdown("#### Advice")
    for i, (h, t, k) in enumerate(A):
        with st.container(border=True, key=f"adv{i}"):
            c = st.columns([1.1, 4.3, 1.6], vertical_alignment="center")
            c[0].markdown(f"**{h}**")
            c[1].markdown(t)
            c[2].page_link(pg[k], label="Open", icon=":material/arrow_forward:")
    R.items += [("note", f"{h}: {t}") for h, t, _ in A]
    rows = (z["f"] or []) + (z["ha"][0] if z["ha"] else []) + (z["he"] or []) + (z["se"] or []) + (z["cd"][0] if z["cd"] else []) + (z["hs"][0] if z["hs"] else [])
    testtab(R, rows, "All pre-tests")
    R.table(pd.DataFrame([[n, q["stat"], q["p"], dec(q["p"], yes="Stationary", no="Unit root")] for n, q in z["ur"].items() if q], columns=["Variable", "IPS statistic", "p-value", "At 5%"]), "Unit roots: Im, Pesaran and Shin", "Constant, one lag.")
    with st.expander("Rules behind the advice"):
        st.markdown("- F test of the unit effects below 5%: effects are needed.\n- Mundlak test (clustered version of the Hausman test) below 5%: fixed effects, otherwise random effects.\n- Coefficient of the lagged outcome above 0.3: dynamic model.\n- Pesaran CD below 5%: errors robust to dependence between units.\n- Hsiao test of equal slopes below 5%: heterogeneous coefficients.\n- VIF above 10 within units: collinearity.\n- Bonferroni p-value of a studentized residual below 5%: outlier.")
    R.export()
