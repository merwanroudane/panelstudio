"""Panel ARDL in error-correction form: PMG, MG, DFE; nonlinear and Fourier versions; Fourier mean group; SUR-ARDL; bias corrections."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import bias, ecm, sur, surardl as sa
from engine.base import CHI2, ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import Opt, P, advanced, header, panel, report, run
from ui.report import cell, coef_table, stars
from .ardlcommon import D, LEV, asym_table, cdnote, compare, dec, dots, guard, long, mult_tab, pc, pick, post_tab, unit_tab, warnings

FULL = {"PMG": "Pooled mean group (PMG)", "MG": "Mean group (MG)", "DFE": "Dynamic fixed effects (DFE)",
        "PMG-LS": "PMG by least squares", "PMG-LSC": "PMG by least squares, common adjustment"}
KIND = {
    "ardl": ("Panel ARDL: PMG, MG, DFE", "timeline", "The error-correction form of the panel ARDL model. PMG keeps the long run common and lets the short run differ, MG lets everything differ, DFE keeps all slopes common.",
             ", ".join([D("Pesaran and Smith (1995)", "10.1016/0304-4076(94)01644-F"), D("Pesaran, Shin and Smith (1999)", "10.1080/01621459.1999.10474156"), D("Blackburne and Frank (2007)", "10.1177/1536867X0700700204"), D("Ditzen (2018)", "10.1177/1536867X1801800306")]), "xtpmg, xtdcce2"),
    "nardl": ("Nonlinear panel ARDL", "swap_vert", "Splits a regressor into its increases and decreases, so that each may have its own long-run and short-run effect, and tests for symmetry.",
              ", ".join([D("Shin, Yu and Greenwood-Nimmo (2014)", "10.1007/978-1-4899-8008-3_9"), D("Salisu and Isah (2017)", "10.1016/j.econmod.2017.07.010")]), "pnardl, xtcsnardl"),
    "fardl": ("Fourier panel ARDL", "ssid_chart", "Sine and cosine terms follow smooth structural change of unknown form and date. Works for the linear and for the nonlinear model.",
              ", ".join([D("Enders and Lee (2012)", "10.1111/j.1468-0084.2011.00662.x"), D("Pesaran, Shin and Smith (1999)", "10.1080/01621459.1999.10474156")]), "xtpfardl, xtpfnardl"),
}


def _lags(o, c1, c2, names, p=1, q=1):
    a = int(o.int(c1, "p", "Lags of the dependent variable (p)", p, 1, 8, help="Counted in levels: p = 1 means that no lagged change of the dependent variable enters the error-correction form."))
    t = o.nums(c2, "q", "Lags of the regressors (q)", str(q), lo=-1, hi=13, help="One number for all regressors, or one for each: 1 0 2")
    t = [int(v) for v in t]
    if len(t) not in (1, len(names)):
        st.error(f"Type one number, or {len(names)} numbers, one for each regressor.")
        st.stop()
    return a, t[0] if len(t) == 1 else t


def page_ecm(kind):
    x = panel()
    o = Opt(kind, x)
    h = KIND[kind]
    header(*h)
    with st.container(border=True, key=f"opt_{kind}"):
        y, xs = pick(o, x)
        c = st.columns([2.2, 1.2, 1.2, 1.2])
        es = o.multi(c[0], "est", "Estimators", list(FULL), ["PMG", "MG", "DFE"] if kind == "ardl" else ["PMG", "MG"], names=FULL,
                     help="PMG maximises the likelihood, as in xtpmg. PMG by least squares follows xtdcce2: the levels of the regressors have common coefficients, which are divided by minus the adjustment. The two give different numbers.")
        p, q = _lags(o, c[1], c[2], xs)
        lv = o.sel(c[3], "level", "Confidence level, %", LEV, index=1)
        a = o.multi(st, "asym", "Split into increases and decreases", xs, xs[-1:] if kind == "nardl" else [], help="Partial sums of the positive and the negative changes.") if kind != "ardl" else []
        k, grid = 0., None
        if kind == "fardl":
            c = st.columns(4)
            ho = o.sel(c[0], "kh", "Fourier frequency", {"fix": "Fixed", "auto": "Smallest SSR, whole numbers", "frac": "Smallest SSR, steps of 0.1"}, index=1)
            km = o.num(c[1], "k", "Frequency" if ho == "fix" else "Largest frequency", 1. if ho == "fix" else 3., .1, 5., step=.1)
            k = km
            grid = None if ho == "fix" else np.arange(1, int(km) + 1) if ho == "auto" else np.round(np.arange(.1, km + .01, .1), 1)
        with advanced():
            c = st.columns(4)
            cu = o.tog(c[0], "cur", "Regressors in the long run at time t", True, help="On: the long-run relation uses the current value of the regressors, as in xtpmg. Off: their first lag.")
            tr = o.tog(c[1], "trend", "Unit trends")
            lin = o.multi(c[2], "lin", "Short-run controls", [v for v in x.vars if v != y and v not in xs], help="Enter only as current changes.")
            sg = o.tog(c[3], "sig", "Hausman: common error variance")
            c = st.columns(4)
            cs = o.tog(c[0], "csa", "Add cross-section averages", help="Averages of all variables in the short-run block (Chudik and Pesaran 2015). The page CS-ARDL has more options.")
            cl = int(o.int(c[1], "cl", "Lags of the averages", 1, 0, 6, off=not cs))
            bt = int(o.int(c[2], "boot", "Bootstrap over units, replications", 0, 0, 5000, step=50, help="0: analytical standard errors only."))
            sd = int(o.int(c[3], "seed", "Random seed", 1, 0))
            c = st.columns(4)
            H = int(o.int(c[0], "H", "Horizon of the multipliers", 20, 5, 60))
    if not es:
        st.warning("Choose at least one estimator.")
        st.stop()
    if kind == "nardl" and not a:
        st.info("No regressor is split, so the model is linear.")

    def go(cb):
        kw = dict(p=p, q=q, asym=tuple(a), lin=tuple(lin), current=cu, trend=tr, csa=int(cs), csalags=cl if cs else 0)
        kk, path = k, None
        if grid is not None:
            kk, path = ecm.choose_k(x.df, y, xs, list(grid), **kw)
        d = ecm.Design(x.df, y, xs, k=kk, **kw)
        F = {}
        for e in es:
            F[e] = ecm.EST[e](d)
        hs = {}
        if "MG" in F:
            for e in ("PMG", "DFE"):
                if e in F:
                    hs[e] = guard(ecm.hausman, F["MG"], F[e], sigmamore=sg)[0]
        B = {}
        if bt:
            for i, e in enumerate(es):
                B[e] = guard(ecm.bootstrap, x.df, lambda g, e=e: ecm.EST[e](ecm.Design(g, y, xs, k=kk, **kw)), bt, sd, lambda v, i=i: cb((i + v) / len(es)))[0]
        M = {e: F[e].multipliers(H, lv, seed=sd) for e in F}
        return dict(F=F, h=hs, B=B, M=M, k=kk, path=path, grid=grid, H=H)
    r = run(o, go, "Estimate")
    if not r:
        return
    z, w = r["out"], r["val"]
    F, H, lv = z["F"], z["H"], w["level"]
    R = report(o, r, h[0])
    warnings(R, list(dict.fromkeys(m for f in F.values() for m in f.warn)))
    f0 = next(iter(F.values()))
    c = {"Units": f0.N, "Observations": f0.n, "Periods used": f"{f0.Tr[0]} to {f0.Tr[2]}" if f0.Tr[0] < f0.Tr[2] else str(f0.Tr[0])}
    c |= {f"Speed of adjustment, {e}": cell(f.phi, 3) for e, f in F.items()}
    if z["k"]:
        c["Fourier frequency"] = f"{z['k']:g}"
    R.cards(c)
    t = st.tabs(["Coefficients", "Tests", "Units", "Multipliers", "Residuals"], key=o.k("tabs"))
    with t[0]:
        B, S, n = compare(R, {e: (f.lr, f.b_lr, f.se_lr) for e, f in F.items()}, f"Long-run coefficients of {w['y']}")
        R.fig(dots(B, S, list(F), n), "Long-run coefficients with 95% intervals")
        compare(R, {e: (f.sr, f.b_sr, f.se_sr) for e, f in F.items()}, "Speed of adjustment and short-run coefficients", "PMG and MG: averages over units." + (" Δ: change." if True else ""))
        R.table(pd.DataFrame([["Log likelihood"] + [f.ll for f in F.values()], ["AIC"] + [f.aic for f in F.values()], ["BIC"] + [f.bic for f in F.values()], ["R² (of the change)"] + [f.r2 for f in F.values()], ["RMSE"] + [f.rmse for f in F.values()],
                              ["Residual CD (p-value)"] + [cdnote(f.cd) for f in F.values()], ["Half-life of a gap, periods"] + [np.log(.5) / np.log(1 + f.phi) if -1 < f.phi < 0 else np.nan for f in F.values()],
                              ["Units with 0 > adjustment > −2"] + ["–" if e == "DFE" else f"{100 * np.mean((f.Bi[:, 0] < 0) & (f.Bi[:, 0] > -2)):.0f}%" for e, f in F.items()]], columns=["Statistic"] + list(F)), "Fit and adjustment")
        if any(b is not None for b in z["B"].values()):
            for e, b in z["B"].items():
                if b is None:
                    continue
                f = F[e]
                q = [(100 - lv) / 200, (100 + lv) / 200]
                m = b.shape[1] if b.ndim == 2 else 0
                nm = (f.lr + f.sr)[:m]
                ci = np.nanquantile(b, q, 0)
                R.table(pd.DataFrame({"Coefficient": nm, "Estimate": f.coefs()[:m], "Bootstrap s.e.": np.nanstd(b, 0, ddof=1), f"{lv}% lower": ci[0], f"{lv}% upper": ci[1]}), f"{e}: bootstrap over units")
    with t[1]:
        rows = [[f"MG against {e}", v["stat"], v["df"], v["p"], f"{e} is preferred" if v["p"] >= .05 else "MG is preferred"] for e, v in z["h"].items() if v]
        if rows:
            R.table(pd.DataFrame(rows, columns=["Comparison", "Chi-square", "df", "p-value", "At 5%"]), "Hausman test of the long-run restrictions", "H0: the restricted estimator is consistent." + (" The covariance difference is not positive definite; its generalised inverse is used." if any(v and v["indefinite"] for v in z["h"].values()) else ""))
        if {"PMG", "MG"} <= set(F) and np.isfinite(F["PMG"].ll + F["MG"].ll):
            q = max(2 * (F["MG"].ll - F["PMG"].ll), 0.)
            k = len(F["PMG"].lr) * (F["PMG"].N - 1)
            v = float(CHI2.sf(q, k))
            R.table(pd.DataFrame([["Equal long-run coefficients (PMG against MG)", q, k, v, dec(v)]], columns=["Hypothesis", "LR", "df", "p-value", "At 5%"]), "Likelihood ratio test of the common long run", "It rejects easily when there are many periods, so read it together with the Hausman test.")
        for e, f in F.items():
            if f.d.asym:
                st.markdown(f"##### {FULL[e]}")
                asym_table(R, f.asymmetry())
        a = [(e, f.fourier_test()) for e, f in F.items() if z["k"]]
        a = [(e, v) for e, v in a if v is not None]
        if a:
            R.table(pd.DataFrame([[e, v[0], v[1], v[2], dec(v[2], yes="Fourier terms matter", no="Not significant")] for e, v in a], columns=["Estimator", "Wald", "df", "p-value", "At 5%"]), "Test of the Fourier terms", "H0: the average coefficients of sine and cosine are zero.")
        if z["path"] is not None:
            R.fig(pl.lines(z["grid"], [z["path"]], ["SSR"], "Sum of squared residuals", "Fourier frequency k", markers=True), "Choice of the Fourier frequency")
        rows = [[e, f.sr[0], f.b_sr[0], f.se_sr[0], f.b_sr[0] / f.se_sr[0], dec(CHI2.sf((f.b_sr[0] / f.se_sr[0]) ** 2, 1) if f.b_sr[0] < 0 else 1., yes="Error correction", no="No error correction")] for e, f in F.items()]
        R.table(pd.DataFrame(rows, columns=["Estimator", "Coefficient", "Estimate", "Std. error", "t", "At 5%"]), "Error correction", "A negative and significant adjustment coefficient supports a long-run relation. Use the cointegration page for tests with their own critical values.")
        rows = [[e, v[0], pc(v[1], v[3]), pc(v[4], v[6]), dec(v[6], yes="Causality", no="No causality")] for e, f in F.items() for v in f.causality()]
        if rows:
            R.table(pd.DataFrame(rows, columns=["Estimator", "From", "Short run: Wald (p)", "Short and long run: Wald (p)", "At 5%"]), f"Causality to {w['y']} in the error-correction model",
                    "Short run: all changes of the regressor. Short and long run: the same terms and the adjustment coefficient. With q = 1 the short-run term is the current change alone.")
    with t[2]:
        e = st.segmented_control("Estimator", [e for e in F if e != "DFE"] or list(F), default=next((e for e in F if e != "DFE"), next(iter(F))), key=o.k("ue"), required=True, persist_state=P)
        f = F[e]
        ids = np.asarray(f.d.ids)
        g = f.d.use if f.d.use.dtype != bool else np.flatnonzero(f.d.use)
        un = ids[g] if len(f.Bi) != len(ids) else ids
        if e == "DFE":
            st.info("Dynamic fixed effects has one set of slopes for all units.")
        else:
            lr = f.LRi is not None
            nm = ([f"Long run {v}" for v in f.lr] if lr else []) + f.sr
            A = np.column_stack([f.LRi, f.Bi]) if lr else f.Bi
            S = np.column_stack([np.full(f.LRi.shape, np.nan), f.SEi]) if lr else f.SEi
            unit_tab(o, R, x, un, nm, A, S, np.r_[f.b_lr, f.b_sr] if lr else f.b_sr, np.r_[f.se_lr, f.se_sr] if lr else f.se_sr, f"{e}: coefficients by unit", "uc")
    with t[3]:
        e = st.segmented_control("Estimator ", list(F), default=next(iter(F)), key=o.k("me"), required=True, persist_state=P)
        mult_tab(R, z["M"][e], F[e].d.asym, H, lv)
        R.fig(pl.lines(np.arange(H + 1), [f.gap(H) for f in F.values()], list(F), "Share of the gap", "Periods", zero=True), "How fast a gap closes", "Share of a disequilibrium that is left after each period.")
    with t[4]:
        e = st.segmented_control("Estimator  ", list(F), default=next(iter(F)), key=o.k("re"), required=True, persist_state=P)
        f = F[e]
        U = f.U
        g = np.isfinite(U).any(0)
        post_tab(o, R, x, U[:, g], np.asarray(f.d.ids)[g], f.d.t)
    R.export()


def page_ardl():
    page_ecm("ardl")


def page_nardl():
    page_ecm("nardl")


def page_fardl():
    page_ecm("fardl")


# ================================================================ Fourier MG
def page_fmg():
    x = panel()
    o = Opt("fmg", x)
    header("Fourier mean group and SUR", "graphic_eq", "Long-run regressions in levels with Fourier terms for each unit, estimated one by one (mean group) or as a system of seemingly unrelated regressions.",
           ", ".join([D("Guliyev (2025)", "10.1016/j.igd.2025.100245"), D("Zellner (1962)", "10.1080/01621459.1962.10480664")]), "xtfmg")
    with st.container(border=True, key="opt_fmg"):
        y, xs = pick(o, x)
        c = st.columns(4)
        km = o.num(c[0], "k", "Fourier frequency (0: none)", 1., 0., 5., step=.1)
        cs = o.tog(c[1], "csa", "Cross-section averages")
        tr = o.tog(c[2], "trend", "Unit trends")
        it = o.tog(c[3], "iter", "Iterate the SUR system")

    def go(cb):
        F, m = {}, []
        for i, (n, k, s) in enumerate((("MG", 0., False), ("Fourier MG", km, False), ("SUR-MG", 0., True), ("Fourier SUR-MG", km, True))):
            if n.startswith("Fourier") and not km:
                continue
            a, e = guard(sur.fmg, x.df, y, xs, s, k, cs, tr, it)
            if a:
                F[n] = a
            elif e:
                m.append(f"{n}: {e}")
            cb((i + 1) / 4)
        if not F:
            raise ModelError(m[0])
        return dict(F=F, m=m)
    r = run(o, go, "Estimate")
    if not r:
        return
    F = r["out"]["F"]
    R = report(o, r, "Fourier mean group and SUR")
    warnings(R, r["out"]["m"])
    t = st.tabs(["Coefficients", "Units", "Residuals"], key=o.k("tabs"))
    with t[0]:
        B, S, n = compare(R, {e: (f["names"], f["b"], f["se"]) for e, f in F.items()}, f"Coefficients of {r['val']['y']}", "Averages over units.")
        R.fig(dots(B, S, list(F), n), "Coefficients with 95% intervals")
        R.table(pd.DataFrame([[e, f["N"], f["n"], cdnote(f["cd"]), f["cd"][3]] for e, f in F.items()], columns=["Estimator", "Units", "Observations", "Residual CD (p-value)", "Mean |correlation|"]), "Residual dependence")
    with t[1]:
        e = st.selectbox("Estimator", list(F), key=o.k("e"), persist_state=P)
        f = F[e]
        unit_tab(o, R, x, f["ids"], f["names"], f["Bi"], f["SEi"], f["b"], f["se"], f"{e}: coefficients by unit")
    with t[2]:
        e = st.selectbox("Estimator ", list(F), key=o.k("e2"), persist_state=P)
        post_tab(o, R, x, F[e]["U"], F[e]["ids"], F[e]["t"])
    R.export()


# ================================================================== SUR-ARDL
def page_surardl():
    x = panel()
    o = Opt("surardl", x)
    header("SUR-ARDL and bounds tests", "account_tree", "One ARDL equation for each unit, estimated together so that common shocks are used. Gives a bounds test and long-run effects for every unit. Meant for few units and many periods.",
           ", ".join([D("Pesaran, Shin and Smith (2001)", "10.1002/jae.616"), D("Narayan (2005)", "10.1080/00036840500278103"), D("Arif and Furuoka (2026)", "10.21203/rs.3.rs-9237078/v1"), D("McNown, Sam and Goh (2018)", "10.1080/00036846.2017.1366643")]), "surardl")
    with st.container(border=True, key="opt_surardl"):
        y, xs = pick(o, x)
        N = x.df._id.nunique()
        al = sorted(x.df._id.unique())
        T = x.df._t.nunique()
        un = st.multiselect("Units", al, al[:min(N, 6 if N > 10 else N)], format_func=x.unit, key=o.k("un"), persist_state=P, help="The system needs more periods than units. Few units give more precise results.")
        o._r("un", "Units in the system", tuple(un), ", ".join(x.unit(i) for i in un))
        c = st.columns(5)
        cr = o.sel(c[0], "crit", "Lags", {"": "Fixed", "AIC": "AIC, unit by unit", "BIC": "BIC, unit by unit"})
        p = int(o.int(c[1], "p", "p" if not cr else "Largest p", 1 if not cr else 2, 1, 4))
        q = int(o.int(c[2], "q", "q" if not cr else "Largest q", 1 if not cr else 2, 0, 4))
        cs = o.sel(c[3], "case", "Case", sa.CASES, index=2)
        me = o.sel(c[4], "method", "Estimator", {"twostep": "Two-step SUR", "iterated": "Iterated SUR", "ols": "OLS by unit"})
        c = st.columns(4)
        bt = int(o.int(c[0], "boot", "Bootstrap replications", 199, 0, 10000, step=100, help="Critical values of the F and t tests for each unit. They keep the correlation between units."))
        tg = o.sel(c[1], "target", "Bootstrap under H0 for", {"each": "One unit at a time", "all": "All units together"})
        sd = int(o.int(c[2], "seed", "Random seed", 1, 0))
        lv = o.sel(c[3], "level", "Confidence level, %", LEV, index=1)
    if len(un) < 2:
        st.warning("Choose at least two units.")
        st.stop()

    def go(cb):
        z = sa.surardl(x.df[x.df._id.isin(un)], y, xs, (p, *[q] * len(xs)), cs, cr or None, p, q, method=me, boot=bt, target=tg, seed=sd, level=lv, cb=cb)
        z["PA"] = {n: guard(sa.pairs, z, j)[0] for n, j in [("Adjustment", None)] + [(v, i) for i, v in enumerate(xs)]}
        return z
    r = run(o, go, "Estimate", "The bootstrap re-estimates the whole system in each replication.")
    if not r:
        return
    z, w = r["out"], r["val"]
    R = report(o, r, "SUR-ARDL")
    warnings(R, z["warn"])
    un = [x.unit(e["id"]) for e in z["eqs"]]
    ys, X = w["y"], z["xs"]
    R.cards({"Units": z["N"], "Periods": z["T"], "Breusch-Pagan independence": pc(z["bp"][0], z["bp"][2]), "CD": pc(z["cd"][0], z["cd"][1]), "Critical values": z["src"]})
    t = st.tabs(["Bounds tests", "Long run", "Equations", "Equal coefficients", "System"], key=o.k("tabs"))
    f5, t5 = np.asarray(z["F"][.05]), z["tt"][1]
    with t[0]:
        bo = "bp_" in z
        rows = []
        for i, e in enumerate(z["eqs"]):
            a = [un[i], "(" + ", ".join(str(int(v)) for v in e["lags"]) + ")", e["F"], e["t"], e["Fx"]]
            if bo:
                a = a[:2] + [pc(v, z["bp_"][i, j]) for j, v in enumerate(a[2:])] + [z["bcon"][i]]
            else:
                a += ["Cointegration" if e["F"] > f5[1] else "No cointegration" if e["F"] < f5[0] else "Inconclusive"]
            rows.append(a)
        R.table(pd.DataFrame(rows, columns=["Unit", "Lags", "F, all levels", "t, dependent variable", "F, regressors", "Conclusion at 5%"]), "Bounds tests by unit",
                ("Bootstrap p-values in parentheses; cointegration needs all three tests to reject. " if bo else "") + "H0: no long-run relation.")
        R.table(pd.DataFrame([[f"{100 * l:g}%", v[0], v[1]] + (list(z["tt"][{.1: 0, .05: 1, .025: 2, .01: 3}[l]]) if l in (.1, .05, .025, .01) else []) for l, v in z["F"].items()], columns=["Level", "F, I(0)", "F, I(1)", "t, I(0)", "t, I(1)"]), "Critical values of the bounds tests", f"F: {z['src']}. t: Pesaran, Shin and Smith (2001).")
        if bo:
            R.table(pd.DataFrame([[un[i]] + list(z["bcv"][i].ravel()) for i in range(len(un))], columns=["Unit"] + [f"{n} {l}%" for n in ("F", "t", "Fx") for l in (10, 5, 1)]), "Bootstrap critical values", f"{len(z['draws'])} replications.")
        f = pl.bars(un, [[e["F"] for e in z["eqs"]]], "F statistic", "")
        for v, n in zip(f5, ("I(0) bound", "I(1) bound")):
            f.add_hline(y=float(v), line=dict(color="#555", dash="dash", width=1.5), annotation_text=n)
        R.fig(f, "F statistics and the 5% bounds")
    with t[1]:
        L = z["LR"]
        K = len(X)
        B, S = L[:, 2].reshape(-1, K), L[:, 3].reshape(-1, K)
        d, num = coef_table(B, S, un, X)
        R.table(d, f"Long-run coefficients of {ys}", "Standard errors in parentheses (delta method). *** p<0.01, ** p<0.05, * p<0.10.", numbers=num)
        k = st.selectbox("Regressor", range(K), format_func=lambda i: X[i], key=o.k("rg"), persist_state=P)
        R.fig(pl.caterpillar(B[:, k], S[:, k], un, X[k]), f"Long-run effect of {X[k]} by unit", "With 95% intervals.")
        A = np.array([[e["b"][0], e["se"][0]] for e in z["eqs"]])
        R.fig(pl.caterpillar(A[:, 0], A[:, 1], un, "Adjustment"), "Speed of adjustment by unit")
    with t[2]:
        nm = list(dict.fromkeys(n for e in z["eqs"] for n in e["names"]))
        compare(R, {u: (e["names"], e["b"], e["se"]) for u, e in zip(un, z["eqs"])}, "Error-correction equations", names=nm)
        R.table(pd.DataFrame([[u, e["r2"], e["rmse"], pc(*e["bg"])] for u, e in zip(un, z["eqs"])], columns=["Unit", "R²", "RMSE", "Breusch-Godfrey (p)"]), "Fit of the equations")
    with t[3]:
        R.table(pd.DataFrame([[a, b, c_, d, dec(d, yes="Units differ", no="Units equal")] for a, b, c_, d in z["pool"]], columns=["Hypothesis", "Wald", "df", "p-value", "At 5%"]), "Tests of equal coefficients over units")
        a = {n: m for n, m in z["PA"].items() if m is not None}
        if a:
            n = st.selectbox("Pairwise tests of", list(a), key=o.k("pw"), persist_state=P)
            R.fig(pl.heat(a[n], un, un, "p-value", 0, 1, height=max(360, 30 * len(un) + 120)), f"Pairwise equality: {n}", "Holm-adjusted p-values.")
    with t[4]:
        R.fig(pl.heat(z["R"], un, un, "Correlation", -1, 1, height=max(360, 30 * len(un) + 120)), "Residual correlations between equations")
        post_tab(o, R, x, z["U"], z["ids"], z["t"])
    R.export()


# =========================================================== bias corrections
def page_bias():
    x = panel()
    o = Opt("bias", x)
    header("Bias-corrected panel ARDL", "balance", "The long-run estimates of dynamic heterogeneous panels are biased when T is moderate. This page compares the half-panel jackknife, analytical and bootstrap corrections, and the trimmed mean group.",
           ", ".join([D("Chudik, Mohaddes, Pesaran and Raissi (2017)", "10.1162/REST_a_00593"), D("Dhaene and Jochmans (2015)", "10.1093/restud/rdv007"), D("Kahn et al. (2021)", "10.1016/j.eneco.2021.105624")]), "xtbchpanel")
    with st.container(border=True, key="opt_bias"):
        y, xs = pick(o, x)
        c = st.columns([1, 1, 1.2, 2.2])
        p, q = int(o.int(c[0], "p", "Lags p", 1, 1, 8)), int(o.int(c[1], "q", "Lags q", 1, 0, 8))
        rp = int(o.int(c[2], "reps", "Bootstrap replications", 199, 49, 5000, step=50))
        ms = o.multi(c[3], "ms", "Estimators", list(bias.GEN), list(bias.GEN), names=bias.GEN)
        c = st.columns(4)
        fd = o.tog(c[0], "fd", "Variables in first differences", help="Growth regressions: the model is estimated on the changes.")
        cc = o.tog(c[1], "cce", "Lagged average of the dependent variable", help="A simple control for common shocks.")
        wd = o.sel(c[2], "world", "Observed common variable", ["none"] + [v for v in x.vars if v != y and v not in xs])
        sd = int(o.int(c[3], "seed", "Random seed", 12345, 0))
        mv = o.multi(st, "mv", "Measure as deviation from the past average", xs, help="Absolute deviation from the mean of the last m periods, as in the climate and growth literature.")
        m = [int(v) for v in o.nums(st, "m", "Windows m", "20 30", lo=1, hi=200)] if mv else [None]
        gv = o.sel(st, "g", "Compare two groups of units, split at the median of", ["none"] + x.vars)

    def go(cb):
        kw = dict(d=fd, cce=cc, world=None if wd == "none" else wd, mavars=tuple(mv), methods=tuple(ms), reps=rp, seed=sd)
        out, n = {}, len(m) + (2 if gv != "none" else 0)
        for i, a in enumerate(m):
            out[f"m = {a}" if a else "All units"] = bias.general(x.df, y, xs, p, q, m=a, cb=lambda v, i=i: cb((i + v) / n), **kw)
        if gv != "none":
            g = x.df.groupby("_id")[gv].mean()
            for j, (l, s) in enumerate(((f"Low {gv}", g <= g.median()), (f"High {gv}", g > g.median()))):
                out[l] = bias.general(x.df, y, xs, p, q, m=m[0], group=set(g.index[s]), cb=lambda v, j=j: cb((len(m) + j + v) / n), **kw)
        return out
    r = run(o, go, "Estimate")
    if not r:
        return
    Z = r["out"]
    R = report(o, r, "Bias-corrected panel ARDL")
    k = st.segmented_control("Sample or window", list(Z), default=next(iter(Z)), key=o.k("w"), required=True, persist_state=P) if len(Z) > 1 else next(iter(Z))
    z = Z[k]
    warnings(R, z["warn"])
    R.cards({"Units": z["N"], "Observations": z["n"], "Mean persistence of y": z["phi"]})
    E = {bias.GEN[a]: (z["xs"], b, s) for a, (b, s) in z["est"].items()}
    B, S, n = compare(R, E, f"Long-run effects on {r['val']['y']}" + (f", {k}" if len(Z) > 1 else ""), "Rows of the figure: estimators.")
    R.fig(dots(B, S, list(E), n), "Long-run effects with 95% intervals", "Corrections that spread much more than the uncorrected estimate mean that some units are close to a unit root.")
    if len(Z) > 1:
        v = st.selectbox("Regressor", z["xs"], key=o.k("v"), persist_state=P)
        j = z["xs"].index(v)
        R.table(pd.DataFrame([[bias.GEN[a]] + [f"{cell(float(Z[c]['est'][a][0][j]), 4)} ({cell(float(Z[c]['est'][a][1][j]), 4)})" for c in Z] for a in z["est"]], columns=["Estimator"] + list(Z)), f"Long-run effect of {v} in every sample", "Standard errors in parentheses.")
    unit_tab(o, R, x, z["ids"], [f"Long run {v}" for v in z["xs"]], z["th"], z["seth"], title="Long-run effects by unit, before correction")
    R.export()


def page_longb():
    x = panel()
    o = Opt("longb", x)
    header("Long run in short panels", "hourglass_bottom", "Corrections of the long-run coefficients in the model with one lag of the dependent variable: direct and naive corrections, bootstrap, and the empirical and hierarchical Bayes estimators.",
           ", ".join([D("Hsiao, Pesaran and Tahmiscioglu (1999)", "10.1017/CBO9780511493140.013"), D("Kiviet and Phillips (1993)", "10.1017/S0266466600007337")]), "xtlongestim")
    L = {k: v for k, v in bias.LONG.items()}
    with st.container(border=True, key="opt_longb"):
        y, xs = pick(o, x)
        ms = o.multi(st, "ms", "Estimators", list(L), list(L), names=L)
        c = st.columns(5)
        rp = int(o.int(c[0], "reps", "Bootstrap replications", 400, 50, 5000, step=50))
        bn, dr = int(o.int(c[1], "burn", "Gibbs burn-in", 1000, 100, 50000, step=500)), int(o.int(c[2], "draws", "Gibbs draws", 2000, 200, 100000, step=500))
        pa = o.tog(c[3], "par", "Normal errors in the bootstrap")
        sd = int(o.int(c[4], "seed", "Random seed", 12345, 0))
    r = run(o, lambda cb: bias.longestim(x.df, y, xs, tuple(ms), rp, sd, pa, bn, dr, cb=cb), "Estimate")
    if not r:
        return
    z = r["out"]
    R = report(o, r, "Long run in short panels")
    warnings(R, z["warn"])
    R.cards({"Units": z["N"], "Observations": z["n"]})
    E = {L.get(k, k): (z["xs"], b, s) for k, (b, s) in z["LR"].items()}
    B, S, n = compare(R, E, f"Long-run coefficients of {r['val']['y']}")
    j = [i for i, k in enumerate(z["LR"]) if k != "pols"]
    R.fig(dots(B[j], S[j], [list(E)[i] for i in j], n), "Long-run coefficients with 95% intervals")
    compare(R, {L.get(k, k): (z["names"], b, s) for k, (b, s) in z["SR"].items()}, "Short-run coefficients")
    if z.get("chain"):
        R.fig(pl.chain(z["chain"]["lr"], [f"Long run {v}" for v in z["xs"]]), "Draws of the hierarchical Bayes estimator")
        R.fig(pl.hists(list(z["chain"]["lr"].T), [f"Long run {v}" for v in z["xs"]]), "Posterior distribution")
    unit_tab(o, R, x, z["ids"], [f"Long run {v}" for v in z["xs"]], z["th"], z["seth"], title="Long-run effects by unit")
    R.export()
