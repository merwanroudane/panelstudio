"""Panel quantile ARDL and quantile CCE."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import cce, feqr as fq, qardl as qt
from engine.base import ModelError
from ui import plots as pl
from ui.kit import Opt, P, advanced, header, panel, report, run
from ui.report import cell
from .ardlcom import _lags, mult_tab, post_tab
from .common import D, LEV, compare, dec, guard, pc, pick, unit_tab, warnings
from .qcom import aftercube, aftertab, pretab, pretests, shape_tab

METH = {"mg": "Mean group (MG)", "pmg": "Pooled mean group (PMG)", "dfe": "Dynamic fixed effects (DFE)", "pooled": "Precision-weighted pooling"}
MOD = {"csecm": "Error-correction form", "csardl": "ARDL in levels", "csdl": "Distributed lags (CS-DL)", "dcce": "Dynamic, short form", "cce": "Static long-run regression"}


def _page(kind):
    x = panel()
    o = Opt(kind, x)
    plain = kind == "qardl"
    if plain:
        header("Panel quantile ARDL", "stacked_line_chart", "Long-run and short-run effects at every quantile of the dependent variable, with MG, PMG and DFE versions, tests of equality over quantiles and asymmetric (nonlinear) versions.",
               ", ".join([D("Cho, Kim and Shin (2015)", "10.1016/j.jeconom.2015.05.003"), D("Koenker and Bassett (1978)", "10.2307/1913643"), D("Galvao et al. (2017)", "10.1093/jjfinec/nbx016")]), "xtpqardl")
    else:
        header("Quantile ARDL with cross-section averages", "hub", "Quantile versions of CS-ARDL, CS-DL and CS-ECM for dependent units: averages over units, and their lags, absorb the common shocks at each quantile.",
               ", ".join([D("Harding, Lamarche and Pesaran (2020)", "10.1002/jae.2753"), D("Chudik and Pesaran (2015)", "10.1016/j.jeconom.2015.03.007")]), "xtcspqardl, xtpqcce")
    with st.container(border=True, key=f"opt_{kind}"):
        y, xs = pick(o, x)
        c = st.columns([1.5, 1.5, 1, 1])
        m = o.sel(c[0], "model", "Model", MOD if not plain else {k: MOD[k] for k in ("csecm", "csardl", "cce")})
        e = o.sel(c[1], "meth", "Estimator", METH if m == "csecm" else {k: METH[k] for k in ("mg", "dfe", "pooled")})
        p, q = _lags(o, c[2], c[3], xs)
        tau = o.nums(st, "taus", "Quantiles", "0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9", lo=0, hi=1)
        tau = sorted(set(tau))
        a = o.multi(st, "asym", "Split into increases and decreases", xs)
        c = st.columns(2)
        o.tog(c[0], "pre", "Tests before the model", True, help="Need for quantiles, unit effects, dependence, equality of slopes, unit roots at quantiles.")
        o.tog(c[1], "po", "Tests after the model", True, help="Coverage, serial correlation, dependence, functional form, breaks.")
        with advanced():
            c = st.columns(4)
            cl = int(o.int(c[0], "cl", "Lags of the averages", 3, 0, 10)) if not plain else 0
            k = o.num(c[1], "k", "Fourier frequency (0: none)", 0., 0., 5., step=.1)
            tr = o.tog(c[2], "trend", "Unit trends")
            vc = o.sel(c[3], "vce", "Unit covariance", {"iid": "Classical, fitted sparsity", "kernel": "Powell kernel"})
            c = st.columns(4)
            lv = o.sel(c[0], "level", "Confidence level, %", LEV, index=1)
            H = int(o.int(c[1], "H", "Horizon of the multipliers", 20, 5, 60))
            cu = o.tog(c[2], "cur", "Current regressors", True)

    def go(cb):
        s = cce.Spec(x.df, y, xs, m, p, q, tuple(a), [] if plain else None, cl, tr, k=k, current=cu)
        f = qt.QPanel(s, tau, e, vc, cb=cb)
        mid = int(np.argmin(abs(np.array(tau) - .5)))
        M = {t: guard(f.multipliers, t, H, lv, 300)[0] for t in {0, mid, len(tau) - 1}} if m != "cce" and m != "csdl" else {}
        return dict(f=f, M={t: v for t, v in M.items() if v}, H=H, eq=guard(f.equality)[0], sy=guard(f.symmetry)[0], sw=guard(f.swamy)[0] if e != "dfe" else None, a=f.asymmetry() if a else None, pre=pretests(x, y, xs, tau) if o.val["pre"] else None,
                    po=guard(aftercube, x.df, y, xs, f.U, f.s.ids, f.s.t, tau)[0] if o.val["po"] else None)
    r = run(o, go, "Estimate")
    if not r:
        return
    z, w = r["out"], r["val"]
    f = z["f"]
    T, tl = f.taus, [f"τ = {t:g}" for t in f.taus]
    zz = {90: 1.645, 95: 1.96, 99: 2.576}[w["level"]]
    R = report(o, r, "Panel quantile ARDL" + ("" if plain else " with cross-section averages"))
    warnings(R, f.warn)
    mid = int(np.argmin(abs(np.array(T) - .5)))
    c = {"Units": f.N, "Observations": f.n, "Estimator": METH[f.method]}
    if "Adjustment" in f.lrn:
        c["Speed of adjustment at " + tl[mid]] = cell(float(f.b_lr[mid, f.lrn.index("Adjustment")]), 3)
    R.cards(c)
    t = st.tabs(["Coefficients", "Tests over quantiles", "Units", "Multipliers", "Residuals", "Residuals at quantiles", "Before the model"], key=o.k("tabs"))
    with t[0]:
        B, S = f.b_lr, f.se_lr
        compare(R, {l: (f.lrn, B[i], S[i]) for i, l in enumerate(tl)}, f"Long-run coefficients of {w['y']} by quantile")
        same = [f"{tl[i]} and {tl[i + 1]}" for i in range(len(tl) - 1) if np.allclose(B[i], B[i + 1], rtol=1e-6)]
        if same:
            R.note(f"The estimates are identical at {'; '.join(same)}. The units have too few periods for this many coefficients to tell these quantiles apart: use fewer lags, or quantiles closer to the median.", "warning")
        R.fig(pl.qcoef(T, list(B.T), list(S.T), list(f.lrn), zz), "Long-run coefficients over quantiles", f"Bands: {w['level']}%.")
        if f.method == "mg":
            md = np.nanmedian(f.LRi, 0)
            far = [i for i in range(len(T)) if (abs(B[i] - md[i]) > 1.5 * np.maximum(abs(md[i]), .1)).any()]
            if far:
                R.note("At " + ", ".join(tl[i] for i in far) + " a few units with almost no adjustment dominate the average long run. Use the medians over units there, or the pooled estimator.", "warning")
                R.table(pd.DataFrame([[l, *md[i]] for i, l in enumerate(tl)], columns=["Quantile", *f.lrn]), "Median over units of the long-run coefficients")
        j = [i for i, n in enumerate(f.lrn) if n != "Adjustment"]
        if len(T) > 1 and j:
            R.fig(pl.heat(B[:, j].T, [f"{q:g}" for q in T], [f.lrn[i] for i in j], "Coefficient", fmt=".3f", xtitle="Quantile"), "Map of the long-run coefficients")
        compare(R, {l: (f.names, f.b[i], f.se[i]) for i, l in enumerate(tl)}, "Coefficients of the estimated equations by quantile")
        d = {"Quantile": T, "Pseudo R² (Koenker-Machado)": f.r1, "Residual CD": f.cd[:, 0], "p-value": f.cd[:, 1]}
        cv = getattr(f, "conv", None)
        R.table(pd.DataFrame(d | ({} if cv is None else {"Units with error correction": [f"{100 * a:.0f}%" for a in np.atleast_1d(cv)]})), "Fit by quantile")
    with t[1]:
        if z["eq"] and len(T) > 1:
            R.table(pd.DataFrame([[a, b, s, d, p_, dec(p_, yes="Differs over quantiles", no="Constant")] for a, b, s, d, p_ in z["eq"]], columns=["Block", "Coefficient", "Wald", "df", "p-value", "At 5%"]), "Equality of the coefficients over quantiles", "H0: the coefficient is the same at all chosen quantiles.")
        if z["sy"]:
            R.table(pd.DataFrame([[a, b, s, d, p_, dec(p_, yes="Not symmetric", no="Symmetric")] for a, b, s, d, p_ in z["sy"]], columns=["Quantiles", "Coefficient", "Wald", "df", "p-value", "At 5%"]), "Symmetry around the median (Newey and Powell 1987)")
        if z["a"]:
            R.table(pd.DataFrame([[a[0], a[1], a[2], a[3], a[4], a[6], dec(a[6], yes="Asymmetric", no="Symmetric")] for a in z["a"]], columns=["Variable", "Quantile", "Increase", "Decrease", "Wald", "p-value", "At 5%"]), "Increases against decreases in the long run")
        if z["sw"]:
            R.table(pd.DataFrame([[a[0], a[1], a[2], a[3], a[4], a[5], dec(a[5], yes="Slopes differ", no="Slopes equal")] for a in z["sw"]], columns=["Quantile", "Swamy S", "df", "p (S)", "Standardised", "p-value", "At 5%"]), "Slope homogeneity over units at each quantile")
    with t[2]:
        if f.method == "dfe":
            st.info("Dynamic fixed effects has one set of slopes for all units.")
        else:
            i = st.selectbox("Quantile", range(len(T)), mid, format_func=lambda i: tl[i], key=o.k("uq"), persist_state=P)
            ids = np.asarray(f.s.ids)
            ids = ids[f.s.use] if len(f.LRi) != len(ids) else ids
            unit_tab(o, R, x, ids, list(f.lrn), f.LRi[:, i], f.SLi[:, i], B[i], S[i], f"Long-run coefficients by unit, {tl[i]}")
    with t[3]:
        if z["M"]:
            i = st.selectbox("Quantile ", sorted(z["M"]), min(1, len(z["M"]) - 1), format_func=lambda i: tl[i], key=o.k("mq"), persist_state=P)
            mult_tab(R, z["M"][i], f.s.asym, z["H"], w["level"])
            h = np.arange(z["H"] + 1)
            v = list(z["M"][i])
            R.fig(pl.panels(h, [z["M"][i][n][0] for n in v], v, "Response", "Periods") if len(z["M"]) == 1 else _mq(z["M"], v, tl, h), "Multipliers at low, middle and high quantiles")
        else:
            st.info("Multipliers need a model with the lagged dependent variable.")
    with t[4]:
        i = st.selectbox("Quantile  ", range(len(T)), mid, format_func=lambda i: tl[i], key=o.k("rq"), persist_state=P)
        U = f.U[i]
        g = np.isfinite(U).any(0)
        post_tab(o, R, x, U[:, g], np.asarray(f.s.ids)[g], f.s.t, stable=False)
    with t[5]:
        aftertab(o, R, x, None, z["po"], list(xs))
    with t[6]:
        pretab(R, z["pre"])
    R.export()


def _mq(M, v, tl, h):
    from ui.colors import CAT
    nc = min(3, len(v))
    nr = int(np.ceil(len(v) / nc))
    f = pl.grid(nr, nc, v)
    for j, n in enumerate(v):
        for c, i in enumerate(sorted(M)):
            f.add_scatter(x=h, y=M[i][n][0], mode="lines", name=tl[i], line=dict(color=CAT[c], width=2.2), showlegend=j == 0, legendgroup=tl[i], hovertemplate="%{y:.4g}", row=j // nc + 1, col=j % nc + 1)
    f.update_xaxes(title_text="Periods", row=nr)
    return pl.finish(f, 90 + 250 * nr, True)


def page_qardl():
    _page("qardl")


def page_qcs():
    _page("qcs")


def page_qcce():
    x = panel()
    o = Opt("qcce", x)
    header("Quantile CCE: smoothed and two-step", "water", "Two further estimators for dependent units: the smoothed quantile CCE mean group with bias correction, and a two-step quantile error-correction model with a pooled long run.",
           ", ".join([D("Harding, Lamarche and Pesaran (2020)", "10.1002/jae.2753"), D("Zhang and Su (2026)", "10.1080/07350015.2026.2641575")]), "xtpqcce, xtcspqardl")
    with st.container(border=True, key="opt_qcce"):
        y, xs = pick(o, x)
        c = st.columns([1.8, 2.2])
        m = o.sel(c[0], "m", "Estimator", {"csqr": "Smoothed quantile CCE mean group", "ecm2": "Two-step quantile error correction"})
        tau = sorted(set(o.nums(c[1], "taus", "Quantiles", "0.25 0.5 0.75", lo=0, hi=1)))
        c = st.columns(4)
        cl = int(o.int(c[0], "cl", "Lags of the averages", 0 if m == "csqr" else 3, 0, 8))
        if m == "csqr":
            bc = o.tog(c[1], "bc", "Bias correction", True)
            c0 = o.num(c[2], "c0", "Bandwidth constant", .5, .05, 5., step=.05)
            tr = o.tog(c[3], "trend", "Unit trends")
            a = o.multi(st, "asym", "Split into increases and decreases", xs)
            fn = lambda cb: qt.csqr(x.df, y, xs, tau, cl, bc, c0, trend=tr, asym=tuple(a), cb=cb)
        else:
            p, q = int(o.int(c[1], "p", "Lags p", 1, 1, 6)), int(o.int(c[2], "q", "Lags q", 1, 0, 6))
            rp = int(o.int(c[3], "reps", "Bootstrap replications", 100, 20, 2000, step=50))
            fn = lambda cb: qt.ecm2(x.df, y, xs, tau, p, q, cl, rp, cb=cb)
        c = st.columns(2)
        o.tog(c[0], "pre", "Tests before the model", True, help="Need for quantiles, unit effects, dependence, equality of slopes, unit roots at quantiles.")
        o.tog(c[1], "po", "Tests after the model", True, help="Coverage, serial correlation, dependence, functional form, breaks.")
    def go(cb):
        z = fn(cb)
        z["po"] = guard(aftercube, x.df, y, xs, z["U"], z["uid"], z["ut"], tau)[0] if o.val["po"] else None
        z["pre"] = pretests(x, y, xs, tau) if o.val["pre"] else None
        return z
    r = run(o, go, "Estimate")
    if not r:
        return
    z = r["out"]
    T, tl = z["taus"], [f"τ = {t:g}" for t in z["taus"]]
    R = report(o, r, "Quantile CCE")
    R.cards({"Units": z["N"], "Observations": z["n"]})
    t = st.tabs(["Coefficients", "Tests over quantiles", "Units", "After the model", "Before the model"], key=o.k("tabs"))
    with t[0]:
        if "lr" in z:
            compare(R, {l: (z["xs"], z["lr"][i], z["lrse"][i]) for i, l in enumerate(tl)}, f"Long-run coefficients of {r['val']['y']}", "Pooled over units.")
            if len(T) > 1:
                R.fig(pl.qcoef(T, list(z["lr"].T), list(z["lrse"].T), z["xs"], 1.96), "Long-run coefficients over quantiles", "95% bands.")
        compare(R, {l: (z["names"], z["b"][i], z["se"][i]) for i, l in enumerate(tl)}, "Adjustment and short-run coefficients" if "lr" in z else f"Coefficients of {r['val']['y']}", "Averages over units.")
        if len(T) > 1:
            R.fig(pl.qcoef(T, list(z["b"].T), list(z["se"].T), z["names"], 1.96), "Coefficients over quantiles", "95% bands.")
            R.fig(pl.heat(z["b"].T, [f"{q:g}" for q in T], z["names"], "Coefficient", fmt=".3f", xtitle="Quantile"), "Map of the coefficients")
        if "raw" in z:
            R.table(pd.DataFrame(np.column_stack([T, z["h"], z["raw"]]), columns=["Quantile", "Bandwidth"] + [f"{n}, not corrected" for n in z["names"]]), "Before the bias correction")
    with t[1]:
        B = z["Bi"]
        B = B[np.isfinite(B).all((1, 2))]
        if len(T) < 2:
            st.info("Choose at least two quantiles.")
        else:
            F = fq.QFit(z["names"], T, z["b"], np.cov(B.reshape(len(B), -1).T) / len(B))
            shape_tab(o, R, F, None, None, None, z["names"], None)
        i = min(range(len(T)), key=lambda i: abs(T[i] - .5))
        w = [[n, l, B[:, k, j].mean(), np.median(B[:, k, j]), B[:, k, j].std(ddof=1), 100 * (B[:, k, j] > 0).mean()] for j, n in enumerate(z["names"]) for k, l in enumerate(tl)]
        R.table(pd.DataFrame(w, columns=["Coefficient", "Quantile", "Mean over units", "Median over units", "Std. dev. over units", "Units above zero, %"]), "How different are the units?")
        R.fig(pl.hists([B[:, i, j] for j in range(B.shape[2])], z["names"], "Unit coefficient"), f"Histograms of the unit coefficients, {tl[i]}")
    with t[2]:
        i = st.selectbox("Units at quantile", range(len(T)), format_func=lambda i: tl[i], key=o.k("u"), persist_state=P)
        unit_tab(o, R, x, z["ids"], z["names"], z["Bi"][:, i], None, z["b"][i], z["se"][i], f"Coefficients by unit, {tl[i]}")
    with t[3]:
        aftertab(o, R, x, None, z["po"], list(xs))
    with t[4]:
        pretab(R, z["pre"])
    R.export()
