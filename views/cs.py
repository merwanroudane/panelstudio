"""Models for dependent units: CS-ARDL family, CCE with I(1) factors and breaks, AMG, newer CCE estimators, and the long-run estimators."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import f as FD
from engine import cce, longrun as lr
from engine.base import ModelError, cube
from ui import plots as pl
from ui.kit import Opt, P, advanced, header, panel, report, run
from ui.report import cell
from .ardl import _lags
from .ardlcommon import D, LEV, asym_table, cdnote, compare, dec, dots, guard, long, mult_tab, pc, pick, post_tab, unit_tab, warnings


POOL = {"mg": "None (mean group)", "lr": "Long-run terms (PMG by least squares)", "lradj": "Long-run terms and adjustment", "all": "All slopes", "some": "Chosen regressors"}
AVG = {"units": "Units in the sample", "whole": "All units of the file", "group": "Units of the same group", "none": "No averages"}


def _pooled(s, how, some):
    """Numbers of the regression columns with equal coefficients."""
    b = lambda v: v[:-1] if v[-1:] in "+−" else v
    lr = {"lev"} if s.model in ("csecm", "csdl") else {"lev", "x"}
    if how in ("lr", "lradj"):
        return tuple(j for j, r in enumerate(s.role) if r[0] in lr or how == "lradj" and r[0] in ("ec", "y"))
    return tuple(j for j, r in enumerate(s.role) if r[0] in ("x", "lev", "dx") and b(r[1]) in some) if how == "some" else ()


def page_csardl():
    x = panel()
    o = Opt("csardl", x)
    header("CS-ARDL, CS-DL, CS-ECM and dynamic CCE", "diversity_2", "Adds averages over units, and their lags, to absorb common shocks. The CS-NARDL and the Fourier CS-ARDL are options of the same page.",
           ", ".join([D("Pesaran (2006)", "10.1111/j.1468-0262.2006.00692.x"), D("Chudik and Pesaran (2015)", "10.1016/j.jeconom.2015.03.007"), D("Chudik, Mohaddes, Pesaran and Raissi (2016)", "10.1108/S0731-905320160000036013"), D("Ditzen (2018)", "10.1177/1536867X1801800306"), D("Ditzen (2021)", "10.1177/1536867X211045560")]), "xtdcce2, xtcspqardl, xtcsnardl")
    with st.container(border=True, key="opt_csardl"):
        y, xs = pick(o, x)
        c = st.columns([1.8, 1.2, 1.2, 1.2])
        ms = o.multi(c[0], "ms", "Models", list(cce.MODELS), ["csardl", "csdl"], names=cce.MODELS)
        p, q = _lags(o, c[1], c[2], xs)
        T = x.df._t.nunique()
        cl = int(o.int(c[3], "cl", "Lags of the averages", min(3, int(T ** (1 / 3))), 0, 10, help="The usual rule is the cube root of T."))
        a = o.multi(st, "asym", "Split into increases and decreases (CS-NARDL)", xs)
        c = st.columns([1.6, 2.2])
        pl_ = o.sel(c[0], "pool", "Equal slopes in all units", POOL, help="PMG by least squares, as in xtdcce2: choose the CS-ECM and pool the long-run terms. The pooled levels are divided by minus the average adjustment.")
        pv = o.multi(c[1], "pv", "Regressors with equal slopes", xs, xs[:1]) if pl_ == "some" else []
        po = pl_ == "all"
        with advanced():
            st.markdown("**Averages**")
            c = st.columns(4)
            av = o.sel(c[0], "av", "Averages over", AVG, help="All units of the file: also the units that you left out on the Data page.")
            gv = o.sel(c[1], "gv", "Variable that defines the groups", [v for v in x.vars if v not in [y] + xs] or ["none"]) if av == "group" else None
            cs_ = o.nums(c[1 if av != "group" else 2], "cls", "Lags of each average", "", lo=-1, hi=11, help="Empty: the same number for all. Otherwise one number for each averaged variable, in their order: 0 3 3") if av != "none" else []
            fu = o.tog(c[3], "full", "Averages use every period", help="Also the observations that the lags remove from the regression (fullsample).", off=av in ("whole", "none"))
            cv = o.multi(st, "csv", "Variables averaged over units", x.vars, [y] + xs, help="Other variables of the data set may be added; their averages help to span the common factors.")
            st.markdown("**Estimation**")
            c = st.columns(4)
            jk = o.sel(c[0], "corr", "Bias correction", {"": "None", "jack": "Half-panel jackknife", "rec": "Recursive mean adjustment"})
            vc = o.sel(c[1], "vce", "Standard errors", {"np": "Nonparametric over units", "nw": "Newey-West type", "cluster": "Clustered by unit (fixed T)", "ols": "Ordinary least squares"} if po else {"np": "Nonparametric over units", "cluster": "Clustered by unit (fixed T)"} if pl_ != "mg" else {"np": "Nonparametric over units"})
            rb = o.tog(c[2], "rob", "Outlier-robust averages", off=pl_ != "mg")
            lv = o.sel(c[3], "level", "Confidence level, %", LEV, index=1)
            c = st.columns(4)
            co = o.sel(c[0], "const", "Constant", {"unit": "One for each unit", "common": "Common", "none": "None"})
            tr = o.sel(c[1], "trend", "Trend", {"none": "None", "unit": "One for each unit", "common": "Common"})
            k = o.num(c[2], "k", "Fourier frequency (0: none)", 0., 0., 5., step=.1)
            H = int(o.int(c[3], "H", "Horizon of the multipliers", 20, 5, 60))
            st.markdown("**Instruments**")
            c = st.columns(3)
            en = o.multi(c[0], "en", "Endogenous regressors", [v for v in xs if v not in a], help="Their current values are instrumented.")
            iv = o.multi(c[1], "iv", "Outside instruments", [v for v in x.vars if v != y and v not in xs])
            il = o.nums(c[2], "il", "Own lags used as instruments", "1 2", lo=0, hi=13, help="Lags of the endogenous regressors. The instruments must be at least as many as the instrumented terms.") if en else []
            st.markdown("**Bootstrap**")
            c = st.columns(3)
            bk = o.sel(c[0], "boot", "Bootstrap", {"none": "None", "units": "Resample the units", "wild": "Wild, signs by period"}, help="Resampling the units also covers differences between units. The wild bootstrap keeps the slopes of each unit, so it measures only the error of estimation.")
            br = int(o.int(c[1], "reps", "Replications", 199, 50, 5000, step=50, off=bk == "none"))
            bs = int(o.int(c[2], "seed", "Random seed", 1, 0, off=bk == "none"))
    if av == "none":
        cs_ = []
    elif cs_ and len(cs_) not in (1, len(cv)):
        st.error(f"Type one number of lags, or {len(cv)} numbers, one for each averaged variable.")
        st.stop()
    if not ms:
        st.warning("Choose at least one model.")
        st.stop()

    def go(cb):
        F, m = {}, []
        cg = cl if not cs_ else int(cs_[0]) if len(cs_) == 1 else {v: int(l) for v, l in zip(cv, cs_)}
        wh = {v: getattr(x, "full", x.df).groupby("_t")[v].mean().to_dict() for v in cv} if av == "whole" else None
        df = x.df
        if gv:                                              # groups need at least two units in every period
            g = df.dropna(subset=[gv]).groupby([gv, "_t"]).size()
            if not x.unit_const(gv) or g.min() < 2:
                a_ = df.groupby("_id")[gv].mean()
                df = df.assign(**{gv: df._id.map((a_ > a_.median()).astype(float))})
                m.append(f"{gv} does not sort the units into groups of two or more, so the units were split at the median of their averages of {gv}.")
        for i, n in enumerate(ms):
            def est(n=n):
                s = cce.Spec(df, y, xs, n, p, q, tuple(a), list(cv), cg, {"none": False, "unit": True}.get(tr, tr), {"none": False, "unit": True}.get(co, co), k, fu, jk == "rec", nocsa=av == "none" or not cv,
                             scalar_y0=not cs_, group=gv, whole=wh, endog=tuple(en), inst=tuple(iv) if en else (), instlags=tuple(int(v) for v in il))
                return cce.CCE(s, po, jk == "jack", vc, rb and pl_ == "mg", _pooled(s, pl_, pv))
            f, e = guard(est)
            if f is None:
                m.append(f"{cce.MODELS[n]}: {e}")
            else:
                F[cce.MODELS[n]] = f
            cb((i + 1) / len(ms) / (1 if bk == "none" else 10))
        if not F:
            raise ModelError(m[0])
        B = {}
        if bk != "none":
            for i, (n, f) in enumerate(F.items()):
                B[n], e = guard(cce.bootstrap, df, f, bk, br, bs, lv, lambda v, i=i: cb(.1 + .9 * (i + v) / len(F)))
                if e:
                    m.append(f"{n}, bootstrap: {e}")
        M = {n: guard(f.multipliers, H, lv)[0] for n, f in F.items() if f.model in ("csardl", "csecm", "dcce")}
        return dict(F=F, m=m, M={n: v for n, v in M.items() if v}, H=H, B={n: b for n, b in B.items() if b})
    r = run(o, go, "Estimate")
    if not r:
        return
    z, w = r["out"], r["val"]
    F = z["F"]
    R = report(o, r, "Panel ARDL with cross-section averages")
    warnings(R, z["m"] + list(dict.fromkeys(m for f in F.values() for m in f.warn)))
    f0 = next(iter(F.values()))
    R.cards({"Units": f0.N, "Observations": f0.n} | {f"Speed of adjustment, {n}": cell(float(f.adj), 3) for n, f in F.items() if np.isfinite(f.adj)} | {f"Residual CD, {n}": cdnote(f.cd) for n, f in F.items()})
    t = st.tabs(["Coefficients", "Symmetry and fit", "Units", "Multipliers", "Residuals"], key=o.k("tabs"))
    with t[0]:
        L = {n: f for n, f in F.items() if f.haslr}
        if L:
            B, S, n = compare(R, {e: (f.lrn, f.b_lr, f.se_lr) for e, f in L.items()}, f"Long-run coefficients of {w['y']}", "Adjustment: speed of return to the long run.")
            j = [i for i, v in enumerate(n) if v != "Adjustment"]
            if j:
                R.fig(dots(B[:, j], S[:, j], list(L), [n[i] for i in j]), "Long-run coefficients with 95% intervals")
        compare(R, {e: (f.names, f.b, f.se) for e, f in F.items()}, "Coefficients of the estimated equations", "L.: first lag, Δ: change. " + {"mg": "Averages over units.", "all": "Equal slopes in all units."}.get(w["pool"], "Equal in all units: " + ", ".join(dict.fromkeys(f.names[j] for f in F.values() for j in f.pool)) + ". The others are averages over units."))
        for e, b in z["B"].items():
            f = F[e]
            nm = [*f.names, *(f"Long run: {v}" if v != "Adjustment" else v for v in f.lrn)] if f.haslr and f.model != "cce" else list(f.names)
            g = lambda v: np.concatenate(v)[:len(nm)]
            t_, c_ = g(b["t"]), g(b["pc"])
            R.table(pd.DataFrame({"Coefficient": nm, "Estimate": g((f.b, f.b_lr)), "Std. error": g((f.se, f.se_lr)), "Bootstrap s.e.": g(b["se"]), f"{w['level']}% lower (t)": t_[:, 0], "upper (t)": t_[:, 1], f"{w['level']}% lower (percentile)": c_[:, 0], "upper (percentile)": c_[:, 1]}),
                    f"{e}: bootstrap", f"{b['n']} replications, " + ("units resampled with replacement." if b["kind"] == "units" else "signs drawn by period, lags of the dependent variable rebuilt. The slopes of each unit are kept, so differences between units do not add to the error.") + " (t): interval from the bootstrap distribution of the t ratio.")
    with t[1]:
        for e, f in F.items():
            if f.s.asym and f.haslr:
                st.markdown(f"##### {e}")
                asym_table(R, f.asymmetry())
        R.table(pd.DataFrame([["Units", *[f.N for f in F.values()]], ["Observations", *[f.n for f in F.values()]], ["Regressors by unit", *[f.s.K + f.s.Kw for f in F.values()]], ["R²", *[f.r2 for f in F.values()]], ["Adjusted R²", *[f.r2a for f in F.values()]], ["F: all slopes are zero (p-value)", *[pc(f.F[0], float(FD.sf(*f.F))) for f in F.values()]], ["RMSE", *[f.rmse for f in F.values()]], ["Residual CD (p-value)", *[cdnote(f.cd) for f in F.values()]], ["Mean |residual correlation|", *[f.cd[3] for f in F.values()]]], columns=["Statistic"] + list(F)), "Fit")
        iv = [[e, v, a, f.s.over] for e, f in F.items() for v, a in f.first.items()]
        if iv:
            R.table(pd.DataFrame(iv, columns=["Model", "Instrumented term", "First-stage F", "Extra instruments"]), "Strength of the instruments", "Median over units of the F test of the outside instruments. Values below 10 point to weak instruments. Extra: instruments beyond the number needed.")
        for e, f in F.items():
            if len(f.wn):
                R.table(long(list(f.wn), f.det, f.det_se), f"{e}: averages and deterministic terms", show=False)
    with t[2]:
        e = st.selectbox("Model", list(F), key=o.k("ue"), persist_state=P)
        f = F[e]
        ids = np.asarray(f.s.ids)
        ids = ids[f.s.use] if len(f.Bi) != len(ids) else ids
        nm = [f"Long run {v}" if v != "Adjustment" else v for v in f.lrn] if f.haslr else f.names
        unit_tab(o, R, x, ids, nm, f.LRi if f.haslr else f.Bi, f.SLi if f.haslr else f.SEi, f.b_lr if f.haslr else f.b, f.se_lr if f.haslr else f.se, f"{e}: coefficients by unit")
    with t[3]:
        if z["M"]:
            e = st.selectbox("Model ", list(z["M"]), key=o.k("me"), persist_state=P)
            mult_tab(R, z["M"][e], F[e].s.asym, z["H"], w["level"])
        else:
            st.info("Multipliers need a model with the lagged dependent variable: CS-ARDL, CS-ECM or dynamic CCE.")
    with t[4]:
        e = st.selectbox("Model  ", list(F), key=o.k("re"), persist_state=P)
        f = F[e]
        g = np.isfinite(f.U).any(0)
        v = f.fitted()
        i, u = np.nonzero(np.isfinite(v["fit"]))
        d = pd.DataFrame({x.idv: [x.unit(c) for c in np.asarray(f.s.ids)[u]], x.tv: [x.tlab(c) for c in f.s.t[i]], "dependent": v["dep"][i, u], "fitted": v["fit"][i, u], "residual": v["u"][i, u], "residual_with_factors": v["uf"][i, u]}).sort_values([x.idv, x.tv], kind="stable")
        st.download_button("Fitted values and residuals (CSV)", d.to_csv(index=False).encode("utf-8-sig"), f"fitted_{f.model}.csv", "text/csv", icon=":material/download:", key=o.k("fit"), on_click="ignore",
                           help="The last column keeps the part that the averages explain, so it still holds the common factors.")
        post_tab(o, R, x, f.U[:, g], np.asarray(f.s.ids)[g], f.s.t)
    R.export()


# ========================================================= choice of averages
def page_averages():
    x = panel()
    o = Opt("averages", x)
    header("Choice of the averages", "filter_list", "Do the cross-section averages capture the common factors, and which ones are needed? A rank condition test, information criteria for every set of averages, and the regularised CCE. For static models.",
           ", ".join([D("De Vos, Everaert and Sarafidis (2024)", "10.1080/07474938.2023.2292383"), D("Margaritella and Westerlund (2023)", "10.1093/ectj/utad009"), D("Juodis (2022)", "10.1002/jae.2899")]), "xtdcce2: rcclassifier, estat ic, rcce")
    with st.container(border=True, key="opt_averages"):
        y, xs = pick(o, x)
        c = st.columns(4)
        cr = o.sel(c[0], "crit", "Number of factors by", {"gr": "Growth ratio", "er": "Eigenvalue ratio"})
        sh = o.sel(c[1], "shrink", "Shrinkage of the time dimension", {"none": "None", "fold": "Means of folded periods", "random": "Random weights"}, help="In our simulations with 40 to 100 units and 60 periods, None classified best. Means of folded periods is the most cautious choice: it reports a failure more often.")
        po = o.tog(c[2], "pool", "Equal slopes in all units")
        tr = o.tog(c[3], "trend", "Unit trends")
        c = st.columns(4)
        nc = int(o.int(c[0], "nc", "Fixed number of components", 1, 1, 8, help="The regularised CCE is also estimated with this number."))
        sc = o.tog(c[1], "scale", "Scale the averages", help="Divides by the covariance of the data around the averages (Juodis 2022), so that units of measurement do not matter.")
        rp = int(o.int(c[2], "reps", "Bootstrap replications", 199, 0, 5000, step=50, help="Units are resampled. The regularised CCE needs bootstrap standard errors."))
        sd = int(o.int(c[3], "seed", "Random seed", 1, 0))

    def go(cb):
        m = []
        k, e = guard(cce.rankcondition, x.df, y, xs, None, cr, sh, 5000, sd)
        m += [f"Rank condition: {e}"] if e else []
        t, e = guard(cce.criteria, x.df, y, xs, None, po, tr)
        m += [f"Information criteria: {e}"] if e else []
        F, B = {}, {}
        n = len(xs) + 1
        L = {"CCE, all averages": None, "Regularised, eigenvalue ratio": "er", "Regularised, growth ratio": "gr", f"Regularised, {min(nc, n)} component{'s' if min(nc, n) > 1 else ''}": min(nc, n)}
        if t:
            L["CCE, averages chosen by IC1"] = t["rows"][t["best"][0]]["set"]
        for i, (a, h) in enumerate(L.items()):
            f, e = guard(lambda: cce.CCE(cce.Spec(x.df, y, xs, "cce", crlags=0, trend=tr, csa=list(h) if isinstance(h, tuple) else None, rcce=None if isinstance(h, tuple) else h, rscale=sc), po))
            if f is None:
                m.append(f"{a}: {e}")
                continue
            F[a] = f
            if rp:
                B[a], e = guard(cce.bootstrap, x.df, f, "units", max(rp, 50), sd, 95, lambda v, i=i: cb((i + v) / len(L)))
                m += [f"{a}, bootstrap: {e}"] if e else []
        if not F:
            raise ModelError(m[0])
        return dict(k=k, t=t, F=F, B={a: b for a, b in B.items() if b}, m=m)
    r = run(o, go, "Compare the averages")
    if not r:
        return
    z, w = r["out"], r["val"]
    F, k, t = z["F"], z["k"], z["t"]
    R = report(o, r, "Choice of the averages")
    warnings(R, z["m"])
    if k:
        R.cards({"Rank condition": "holds" if k["RC"] else "fails", "Factors in the data (m)": str(k["m"]), "Rank of the average loadings (g)": str(k["g"]), "Averages": str(k["K"])})
        R.table(pd.DataFrame([[f"Rank ≤ {a}" if a else "Rank = 0", b, c, p, dec(p)] for a, b, c, p in k["table"]], columns=["H0", "Statistic", "95% critical value", "p-value", "At 5%"]), "Rank of the average factor loadings",
                "The rank g is the first value that is not rejected. The condition holds when g is at least the number of factors m. When it fails, CCE may be inconsistent: use the generalised CCE of the page Newer CCE estimators. Unit means are removed first.")
    if t:
        d = pd.DataFrame([[", ".join(a["set"]), a["n"], *[f"{v:.4g}" + (" *" if i == b else "") if j > 1 else f"{v:.4f}" + (" *" if i == b else "") for j, (v, b) in enumerate(zip(a["v"], t["best"]))], cdnote(a["cd"])] for i, a in enumerate(t["rows"])],
                         columns=["Averages of", "Number", *t["names"], "Residual CD"])
        R.table(d, "Information criteria for the sets of averages", "A star marks the smallest value. PC1 and PC2 use the error variance of the largest set. The criteria hold for static models; do not use them to choose lags.",
                numbers=pd.DataFrame([[", ".join(a["set"]), a["n"], *a["v"]] for a in t["rows"]], columns=["Averages of", "Number", *t["names"]]))
    B, S, n = compare(R, {a: (f.names, f.b, z["B"][a]["se"][0] if a in z["B"] else f.se) for a, f in F.items()}, f"Slopes of {w['y']} with each choice of averages", "Standard errors from the bootstrap over units." if z["B"] else "Analytical standard errors. The regularised estimates need the bootstrap.")
    R.fig(dots(B, S, list(F), n), "Slopes with 95% intervals")
    R.table(pd.DataFrame([[a, ", ".join(v.replace("mean ", "") for v in f.wn if v.startswith("mean ")) or f"{f.s.nr} component{'s' if f.s.nr > 1 else ''}", f.r2a, f.rmse, cdnote(f.cd)] for a, f in F.items()], columns=["Estimator", "Averages used", "Adjusted R²", "RMSE", "Residual CD (p-value)"]), "Fit")
    if z["B"]:
        with st.expander("Bootstrap intervals"):
            for a, b in z["B"].items():
                f = F[a]
                R.table(pd.DataFrame({"Regressor": f.names, "Estimate": f.b, "Bootstrap s.e.": b["se"][0], "95% lower (t)": b["t"][0][:, 0], "upper (t)": b["t"][0][:, 1], "95% lower (percentile)": b["pc"][0][:, 0], "upper (percentile)": b["pc"][0][:, 1]}), a)
    R.export()


# ==================================================== I(1) factors and breaks
def page_breaks():
    x = panel()
    o = Opt("breaks", x)
    header("CCE with I(1) factors and breaks", "call_split", "The CCE estimator stays valid when the common factors have unit roots. This page adds common break dates in the slopes and in the loadings.",
           ", ".join([D("Kapetanios, Pesaran and Yamagata (2011)", "10.1016/j.jeconom.2010.10.001"), D("Baltagi, Feng and Kao (2016)", "10.1016/j.jeconom.2015.03.048")]), "xtkpybreak")
    with st.container(border=True, key="opt_breaks"):
        y, xs = pick(o, x)
        c = st.columns(4)
        m = o.sel(c[0], "m", "Common breaks", [0, 1, 2, 3], index=1)
        ld = o.tog(c[1], "ld", "Loadings change at the breaks", True)
        wy = o.tog(c[2], "wy", "Average of the dependent variable", help="Adds the average of y to those of the regressors.")
        tr = o.num(c[3], "trim", "Trimming", .1, .05, .3, step=.01)
    r = run(o, lambda cb: dict(z=cce.breaks(x.df, y, xs, m, ld, wy, tr), s=[cce.breaks(x.df, y, xs, j, ld, wy, tr)["ssr"] if j else np.nan for j in range(1, 4)] if m else None), "Estimate")
    if not r:
        return
    z = r["out"]["z"]
    R = report(o, r, "CCE with I(1) factors and common breaks")
    T, N, cut = z["T"], z["N"], z["cut"]
    dl = lambda j: x.tlab(int(z["t"][int(j)]))
    seg = [f"{dl(a)} to {dl(b - 1)}" for a, b in zip(cut[:-1], cut[1:])]
    R.cards({"Units": N, "Periods": T, "Last period before each break": ", ".join(dl(b) for b in z["breaks"]) or "no breaks", "Residual CD": cdnote(z["cd"])})
    bmg, bp = np.asarray(z["b"]).reshape(len(seg), -1), np.asarray(z["bp"]).reshape(len(seg), -1)
    E = {f"MG, {s}": (xs, bmg[i], np.asarray(z["se"]).reshape(len(seg), -1)[i]) for i, s in enumerate(seg)} | {f"Pooled, {s}": (xs, bp[i], np.asarray(z["sep"]).reshape(len(seg), -1)[i]) for i, s in enumerate(seg)}
    xs = r["val"]["x"]
    E = {k: (xs, b, s) for k, (_, b, s) in E.items()}
    B, S, n = compare(R, E, f"Coefficients of {r['val']['y']} in each regime")
    R.fig(dots(B, S, list(E), n), "Coefficients in each regime with 95% intervals")
    if z.get("chow"):
        R.table(pd.DataFrame([[f"{seg[i]} against {seg[i + 1]}", *a, dec(a[2], yes="Slopes change", no="No change")] for i, a in enumerate(z["chow"])], columns=["Regimes", "Wald", "df", "p-value", "At 5%"]), "Equal slopes in neighbouring regimes", "The dates are estimated, so read the p-values as a guide.")
    nm = [f"{v}, {s}" for s in seg for v in xs]
    unit_tab(o, R, x, z["ids"], nm, z["Bi"], z["SEi"], bmg.ravel(), np.asarray(z["se"]).ravel(), "Coefficients by unit")
    with st.expander("Residual tests"):
        post_tab(o, R, x, z["U"], z["ids"], z["t"])
    R.export()


# ======================================================================= AMG
def page_amg():
    x = panel()
    o = Opt("amg", x)
    header("Augmented mean group", "trending_up", "Estimates the common dynamic process from period dummies in first differences and adds it to every unit equation.",
           ", ".join([D("Eberhardt (2012)", "10.1177/1536867X1201200105"), D("Eberhardt and Presbitero (2015)", "10.1016/j.jinteco.2015.04.005")]), "xtmg")
    with st.container(border=True, key="opt_amg"):
        y, xs = pick(o, x)
        c = st.columns(3)
        tr = o.tog(c[0], "trend", "Unit trends")
        im = o.tog(c[1], "imp", "Coefficient of the process equal to one")
        rb = o.tog(c[2], "rob", "Outlier-robust averages as main result")

    def go(cb):
        a = cce.amg(x.df, y, xs, tr, im, rb)
        F = {"AMG": (a["names"], a["b"], a["se"]), "AMG, outlier robust": (a["names"], a["rb"], a["rse"])}
        for n, csa in (("CCE-MG", None), ("MG", [])):
            f = guard(lambda: cce.CCE(cce.Spec(x.df, y, xs, "cce", csa=csa, crlags=0, trend=tr)))[0]
            if f:
                F[n] = (f.names, f.b, f.se)
        return dict(a=a, F=F)
    r = run(o, go, "Estimate")
    if not r:
        return
    a, F = r["out"]["a"], r["out"]["F"]
    R = report(o, r, "Augmented mean group")
    R.cards({"Units": a["N"], "Observations": a["n"], "RMSE": a["rmse"], "Residual CD": cdnote(a["cd"])})
    B, S, n = compare(R, F, f"Coefficients of {r['val']['y']}", "MG and CCE-MG for comparison.")
    j = [i for i, v in enumerate(n) if v in r["val"]["x"]]
    R.fig(dots(B[:, j], S[:, j], list(F), [n[i] for i in j]), "Slopes with 95% intervals")
    R.fig(pl.lines(x.time(a["t"]), [a["cdp"]], ["Process"], "Common dynamic process"), "Common dynamic process")
    unit_tab(o, R, x, a["ids"], a["names"], a["Bi"], a["SEi"], a["b"], a["se"], "Coefficients by unit")
    with st.expander("Residual tests"):
        post_tab(o, R, x, a["U"], a["ids"], a["t"])
    R.export()


# ================================================================= newer CCE
def page_cce2():
    x = panel()
    o = Opt("cce2", x)
    header("Newer CCE estimators", "auto_awesome", "Dynamic pooled CCE with bias corrections and a wild bootstrap, generalised CCE that protects against a failing rank condition, and CCE that selects the averages.",
           ", ".join([D("De Vos and Everaert (2021)", "10.1080/07350015.2019.1654879"), D("Lu, Su and Ba (2026)", "10.1016/j.jeconom.2026.106183"), D("De Vos and Stauskas (2024)", "10.1016/j.jeconom.2023.105648")]), "xtdyncce, xtgcce, xtbestcce")
    Ms = {"dyn": "Dynamic pooled CCE", "g": "Generalised CCE mean group", "bp": "Pooled CCE, selected averages", "bm": "Mean group CCE, selected averages"}
    with st.container(border=True, key="opt_cce2"):
        y, xs = pick(o, x)
        ms = o.multi(st, "ms", "Estimators", list(Ms), list(Ms), names=Ms)
        c = st.columns(5)
        L = int(o.int(c[0], "L", "Lags of the averages (dynamic)", 1, 0, 8))
        bi = o.sel(c[1], "bias", "Bias correction (dynamic)", {"none": "None", "an": "Analytical", "hpj": "Half-panel jackknife", "dvs": "De Vos and Everaert"})
        pe = o.sel(c[2], "pen", "Penalty of the selection", {"log": "Log", "sqrt": "Square root"})
        rp = int(o.int(c[3], "reps", "Bootstrap replications", 399, 0, 5000, step=100))
        sd = int(o.int(c[4], "seed", "Random seed", 1, 0))

    def go(cb):
        F, m = {}, []
        G = {"dyn": lambda f: lr.dynccep(x.df, y, xs, L, bias=bi, reps=rp, seed=sd, cb=f), "g": lambda f: lr.gcce(x.df, y, xs, cb=f), "bp": lambda f: lr.bestcce(x.df, y, xs, "pooled", penalty=pe, reps=max(rp, 99), seed=sd, cb=f), "bm": lambda f: lr.bestcce(x.df, y, xs, "mg", penalty=pe, reps=max(rp, 99), seed=sd, cb=f)}
        for i, n in enumerate(ms):
            a, e = guard(G[n], lambda v, i=i: cb((i + v) / len(ms)))
            if a:
                F[n] = a
            else:
                m.append(f"{Ms[n]}: {e}")
        if not F:
            raise ModelError(m[0] if m else "Choose at least one estimator.")
        return dict(F=F, m=m)
    r = run(o, go, "Estimate")
    if not r:
        return
    F = r["out"]["F"]
    R = report(o, r, "Newer CCE estimators")
    warnings(R, r["out"]["m"] + [w for f in F.values() for w in f["warn"]])
    compare(R, {Ms[n]: (f["names"], f["b"], f["se"]) for n, f in F.items()}, f"Coefficients of {r['val']['y']}")
    E = {Ms[n]: ((f["lr"]["names"], f["lr"]["b"], f["lr"]["se"]) if n == "dyn" and f.get("lr") else (f["names"], f["b"], f["se"])) for n, f in F.items()}
    B, S, n = compare(R, E, "Long-run effects", "The dynamic estimator is converted to its long-run effects.")
    R.fig(dots(B, S, list(E), n), "Long-run effects with 95% intervals")
    for k in ("bp", "bm"):
        if k in F:
            R.table(pd.DataFrame([[a, b, c] for a, b, c in F[k]["table"]], columns=["Averages", "Number", "Criterion"]), f"{Ms[k]}: selection of the averages", "Chosen: " + ", ".join(F[k]["used"]) + ".")
            if F[k].get("ci") is not None:
                R.table(long(F[k]["names"], F[k]["b"], F[k]["bse"], ci=F[k]["ci"]), f"{Ms[k]}: bootstrap over units", "Percentile interval.")
    g = [k for k in F if "Bi" in F[k]]
    if g:
        k = st.selectbox("Units of", g, format_func=lambda k: Ms[k], key=o.k("g"), persist_state=P)
        unit_tab(o, R, x, F[k]["ids"], F[k]["names"], F[k]["Bi"], None, F[k]["b"], F[k]["se"], f"{Ms[k]}: coefficients by unit")
    R.export()


# ================================================================== long run
def page_longrun():
    x = panel()
    o = Opt("longrun", x)
    header("Long-run estimators: PB, System PMG and others", "anchor", "Pooled Bewley, System PMG, Breitung, means of sub-periods, FMOLS and DOLS side by side, all for the same long-run relation.",
           ", ".join([D("Chudik, Pesaran and Smith (2023)", "10.1016/j.ecosta.2023.11.001"), D("Breitung (2005)", "10.1081/ETC-200067895"), D("Pedroni (2001)", "10.1162/003465301753237803"), D("Mark and Sul (2003)", "10.1111/j.1468-0084.2003.00066.x")]), "xtpb, xtpanelcoint, xtcointreg")
    L = {k: v for k, v in lr.LAB.items() if k in ("pb", "pbj", "pbb", "spmg", "breitung", "mgmw", "fmg", "fmp", "dg", "dp")}
    with st.container(border=True, key="opt_longrun"):
        y, xs = pick(o, x)
        ms = o.multi(st, "ms", "Estimators", list(L), ["pb", "pbj", "spmg", "breitung", "mgmw", "fmg", "dg"], names=L)
        c = st.columns(5)
        p = int(o.int(c[0], "p", "Lags of PB", 1, 0, 8, help="Lagged changes in the Bewley regression."))
        p2 = int(o.int(c[1], "p2", "Lags of the VAR (System PMG, Breitung)", 2, 1, 8))
        q = int(o.int(c[2], "q", "Sub-periods of MGMW", 5, 2, 20))
        ll = int(o.int(c[3], "ll", "Leads and lags of DOLS", 2, 0, 6))
        ke = o.sel(c[4], "kern", "Kernel of FMOLS", {"bartlett": "Bartlett", "parzen": "Parzen", "qs": "Quadratic spectral"})
        c = st.columns(4)
        rp = int(o.int(c[0], "reps", "Bootstrap replications", 500, 50, 10000, step=100))
        bs = o.tog(c[1], "bs", "Bootstrap intervals of System PMG")
        tr = o.tog(c[2], "trend", "Trends in FMOLS and DOLS")
        sd = int(o.int(c[3], "seed", "Random seed", 1, 0))

    def go(cb):
        F, m = {}, []
        G = {"pb": lambda f: lr.pb(x.df, y, xs, p), "pbj": lambda f: lr.pb(x.df, y, xs, p, "jackknife", rp, sd, cb=f), "pbb": lambda f: lr.pb(x.df, y, xs, p, "bootstrap", rp, sd, cb=f), "spmg": lambda f: lr.spmg(x.df, y, xs, p2, boot=rp if bs else 0, seed=sd, cb=f),
             "breitung": lambda f: lr.breitung(x.df, y, xs, p2), "mgmw": lambda f: lr.mgmw(x.df, y, xs, q)}
        for h in ("fmg", "fmp", "dg", "dp"):
            G[h] = lambda f, h=h: lr.coreg(x.df, y, xs, h, trend=tr, kern=ke, leads=ll, lags=ll)
        for i, n in enumerate(ms):
            a, e = guard(G[n], lambda v, i=i: cb((i + v) / len(ms)))
            if a:
                F[n] = a
            else:
                m.append(f"{L[n]}: {e}")
        if not F:
            raise ModelError(m[0] if m else "Choose at least one estimator.")
        return dict(F=F, m=m, pme=guard(lr.pme, x.df, [y] + xs)[0])
    r = run(o, go, "Estimate")
    if not r:
        return
    z = r["out"]
    F, xs = z["F"], r["val"]["x"]
    R = report(o, r, "Long-run estimators")
    warnings(R, z["m"] + [f"{L[n]}: {w}" for n, f in F.items() for w in f["warn"]])
    f0 = next(iter(F.values()))
    R.cards({"Units": f0["N"], "Observations": f0["n"]} | ({"Long-run relations (PME)": z["pme"]["r"]} if z["pme"] else {}))
    E = {L[n]: (f["names"], f["b"], f["se"]) for n, f in F.items()}
    B, S, n = compare(R, E, f"Long-run coefficients of {r['val']['y']}")
    R.fig(dots(B, S, list(E), n), "Long-run coefficients with 95% intervals")
    ci = [(L[k], v, *f["ci"][j]) for k, f in F.items() if f.get("ci") is not None for j, v in enumerate(f["names"])]
    if ci:
        R.table(pd.DataFrame(ci, columns=["Estimator", "Regressor", "Lower", "Upper"]), "Bootstrap 95% intervals")
    g = [k for k in ("spmg", "breitung") if k in F]
    if g:
        k = st.selectbox("Adjustment of", g, format_func=L.get, key=o.k("adj"), persist_state=P)
        f = F[k]
        un = [x.unit(i) for i in f["ids"]]
        A = f["adj"]
        R.table(pd.DataFrame({x.idv: un} | {f"Δ{v}": A[:, j] for j, v in enumerate(f["adjn"])}), f"{L[k]}: adjustment of every variable to the long-run relation", "Averages: " + ", ".join(f"Δ{v} {np.nanmean(A[:, j]):.3f}" for j, v in enumerate(f["adjn"])) + ".")
        j = st.selectbox("Variable", range(len(f["adjn"])), format_func=lambda j: f["adjn"][j], key=o.k("av"), persist_state=P)
        R.fig(pl.caterpillar(A[:, j], None, un, f["adjn"][j], float(np.nanmean(A[:, j])), xtitle="Adjustment coefficient"), f"{L[k]}: adjustment of {f['adjn'][j]} by unit")
    g = [k for k in F if F[k].get("Bi") is not None]
    if g:
        k = st.selectbox("Units of", g, format_func=L.get, key=o.k("bi"), persist_state=P)
        unit_tab(o, R, x, F[k]["ids"], F[k]["names"], F[k]["Bi"], None, F[k]["b"], F[k]["se"], f"{L[k]}: coefficients by unit")
    R.export()


def page_poly():
    x = panel()
    o = Opt("poly", x)
    header("Polynomial long run", "moving", "FMOLS and DOLS when a regressor enters with its square or cube, as in the environmental Kuznets curve, with turning points and their intervals.",
           ", ".join([D("Wagner and Hong (2016)", "10.1017/S0266466615000213"), D("de Jong and Wagner (2022)", "10.1016/j.ecosta.2022.03.005")]), "xtpcmg")
    H = {"fmg": "Group-mean FMOLS", "fmp": "Pooled FMOLS", "dg": "Group-mean DOLS", "dp": "Pooled DOLS"}
    with st.container(border=True, key="opt_poly"):
        y, xs = pick(o, x)
        c = st.columns([1.3, 1, 1.7, 1, 1])
        v = o.sel(c[0], "pv", "Regressor with powers", xs)
        g = o.sel(c[1], "deg", "Degree", [2, 3])
        ms = o.multi(c[2], "ms", "Estimators", list(H), ["fmg", "dg"], names=H)
        tr = o.tog(c[3], "trend", "Unit trends")
        ll = int(o.int(c[4], "ll", "Leads and lags", 2, 0, 6))

    def go(cb):
        pw = [g if a == v else 1 for a in xs]
        F = {n: lr.coreg(x.df, y, xs, n, pw, tr, leads=ll, lags=ll) for n in ms}
        if not F:
            raise ModelError("Choose at least one estimator.")
        return dict(F=F, j=xs.index(v), g=g, v=v)
    r = run(o, go, "Estimate")
    if not r:
        return
    z = r["out"]
    F, j, g, v = z["F"], z["j"], z["g"], z["v"]
    R = report(o, r, "Polynomial long run")
    compare(R, {H[n]: (f["names"], f["b"], f["se"]) for n, f in F.items()}, f"Long-run coefficients of {r['val']['y']}")
    s, T = slice(j, j + g), []
    a = x.df[v].dropna()
    q = np.linspace(a.quantile(.01), a.quantile(.99), 80)
    C = []
    for n, f in F.items():
        for t in lr.turning(f["b"][s], f["V"][s, s], g):
            T.append([H[n], *t, "yes" if a.min() <= t[0] <= a.max() else "no"])
        C.append(sum(f["b"][j + i] * q ** (i + 1) for i in range(g)))
    if T:
        R.table(pd.DataFrame(T, columns=["Estimator", "Turning point", "Std. error", "95% lower", "95% upper", "Type", "Inside the data"]), "Turning points", f"In the units of {v}. Delta method.")
    else:
        R.note("The estimated polynomial has no turning point.")
    R.fig(pl.lines(q, [c - c.mean() for c in C], [H[n] for n in F], f"Effect on {r['val']['y']} (centred)", v), f"Long-run curve of {v}")
    R.export()


# =============================================================== time varying
def page_tv():
    x = panel()
    o = Opt("tv", x)
    header("Time-varying mean group", "show_chart", "Kernel-weighted unit regressions averaged over units: the coefficients move smoothly over time. Instruments can replace endogenous regressors.",
           ", ".join([D("Bai, Marcellino and Kapetanios (2026)", "10.1016/j.ecosta.2023.06.004"), D("Giraitis, Kapetanios and Marcellino (2021)", "10.1016/j.jeconom.2020.08.013")]), "xttvpivmg")
    with st.container(border=True, key="opt_tv"):
        y, xs = pick(o, x)
        rest = [v for v in x.vars if v != y and v not in xs]
        c = st.columns(2)
        en = o.multi(c[0], "en", "Endogenous regressors", rest)
        iv = o.multi(c[1], "iv", "Instruments", [v for v in rest if v not in en])
        c = st.columns(4)
        h = o.num(c[0], "h", "Bandwidth exponent", .5, .3, .9, step=.05, help="The bandwidth is T to this power.")
        ke = o.sel(c[1], "kern", "Kernel", {"gaussian": "Gaussian", "epanechnikov": "Epanechnikov"})
        cv = o.tog(c[2], "cv", "Choose the bandwidth by cross-validation")
        lv = o.sel(c[3], "level", "Band level, %", LEV, index=1)
    r = run(o, lambda cb: lr.tvmg(x.df, y, xs, tuple(en), tuple(iv), h, kern=ke, cv=cv, level=lv, cb=cb), "Estimate")
    if not r:
        return
    z = r["out"]
    R = report(o, r, "Time-varying mean group")
    R.cards({"Units": z["N"], "Periods": z["T"], "Bandwidth exponent": f"{z['h']:g}"})
    n = z["names"]
    R.table(long(n, z["avg"], z["avgse"]), "Average over the period")
    R.fig(pl.panels(x.time(z["t"]), list(z["b"].T), n, "Coefficient", bands=[(z["lo"][:, j], z["hi"][:, j]) for j in range(len(n))]), "Coefficients over time", f"Mean over units with {r['val']['level']}% bands.",
          data=pd.DataFrame({x.tv: [x.tlab(int(i)) for i in z["t"]]} | {f"{a}{b}": c[:, j] for j, a in enumerate(n) for b, c in (("", z["b"]), (" lower", z["lo"]), (" upper", z["hi"]))}))
    R.export()


def page_mgdl():
    x = panel()
    o = Opt("mgdl", x)
    header("Responses to a shock: MG distributed lags", "electric_bolt", "Distributed-lag regressions for each unit, averaged over all units or inside groups, with averages that absorb common shocks.",
           D("Choi and Chudik (2026)", "10.1080/07474938.2026.2757095"), "xtpanelcoint mgdl")
    with st.container(border=True, key="opt_mgdl"):
        c = st.columns([1.2, 1.2, 1, 1.4])
        y = o.sel(c[0], "y", "Response variable", x.vars)
        s = o.sel(c[1], "s", "Shock variable", [v for v in x.vars if v != y])
        h = int(o.int(c[2], "h", "Horizon", 8, 1, 40))
        g = o.sel(c[3], "g", "Groups of units", ["none"] + [v for v in x.vars if v not in (y, s)], help="A variable that takes few values and is constant inside a unit; otherwise the units are split at its median.")
        c = st.columns(4)
        ar = o.tog(c[0], "ar", "Lagged dependent variable", True)
        au = o.tog(c[1], "aug", "Cross-section averages", True)
        bf = o.tog(c[2], "bonf", "Joint bands (Bonferroni)")
        lv = o.sel(c[3], "level", "Band level, %", LEV, index=1)

    def go(cb):
        d, gg = x.df, None
        if g != "none":
            m = d.groupby("_id")[g].mean()
            d = d.copy()
            d["_g"] = d._id.map(m if m.nunique() <= 8 and x.unit_const(g) else (m > m.median()).astype(float))
            gg = "_g"
        return lr.mgdl(d, y, s, h, gg, ar, au, bf, lv)
    r = run(o, go, "Estimate")
    if not r:
        return
    z = r["out"]
    G = z["groups"]
    R = report(o, r, "Mean group distributed lags")
    nm = [str(a["name"]) if r["val"]["g"] == "none" else f"{r['val']['g']}: {'low' if float(a['name']) == 0 else 'high' if float(a['name']) == 1 else a['name']}" for a in G]
    hz = np.arange(z["h"] + 1)
    R.cards({"Units": z["N"]} | {f"Units, {n}": a["n"] for n, a in zip(nm, G) if len(G) > 1})
    R.fig(pl.lines(hz, [a["irf"] for a in G], nm, "Response", "Periods", [(a["ilo"], a["ihi"]) for a in G], zero=True), f"Response of {r['val']['y']} to {r['val']['s']}")
    R.fig(pl.lines(hz, [a["cum"] for a in G], nm, "Cumulative response", "Periods", [(a["lo"], a["hi"]) for a in G], zero=True), "Cumulative response")
    R.table(pd.DataFrame([[n, k, a["irf"][k], a["se"][k], a["cum"][k], a["cse"][k], a["lo"][k], a["hi"][k]] for n, a in zip(nm, G) for k in hz], columns=["Group", "Period", "Response", "Std. error", "Cumulative", "Std. error ", "Lower", "Upper"]), "Responses")
    R.export()
