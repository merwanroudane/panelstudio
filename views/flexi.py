"""Beyond one common slope: asymmetry, coefficients over time, structural indicators, quantiles, robust and penalised estimation."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import flex as fx, influence as fl, regul as rg, static as sm
from engine.base import ModelError
from ui import plots as pl
from ui.kit import Opt, P, advanced, header, panel, report, run
from ui.report import cell
from .common import CAT, D, LEV, coefs, dec, dotsm, fitfig, groupcards, guard, models, pc, pick, pval, r2foot, rowdata, smp, testtab, unit_tab, vceopts, warnings

FE3 = {"fe": "Fixed effects", "two": "Two-way fixed effects", "pool": "Pooled", "re": "Random effects", "fd": "First differences", "be": "Between"}


# ================================================================ asymmetry
def page_asym():
    x = panel()
    o = Opt("asy", x)
    header("Asymmetric fixed effects", "swap_vert", "Does a rise have the same effect as a fall of the same size? Each chosen regressor is split into its cumulative increases and decreases, and the symmetry is tested.",
           ", ".join([D("Allison (2019)", "10.1177/2378023119826441"), D("York and Light (2017)", "10.1177/2378023117697180"), D("Thombs, Huang and Fitzgerald (2022)", "10.1177/00811750211046307")]), "xtasym")
    with st.container(border=True, key="opt_asy"):
        c = st.columns([1, 1.6, 1.6])
        y = o.sel(c[0], "y", "Dependent variable", x.vars)
        rest = [v for v in x.vars if v != y and not x.unit_const(v)]
        a = o.multi(c[1], "a", "Regressors split into rises and falls", rest, rest[:1])
        b = o.multi(c[2], "b", "Other regressors", [v for v in rest if v not in a], [v for v in rest if v not in a][:2])
        c = st.columns(3)
        m = o.sel(c[0], "m", "Model", {"fe": "Fixed effects", "two": "Two-way fixed effects", "cre": "Correlated random effects", "fd": "First differences", "fdc": "First differences with a constant", "fdt": "First differences with period effects", "ggls": "Generalised least squares in differences"})
        cv = o.sel(c[1], "conv", "Sign of the falls", {"shin": "Falls enter as negative sums", "abs": "Falls enter as positive sizes"}, help="With negative sums, symmetry means equal coefficients. With positive sizes, symmetry means opposite coefficients. The fit is the same.")
        th = o.num(c[2], "c", "Ignore changes smaller than", 0., 0., help="Changes inside this band count as no change.")
        k = vceopts(o, ("cluster", "robust", "iid", "two", "dk"))
    if not a:
        st.warning("Choose at least one regressor to split.")
        st.stop()

    def go(cb):
        S = smp(x, [y] + a + b)
        kk = {} if m == "ggls" else {q: v for q, v in k.items() if q != "vce"}
        r = fx.asym(S, S.y(y), S.X(a), S.X(b), a, b, m, th, cv, k["vce"] if m != "cre" or k["vce"] in ("cluster", "robust", "iid") else "cluster", **kk)
        return dict(S=S, y=S.y(y), r=r)
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, q = z["S"], z["r"]
    R = report(o, r, "Asymmetric panel model")
    groupcards(R, S)
    models(R, {"Asymmetric": q, "Symmetric fixed effects": q.symm}, f"Asymmetric effects on {V['y']}", "", r2foot({"Asymmetric": q, "Symmetric fixed effects": q.symm}))
    R.table(pd.DataFrame([[n, u, d, e, w, p, dec(p, yes="Asymmetric", no="Symmetric")] for n, u, d, e, w, p in q.sym], columns=["Regressor", "Effect of a rise", "Effect of a fall", "Difference" if V["conv"] == "shin" else "Sum", "F or χ²(1)", "p-value", "At 5%"]), "Tests of symmetry",
            f"Joint test: {q.joint[0]:.3f} with {q.joint[1]} restriction{'s' if q.joint[1] > 1 else ''}, p {'' if q.joint[2] < .001 else '= '}{pval(q.joint[2])}.")
    sg = 1 if V["conv"] == "shin" else -1
    rows = [(n, q.names.index(n + " increase"), q.names.index(n + " decrease")) for n in V["a"]]
    f = pl.grid(1, min(3, len(rows)), [n for n, *_ in rows[:3]])
    for j, (n, i, d) in enumerate(rows[:3]):
        g = np.linspace(-1, 1, 41) * float(np.nanstd(q.raw[n]["d"]))
        yy = np.where(g > 0, q.b[i], sg * q.b[d]) * g
        se = np.where(g > 0, q.se[i], q.se[d]) * np.abs(g)
        pl.band(f, g, yy - 1.96 * se, yy + 1.96 * se, pl.main()[1], "Band", 1, j + 1)
        f.add_scatter(x=g, y=yy, mode="lines", line=dict(color=pl.main()[0], width=2.6), showlegend=False, hovertemplate="change %{x:.3g}: %{y:.4g}<extra></extra>", row=1, col=j + 1)
        f.add_scatter(x=g, y=q.symm.b[q.symm.names.index(n)] * g, mode="lines", line=dict(color="#555", width=1.5, dash="dash"), showlegend=False, hoverinfo="skip", row=1, col=j + 1)
        f.add_vline(x=0, line=dict(color="#8a7a5c", width=1), row=1, col=j + 1)
    f.update_xaxes(title_text="Change of the regressor")
    f.update_yaxes(title_text=f"Effect on {V['y']}", col=1)
    R.fig(pl.finish(f, 380, unified=False), "Effect of a change, by direction and size", "Horizontal axis: one standard deviation of the observed changes on each side. Dashed line: symmetric model.")
    R.table(pd.DataFrame([[n, int((d > V["c"]).sum()), int((d < -V["c"]).sum()), int((np.abs(d) <= V["c"]).sum()), float(np.mean(d[d > V["c"]])) if (d > V["c"]).any() else np.nan, float(np.mean(d[d < -V["c"]])) if (d < -V["c"]).any() else np.nan] for n, d in ((n, q.raw[n]["d"][np.isfinite(q.raw[n]["d"])]) for n in V["a"])], columns=["Regressor", "Rises", "Falls", "No change", "Mean rise", "Mean fall"]), "Changes in the data")
    R.table(coefs(q), "Coefficients in detail")
    R.export()


# ============================================================= time varying
def page_tv():
    x = panel()
    o = Opt("tvp", x)
    header("Coefficients that change over time", "show_chart", "Local linear dummy-variable estimation: the slopes and the common trend are smooth functions of time, and the unit effects stay fixed.",
           ", ".join([D("Li, Chen and Gao (2011)", "10.1111/j.1368-423X.2011.00350.x"), D("Casas, Gao, Peng and Xie (2021)", "10.1002/jae.2809")]), "xtnptimevar; R tvReg: tvPLM")
    with st.container(border=True, key="opt_tvp"):
        y, xs = pick(o, x, nx=2, xlab="Regressors")
        c = st.columns(5)
        m = o.sel(c[0], "m", "Unit effects", {"fe": "Fixed", "pool": "None (pooled)"})
        kn = o.sel(c[1], "kern", "Kernel", {"epa": "Epanechnikov", "gauss": "Gaussian"})
        ln = o.sel(c[2], "lin", "Local fit", {True: "Linear", False: "Constant"})
        au = o.tog(c[3], "auto", "Bandwidth by cross-validation", True, help="Leaves out groups of units.")
        h = o.num(c[4], "h", "Bandwidth, share of the periods", .3, .05, 3., step=.05, off=au)
        lv = o.sel(st, "lev", "Confidence level, %", LEV, index=1)

    def go(cb):
        S = smp(x, [y] + xs)
        return dict(S=S, r=fx.timevarying(S, S.y(y), S.X(xs), xs, m, None if au else h, kn, ln, level=lv, cb=cb))
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, q = z["S"], z["r"]
    R = report(o, r, "Time-varying coefficients")
    groupcards(R, S, extra={"Bandwidth": float(q["h"])})
    tx = x.time(q["t"])
    f = pl.panels(tx, list(q["B"].T), q["names"], "Coefficient", "", [(q["B"][:, j] - q["z"] * q["SE"][:, j], q["B"][:, j] + q["z"] * q["SE"][:, j]) for j in range(len(q["names"]))])
    nc = min(3, len(q["names"]))
    for j, n in enumerate(q["names"]):
        f.add_hline(y=q["const"].b[j], line=dict(color=pl.main()[2], width=1.8, dash="dash"), row=j // nc + 1, col=j % nc + 1)
    R.fig(f, "Coefficients over time", f"Bands: {V['lev']}%, pointwise, clustered by unit. Dashed line: constant-coefficient estimate.")
    R.fig(pl.lines(tx, [q["f"]], ["Common trend"], "f(t)"), "Common trend")
    R.table(pd.DataFrame([[n, float(w), float(p), dec(p, yes="Changes over time", no="Constant")] for n, w, p in q["test"]], columns=["Regressor", "F or χ²", "p-value", "At 5%"]), "Is the coefficient constant?", "Joint test of the interactions of the regressor with time and squared time in a two-way within regression, clustered by unit.")
    d = {x.tv: [x.tlab(t) for t in q["t"]]}
    for j, n in enumerate(q["names"]):
        d[n], d[f"s.e. {n}"] = q["B"][:, j], q["SE"][:, j]
    R.table(pd.DataFrame(d), "Coefficients by period")
    if q["cv"]:
        g = np.isfinite(q["cv"][1])
        R.fig(pl.lines(q["cv"][0][g], [q["cv"][1][g]], ["Criterion"], "Prediction error", "Bandwidth, share of the periods", markers=True), "Choice of the bandwidth")
    R.export()


# ===================================================================== gets
def page_gets():
    x = panel()
    o = Opt("gets", x)
    header("Structural breaks and outliers by indicators", "troubleshoot", "Indicator saturation: one candidate dummy for every possible break or outlier, and a general-to-specific search that keeps the significant ones. No date has to be known.",
           ", ".join([D("Pretis and Schwarz (2022)", "10.2139/ssrn.4022745"), D("Koch et al. (2022)", "10.1038/s41560-022-01095-6")]), "xtgets; R: getspanel")
    with st.container(border=True, key="opt_gets"):
        y, xs = pick(o, x, nx=2, xlab="Regressors")
        ks = o.multi(st, "kinds", "Search for", list(fx.GETS), ["fesis"], names=fx.GETS)
        c = st.columns(4)
        ef = o.sel(c[0], "eff", "Effects", {"two": "Unit and period", "id": "Unit", "time": "Period", "none": "None"})
        al = o.sel(c[1], "alpha", "Significance level of the search", [.001, .01, .05, .005, .0001], help="On average this share of the candidate dummies is kept by chance.")
        se = o.sel(c[2], "search", "Search", {"screen": "One by one, then backward", "split": "Split blocks, then backward"})
        vc = o.sel(c[3], "vce", "Standard errors", {"cluster": "Clustered by unit", "iid": "Conventional", "robust": "Heteroskedasticity robust"})
        c = st.columns([2, 1.4])
        us = o.multi(c[0], "units", "Search only in these units (empty: all)", sorted(set(x.df._id)), names={i: x.unit(i) for i in set(x.df._id)})
        sb = o.multi(c[1], "xsub", "Regressors whose coefficient may break", xs, help="For CFESIS and CSIS. Empty: all.")
    if not ks:
        st.warning("Choose what to search for.")
        st.stop()

    def go(cb):
        S = smp(x, [y] + xs)
        r = fx.gets(S, S.y(y), S.X(xs), xs, ks, ef, al, x.tlab, lambda i: x.unit(S.ids[i]), [int(np.where(S.ids == u)[0][0]) for u in us if u in S.ids] or None, [xs.index(v) for v in sb] or None, vce=vc, search=se, cb=cb)
        return dict(S=S, y=S.y(y), r=r)
    r = run(o, go, "Search", "The search grows with units × periods × types.")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, q = z["S"], z["r"]
    R = report(o, r, "Indicator saturation")
    groupcards(R, S, extra={"Candidates": q.K, "Kept": len(q.found), "Expected by chance": f"{q.expected:.2f}", "BIC, before and after": f"{q.bic[0]:.1f}, {q.bic[1]:.1f}"})
    if not q.found:
        R.note("No indicator is significant at this level. The model without breaks stands.", "success")
    M = {"Without indicators": q.base, "With indicators": sub(q, V["x"])}
    models(R, M, f"Model of {V['y']} before and after the search")
    if q.found:
        t = coefs(q).iloc[len(V["x"]):].rename(columns={"Regressor": "Indicator"})
        R.table(t, "Indicators that were kept", f"|t| above {q.crit:.2f} in the search. Standard errors here follow the chosen covariance.")
        ty = {"fesis": 0, "tis": 1, "cfesis": 2, "iis": 3, "jsis": 0, "jiis": 3, "csis": 2}
        fu = sorted({a[1] for a in q.found if a[1] is not None})
        if fu:
            ts = np.arange(S.tt.min(), S.tt.max() + 1)
            Z = np.full((len(fu), len(ts)), np.nan)
            for a, i in enumerate(fu):
                g = S.id == i
                Z[a, S.tt[g] - S.tt.min()] = (q.fit - q.counter)[g]
            R.fig(pl.heat(Z, [x.tlab(t) for t in ts], [x.unit(S.ids[i]) for i in fu], "Effect", text=False, mid=0, height=max(300, 30 * len(fu) + 120)), "Estimated effect of the indicators", "Contribution of the kept indicators to the fitted value.")
            s = st.multiselect("Units in the figure", fu, fu[:6], format_func=lambda i: x.unit(S.ids[i]), key=o.k("fu"), persist_state=P, max_selections=12)
            if s:
                nc = min(3, len(s))
                f = pl.grid(int(np.ceil(len(s) / nc)), nc, [x.unit(S.ids[i]) for i in s])
                for a, i in enumerate(s):
                    g, w = S.id == i, dict(row=a // nc + 1, col=a % nc + 1)
                    tx = x.time(S.tt[g])
                    f.add_scatter(x=tx, y=z["y"][g], mode="lines+markers", line=dict(color="#8a7a5c", width=1.4), marker=dict(size=5), name="Observed", showlegend=a == 0, **w)
                    f.add_scatter(x=tx, y=q.fit[g], mode="lines", line=dict(color=CAT[0], width=2.2), name="Fitted", showlegend=a == 0, **w)
                    f.add_scatter(x=tx, y=q.counter[g], mode="lines", line=dict(color=CAT[1], width=2, dash="dash"), name="Without the breaks", showlegend=a == 0, **w)
                f.update_yaxes(title_text=V["y"], col=1)
                R.fig(pl.finish(f, 110 + 240 * int(np.ceil(len(s) / nc)), True), "Observed, fitted and counterfactual paths", "The dashed line is the fitted value without the indicators.")
    R.export()


def sub(q, names):
    """The first coefficients of a result, as a result of its own."""
    import copy
    r = copy.copy(q)
    k = len(names)
    r.names, r.b, r.V, r.scale = q.names[:k], q.b[:k], q.V[:k, :k], q.scale[:k]
    r.df = q.df if np.ndim(q.df) == 0 else q.df[:k]
    return r


# ================================================================ quantiles
QM = {"mmqr": "Quantiles via moments (Machado and Santos Silva)", "canay": "Two-step estimator (Canay)", "dummy": "Quantile regression with unit dummies (Koenker)", "spj": "Unit dummies with split-panel jackknife"}


def tag(r, n):
    r.n = n
    return r


def pl_stars(p):
    from ui.report import stars
    return stars(p)


# =================================================================== robust
RT = {"median": "Unit medians removed", "fd": "First differences", "pair": "All pairwise differences", "none": "None (pooled)"}


def page_robust():
    x = panel()
    o = Opt("rob", x)
    header("Robust estimation", "shield", "Estimators that a few outlying rows cannot move: M, S and MM regression after the unit effects are removed, and weighted likelihood.",
           ", ".join([D("Bramati and Croux (2007)", "10.1111/j.1368-423X.2007.00220.x"), D("Aquaro and Čížek (2013)", "10.1016/j.csda.2012.07.003"), D("Verardi and Croux (2009)", "10.1177/1536867X0900900306")]), "xtrobreg, xtrobust, robreg")
    with st.container(border=True, key="opt_rob"):
        y, xs = pick(o, x, nx=3, xlab="Regressors")
        c = st.columns(4)
        es = o.multi(c[0], "est", "Estimators", ["mm", "s", "m", "wle"], ["mm", "m"], names={"mm": "MM", "s": "S", "m": "M (Huber)", "wle": "Weighted likelihood"})
        tr = o.sel(c[1], "tr", "Unit effects", RT)
        ef = o.sel(c[2], "eff", "Efficiency under normal errors, %", [95, 90, 85, 80])
        ns = o.int(c[3], "starts", "Random starts", 200, 20, 5000, step=100)

    def go(cb):
        if not es:
            raise ModelError("Choose at least one estimator.")
        S = smp(x, [y] + xs)
        Y, X, M, msg = S.y(y), S.X(xs), {}, []
        N = {"mm": "MM", "s": "S", "m": "M", "wle": "Weighted likelihood"}
        for i, e in enumerate(es):
            r, m = guard(lambda: fl.wle(S, Y, X, xs, "pool" if tr == "none" else "fe") if e == "wle" else fx.robust(S, Y, X, xs, tr, e, ef, int(ns)))
            if r is None:
                msg.append(f"{N[e]}: {m}")
            else:
                M[N[e]] = r
            cb((i + 1) / len(es))
        if not M:
            raise ModelError(" ".join(msg))
        M["Pooled OLS" if tr == "none" else "Fixed effects"] = sm.pooled(S, Y, X, xs) if tr == "none" else sm.within(S, Y, X, xs)
        return dict(S=S, y=Y, M=M, msg=msg)
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, M = z["S"], z["M"]
    R = report(o, r, "Robust panel regression")
    warnings(R, z["msg"])
    groupcards(R, S)
    models(R, M, f"Robust estimates: {V['y']}", f"{RT[V['tr']]}. Clustered by unit.", [("Scale of the errors", {k: cell(float(q.sig), 4) if hasattr(q, "sig") else "–" for k, q in M.items()})] + r2foot(M))
    dotsm(R, M, "Robust and ordinary estimates", V["x"][:9])
    k = [a for a, q in M.items() if hasattr(q, "w")]
    if k:
        k = st.selectbox("Weights of", k, key=o.k("w"), persist_state=P)
        q = M[k]
        R.fig(pl.hists([q.w], ["Weights"], "Weight"), f"Weights of the rows: {k}", "Rows with a weight near zero have almost no say in the estimate.")
        if len(q.w) == S.n:
            i = np.argsort(q.w)[:25]
            R.table(rowdata(x, S, **{"Weight": q.w, V["y"]: z["y"]}).iloc[i], f"Rows with the smallest weights: {k}")
        if getattr(q, "wi", None) is not None and len(q.wi) == S.N:
            R.fig(pl.caterpillar(q.wi, None, [x.unit(a) for a in S.ids], "Weight", xtitle="Mean weight"), f"Mean weight of each unit: {k}")
    R.export()


# ============================================================ ridge and lasso
def page_regul():
    x = panel()
    o = Opt("reg", x)
    header("Ridge, lasso, double selection", "filter_alt", "Shrinkage for collinear regressors, selection among many of them, and valid inference on one effect after the controls were chosen by the data.",
           ", ".join([D("Hoerl and Kennard (1970)", "10.1080/00401706.1970.10488634"), D("Tibshirani (1996)", "10.1111/j.2517-6161.1996.tb02080.x"), D("Belloni, Chernozhukov, Hansen and Kozbur (2016)", "10.1080/07350015.2015.1102733")]), "xtregfem, xtregrem, xtregbem (ridge); lassopack, pdslasso; R: hdm")
    with st.container(border=True, key="opt_reg"):
        w = o.seg(st, "w", "Method", {"ridge": "Ridge", "lasso": "Lasso and elastic net", "pds": "Double selection"})
        k = {}
        if w == "pds":
            c = st.columns([1, 1.3, 2.4])
            y = o.sel(c[0], "y", "Dependent variable", x.vars)
            rest = [v for v in x.vars if v != y]
            d = o.multi(c[1], "d", "Regressors of interest", rest, rest[:1])
            xs = o.multi(c[2], "ctl", "Candidate controls", [v for v in rest if v not in d], [v for v in rest if v not in d])
        else:
            y, xs = pick(o, x, nx=6, xlab="Regressors")
        c = st.columns(4)
        m = o.sel(c[0], "m", "Effects", FE3)
        if w == "ridge":
            k["how"] = o.sel(c[1], "how", "Ridge parameter k", rg.RIDGE)
            k["k"] = o.num(c[2], "k", "k", .1, 0., 1000., step=.05, off=k["how"] != "orr")
            k["vce"] = o.sel(c[3], "vce", "Standard errors", {"iid": "Conventional", "cluster": "Clustered by unit"})
            c = st.columns([1.6, 1, 1])
            k["base"] = o.sel(c[0], "base", "Penalty scaled by", {"model": "Variation left after the effects", "raw": "Variation of the raw data"}, help="The second choice reproduces the older Stata commands.")
        elif w == "lasso":
            k["select"] = o.sel(c[1], "sel", "Penalty chosen by", rg.LASSO)
            k["l1"] = o.num(c[2], "l1", "Share of the L1 penalty", 1., 0.05, 1., step=.05, help="One: lasso. Below one: elastic net.")
            k["lam"] = o.num(c[3], "lam", "λ", .05, 0., None, step=.01, fmt="%.4f", off=k["select"] != "fixed")
            c = st.columns([1, 2, 1])
            k["adaptive"] = o.tog(c[0], "ad", "Adaptive lasso", help="Penalises small first-step coefficients more.")
        q = o.multi(c[1] if w == "lasso" else st, "keep", "Always keep", xs) if w != "ridge" else []
        pw = o.tog(st, "sq", "Add squares and interactions of the regressors", help="Turns the choice into a search over a larger dictionary.") if w != "ridge" else False
        sd = o.int(c[2], "folds", "Folds of the cross-validation", 10, 2, 50)

    def go(cb):
        S = smp(x, [y] + xs + (d if w == "pds" else []))
        Y, X, nm = S.y(y), S.X(xs), list(xs)
        if pw:
            Q = X - X.mean(0)
            p = Q.shape[1]
            I = [(i, j) for i in range(p) for j in range(i, p)]
            Z = np.column_stack([Q[:, i] * Q[:, j] for i, j in I])
            n2 = [f"{nm[i]}²" if i == j else f"{nm[i]} × {nm[j]}" for i, j in I]
            g = [j for j in range(Z.shape[1]) if rg.transform(S, Y, Z[:, [j]], m)[1].std() > 1e-9 * max(Z[:, j].std(), 1e-300)]
            X, nm = np.column_stack([X, Z[:, g]]), nm + [n2[j] for j in g]
        gone = [] if m in ("pool", "be", "re") else [n for n, v in zip(nm, rg.transform(S, Y, X, m)[1].std(0) > 1e-9 * np.maximum(X.std(0), 1e-300)) if not v]
        if gone:
            g = [j for j, n in enumerate(nm) if n not in gone]
            X, nm = X[:, g], [nm[j] for j in g]
        if not nm:
            raise ModelError("No regressor varies once the effects are removed.")
        if w == "ridge":
            r = rg.ridge(S, Y, X, nm, m, folds=int(sd), **k)
        elif w == "lasso":
            r = rg.lasso(S, Y, X, nm, m, k["select"], k["l1"], k["lam"], k["adaptive"], int(sd), keep=tuple(v for v in q if v in nm))
        else:
            if not d:
                raise ModelError("Choose at least one regressor of interest.")
            r = rg.pds(S, Y, S.X(d), X, d, nm, m, tuple(v for v in q if v in nm))
        return dict(S=S, y=Y, r=r, nm=nm, gone=gone)
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    S, q, nm = z["S"], z["r"], z["nm"]
    R = report(o, r, {"ridge": "Ridge regression", "lasso": "Lasso and elastic net", "pds": "Double selection"}[V["w"]])
    if z["gone"]:
        R.note(f"Left out, because the effects absorb them: {', '.join(z['gone'])}.")
    if V["w"] == "ridge":
        groupcards(R, S, extra={"k": float(np.max(q.k)), "Effective parameters": float(q.edf), "Largest VIF, before and after": f"{np.max(q.vif):.2f}, {np.max(q.vifk):.2f}"})
        R.table(coefs(q).assign(**{"Least squares": q.ols, "VIF": q.vif, "VIF, ridge": q.vifk}), f"Ridge estimates: {V['y']}", "The estimates are biased towards zero on purpose. The standard errors describe their variance only.")
        f = pl.lines(q.kt, list((q.path / np.maximum(np.abs(q.path[0]), 1e-300)).T)[:8], nm[:8], "Coefficient relative to least squares", "k")
        f.add_vline(x=float(np.max(q.k)), line=dict(color="#555", dash="dash", width=1.4))
        R.fig(f, "Ridge trace", "Dashed line: the chosen k." + (" First eight regressors." if len(nm) > 8 else ""))
        if q.crit is not None:
            R.fig(pl.lines(np.log10(np.maximum(q.grid, 1e-12)), [q.crit], ["Criterion"], "Criterion", "log10 k"), "Choice of k")
    elif V["w"] == "lasso":
        groupcards(R, S, extra={"Candidates": len(nm), "Selected": int(q.sel.sum()), "λ": float(q.lam)})
        if not q.sel.any():
            R.note("The penalty removes every regressor. Try another criterion.", "warning")
        else:
            p = q.post
            R.table(pd.DataFrame({"Regressor": [n for n, a in zip(nm, q.sel) if a], "Lasso": q.b[q.sel], "Least squares after selection": p.b, "Std. error": p.se, "p-value": p.p}), f"Selected regressors: {V['y']}", "The p-values take the selection as given and are too optimistic. Use double selection for inference on one effect.")
            R.table(pd.DataFrame({"Regressor": nm, "Selected": ["yes" if a else "no" for a in q.sel], "Lasso coefficient": q.b}), "All candidates", show=len(nm) > int(q.sel.sum()))
        if getattr(q, "path", None) is not None:
            i = np.argsort(-np.abs(q.path).max(0))[:8]
            f = pl.lines(np.log10(q.grid), list(q.path.T[i]), [nm[j] for j in i], "Standardised coefficient", "log10 λ")
            f.add_vline(x=float(np.log10(q.lam)), line=dict(color="#555", dash="dash", width=1.4))
            R.fig(f, "Lasso path", "The eight regressors with the largest coefficients. Dashed line: the chosen λ.")
        if getattr(q, "crit", None) is not None:
            cs = getattr(q, "critse", None)
            f = pl.lines(np.log10(q.grid), [q.crit], ["Criterion"], "Criterion", "log10 λ", bands=[(q.crit - cs, q.crit + cs)] if cs is not None else None)
            f.add_vline(x=float(np.log10(q.lam)), line=dict(color="#555", dash="dash", width=1.4))
            R.fig(f, "Choice of the penalty")
    else:
        groupcards(R, S, extra={"Candidate controls": len(q.controls), "Selected": int(np.any(list(q.picks.values()), 0).sum())})
        from engine.lin import Res
        M = {"Double selection": sub(q, q.names[:q.m])} | {k: Res(q.names[:q.m], b, np.diag(s ** 2), S.N - 1, n=q.n) for k, (b, s) in q.other.items()}
        models(R, M, f"Effect on {V['y']} after double selection", "Clustered by unit. The inference allows for the selection of the controls.")
        dotsm(R, M, "Effect by treatment of the controls")
        R.table(pd.DataFrame({"Control": q.controls} | {("In the equation of the outcome" if a == "Outcome" else f"In the equation of {a}"): ["yes" if b else "no" for b in v] for a, v in q.picks.items()}), "Which equation selected each control?")
        R.table(coefs(q), "Final regression")
    R.export()
