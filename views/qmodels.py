"""Panel quantile regression models with unit effects, endogeneity, other losses and random effects."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import lin
from engine import feqr as fq, qiv, qmore as qm, qtests as qt
from engine.base import ModelError
from ui import plots as pl
from ui.colors import CAT
from ui.kit import P, Opt, advanced, header, panel, report, run
from ui.report import cell, pval, stars
from .common import AX, D, compare, dots, groupcards, guard, pick, testtab, unit_tab, warnings
from .qcom import (NINE, STAR, coeftab, finishrun, pretab, pretests, process, sample, show, surface, taus, testopts, tl, vceopt, after, aftertab, shiftU, unitwise)

R04 = D("Koenker (2004)", "10.1016/j.jmva.2004.05.006")


def start(key, title, icon, text, refs, cmd, nx=3, xlab="Regressors", mx=None):
    x = panel()
    o = Opt(key, x)
    header(title, icon, text, ", ".join(refs), cmd)
    return x, o


def box(o):
    return st.container(border=True, key=f"opt_{o.page}")


def side(R, M, title, xs, note=""):
    """Several estimators at every quantile: table and figure."""
    T = next(iter(M.values())).taus
    wide = len(T) > 6                                   # standard errors on their own row
    rows, num = [], []
    for n in xs:
        for l, F in M.items():
            j = F.names.index(n)
            se = [f"({cell(float(s), 3)})" if np.isfinite(s) else "" for s in F.se[:, j]]
            b_ = [cell(float(b), 3 if wide else 4) + stars(p) for b, p in zip(F.b[:, j], F.p[:, j])]
            rows += [[n, l] + b_, ["", ""] + se] if wide else [[n, l] + [f"{b} {s}".strip() for b, s in zip(b_, se)]]
            num += [dict(Regressor=n, Estimator=l, Quantile=t, Coefficient=b, SE=s) for t, b, s in zip(T, F.b[:, j], F.se[:, j])]
    R.table(pd.DataFrame(rows, columns=["Regressor", "Estimator"] + [tl(t) for t in T]), title, (note + " " if note else "") + "Standard errors in parentheses. " + STAR, numbers=pd.DataFrame(num))
    nm = xs[:9]
    nc = min(3, len(nm))
    nr = int(np.ceil(len(nm) / nc))
    f = pl.grid(nr, nc, list(nm))
    for j, n in enumerate(nm):
        for i, (l, F) in enumerate(M.items()):
            k = F.names.index(n)
            f.add_scatter(x=T, y=F.b[:, k], mode="lines+markers" if len(T) > 1 else "markers", name=l, legendgroup=l, showlegend=j == 0, line=dict(color=CAT[i % 8], width=2.2, dash="dot" if i > 7 else "solid"), marker=dict(size=7), hovertemplate="%{y:.4g}", row=j // nc + 1, col=j % nc + 1)
        f.add_hline(y=0, line=dict(color="#8a7a5c", width=1), row=j // nc + 1, col=j % nc + 1)
    f.update_xaxes(title_text="Quantile", row=nr)
    R.fig(pl.finish(f, 110 + (250 if nr > 1 else 300) * nr, True), "The estimators over the quantiles")


# ================================================================ moments
def page_mmqr():
    x, o = start("mmqr", "Quantiles via moments (MM-QR)", "stacked_line_chart", "The regressors and the unit effects may move the location and the scale of the outcome. The effect at each quantile follows from the two, and never crosses.",
                 [D("Machado and Santos Silva (2019)", "10.1016/j.jeconom.2019.04.009")], "xtqreg, mmqreg, mmqrtest, R: MMQR")
    with box(o):
        o_y, xs = pick(o, x, nx=3)
        c = st.columns([1.8, 1.3, 1.2, 1])
        ts = taus(o, c[0])
        vceopt(o, c[1], ("cluster", "robust", "iid", "two"))
        o.sel(c[2], "eff", "Effects", {"id": "Unit", "two": "Unit and period"})
        o.tog(c[3], "jack", "Jackknife", help="Split-panel jackknife of the location, the scale and the quantiles, for panels with few periods.")
        testopts(o)

    def go_(cb):
        S, y, X = sample(x, o_y, xs)
        per = o.val["eff"] == "two"
        F = fq.mmqr(S, y, X, xs, ts, o.val["vce"], per, o.val["jack"])
        z = dict(S=S, y=y, X=X, xs=xs, F=F, mm=guard(qt.mmtests, S, y, X, xs, ts, per, 99) if o.val["po"] else None)
        return finishrun(x, o, z, cb, est="mm")
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Quantiles via moments"), r["out"]

    def ls(R, z):
        F, S = z["F"], z["S"]
        compare(R, {"Location": (F.names, F.loc[0], F.loc[1]), "Scale": (F.names, F.scale[0], F.scale[1])}, "Location and scale functions", "A scale coefficient different from zero means that the effect changes over the quantiles.")
        w = F.scale[0]
        R.table(pd.DataFrame([[n, "larger at high quantiles" if v > 0 else "smaller at high quantiles", "raises dispersion" if v > 0 else "lowers dispersion", p] for n, v, p in zip(F.names, w, 2 * __import__("scipy.stats").stats.norm.sf(abs(w / F.scale[1])))],
                             columns=["Regressor", "Coefficient", "Dispersion of the outcome", "p-value"]), "What the scale function says")
        R.fig(pl.lines(F.taus, [F.q], ["q(τ)"], "Quantile of the standardised residuals", "Quantile", markers=True, zero=True), "The common quantile function q(τ)", "Coefficient at τ = location + q(τ) × scale.")
        un = [r["ctx"].unit(i) for i in S.ids]
        f = pl.grid(1, 2, ["Effects on location and on scale", "Scale effects"])
        f.add_scatter(x=F.a, y=F.d, mode="markers", text=un, marker=dict(size=9, color=CAT[0], opacity=.75), showlegend=False, hovertemplate="%{text}: %{x:.3g}, %{y:.3g}<extra></extra>", row=1, col=1)
        f.add_histogram(x=F.d, marker_color=CAT[1], nbinsx=25, showlegend=False, row=1, col=2)
        f.update_xaxes(title_text="Location effect", row=1, col=1)
        f.update_yaxes(title_text="Scale effect", row=1, col=1)
        R.fig(pl.finish(f, 360, unified=False), "Unit effects on location and on scale", "When all scale effects are equal, the units differ only in level.")

    def cond(R, z):
        a, e = z["mm"] or (None, "Switch on the tests after the model in the options.")
        if not a:
            return st.info(e)
        g = lambda *k: [q for q in a["rows"] if q["test"].startswith(k)]
        testtab(R, g("Scale"), "Is the scale function needed?", yes="Quantiles matter", no="Same effect at all quantiles")
        testtab(R, g("Mean", "Absolute", "Quantile", "All of"), "Is the location-scale form right?", "The standardised residuals should not depend on the regressors, their squares and products. Clustered by unit.", yes="Form rejected", no="Form accepted")
        testtab(R, g("Same unit"), "Do the unit effects also change the scale?", f"Standard deviation of the scale effects {a['sdd']:.4f}; correlation with the location effects {a['corr']:.3f}. When it rejects, estimators with one effect for all quantiles are not valid.", yes="They change it", no="Location only")
        testtab(R, g("Canay"), "Two-step estimator of Canay against quantiles via moments", "99 bootstrap samples of units.", yes="They differ", no="They agree")
        if a["neg"]:
            R.note(f"The fitted scale is zero or negative for {100 * a['neg']:.1f}% of the observations." + (" With more than a few percent, prefer an estimator with unit effects at each quantile." if a["neg"] > .02 else ""), "warning" if a["neg"] > .02 else "info")
    show(o, r, R, z, [("Location and scale", ls), ("Conditions of the method", cond)])


# ================================================================ unit dummies and corrections
BC = {"fe": "No correction", "mj": "Modified jackknife MJ(S)", "jk": "Jackknife JK(S)", "spj": "Split-panel jackknife", "sm": "Smoothed", "smspj": "Smoothed, split-panel jackknife"}


def page_fe():
    x, o = start("qfe", "Unit effects at every quantile", "bar_chart", "One intercept for each unit at each quantile, the most general additive form. Few periods bias it, so the page also gives the jackknife and smoothed corrections.",
                 [R04, D("Kato, Galvao and Montes-Rojas (2012)", "10.1016/j.jeconom.2012.02.007"), D("Galvao and Kato (2016)", "10.1016/j.jeconom.2016.01.008"), AX("Arellano, Higgins and Weidner (2026)", "2610.38665")], "xtfeqiv")
    with box(o):
        yn, xs = pick(o, x, nx=3)
        c = st.columns([1.8, 1.5, 1.4, .8])
        ts = taus(o, c[0])
        m = o.sel(c[1], "m", "Bias correction", BC)
        ks = ("cluster", "robust", "iid", "cs", "two", "boot", "wboot") if m == "fe" else ("cluster", "robust", "iid") if m[:2] == "sm" else ("cluster",)
        v = o.sel(c[2], "vce" + m[:2], "Standard errors", {k: {"cluster": "Clustered by unit", "robust": "Robust to heteroskedasticity", "iid": "Independent observations", "cs": "Robust to common shocks", "two": "Clustered by unit and period", "boot": "Bootstrap of units", "wboot": "Random weights by unit"}[k] for k in ks} if m not in ("mj", "jk", "spj") else {"cluster": "Analytical, of the paper"})
        rp = int(o.int(c[3], "reps", "Bootstrap", 100, 20, 5000, step=50, off=v not in ("boot", "wboot")))
        testopts(o)

    def go_(cb):
        S, y, X = sample(x, yn, xs)
        z = dict(S=S, y=y, X=X, xs=xs)
        z["all"], e = guard(fq.mjack, S, y, X, xs, ts, cb=lambda v: cb(.3 * v))
        z["mje"] = e
        if m in ("mj", "jk", "spj"):
            if e:
                raise ModelError(e)
            F = z["all"][0][m] if isinstance(z["all"], tuple) else z["all"][m]
            if m == "jk" and not np.isfinite(F.b).all():
                raise ModelError("The jackknife is not defined for these quantiles.")
        elif m[:2] == "sm":
            F = fq.smooth(S, y, X, xs, ts, vce=v, spj=m == "smspj")
        else:
            F = fq.dummies(S, y, X, xs, ts, v, rp, cb=lambda q: cb(.3 + .4 * q))
        if F.alpha is None:
            F.alpha = np.array([[np.quantile(q, t) for q in np.split(y - X @ F.b[i], np.cumsum(S.Ti)[:-1])] for i, t in enumerate(ts)])
        z["F"] = F
        return finishrun(x, o, z, lambda q: cb(.7 + .3 * q))
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Quantile regression with unit effects"), r["out"]

    def bias(R, z):
        if z["all"] is None:
            return st.info(z["mje"])
        a, d = z["all"] if isinstance(z["all"], tuple) else (z["all"], None)
        M = {f.label: f for k, f in a.items() if np.isfinite(f.b).all()}
        side(R, M, "Correction of the bias from few periods", z["xs"], "If the columns agree, the number of periods is large enough.")
        if d:
            R.table(pd.DataFrame([[tl(q["tau"]), q["S"], q["Smin"], q["kappa"], q["bT"], q["skip"]] for q in d], columns=["Quantile", "Subsample size S", "Smallest S", "Constant κ", "Bias constant", "Units left as they are"]), "Settings of the jackknife", "Arellano, Higgins and Weidner (2026).")
    show(o, r, R, z, [("Bias correction", bias)])


# ================================================================ Koenker penalised
def page_koenker():
    x, o = start("koen", "Koenker's penalised effects and the lasso", "compress", "The estimator of Koenker (2004): the unit effects are common to all quantiles and shrunk by an l1 penalty. Variants with effects at each quantile, and the adaptive lasso.",
                 [R04, D("Lamarche (2010)", "10.1016/j.jeconom.2010.03.042")], "R: rqpd, pqrfe, alqrfe")
    with box(o):
        yn, xs = pick(o, x, nx=3)
        c = st.columns([1.7, 1.5, 1.1, 1])
        ts = taus(o, c[0], "0.1 0.25 0.5 0.75 0.9")
        kd = o.sel(c[1], "kind", "Unit effects", {"c": "Common to all quantiles, Koenker (2004)", "q": "One set for each quantile"})
        ad = o.tog(c[2], "ad", "Adaptive weights", help="Each effect has its own weight in the penalty, from the estimate without penalty.")
        au = o.tog(c[3], "auto", "Choose the penalty", True, help="Lowest value of the information criterion along a grid.")
        c = st.columns([1, 1.5, 1, 1.4])
        l0 = o.num(c[0], "lam", "Penalty λ", 1., 0., 1e4, step=.5, off=au)
        v = vceopt(o, c[1], ("wboot", "boot", "cluster", "robust", "iid"))
        rp = int(o.int(c[2], "reps", "Bootstrap", 60, 20, 5000, step=20, off=v not in ("boot", "wboot")))
        w = o.nums(c[3], "wq", "Weights of the quantiles (empty: equal)", "")
        testopts(o)

    def go_(cb):
        S, y, X = sample(x, yn, xs)
        if len(ts) > 7 and kd == "c" and S.n * len(ts) > 40000:
            raise ModelError("Use at most seven quantiles together with this sample.")
        if w and len(w) != len(ts):
            raise ModelError("Give one weight for each quantile.")
        sc = S.Ti.mean() ** .5 * y.std() / max((lambda e: e.std())(y - np.array([y[S.id == i].mean() for i in range(S.N)])[S.id]), 1e-9) * .5
        g = np.exp(np.linspace(np.log(.02), np.log(20), 14)) * np.sqrt(S.Ti.mean()) / 4
        L = fq.lampath(S, y, X, ts, g, True, ad, cb=lambda q: cb(.35 * q))
        l = L["best"] if au else l0
        F = fq.koenker(S, y, X, xs, ts, l, None if not w else np.array(w) / sum(w), ad, kd == "c", v, rp, cb=lambda q: cb(.35 + .45 * q))
        z = dict(S=S, y=y, X=X, xs=xs, F=F, L=L, l=l, fe=fq.dummies(S, y, X, xs, ts), po=None, pool=fq.pooled(S, y, X, xs, ts))
        return finishrun(x, o, z, lambda q: cb(.8 + .2 * q))
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Penalised unit effects"), r["out"]

    def path(R, z):
        L, F, S = z["L"], z["F"], z["S"]
        R.cards({"Penalty λ": f"{z['l']:.4g}", "Units with an effect different from zero": ", ".join(str(int(a)) for a in np.unique(F.active)), "Units": S.N})
        g = np.log10(L["grid"])
        f = pl.grid(1, 2, ["Information criterion", "Effects different from zero"])
        for c, k in ((1, 1), (2, 2)):
            f.add_scatter(x=g, y=L["ic"][:, k], mode="lines+markers", line=dict(color=CAT[c - 1], width=2), showlegend=False, hovertemplate="%{y:.5g}<extra></extra>", row=1, col=c)
            f.add_vline(x=np.log10(max(z["l"], 1e-9)), line=dict(color="#8a7a5c", dash="dash"), row=1, col=c)
        f.update_xaxes(title_text="Logarithm (base 10) of λ")
        R.fig(pl.finish(f, 330, unified=False), "Choice of the penalty", "Dashed line: the penalty in use.")
        n = z["xs"][:9]
        nc = min(3, len(n))
        nr = int(np.ceil(len(n) / nc))
        f = pl.grid(nr, nc, list(n))
        for j in range(len(n)):
            for i, t in enumerate(F.taus):
                f.add_scatter(x=g, y=L["b"][:, i, j], mode="lines", name=tl(t), legendgroup=tl(t), showlegend=j == 0, line=dict(color=CAT[i % 8], width=2), hovertemplate="%{y:.4g}", row=j // nc + 1, col=j % nc + 1)
        f.update_xaxes(title_text="log₁₀ λ", row=nr)
        R.fig(pl.finish(f, 110 + 260 * nr, True), "Coefficients along the penalty", "Left: unit effects are free. Right: they are zero, which is the pooled regression.")
        f = go.Figure()
        for i in range(S.N):
            f.add_scatter(x=g, y=L["a"][:, i], mode="lines", line=dict(color=CAT[i % 8], width=1), opacity=.55, showlegend=False, hovertemplate=r["ctx"].unit(S.ids[i]) + ": %{y:.3g}<extra></extra>")
        f.update_xaxes(title_text="log₁₀ λ")
        f.update_yaxes(title_text="Unit effect")
        R.fig(pl.finish(f, 380, unified=False), "Unit effects along the penalty")
        side(R, {"Penalised": F, "Effects at each quantile": z["fe"], "No effects": z["pool"]}, "Between two extremes", z["xs"])
    show(o, r, R, z, [("Penalty", path)], eff=True)


# ================================================================ Canay, CRE
CK = {"normal": "Canay two-step", "modified": "Canay, modified", "mundlak": "Correlated effects, unit means (Mundlak)", "compact": "Correlated effects, compact", "dahl": "Correlated effects, all periods (Abrevaya and Dahl)", "pool": "Pooled, no unit effects"}


def page_canay():
    x, o = start("cana", "Canay, correlated effects, pooled", "layers", "Simple estimators that remove or model the unit effect before the quantile regression: the two-step estimator of Canay, correlated random effects, and the pooled regression.",
                 [D("Canay (2011)", "10.1111/j.1368-423X.2011.00349.x"), D("Abrevaya and Dahl (2008)", "10.1198/073500107000000269"), D("Bache, Dahl and Kristensen (2013)", "10.1007/s00181-012-0570-8")], "qregfe, qreg, R: rqpd")
    with box(o):
        yn, xs = pick(o, x, nx=3)
        c = st.columns([1.7, 1.8, 1.3, .8])
        ts = taus(o, c[0])
        m = o.sel(c[1], "m", "Estimator", CK)
        v = vceopt(o, c[2], ("boot", "cluster", "robust") if m in ("normal", "modified") else ("cluster", "robust", "boot"), key="vce" + ("a" if m in ("normal", "modified") else "b"))
        rp = int(o.int(c[3], "reps", "Bootstrap", 100, 20, 5000, step=50, off=v != "boot"))
        testopts(o)

    def go_(cb):
        S, y, X = sample(x, yn, xs)
        a = dict(vce=v, reps=rp, seed=1, cb=lambda q: cb(.6 * q))
        F = fq.pooled(S, y, X, xs, ts, **a) if m == "pool" else fq.canay(S, y, X, xs, ts, m, **a) if m in ("normal", "modified") else fq.cre(S, y, X, xs, ts, m, **a)
        F.label = CK[m]
        z = dict(S=S, y=y, X=X, xs=xs, F=F)
        z["M"] = {CK["normal"]: guard(fq.canay, S, y, X, xs, ts, vce="cluster")[0], CK["mundlak"]: guard(fq.cre, S, y, X, xs, ts, vce="cluster")[0], CK["pool"]: fq.pooled(S, y, X, xs, ts), "Effects at each quantile": fq.dummies(S, y, X, xs, ts)}
        z["mmt"] = guard(qt.mmtests, S, y, X, xs, ts, False, 60) if o.val["po"] else None
        return finishrun(x, o, z, lambda q: cb(.7 + .3 * q), eff=False if m == "pool" else True, est="pool" if m == "pool" else "fe")
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Simple estimators with unit effects"), r["out"]

    def cond(R, z):
        side(R, {k: f for k, f in z["M"].items() if f is not None}, "The simple estimators side by side", z["xs"], "Clustered by unit.")
        a = z["mmt"] and z["mmt"][0]
        if a:
            testtab(R, [q for q in a["rows"] if q["test"].startswith(("Same unit", "Canay"))], "Is one effect for all quantiles enough?", "Canay's estimator needs unit effects that only shift the distribution. 60 bootstrap samples of units.", yes="Not enough", no="Enough")
    if m[:3] in ("mun", "com", "dah"):
        z["F"].alpha = None if z["F"].alpha is None or z["F"].alpha.shape[1] != z["S"].N else z["F"].alpha
    show(o, r, R, z, [("Comparison and condition", cond)])


# ================================================================ common shocks
def page_shocks():
    x, o = start("shok", "Period effects and common shocks", "hub", "Unit and period effects at every quantile, with the analytical and jackknife corrections, and inference that stays valid when all units receive the same shocks.",
                 [AX("Chiang, Galvao, Wei and Wu (2026)", "2611.35144"), AX("Chiang, Galvao and Wei (2026)", "2602.19201"), D("Galvao and Kato (2016)", "10.1016/j.jeconom.2016.01.008")], "xttwfeqr, xtpqcs")
    with box(o):
        yn, xs = pick(o, x, nx=3)
        c = st.columns([1.6, 1.8, 1, 1])
        ts = taus(o, c[0], "0.1 0.25 0.5 0.75 0.9")
        m = o.sel(c[1], "m", "Model", {"abc": "Unit and period effects, analytical correction", "spj": "Unit and period effects, jackknife", "fe": "Unit and period effects, no correction", "cs": "Unit effects, errors robust to common shocks"})
        L = int(o.int(c[2], "lags", "Lags of the common shocks", 0, 0, 12, off=m != "cs"))
        cl = o.tog(c[3], "cl", "Clustered variance", off=m == "cs")
        testopts(o)

    def go_(cb):
        S, y, X = sample(x, yn, xs)
        z = dict(S=S, y=y, X=X, xs=xs)
        W = {k: fq.dummies(S, y, X, xs, ts, k, **({"lags": L} if k == "cs" else {})) for k in ("iid", "robust", "cluster", "two", "cs")}
        if m == "cs":
            z["F"] = W["cs"]
            z["F"].label = "Unit effects, robust to common shocks"
        elif m == "fe" and not S.balanced:                      # the corrections need a balanced panel, the model does not
            F = z["F"] = fq.dummies(S, y, X, xs, ts, "cluster" if cl else "robust", per=True)
            F.gam = F.gamma
            F.U = np.array([y - X @ F.b[i] - F.alpha[i][S.id] - F.gam[i][S.t] for i in range(F.m)])
            F.alpha = F.alpha + F.gam.mean(1)[:, None]
        else:
            z["tw"], z["D"] = fq.twoway(S, y, X, xs, ts, cluster=cl, cb=lambda q: cb(.6 * q))
            z["F"] = z["tw"][m]
            d = z["D"]
            xm = lin.gmean(X, S.id, False)
            z["F"].alpha = np.array([q["alpha"] + q["gamma"].mean() + xm @ (z["tw"]["fe"].b[i] - z["F"].b[i]) for i, q in enumerate(d)])
            z["F"].U = np.array([q["e"] for q in d])
            z["F"].gam = np.array([q["gamma"] for q in d])
        z["W"] = W
        return finishrun(x, o, z, lambda q: cb(.6 + .4 * q))
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Common shocks at the quantiles"), r["out"]

    def more(R, z):
        S = z["S"]
        if "tw" in z:
            side(R, {f.label: f for f in z["tw"].values()}, "Corrections of the two-way model", z["xs"])
            R.table(pd.DataFrame([[tl(d["tau"]), n, d["BT"][j], d["DN"][j]] for d in z["D"] for j, n in enumerate(z["xs"])], columns=["Quantile", "Regressor", "Bias from the unit effects", "Bias from the period effects"]), "Estimated biases")
        if getattr(z["F"], "gam", None) is not None:
            G = z["F"].gam
            t = [r["ctx"].tlab(v) for v in sorted(set(S.tt))]
            R.fig(pl.lines(t, [g - g.mean() for g in G], [tl(q) for q in z["F"].taus], "Period effect, mean removed", "", zero=True), "Period effects at each quantile", "They show the common shocks: apart, the lines mean shocks that stretch the distribution.")
        nm = {"iid": "Independent observations", "robust": "Robust to heteroskedasticity", "cluster": "Clustered by unit", "two": "Clustered by unit and period", "cs": "Robust to common shocks"}
        rows = [[n, nm[k]] + list(F.se[:, j]) for j, n in enumerate(z["xs"]) for k, F in z["W"].items()]
        R.table(pd.DataFrame(rows, columns=["Regressor", "Standard errors"] + [tl(t) for t in z["F"].taus]), "The same model with other standard errors", "Unit effects at each quantile. Errors robust to common shocks that are much larger than the clustered ones reveal dependence between the units.")
        f = pl.grid(1, min(3, len(z["xs"])), list(z["xs"][:3]))
        for j, n in enumerate(z["xs"][:3]):
            for i, (k, F) in enumerate(z["W"].items()):
                f.add_scatter(x=F.taus, y=F.se[:, j], mode="lines+markers", name=nm[k], legendgroup=k, showlegend=j == 0, line=dict(color=CAT[i], width=2), hovertemplate="%{y:.4g}", row=1, col=j + 1)
        f.update_xaxes(title_text="Quantile")
        f.update_yaxes(rangemode="tozero")
        R.fig(pl.finish(f, 380, True), "Standard errors over the quantiles")
    show(o, r, R, z, [("Shocks and corrections", more)])


# ================================================================ non-additive effects
def page_powell():
    x, o = start("powl", "Non-additive effects (Powell)", "blur_on", "The unit effect stays inside the disturbance, so the coefficients describe the whole distribution of the outcome, not the distribution around each unit's own level. With instruments and MCMC.",
                 [D("Powell (2022)", "10.1007/s00181-022-02216-6")], "qregpd")
    with box(o):
        yn, xs = pick(o, x, nx=2, mx=6)
        c = st.columns([1.5, 1.6, 1, 1])
        ts = taus(o, c[0], "0.25 0.5 0.75")
        z_ = o.multi(c[1], "z", "Instruments (empty: the regressors)", [v for v in x.vars if v != yn], help="List every exogenous variable: the exogenous regressors too.")
        per = o.tog(c[2], "per", "Period effects", True)
        mc = o.tog(c[3], "mc", "MCMC", False, help="Adaptive Metropolis draws of the quasi-posterior; useful when the simplex search depends on its start.")
        if mc:
            c = st.columns(2)
            nd, nb = int(o.int(c[0], "nd", "Draws", 3000, 500, 100000, step=500)), int(o.int(c[1], "nb", "Burn-in", 1500, 100, 50000, step=500))
        testopts(o)

    def go_(cb):
        S, y, X = sample(x, yn, xs) if not z_ else (lambda S: (S, S.y(yn), S.X(xs)))(__import__("engine.lin", fromlist=["Sample"]).Sample(x.df, list(dict.fromkeys([yn] + xs + z_)), True))
        F, O = qiv.powell(S, y, X, xs, ts, S.X(z_) if z_ else None, per, nd if mc else 0, nb if mc else 0, cb=lambda q: cb(.7 * q))
        z = dict(S=S, y=y, X=X, xs=xs, F=F, O=O, fe=fq.dummies(S, y, X, xs, ts), pool=fq.pooled(S, y, X, xs, ts))
        F.c0 = np.array([np.median(d["gamma"]) for d in O])
        return finishrun(x, o, z, lambda q: cb(.7 + .3 * q), eff=False, est="pool", inf=False)
    r = run(o, go_, "Estimate", "The search over the coefficients can take up to a minute.")
    if not r:
        return
    R, z = report(o, r, "Non-additive unit effects"), r["out"]

    def det(R, z):
        O, F = z["O"], z["F"]
        side(R, {"Non-additive effects": F, "Unit effects at each quantile": z["fe"], "Pooled": z["pool"]}, "Against additive effects", z["xs"], "Additive effects describe deviations from the unit's own level, so the coefficients answer another question.")
        if O[0]["df"] > 0:
            from scipy.stats import chi2
            testtab(R, [qt.row(tl(d["tau"]), d["J"], f"χ²({d['df']})", chi2.sf(d["J"], d["df"]), "The instruments are valid") for d in O], "Test of the overidentifying restrictions")
        if o.val["per"]:
            t = [r["ctx"].tlab(v) for v in sorted(set(z["S"].tt))]
            R.fig(pl.lines(t, [d["gamma"] for d in O], [tl(d["tau"]) for d in O], "Period effect", ""), "Period effects at each quantile")
        if "draws" in O[0]:
            i = st.selectbox("Chain at quantile", range(len(O)), format_func=lambda i: tl(O[i]["tau"]), key=o.k("ch"), persist_state=P)
            d = O[i]
            R.table(pd.DataFrame([[n, d["b"][j], d["bmode"][j]] + [m[k] for k in m if k != "acf"] for j, (n, m) in enumerate(zip(z["xs"], d["diag"]))], columns=["Regressor", "Posterior mean", "Best point"] + [{"ess": "Effective draws", "geweke": "Geweke z", "rhat": "Split R̂"}.get(k, k) for k in d["diag"][0] if k != "acf"]),
                    "Convergence of the chain", f"Share of accepted draws {d['acc']:.2f}. |z| below 2 and R̂ below 1.05 are good signs.")
            f = pl.grid(2, min(3, len(z["xs"])), [f"{n}: chain" for n in z["xs"][:3]] + [f"{n}: distribution" for n in z["xs"][:3]])
            for j in range(min(3, len(z["xs"]))):
                q = d["draws"][:, j]
                f.add_scatter(y=q[::max(1, len(q) // 1500)], mode="lines", line=dict(color=CAT[j], width=1), showlegend=False, row=1, col=j + 1)
                f.add_histogram(x=q, marker_color=CAT[j], nbinsx=40, showlegend=False, row=2, col=j + 1)
            R.fig(pl.finish(f, 520, unified=False), f"Draws at {tl(d['tau'])}")
    show(o, r, R, z, [("Details", det)])


# ================================================================ AR errors
def page_ar():
    x, o = start("qar", "Autoregressive errors", "timeline", "Quantile regression whose errors follow an autoregression at the same quantile, with or without unit effects and with panel-corrected standard errors.",
                 [AX("Linden (2026)", "2612.22660"), D("Beck and Katz (1995)", "10.2307/2082979")], "xtqregark")
    with box(o):
        yn, xs = pick(o, x, nx=3)
        c = st.columns([1.7, .8, 1.2, 1.4])
        ts = taus(o, c[0], "0.1 0.25 0.5 0.75 0.9")
        p = int(o.int(c[1], "p", "AR order", 1, 1, 4))
        fe = o.sel(c[2], "fe", "Unit effects", {"no": "None", "fe": "At each quantile"}) == "fe"
        v = o.sel(c[3], "vce", "Standard errors", {"cluster": "Clustered by unit", "cs": "Panel-corrected (common shocks)", "robust": "Robust to heteroskedasticity", "iid": "Independent observations"})
        testopts(o)

    def go_(cb):
        S, y, X = sample(x, yn, xs)
        F, O = qm.arq(S, y, X, xs, ts, p, fe, v, cb=lambda q: cb(.5 * q))
        z = dict(S=S, y=y, X=X, xs=xs, F=F, O=O, st=fq.dummies(S, y, X, xs, ts) if fe else fq.pooled(S, y, X, xs, ts), sel=[])
        F.alpha = np.array([q["alpha"] for q in O]) if fe else None
        c0 = O[0]["rows"]
        for k in range(1, 5):
            g, e = guard(qm.arq, S, y, X, xs, [.5], k, fe)
            if g:
                n = len(g[1][0]["u"])
                z["sel"].append([k, n, np.log(g[1][0]["loss"] / n) + (len(xs) + k + 1) * np.log(n) / (2 * n)])
        return finishrun(x, o, z, lambda q: cb(.5 + .5 * q), eff=fe, est="fe" if fe else "pool")
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Quantile regression with autoregressive errors"), r["out"]

    def det(R, z):
        F, O, S = z["F"], z["O"], z["S"]
        T, p = F.taus, len(O[0]["phi"])
        R.fig(pl.panels(T, [np.array([q["phi"][j] for q in O]) for j in range(p)], [f"AR({j + 1})" for j in range(p)], "Coefficient", "Quantile", [((F.b - 1.96 * F.se)[:, F.names.index(f"AR({j + 1})")], (F.b + 1.96 * F.se)[:, F.names.index(f"AR({j + 1})")]) for j in range(p)]), "Persistence of the errors over the quantiles", "Bands: 95%.")
        rows = []
        for i, q in enumerate(O):
            e, u, c = q["e"], np.full(S.n, np.nan), q["rows"]
            u[c] = q["u"]
            j = S.lagrow(1)
            g = j >= 0
            r0 = np.corrcoef(np.sign(e[g]), np.sign(e[j[g]]))[0, 1]
            g &= np.isfinite(u) & np.isfinite(np.where(j >= 0, u[j], np.nan))
            rows.append([tl(q["tau"]), q["root"], r0, np.corrcoef(np.sign(u[g]), np.sign(u[j[g]]))[0, 1], 1 - q["loss"] / rho0(z, i, S, c)])
        R.table(pd.DataFrame(rows, columns=["Quantile", "Largest root", "Autocorrelation of the signs, errors", "Autocorrelation of the signs, innovations", "Gain in check loss"]), "What the autoregression removes", "A root below one is stable. The innovations should have an autocorrelation near zero.")
        side(R, {"AR errors": F, "Without AR errors": z["st"]}, "With and without autoregressive errors", z["xs"])
        if z["sel"]:
            a = pd.DataFrame(z["sel"], columns=["AR order", "Observations", "Criterion"])
            a["Chosen"] = ["yes" if i == a.Criterion.idxmin() else "" for i in range(len(a))]
            R.table(a, "Order of the autoregression at the median", "Schwarz criterion on the check loss.")

    def rho0(z, i, S, c):
        from engine.ipm import rho
        F = z["st"]
        e = F.U[i][c]
        return rho(e, float(F.taus[i])).sum()
    show(o, r, R, z, [("Autoregression", det)])


# ================================================================ other losses
def page_expect():
    x, o = start("expc", "Expectiles and M-quantiles", "show_chart", "Asymmetric least squares and the asymmetric Huber loss with fixed effects. They use the size of the deviations, not only their sign, and are smooth in the data.",
                 [D("Newey and Powell (1987)", "10.2307/1911031"), D("Breckling and Chambers (1988)", "10.1093/biomet/75.4.761"), D("Danilevicz, Reisen and Bondon (2024)", "10.1007/s11222-024-10396-7")], "R: pqrfe")
    with box(o):
        yn, xs = pick(o, x, nx=3)
        c = st.columns([1.7, 1.3, .9, 1, 1.4])
        ts = taus(o, c[0])
        m = o.sel(c[1], "m", "Loss", {"expectile": "Expectiles", "huber": "M-quantiles, Huber"})
        k = o.num(c[2], "c", "Huber constant", 1.345, .1, 10., step=.1, off=m != "huber")
        fe = o.sel(c[3], "fe", "Effects", {"fe": "Unit", "no": "None"}) == "fe"
        v = o.sel(c[4], "vce", "Standard errors", {"cluster": "Clustered by unit", "robust": "Robust to heteroskedasticity", "boot": "Bootstrap of units"})
        testopts(o)

    def go_(cb):
        S, y, X = sample(x, yn, xs)
        F = qm.mquant(S, y, X, xs, ts, m, k, v, 100, 1, not fe, lambda q: cb(.5 * q))
        F.alpha = F.alpha if fe else None
        z = dict(S=S, y=y, X=X, xs=xs, F=F, q=fq.dummies(S, y, X, xs, ts) if fe else fq.pooled(S, y, X, xs, ts))
        z["o"] = {n: qm.mquant(S, y, X, xs, ts, n, k, "cluster", pooled=not fe) for n in ("expectile", "huber")}
        return finishrun(x, o, z, cb, post=False)
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Expectiles and M-quantiles"), r["out"]

    def det(R, z):
        side(R, {"Expectiles": z["o"]["expectile"], "M-quantiles": z["o"]["huber"], "Quantiles": z["q"]}, "Three ways to look beyond the mean", z["xs"], "The levels are not the same: the expectile of order τ is usually closer to the mean than the quantile of order τ.")
        F = z["F"]
        s = np.array([(u < 0).mean() for u in F.U])
        R.fig(pl.lines(F.taus, [s, F.taus], ["Share of the data below the fit", "45 degree line"], "Share", "Order of the expectile or M-quantile", markers=True), "Which quantile does each order correspond to?")
        w = np.array([np.where(u < 0, 1 - t, t) for u, t in zip(F.U, F.taus)])
        from engine.base import cd
        rows = []
        S = z["S"]
        for i, t in enumerate(F.taus):
            e = w[i] * F.U[i]
            j = S.lagrow(1)
            g = j >= 0
            M = np.full((S.T, S.N), np.nan)
            M[S.t, S.id] = F.U[i]
            c = cd(M)
            rows.append([tl(t), np.corrcoef(e[g], e[j[g]])[0, 1], c[0], c[1], c[2]])
        R.table(pd.DataFrame(rows, columns=["Order", "Autocorrelation of the scores", "Pesaran CD", "p-value", "Mean correlation between units"]), "Residual checks", "Serial correlation asks for clustered errors, dependence for period effects.")
    show(o, r, R, z, [("Against quantiles, checks", det)])


# ================================================================ mixed effects and mixtures
def page_mixed():
    x, o = start("mixd", "Random effects and latent groups", "scatter_plot", "Quantile mixed models with random intercepts and slopes, and finite mixtures: units that belong to hidden groups, or that move between hidden states over time.",
                 [D("Geraci and Bottai (2014)", "10.1007/s11222-013-9381-9"), D("Alfò, Salvati and Ranalli (2017)", "10.1007/s11222-016-9638-1"), D("Farcomeni (2012)", "10.1007/s11222-010-9213-0")], "R: lqmm, lqmix, qrLMM")
    with box(o):
        yn, xs = pick(o, x, nx=2)
        c = st.columns([1.6, 1.8, 1.3, 1])
        ts = taus(o, c[0], "0.25 0.5 0.75")
        m = o.sel(c[1], "m", "Model", {"mm": "Mixed effects, random intercept", "ms": "Mixed effects, random intercept and slope", "tc": "Groups of units, fixed over time", "tv": "Hidden states that change over time"})
        if m in ("mm", "ms"):
            s = o.sel(c[2], "s", "Random slope of", xs, off=m != "ms")
            k = o.sel(c[3], "k", "Random effects", {"normal": "Normal", "laplace": "Laplace"})
            c = st.columns(3)
            nq = int(o.int(c[0], "nq", "Quadrature points", 9, 3, 25, step=2))
            rp = int(o.int(c[1], "reps", "Bootstrap of units", 30, 10, 1000, step=10))
        else:
            G = o.sel(c[2], "G", "Number of groups", {0: "By the criterion, up to 5"} | {i: str(i) for i in range(2, 7)})
            rp = int(o.int(c[3], "reps", "Bootstrap of units", 30, 10, 1000, step=10))
        testopts(o)

    def go_(cb):
        S, y, X = sample(x, yn, xs)
        z = dict(S=S, y=y, X=X, xs=xs, m=m)
        if m in ("mm", "ms"):
            F, z["O"] = qm.lqmm(S, y, X, xs, ts, xs.index(s) if m == "ms" else None, nq, k, rp, cb=lambda q: cb(.8 * q))
        else:
            from engine.feqr import Draw, qdiag
            z["O"], z["ic"], B, V = [], [], [], []
            rg = np.random.default_rng(1)
            ru = np.split(np.arange(S.n), np.cumsum(S.Ti)[:-1])
            for i, q in enumerate(ts):
                C = {g: qm.lqmix(S, y, X, xs, q, g, m, 4 if m == "tc" else 3) for g in (range(1, 6) if not G else [G])}
                z["ic"] += [[tl(q), g, a["ll"], a["npar"], a["aic"], a["bic"]] for g, a in C.items()]
                b = min(C.values(), key=lambda a: a["bic"])
                D_ = []
                for w in range(rp):
                    u = [ru[j] for j in rg.integers(0, S.N, S.N)]
                    ix = np.concatenate(u)
                    a = guard(qm.lqmix, Draw(np.repeat(np.arange(S.N), [len(v) for v in u]), S.t[ix]), y[ix], X[ix], xs, q, b["G"], m, 1)[0]
                    if a:
                        D_.append(a["b"])
                    cb((i + (w + 1) / rp) / len(ts) * .8)
                z["O"].append(b), B.append(b["b"]), V.append(np.cov(np.array(D_).T).reshape(len(xs), len(xs)))
            F = qdiag(xs, ts, np.array(B), V, S, "Latent groups" if m == "tc" else "Hidden Markov states", "Bootstrap of units")
            F.U = np.array([a["e"] for a in z["O"]])
            F.alpha = np.array([a["p"] @ a["a"] if m == "tc" else np.array([(a["P"] @ a["a"])[S.id == j].mean() for j in range(S.N)]) for a in z["O"]])
        z["F"], z["fe"] = F, fq.dummies(S, y, X, xs, ts)
        return finishrun(x, o, z, lambda q: cb(.8 + .2 * q), eff=False, est="pool", inf=False)
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Random effects and latent groups"), r["out"]

    def mixed(R, z):
        O = z["O"]
        two = len(O[0]["sd"]) > 1
        R.table(pd.DataFrame([[tl(a["tau"]), a["scale"], a["sd"][0], a["sdse"][0]] + ([a["sd"][1], a["sdse"][1]] if two else []) + [a["icc"], a["ll"], a["aic"], a["bic"]] for a in O],
                             columns=["Quantile", "Scale of the error", "S.d. of the intercepts", "Std. error"] + (["S.d. of the slopes", "Std. error "] if two else []) + ["Intraclass correlation", "Log-likelihood", "AIC", "BIC"]), "Variance components",
                "The error follows the asymmetric Laplace law, a working likelihood. The intraclass correlation is the share of the unit effect in the total variance.")
        side(R, {"Mixed effects": z["F"], "Unit effects at each quantile": z["fe"]}, "Random against fixed effects", z["xs"], "Large differences mean that the effects are related to the regressors, and random effects are not valid.")
        rows = []
        for i, t in enumerate(z["F"].taus):
            j = [z["F"].names.index(n) for n in z["xs"]]
            d = z["fe"].b[i] - z["F"].b[i, j]
            p = len(j)
            V = z["fe"].V[i * p:(i + 1) * p, i * p:(i + 1) * p] - z["F"].V[np.ix_(np.array(j) + i * z["F"].k, np.array(j) + i * z["F"].k)]
            w = float(d @ np.linalg.pinv(V, hermitian=True) @ d)
            from scipy.stats import chi2
            rows.append(qt.row(tl(t), max(w, 0), f"χ²({p})", chi2.sf(max(w, 0), p), "Effects unrelated to the regressors", "variance difference not positive" if np.linalg.eigvalsh(V).min() < 0 else ""))
        testtab(R, rows, "Hausman type comparison", "An indication only: with a covariance difference that is not positive, rely on the Mundlak test of the first tab group.", yes="Fixed effects", no="Random effects")

    def mix(R, z):
        O, S = z["O"], z["S"]
        x_ = r["ctx"]
        R.table(pd.DataFrame(z["ic"], columns=["Quantile", "Groups", "Log-likelihood", "Parameters", "AIC", "BIC"]), "Number of groups", "The lowest BIC decides.")
        R.table(pd.DataFrame([[tl(a["tau"]), g + 1, a["a"][g], 100 * a["pi"][g], int((a["p"].argmax(1) == g).sum()) if a["p"] is not None else 100 * float((a["state"] == g).mean())] for a in O for g in range(a["G"])], columns=["Quantile", "Group", "Intercept", "Probability, %", "Units" if m0 == "tc" else "Share of the observations, %"]), "The groups" if m0 == "tc" else "The hidden states")
        i = st.selectbox("Quantile of the groups", range(len(O)), len(O) // 2, format_func=lambda i: tl(O[i]["tau"]), key=o.k("gq"), persist_state=P)
        a = O[i]
        un = [x_.unit(u) for u in S.ids]
        gn = [f"Group {g + 1}" if m0 == "tc" else f"State {g + 1}" for g in range(a["G"])]
        if m0 == "tc":
            od = np.lexsort((-a["p"].max(1), a["p"].argmax(1)))
            R.fig(pl.heat(a["p"][od].T, [un[j] for j in od], gn, "Probability", 0, 1, text=False, height=260), "Probability of each group, unit by unit")
            R.table(pd.DataFrame({x_.idv: un, "Group": a["p"].argmax(1) + 1, "Probability": a["p"].max(1)}), "Group of each unit")
        else:
            if a["G"] > 1:
                R.table(pd.DataFrame(a["Q"], columns=[f"To {g}" for g in gn]).assign(**{"From": gn})[["From"] + [f"To {g}" for g in gn]], "Transition probabilities")
                R.fig(pl.heat(a["Q"], gn, gn, "Probability", 0, 1, xtitle="Next period", ytitle="This period"), "Transitions between the states")
            W = np.full((S.N, S.T), np.nan)
            W[S.id, S.t] = a["state"] + 1
            R.fig(pl.heat(W, [x_.tlab(t) for t in sorted(set(S.tt))], un, "State", 1, max(a["G"], 2), text=False, height=max(340, min(900, 13 * S.N + 120))), "Most likely state of each unit and period")
        side(R, {"Latent groups": z["F"], "Unit effects at each quantile": z["fe"]}, "Against fixed effects", z["xs"])
    m0 = z["m"]
    if m0 in ("tc", "tv"):
        z["F"].alpha = z["F"].alpha
    show(o, r, R, z, [("Variance components", mixed) if m0 in ("mm", "ms") else ("Groups", mix)])


# ================================================================ minimum distance and unit slopes
def page_md():
    x, o = start("mdqr", "Minimum distance", "straighten", "A quantile regression inside every unit, then the fitted values on the regressors within units, between units or by random effects. Effects of variables that never change over time can be estimated too.",
                 [D("Melly and Pons (2026)", "10.2139/ssrn.6255272"), D("Galvao and Wang (2015)", "10.1016/j.jmva.2014.08.007")], "mdqr, xtmdqr")
    with box(o):
        yn, xs = pick(o, x, nx=2, xlab="Regressors that change over time")
        cst = [v for v in x.vars if v not in [yn] + xs and x.unit_const(v)]
        c = st.columns([1.7, 1.6, 1.6])
        ts = taus(o, c[0])
        m = o.sel(c[1], "m", "Second step", {"fe": "Within units", "gw": "Efficient, Galvao and Wang", "be": "Between units", "re": "Random effects", "ht": "Hausman-Taylor", "ols": "Pooled"})
        w = o.multi(c[2], "w", "Variables constant over time", cst) if m in ("be", "re", "ht", "ols") else []
        en = o.multi(st, "en", "Regressors related to the unit effects", xs + w, xs[-1:], help="The others serve as instruments through their unit means. At least as many of them as related variables that never change over time.") if m == "ht" else []
        testopts(o)

    def go_(cb):
        from engine.lin import Sample
        S = Sample(x.df, [yn] + xs + w, True)
        y, X, W = S.y(yn), S.X(xs), S.X(w) if w else None
        F, O = qm.mdqr(S, y, X, xs, ts, m, W, w, cb=lambda q: cb(.5 * q), endog=en)
        z = dict(S=S, y=y, X=X, xs=xs, F=F, O=O, al={k: guard(qm.mdqr, S, y, X, xs, ts, k, W if k != "fe" else None, w, endog=en)[0] for k in ("fe", "gw", "be", "re", "ols") + (("ht",) if m == "ht" else ())}, fe=fq.dummies(S, y, X, xs, ts))
        F.U = shiftU(S, y, X, F.b[:, [F.names.index(n) for n in xs]], ts)
        return finishrun(x, o, z, cb, inf=False)
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Minimum distance quantile regression"), r["out"]

    def det(R, z):
        side(R, {a[0].label: a[0] for a in z["al"].values() if a} | {"Unit effects, one step": z["fe"]}, "Within, between and pooled effects", z["xs"], "Within and between effects that differ mean that the unit effects are related to the regressors.")
        g = z["al"]["gw"]
        if g:
            from scipy.stats import chi2
            testtab(R, [qt.row(tl(a["tau"]), a["hom"], f"χ²({a['df']})", chi2.sf(a["hom"], a["df"]), "All units have the same slopes") for a in g[1]], "Homogeneity of the slopes", "Weighted distance between the unit slopes and their average.", yes="Slopes differ", no="Same slopes")
        if m == "ht" and z["O"][0]["J"][1]:
            from scipy.stats import chi2
            testtab(R, [qt.row(tl(a["tau"]), a["J"][0], f"χ²({a['J'][1]})", chi2.sf(*a["J"]), "The instruments are valid") for a in z["O"]], "Hausman-Taylor instruments", "Test of overidentifying restrictions (Hansen J), clustered by unit. Rejecting means that a regressor taken as unrelated to the unit effects is related to them.", yes="Not valid", no="Valid")
        O = z["O"]
        i = st.selectbox("Quantile of the first step", range(len(O)), len(O) // 2, format_func=lambda i: tl(O[i]["tau"]), key=o.k("fs"), persist_state=P)
        un = [z["S"].ids[j] for j in z["F"].used]
        j = [z["F"].names.index(n) for n in z["xs"]]
        unit_tab(o, R, r["ctx"], un, list(z["xs"]) + ["Constant"], O[i]["bi"], None, np.r_[z["F"].b[i, j], np.nan], np.r_[z["F"].se[i, j], np.nan], f"First step: regressions unit by unit, {tl(O[i]['tau'])}")
    z["F"].joint = False
    show(o, r, R, z, [("First and second step", det)])


def page_het():
    x, o = start("hetq", "Quantiles of the unit slopes", "groups", "Every unit has its own coefficients. What do the low, middle and high quantiles of these coefficients over the units look like, and are they different from zero?",
                 [AX("Galvao, Hounyo and Lin (2026)", "2605.01923"), D("Galvao, Juhl, Montes-Rojas and Olmo (2018)", "10.1093/jjfinec/nbx016")], "xtheteroquant")
    with box(o):
        yn, xs = pick(o, x, nx=2)
        c = st.columns([1.7, 1.6, 1, 1])
        ts = taus(o, c[0])
        m = o.sel(c[1], "m", "First step, in each unit", {"ols": "Least squares", "q": "Quantile regression"})
        f0 = o.num(c[2], "q0", "Quantile of the first step", .5, .05, .95, step=.05, off=m == "ols")
        rp = int(o.int(c[3], "reps", "Bootstrap", 200, 50, 5000, step=50))
        testopts(o)

    def go_(cb):
        S, y, X = sample(x, yn, xs)
        F, O = qm.hetq(S, y, X, xs, ts, rp, first=None if m == "ols" else f0, cb=lambda q: cb(.8 * q))
        z = dict(S=S, y=y, X=X, xs=xs, F=F, O=O)
        z["ut"] = [.25, .5, .75] if m == "ols" else [f0]
        if o.val["po"]:
            z["po"] = after(S, y, X, xs, unitwise(S, y, X, z["ut"]), z["ut"])
        return finishrun(x, o, z, cb, post=False)
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Distribution of the unit slopes"), r["out"]
    F, O, S = z["F"], z["O"], z["S"]
    groupcards(R, S, extra={"Units used": F.N, "√T, N, T^1.5": f"{np.sqrt(O['T']):.0f}, {F.N}, {O['T'] ** 1.5:.0f}"})
    if not np.sqrt(O["T"]) < F.N < O["T"] ** 1.5:
        R.note("The theory asks for √T < N < T^1.5. Read the intervals with caution.", "warning")
    t = st.tabs(["Quantiles of the slopes", "Units", "After the model", "Before the model"], key=o.k("tabs"))
    with t[0]:
        nm = F.names
        rows = []
        for j, n in enumerate(nm):
            for i, q in enumerate(F.taus):
                rows.append([n, tl(q), F.b[i, j], F.se[i, j], f"[{cell(O['cs'][0][i, j], 3)}, {cell(O['cs'][1][i, j], 3)}]", O["sd"][i, j], f"[{cell(O['cd'][0][i, j], 3)}, {cell(O['cd'][1][i, j], 3)}]"])
        R.table(pd.DataFrame(rows, columns=["Coefficient", "Quantile over the units", "Estimate", "S.e., random units", "95% interval", "S.e., given units", "95% interval "]), "Quantiles of the unit coefficients",
                "Random units: the units are a sample of a larger population. Given units: only these units matter.")
        nc = min(3, len(nm))
        nr = int(np.ceil(len(nm) / nc))
        f = pl.grid(nr, nc, nm)
        for j in range(len(nm)):
            a, b = j // nc + 1, j % nc + 1
            pl.band(f, F.taus, O["cs"][0][:, j], O["cs"][1][:, j], CAT[0], "Random units", a, b, j == 0, "s")
            pl.band(f, F.taus, O["cd"][0][:, j], O["cd"][1][:, j], CAT[1], "Given units", a, b, j == 0, "d")
            f.add_scatter(x=F.taus, y=F.b[:, j], mode="lines+markers", line=dict(color=pl.main()[0], width=2.2), showlegend=False, hovertemplate="%{y:.4g}<extra></extra>", row=a, col=b)
            f.add_hline(y=O["mg"][j], line=dict(color="#6f624c", dash="dash", width=1.4), row=a, col=b)
        f.update_xaxes(title_text="Quantile over the units", row=nr)
        R.fig(pl.finish(f, 110 + 270 * nr, True), "Distribution of the slopes over the units", "Bands: 95%. Dashed line: mean group estimate.")
        R.table(pd.DataFrame({"Coefficient": nm, "Mean group": O["mg"], "Std. error": O["mgse"], "Share of units above zero, %": 100 * (O["th"] > 0).mean(0), "Interquartile range": np.subtract(*np.percentile(O["th"], [75, 25], axis=0))}), "Mean and spread of the unit coefficients")
        R.fig(pl.hists([O["th"][:, j] for j in range(len(nm))], nm, "Unit coefficient"), "Histograms of the unit coefficients")
    with t[1]:
        unit_tab(o, R, r["ctx"], [S.ids[i] for i in O["ids"]], nm, O["th"], None, O["mg"], O["mgse"])
    with t[2]:
        st.caption("Residuals of one quantile regression in each unit.")
        aftertab(o, R, r["ctx"], S, z.get("po"), z["xs"])
    with t[3]:
        pretab(R, z.get("pre"))
    R.export()


# ================================================================ unconditional quantiles
def page_rif():
    x, o = start("rifq", "Unconditional quantiles (RIF)", "equalizer", "What a small rise of a regressor for everybody does to the quantiles of the outcome in the whole population, with unit and period effects.",
                 [D("Firpo, Fortin and Lemieux (2009)", "10.3982/ECTA6822")], "xtrifreg")
    with box(o):
        yn, xs = pick(o, x, nx=3)
        c = st.columns([1.7, 1.3, 1.4, .9])
        ts = taus(o, c[0])
        per = o.sel(c[1], "eff", "Effects", {"id": "Unit", "two": "Unit and period"}) == "two"
        v = o.sel(c[2], "vce", "Standard errors", {"boot": "Bootstrap of units", "cluster": "Clustered by unit", "robust": "Robust to heteroskedasticity", "two": "Clustered by unit and period"})
        rp = int(o.int(c[3], "reps", "Bootstrap", 200, 20, 5000, step=50, off=v != "boot"))
        testopts(o)

    def go_(cb):
        S, y, X = sample(x, yn, xs)
        F = qm.rif(S, y, X, xs, ts, per, v if v != "boot" else "cluster", rp if v == "boot" else 0, cb=lambda q: cb(.7 * q))
        F.vlab = "Bootstrap of units" if v == "boot" else fq.VCE[F.vlab]
        z = dict(S=S, y=y, X=X, xs=xs, F=F, c=fq.dummies(S, y, X, xs, ts))
        if o.val["po"]:
            z["po"] = guard(qm.rifpost, S, y, X, F, per)
        return finishrun(x, o, z, cb, post=False)
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Unconditional quantile regression"), r["out"]
    S, F = z["S"], z["F"]
    groupcards(R, S)
    t = st.tabs(["Coefficients", "Conditional and unconditional", "Over the quantiles", "After the model", "Before the model"], key=o.k("tabs"))
    with t[0]:
        coeftab(R, F, f"Effects on the unconditional quantiles of {yn if yn == r['val']['y'] else r['val']['y']}", "The influence function depends on the density of the outcome at the quantile; the bootstrap takes this into account.")
        process(R, F)
        R.table(pd.DataFrame({"Quantile": F.taus, "Value of the outcome": F.q, "Density": F.f, "Within R²": F.R1}), "The outcome at each quantile")
        f = go.Figure()
        from scipy.stats import gaussian_kde
        g = np.linspace(z["y"].min(), z["y"].max(), 240)
        f.add_scatter(x=g, y=gaussian_kde(z["y"])(g), mode="lines", line=dict(color=CAT[0], width=2.4), fill="tozeroy", fillcolor=pl.rgba(CAT[0], .15), showlegend=False)
        for q, t_ in zip(F.q, F.taus):
            f.add_vline(x=q, line=dict(color="#8a7a5c", dash="dot", width=1), annotation_text=f"{t_:g}", annotation_position="top")
        R.fig(pl.finish(f, 330, unified=False), "Distribution of the outcome and the chosen quantiles")
        k = z["xs"].index(st.selectbox("Shift the distribution with", z["xs"], key=o.k("sh"), persist_state=P))
        d = z["X"][:, k].std() * .5
        f = go.Figure()
        f.add_bar(x=[f"{a:g}" for a in F.taus], y=F.b[:, k] * d, marker_color=[CAT[1] if v < 0 else CAT[4] for v in F.b[:, k]], showlegend=False)
        f.update_xaxes(title_text="Quantile")
        R.fig(pl.finish(f, 320, unified=False), f"Change of the quantiles after a rise of {z['xs'][k]} by half a standard deviation")
    with t[1]:
        side(R, {"Unconditional": F, "Conditional, unit effects": z["c"]}, "Two different questions", z["xs"], "Conditional: effect on the spread around the level of each unit. Unconditional: effect on the overall distribution, which policy usually cares about.")
    with t[2]:
        from .qcom import shape_tab
        shape_tab(o, R, F, S, z["y"], z["X"], z["xs"], None)
    with t[3]:
        a = z.get("po")
        if a and a[0]:
            R.table(pd.DataFrame(a[0], columns=["Quantile", "Functional form, F", "p-value", "Serial correlation, z", "p-value ", "Mean correlation over time", "Pesaran CD", "p-value  ", "Fitted shares outside 0 to 1, %"]), "Checks after the model",
                    "Functional form: squares and cubes of the fitted values, clustered by unit. Serial correlation: reject and only clustered or bootstrap errors are valid. CD: reject and period effects are useful. A large share outside 0 to 1 means that the linear form is strained at this quantile.")
            R.fig(pl.lines(F.taus, [[q[2] for q in a[0]], [q[4] for q in a[0]], [q[7] for q in a[0]]], ["Functional form", "Serial correlation", "Dependence between units"], "p-value", "Quantile", markers=True), "p-values of the checks over the quantiles")
        elif a:
            st.warning(a[1])
        else:
            st.info("The tests after the model are switched off.")
    with t[4]:
        pretab(R, z.get("pre"))
    R.export()


# ================================================================ instruments
IVM = {"iv": "Inverse quantile regression", "ivmj": "Inverse quantile regression, modified jackknife", "ivspj": "Inverse quantile regression, split-panel jackknife", "hl": "Penalised effects (Harding and Lamarche 2009)", "gmm2": "Smoothed GMM, two steps", "gmm1": "Smoothed GMM, one step", "mm": "Smoothed method of moments"}


def ivdet(o, r):
    def f_(R, z):
        O, F, S = z["O"], z["F"], z["S"]
        b = z["b2"]
        nm = z["dn"] + z["xn"]
        compare(R, {"2SLS, mean": (nm, b["b"], b["se"])} | {tl(t): (F.names, F.b[i], F.se[i]) for i, t in enumerate(F.taus)}, "Instrumental variables at the mean and at the quantiles")
        R.table(pd.DataFrame([[n, f, "strong" if f > 104.7 else "enough by the usual rule" if f > 10 else "weak"] for n, f in zip(z["dn"], b["F"])], columns=["Endogenous regressor", "First stage F", "Strength"]), "Strength of the instruments", "Rule of thumb 10; Lee et al. (2022) ask for 104.7 with one instrument.")
        side(R, {"With instruments": F, "Without instruments": z["ex"]}, "Does endogeneity matter?", nm)
        testtab(R, z["hau"], "Exogeneity at each quantile", "The first stage residual is added to the quantile regression. Rejecting means that the regressor is endogenous there. Clustered by unit.", yes="Endogenous", no="Exogenous")
        if "J" in O[0]:
            g = [d for d in O if np.isfinite(d["J"])]
            if g:
                testtab(R, [qt.row(tl(d["tau"]), d["J"], f"χ²({d['df']})", d["pJ"], "The instruments are valid") for d in g], "Overidentification test at each quantile", yes="Not valid", no="Valid")
        elif np.isfinite(z["over"][0]["p"]):
            testtab(R, z["over"], "Overidentification test at each quantile", "The instruments should have no effect left in the quantile regression of the outcome minus the instrumented part.", yes="Not valid", no="Valid")
        L = [d for d in O if "dual" in d]
        if L:
            nc = min(3, len(L))
            nr = int(np.ceil(len(L) / nc))
            f = pl.grid(nr, nc, [tl(d["tau"]) for d in L])
            rows = []
            for j, d in enumerate(L):
                g, s, c = d["dual"]
                f.add_scatter(x=g, y=s, mode="lines", line=dict(color=CAT[0], width=2.2), showlegend=False, hovertemplate="%{x:.4g}: %{y:.3g}<extra></extra>", row=j // nc + 1, col=j % nc + 1)
                f.add_hline(y=c, line=dict(color="#8a7a5c", dash="dash"), row=j // nc + 1, col=j % nc + 1)
                a = g[s <= c]
                rows.append([tl(d["tau"]), F.b[j, 0], f"[{cell(a.min(), 3)}, {cell(a.max(), 3)}]" if len(a) else "empty", "yes" if len(a) and (a.min() == g[0] or a.max() == g[-1]) else "no"])
            R.table(pd.DataFrame(rows, columns=["Quantile", "Estimate", "95% set", "Reaches the edge of the grid"]), f"Sets for {z['dn'][0]} that are valid with weak instruments", "All values at which the instruments have no significant effect (Chernozhukov and Hansen 2008).")
            R.fig(pl.finish(f, 100 + 240 * nr, unified=False), "Test statistic of the instruments along the coefficient", "The set is where the line lies below the dashed 95% value.")
        if "h" in O[0]:
            R.table(pd.DataFrame([[tl(d["tau"]), d["h"]] for d in O], columns=["Quantile", "Bandwidth"]), "Smoothing")
    return f_


def ivrun(x, o, S, y, X, D_, Z, xn, dn, ts, m, lam, cb):
    f = lambda q: cb(.6 * q)
    if m[:2] == "iv" or m == "hl":
        F, O, b2 = qiv.ivqr(S, y, X, D_, Z, xn, dn, ts, lam if m == "hl" else 0., mj=m == "ivmj", spj=m == "ivspj", cb=f)
    else:
        F, O = qiv.spgmm(S, y, X, D_, Z, xn, dn, ts, {"gmm2": 2, "gmm1": 1, "mm": 0}[m], cb=f)
        b, s, f1 = qiv.tsls(S, y, X, D_, Z)
        b2 = dict(b=b, se=s, F=f1)
    from engine.lin import absorb
    A = np.column_stack([D_, X])
    M = absorb(np.column_stack([D_, Z, X]), [S.id])
    k = D_.shape[1]
    v = M[:, :k] - M[:, k:] @ np.linalg.lstsq(M[:, k:], M[:, :k], rcond=None)[0]
    H = fq.dummies(S, y, np.column_stack([A, v]), dn + xn + [f"residual {n}" for n in dn], ts)
    hau = [qt.row(tl(t), *(lambda w: (w[0], f"χ²({w[1]})", w[2]))(H.wald([H.pick(i, A.shape[1] + j) for j in range(k)])), "Exogenous regressors") for i, t in enumerate(ts)]
    over = [qt.row("", np.nan, "", np.nan)]
    if Z.shape[1] > k:
        over = []
        for i, t in enumerate(ts):
            u = y - D_ @ F.b[i, :k]
            G = fq.dummies(S, u, np.column_stack([X, Z]), xn + [f"z{j}" for j in range(Z.shape[1])], [t])
            w = G.wald([G.pick(0, len(xn) + j) for j in range(Z.shape[1])])
            from scipy.stats import chi2
            over.append(qt.row(tl(t), w[0], f"χ²({Z.shape[1] - k})", chi2.sf(w[0], Z.shape[1] - k), "The instruments are valid"))
    F.alpha = F.alpha if F.alpha is not None else None
    return dict(S=S, y=y, X=A, xs=dn + xn, xs0=dn + xn, xn=xn, dn=dn, F=F, O=O, b2=b2, ex=fq.dummies(S, y, A, dn + xn, ts), hau=hau, over=over)


def page_iv():
    x, o = start("qiv", "Instrumental variables", "swap_calls", "Endogenous regressors in quantile regression with unit effects: inverse quantile regression, its penalised version, and smoothed GMM.",
                 [D("Harding and Lamarche (2009)", "10.1016/j.econlet.2009.04.025"), D("Chernozhukov and Hansen (2006)", "10.1016/j.jeconom.2005.02.009"), D("Kaplan and Sun (2017)", "10.1017/S0266466615000407")], "xtfeqiv, xtpqgmm")
    with box(o):
        c = st.columns([1, 1.4, 1.4, 1.6])
        yn = o.sel(c[0], "y", "Dependent variable", x.vars)
        rest = [v for v in x.vars if v != yn]
        ex = {"d": [v for v in ("renewables",) if v in rest], "z": [v for v in ("subsidy",) if v in rest], "x": [v for v in ("lngdp", "urban") if v in rest]}
        dn = o.multi(c[1], "d", "Endogenous regressors", rest, ex["d"] or rest[:1], mx=3)
        xn = o.multi(c[2], "x", "Exogenous regressors", [v for v in rest if v not in dn], [v for v in ex["x"] if v not in dn])
        zn = o.multi(c[3], "z", "Instruments", [v for v in rest if v not in dn + xn], [v for v in ex["z"] if v not in dn + xn], help="Variables that move the endogenous regressors and have no direct effect on the outcome.")
        c = st.columns([1.4, 1.8, .9, .9])
        ts = taus(o, c[0], "0.1 0.25 0.5 0.75 0.9")
        m = o.sel(c[1], "m", "Estimator", IVM)
        lz = int(o.int(c[2], "lz", "Lags of the regressors as instruments", 0, 0, 4, help="Adds lags 2, 3, ... of the endogenous regressors."))
        lam = o.num(c[3], "lam", "Penalty λ", 1., 0., 1000., step=.5, off=m != "hl")
        testopts(o)
    if not dn or (not zn and not lz):
        return st.warning("Choose at least one endogenous regressor and one instrument.")

    def go_(cb):
        from engine.lin import Sample
        from engine.qlp import shifts
        d = x.df[["_id", "_t", yn] + dn + xn + zn].sort_values(["_id", "_t"]).reset_index(drop=True)
        L = shifts(d, dn, range(2, 2 + lz)) if lz else {}
        for (v, k), a in L.items():
            d[f"{v}, lag {k}"] = a
        z = zn + [f"{v}, lag {k}" for v, k in L]
        S = Sample(d, [yn] + dn + xn + z, True)
        r = ivrun(x, o, S, S.y(yn), S.X(xn) if xn else np.empty((S.n, 0)), S.X(dn), S.X(z), xn, dn, ts, m, lam, cb)
        return finishrun(x, o, r, lambda q: cb(.6 + .4 * q), inf=False)
    r = run(o, go_, "Estimate")
    if not r:
        return
    R = report(o, r, "Instrumental variable quantile regression")
    show(o, r, R, r["out"], [("Instruments", ivdet(o, r))], mean=False)


def page_dyn():
    x, o = start("qdyn", "Dynamic panels", "sync_alt", "The past of the outcome as a regressor. Unit effects make it endogenous when periods are few, so its older lags serve as instruments; jackknife versions are given next to it. For units that share common factors use the page on quantile CS-ARDL.",
                 [D("Galvao (2011)", "10.1016/j.jeconom.2011.02.016"), D("Harding, Lamarche and Pesaran (2020)", "10.1002/jae.2753")], "xtpqgmm, xtfeqiv")
    with box(o):
        yn, xs = pick(o, x, nx=2, mx=5)
        c = st.columns([1.4, 1.8, 1, 1])
        ts = taus(o, c[0], "0.1 0.25 0.5 0.75 0.9")
        m = o.sel(c[1], "m", "Main estimator", {"iv": "Lags as instruments (Galvao 2011)", "ivspj": "Lags as instruments, jackknife", "gmm2": "Smoothed GMM, two steps", "spj": "Unit effects, split-panel jackknife", "fe": "Unit effects, no correction"})
        lz = int(o.int(c[2], "lz", "Lags as instruments", 1, 1, 4, help="1: the second lag of the outcome; 2: the second and the third; and so on."))
        H = int(o.int(c[3], "H", "Horizon of the responses", 12, 2, 60))
        testopts(o)

    def go_(cb):
        from engine.lin import Sample
        from engine.qlp import shifts
        d = x.df[["_id", "_t", yn] + xs].sort_values(["_id", "_t"]).reset_index(drop=True)
        L = shifts(d, [yn], range(1, 2 + lz))
        ly = f"{yn}, lag 1"
        z = []
        for (v, k), a in L.items():
            d[f"{yn}, lag {k}"] = a
            z += [f"{yn}, lag {k}"] if k > 1 else []
        S = Sample(d, [yn, ly] + xs + z, True)
        y, A = S.y(yn), S.X([ly] + xs)
        r = ivrun(x, o, S, y, S.X(xs), S.X([ly]), S.X(z), xs, [ly], ts, m if m in ("iv", "ivspj", "gmm2") else "iv", 0., cb)
        J, e = guard(fq.mjack, S, y, A, [ly] + xs, ts)
        J = J[0] if isinstance(J, tuple) else J
        M = {"Unit effects": r["ex"], "Pooled": fq.pooled(S, y, A, [ly] + xs, ts), "Lags as instruments": r["F"]}
        if J:
            M["Split-panel jackknife"] = J["spj"]
            if np.isfinite(J["mj"].b).all():
                M["Modified jackknife"] = J["mj"]
        r["M"] = M
        if m in ("spj", "fe"):
            r["ivF"], r["F"] = r["F"], M["Split-panel jackknife"] if m == "spj" and J else r["ex"]
            if r["F"].alpha is None:
                r["F"].alpha = np.array([[np.quantile(q, t) for q in np.split(y - A @ r["F"].b[i], np.cumsum(S.Ti)[:-1])] for i, t in enumerate(ts)])
        r["xs0"] = xs
        return finishrun(x, o, r, lambda q: cb(.6 + .4 * q), inf=False)
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Dynamic panel quantile regression"), r["out"]

    def dyn(R, z):
        F = z["F"]
        ly, xs = z["dn"][0], z["xn"]
        side(R, {k: v for k, v in z["M"].items() if np.isfinite(v.b).all()}, "Persistence and effects by estimator", [ly] + xs, "With few periods, unit effects push the persistence down and the pooled regression pushes it up; a good estimate lies between them.")
        rho_ = F.b[:, F.names.index(ly)]
        k = len(F.names)
        rows = []
        for i, t in enumerate(F.taus):
            for n in xs:
                j, l = F.names.index(n), F.names.index(ly)
                a, b = F.b[i, j], F.b[i, l]
                g = np.zeros(F.m * k)
                g[i * k + j], g[i * k + l] = 1 / (1 - b), a / (1 - b) ** 2
                s = np.sqrt(max(g @ np.nan_to_num(F.V) @ g, 0))
                rows.append([tl(t), n, a, a / (1 - b), s, 2 * __import__("scipy.stats").stats.norm.sf(abs(a / (1 - b) / s)) if s > 0 else np.nan, np.log(.5) / np.log(b) if 0 < b < 1 else np.nan])
        R.table(pd.DataFrame(rows, columns=["Quantile", "Regressor", "Short run", "Long run", "Std. error", "p-value", "Half-life of shocks, periods"]), "Short-run and long-run effects", "Long run: coefficient divided by one minus the persistence, delta method.")
        H = r["val"]["H"]
        h = np.arange(H + 1)
        nc = min(3, len(xs))
        nr = int(np.ceil(len(xs) / nc))
        f = pl.grid(nr, nc, [f"{n}: cumulative response" for n in xs])
        for j, n in enumerate(xs):
            for i, t in enumerate(F.taus):
                b = np.clip(rho_[i], -1.2, 1.2)
                f.add_scatter(x=h, y=F.b[i, F.names.index(n)] * np.cumsum(b ** h), mode="lines", name=tl(t), legendgroup=tl(t), showlegend=j == 0, line=dict(color=CAT[i % 8], width=2.2), hovertemplate="%{y:.4g}", row=j // nc + 1, col=j % nc + 1)
        f.update_xaxes(title_text="Periods", row=nr)
        R.fig(pl.finish(f, 110 + 280 * nr, True), "Response to a permanent rise of one unit", "The outcome stays at the same quantile along the path.")
        if (np.abs(rho_) >= 1).any():
            R.note("At some quantile the persistence is one or more: the long run is not defined there. Check the unit roots and the long-run models.", "warning")
    show(o, r, R, z, [("Dynamics", dyn), ("Instruments", ivdet(o, r))], mean=False)


# ================================================================ interactive effects
def page_ife():
    x, o = start("qife", "Interactive effects and factors", "device_hub", "Common factors that depend on the quantile, with loadings for each unit. They absorb shocks that hit all units with different strength.",
                 [D("Ando and Bai (2020)", "10.1080/01621459.2018.1543598"), D("Chen, Dolado and Gonzalo (2021)", "10.3982/ECTA15746")], "xtpqcce; R code of the authors")
    with box(o):
        yn, xs = pick(o, x, nx=2)
        c = st.columns([1.5, 1.3, 1, 1.3])
        ts = taus(o, c[0], "0.1 0.25 0.5 0.75 0.9")
        rk = o.sel(c[1], "r", "Number of factors", {-1: "By the criterion"} | {i: str(i) for i in range(1, 7)})
        rm = int(o.int(c[2], "rm", "Largest number", 4, 1, 8, off=rk > 0))
        dy = o.tog(c[3], "dy", "Add the lagged outcome")
        testopts(o)

    def go_(cb):
        from engine.lin import Sample
        from engine.feqr import qdiag
        from engine.qlp import shifts
        d = x.df[["_id", "_t", yn] + xs].sort_values(["_id", "_t"]).reset_index(drop=True)
        nm = list(xs)
        if dy:
            d[f"{yn}, lag 1"] = shifts(d, [yn], [1])[yn, 1]
            nm = [f"{yn}, lag 1"] + nm
        S = Sample(d, [yn] + nm, True)
        y, X = S.y(yn), S.X(nm)
        O = []
        for i, t in enumerate(ts):
            O.append(qm.ife(S, y, X, nm, t, None if rk < 0 else rk, rm if rk < 0 else rk))
            cb(.6 * (i + 1) / len(ts))
        F = qdiag(nm, ts, np.array([a["b"] for a in O]), [a["V"] for a in O], S, "Interactive effects", "Clustered by unit")
        F.U, F.alpha = np.array([a["e"] for a in O]), np.array([a["L"][:, 0] for a in O])
        z = dict(S=S, y=y, X=X, xs=nm, xs0=xs, F=F, O=O, fe=fq.dummies(S, y, X, nm, ts), nn=guard(qm.nuclear, S, y, X, .5)[0])
        tw = guard(fq.dummies, S, y, X, nm, ts, per=True)[0]
        z["tw"] = tw
        return finishrun(x, o, z, lambda q: cb(.6 + .4 * q), inf=False)
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Quantile regression with interactive effects"), r["out"]

    def fac(R, z):
        O, S, x_ = z["O"], z["S"], r["ctx"]
        ks = sorted(O[0]["ic"])
        R.table(pd.DataFrame([[tl(a["tau"])] + [a["ic"].get(k, np.nan) for k in ks] + [a["r"]] for a in O], columns=["Quantile"] + [f"{k} factors" for k in ks] + ["In use"]), "Number of factors", "Information criterion on the check loss; the lowest value decides.")
        side(R, {"Interactive effects": z["F"], "Unit effects": z["fe"]} | ({"Unit and period effects": z["tw"]} if z["tw"] else {}), "Against additive effects", z["xs"])
        i = st.selectbox("Quantile of the factors", range(len(O)), len(O) // 2, format_func=lambda i: tl(O[i]["tau"]), key=o.k("fq"), persist_state=P)
        a = O[i]
        t = [x_.tlab(v) for v in sorted(set(S.tt))]
        if a["r"]:
            R.fig(pl.lines(t, [a["F"][:, j + 1] for j in range(a["r"])], [f"Factor {j + 1} ({100 * s / np.sum(a['share']):.0f}%)" for j, s in enumerate(a["share"])], "Factor", "", zero=True), f"Common factors at {tl(a['tau'])}", "Percentages: share of the common part.")
            R.fig(pl.heat(a["L"][:, 1:].T, [x_.unit(u) for u in S.ids], [f"Factor {j + 1}" for j in range(a["r"])], "Loading", text=False, height=200 + 40 * a["r"], mid=0), "Loadings of the units")
            R.table(pd.DataFrame({x_.idv: [x_.unit(u) for u in S.ids], "Unit effect": a["L"][:, 0]} | {f"Loading {j + 1}": a["L"][:, j + 1] for j in range(a["r"])}), "Loadings")
        else:
            st.info("No factor is chosen at this quantile: unit effects are enough.")
        n = z["nn"]
        if n:
            s = n["s"][:12]
            R.fig(pl.bars([str(j + 1) for j in range(len(s))], [s], "Singular value", "Order"), "Nuclear norm step at the median", f"Singular values that survive the penalty: {n['rank']}, among them the unit effects. A second look at the number of factors.")
    show(o, r, R, z, [("Factors", fac)])


# ================================================================ all estimators
def page_all():
    x, o = start("qall", "All estimators side by side", "view_column", "The same equation estimated by every method with unit effects. Results that agree are convincing; where they differ, the notes tell why.", [R04, D("Machado and Santos Silva (2019)", "10.1016/j.jeconom.2019.04.009")], "")
    L = {"mm": "Quantiles via moments", "mmj": "Quantiles via moments, jackknife", "fe": "Unit effects at each quantile", "mj": "Modified jackknife", "spj": "Split-panel jackknife", "sm": "Smoothed", "ko": "Koenker, penalised", "ca": "Canay two-step", "cm": "Canay, modified", "cre": "Correlated effects", "tw": "Unit and period effects", "tabc": "Unit and period effects, corrected", "ife": "Interactive effects", "md": "Minimum distance, within", "pool": "Pooled", "rif": "Unconditional (RIF)", "ex": "Expectiles"}
    with box(o):
        yn, xs = pick(o, x, nx=3)
        c = st.columns([1.2, 2.6])
        ts = taus(o, c[0], "0.1 0.25 0.5 0.75 0.9")
        w = o.multi(c[1], "w", "Estimators", list(L), ["mm", "fe", "mj", "spj", "ko", "ca", "cre", "tw", "pool"], names=L)

    def go_(cb):
        S, y, X = sample(x, yn, xs)
        a = (S, y, X, xs, ts)
        J = {}
        def mj(k):
            if not J:
                q = fq.mjack(*a)
                J.update(q[0] if isinstance(q, tuple) else q)
            if not np.isfinite(J[k].b).all():
                raise ModelError("Not defined for these quantiles.")
            return J[k]
        def ife():
            from engine.feqr import qdiag
            O = [qm.ife(S, y, X, xs, t) for t in ts]
            return qdiag(xs, ts, np.array([q["b"] for q in O]), [q["V"] for q in O], S, "")
        E = dict(mm=lambda: fq.mmqr(*a), mmj=lambda: fq.mmqr(*a, jack=True), fe=lambda: fq.dummies(*a), mj=lambda: mj("mj"), spj=lambda: mj("spj"), sm=lambda: fq.smooth(*a, vce="cluster"), ko=lambda: fq.koenker(*a, 1., vce="cluster"),
                 ca=lambda: fq.canay(*a, vce="cluster"), cm=lambda: fq.canay(*a, "modified", vce="cluster"), cre=lambda: fq.cre(*a), tw=lambda: fq.dummies(*a, per=True), tabc=lambda: fq.twoway(*a)[0]["abc"], ife=ife, md=lambda: qm.mdqr(*a)[0], pool=lambda: fq.pooled(*a), rif=lambda: qm.rif(*a), ex=lambda: qm.mquant(*a))
        M, msg = {}, []
        for i, k in enumerate(w):
            F, e = guard(E[k])
            if F is None:
                msg.append(f"{L[k]}: {e}")
            else:
                M[L[k]] = F
            cb((i + 1) / len(w))
        if not M:
            raise ModelError("No estimator could be computed.")
        return dict(S=S, M=M, msg=msg)
    r = run(o, go_, "Estimate all")
    if not r:
        return
    R, z = report(o, r, "All panel quantile estimators"), r["out"]
    groupcards(R, z["S"], extra={"Estimators": len(z["M"])})
    warnings(R, z["msg"])
    xs = r["val"]["x"]
    side(R, z["M"], f"Coefficients for {r['val']['y']}", xs, "Clustered or analytical errors.")
    T = next(iter(z["M"].values())).taus
    i = st.selectbox("Quantile of the comparison", range(len(T)), len(T) // 2, format_func=lambda i: tl(T[i]), key=o.k("cq"), persist_state=P)
    B = np.array([[F.b[i, F.names.index(n)] for n in xs] for F in z["M"].values()])
    E = np.array([[F.se[i, F.names.index(n)] for n in xs] for F in z["M"].values()])
    R.fig(dots(B, np.nan_to_num(E), list(z["M"]), xs), f"Estimates and 95% intervals at {tl(T[i])}")
    rows = []
    for j, n in enumerate(xs):
        for k, t in enumerate(T):
            b = np.array([F.b[k, F.names.index(n)] for F in z["M"].values()])
            p = np.array([F.p[k, F.names.index(n)] for F in z["M"].values()])
            rows.append([n, tl(t), np.median(b), b.min(), b.max(), 100 * max((b > 0).mean(), (b < 0).mean()), 100 * np.nanmean(p < .05)])
    R.table(pd.DataFrame(rows, columns=["Regressor", "Quantile", "Median of the estimates", "Lowest", "Highest", "Same sign, %", "Significant at 5%, %"]), "How much do the methods agree?")
    st.markdown("""**When they differ**

- *Unit effects at each quantile* against *jackknife*: too few periods; trust the corrected ones.
- *Canay* or *Koenker* against *unit effects at each quantile*: the unit effects also change the dispersion, so one effect for all quantiles is not enough.
- *Quantiles via moments* against *unit effects at each quantile*: the location-scale form is not right, or the scale is negative for some rows.
- *Unit* against *unit and period effects*, or *interactive effects*: common shocks are related to the regressors.
- *Pooled* against all others: the unit effects are related to the regressors.
- *Unconditional* and *expectiles* measure something else, so they may differ even when everything is right.""")
    R.export()
