"""Local projections, breaks, kinks and thresholds, groups, quantile-on-quantile, treatment effects, networks and quantile GARCH for panels."""
import os
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import feqr as fq, qlp, qnet, qnl, qtests as qt
from engine.base import CHI2, ModelError
from engine.lin import Sample
from ui import data as dt, diag as dg, plots as pl
from ui.colors import CAT
from ui.kit import P, advanced, report, run
from ui.report import cell, pval, stars
from .common import D, compare, dec, groupcards, guard, pick, testtab, unit_tab, warnings
from .qcom import NINE, STAR, after, aftercube, aftertab, coeftab, posttab, posttests, pretab, pretests, process, sample, shape_tab, surface, taus, tl
from .qmodels import R04, box, side, start

GREY = "#8a7a5c"
EFFX = {"dummies": "At each quantile", "canay": "One for all quantiles (two-step)", "none": "None"}


def tests(o, c=None):
    c = c or st.columns(2)
    o.tog(c[0], "pre", "Tests before the model", True, help="Need for quantiles, unit effects, dependence between units, equality of slopes, unit roots at quantiles.")
    o.tog(c[1], "po", "Tests after the model", True, help="Coverage, serial correlation, dependence, functional form, breaks.")


def beta(R, title, names, B, SE, ts, note=""):
    """Coefficients in rows, quantiles in columns, for models with quantile specific regressors."""
    from scipy.stats import norm
    rows = []
    for n in names:
        r = [n]
        for b, s in zip(B, SE):
            r.append("" if n not in b else f"{cell(float(b[n]))}{stars(2 * norm.sf(abs(b[n] / s[n])))} ({cell(float(s[n]), 3)})")
        rows.append(r)
    R.table(pd.DataFrame(rows, columns=["Regressor"] + [tl(t) for t in ts]), title, (note + " " if note else "") + "Standard errors in parentheses. " + STAR)


# ============================================================ local projections
KD = {"cum": "Cumulated change, y(t+h) - y(t-1)", "level": "Level, y(t+h)", "diff": "Change in that period"}
LE = {"mm": "Quantiles via moments", "fe": "Unit effects at every quantile", "two": "Unit and period effects", "koenker": "Penalised effects (Koenker 2004)", "canay": "Canay two-step", "pool": "Pooled"}


def page_lp():
    x, o = start("qlp", "Quantile local projections", "ssid_chart", "How does a shock move the low, the middle and the high quantiles of the outcome, period after period? One panel quantile regression for each horizon, with states, rises and falls, and joint tests.",
                 [D("Jordà (2005)", "10.1257/0002828053828518"), D("Adrian, Grinberg, Liang, Malik and Yu (2022)", "10.1257/mac.20180428"), D("Machado and Santos Silva (2019)", "10.1016/j.jeconom.2019.04.009")], "")
    with box(o):
        c = st.columns([1.1, 1.1, 2])
        yn = o.sel(c[0], "y", "Outcome", x.vars)
        im = o.sel(c[1], "imp", "Impulse", [v for v in x.vars if v != yn], index=1 if len(x.vars) > 2 else 0, help="The shock or the policy variable. Its coefficient at each horizon is the response.")
        cs = o.multi(c[2], "ctl", "Controls", [v for v in x.vars if v not in (yn, im)], [v for v in x.vars if v not in (yn, im)][:1])
        c = st.columns([1.5, 1.7, .8, .7])
        ts = taus(o, c[0], "0.1 0.25 0.5 0.75 0.9")
        es = o.sel(c[1], "est", "Estimator", LE)
        H = int(o.int(c[2], "H", "Horizons", 6, 1, 40))
        p = int(o.int(c[3], "p", "Lags", 2, 1, 8))
        c = st.columns([1.8, 1.5, 1, 1])
        kd = o.sel(c[0], "kind", "Response of", KD)
        stv = [None] + [v for v in x.vars if v not in (yn, im) and x.df[v].min() >= 0 and x.df[v].max() <= 1]
        sv = o.sel(c[1], "state", "State variable (0 to 1)", {v: v or "None" for v in stv}, help="Two sets of responses, for the two states. The state is used one period before the shock. Only variables between 0 and 1 are listed.")
        asy = o.tog(c[2], "asym", "Rises and falls apart")
        lv = o.sel(c[3], "lev", "Bands, %", [90, 95, 68], index=0)
        with advanced():
            c = st.columns(5)
            vc = o.sel(c[0], "vce", "Standard errors", {"cluster": "Clustered by unit", "cs": "Robust to common shocks, h lags", "two": "Clustered by unit and period"} if es != "mm" else {"cluster": "Clustered by unit", "two": "Clustered by unit and period"})
            rp = int(o.int(c[1], "reps", "Bootstrap of units (0: none)", 0, 0, 5000, step=50, help="Needed for bands that hold at all horizons together and for the joint tests. 100 draws or more."))
            cu = o.tog(c[2], "cur", "Controls of the same period", True)
            cm = o.tog(c[3], "com", "Same sample at all horizons")
            tr = o.tog(c[4], "std", "Impulse in standard deviations")
        tests(o)

    def go_(cb):
        d = x.df
        if tr:
            d = d.copy()
            g = d[im] - d.groupby("_id")[im].transform("mean")
            d[im] = d[im] / g.std()
        L = qlp.QLP(d, yn, im, cs, ts, H, p, kd, es, sv, asy, vc, None, cu, cm, rp, cb=lambda q: cb(.8 * q))
        z = dict(L=L, S=L.S[0])
        # is the impulse predictable from the past?
        s = qlp.shifts(d.sort_values(["_id", "_t"]).reset_index(drop=True), [yn, im] + cs, range(p + 1))
        q = d.sort_values(["_id", "_t"]).reset_index(drop=True)[["_id", "_t"]].copy()
        q["z"] = s[im, 0]
        lag = []
        for v in [yn, im] + cs:
            for k in range(1, p + 1):
                q[f"{v}, lag {k}"] = s[v, k]
                lag.append(f"{v}, lag {k}")
        q = q.dropna()
        Sx = Sample(q, ["z"] + lag)
        G, e = guard(fq.dummies, Sx, Sx.y("z"), Sx.X(lag), lag, [.5])
        z["ex"] = [] if G is None else [qt.row(f"Lags of {v}", *(lambda w: (w[0], f"χ²({w[1]})", w[2]))(G.wald([G.pick(0, lag.index(f"{v}, lag {k}")) for k in range(1, p + 1)])), "They do not predict the impulse") for v in [yn, im] + cs]
        if o.val["pre"]:
            z["pre"] = pretests(x, yn, [im] + cs, ts)
        if o.val["po"]:
            z["po"] = {}
            for h in sorted({0, H // 2, H}):
                A, F = L.S[h], L.F[h]
                X = A.X([f"x{j}" for j in range(len(L.names))])
                U = F.U if getattr(F, "U", None) is not None and len(F.U[0]) == A.n else None
                if U is not None:
                    z["po"][h] = (A, after(A, A.y(f"y{h}"), X, L.names, U, L.taus, es != "pool"))
                cb(.8 + .2 * (h + 1) / (H + 1))
        return z
    r = run(o, go_, "Estimate the responses")
    if not r:
        return
    R, z = report(o, r, "Panel quantile local projections"), r["out"]
    L, x = z["L"], r["ctx"]
    h = np.arange(L.H + 1)
    T, m = L.taus, len(L.imp)
    lo, hi = L.band(lv)
    lev = f"{lv}%"
    R.cards({"Units": L.N, "Observations, first and last horizon": f"{L.n[0]}, {L.n[-1]}", "Quantiles": len(T), "Impulse": "one standard deviation" if tr else "one unit"})
    if L.change:
        R.note(f"{L.x} has only one sign, so the rises and falls are those of its change from one period to the next.")
    lab = ["Responses", "Surface", "Tests of the responses"] + (["States, rises and falls"] if m > 1 else []) + ["Future distribution", "One horizon in detail"] + (["After the model"] if z.get("po") else []) + ["Before the model"]
    t = dict(zip(lab, st.tabs(lab, key=o.k("tabs"))))
    with t["Responses"]:
        for j, n in enumerate(L.imp):
            f = pl.panels(h, [L.b[:, i, j] for i in range(len(T))], [tl(q) for q in T], "Response", "Periods after the shock", [(lo[:, i, j], hi[:, i, j]) for i in range(len(T))])
            R.fig(f, f"Response of {L.y} to {n}", f"Bands: {lev}, one horizon at a time.")
        k = [0, int(np.argmin(np.abs(np.array(T) - .5))), len(T) - 1]
        for j, n in enumerate(L.imp):
            if len(T) > 1:
                R.fig(pl.lines(h, [L.b[:, i, j] for i in dict.fromkeys(k)], [tl(T[i]) for i in dict.fromkeys(k)], "Response", "Periods after the shock", zero=True, markers=True), f"Low, middle and high quantiles: {n}")
        rows = [[n, a] + [f"{cell(float(L.b[a, i, j]))}{stars(2 * qt.NORM.sf(abs(L.b[a, i, j] / L.se[a, i, j])))} ({cell(float(L.se[a, i, j]), 3)})" for i in range(len(T))] for j, n in enumerate(L.imp) for a in h]
        R.table(pd.DataFrame(rows, columns=["Impulse", "Horizon"] + [tl(q) for q in T]), "Responses", "Standard errors in parentheses. " + STAR,
                numbers=pd.DataFrame([dict(Impulse=n, Horizon=a, Quantile=q, Response=L.b[a, i, j], SE=L.se[a, i, j], Low=lo[a, i, j], High=hi[a, i, j]) for j, n in enumerate(L.imp) for a in h for i, q in enumerate(T)]))
        s = L.supt(lv)
        if s:
            for j, n in enumerate(L.imp):
                R.fig(pl.panels(h, [L.b[:, i, j] for i in range(len(T))], [tl(q) for q in T], "Response", "Periods after the shock", [(s[0][:, i, j], s[1][:, i, j]) for i in range(len(T))]), f"Bands for the whole path: {n}", f"With {lev} probability the entire response lies inside (sup-t bands, Montiel Olea and Plagborg-Møller 2019).")
    with t["Surface"]:
        if len(T) < 2 or L.H < 1:
            st.info("The surface needs two quantiles or more.")
        else:
            j = st.selectbox("Impulse ", range(m), format_func=lambda j: L.imp[j], key=o.k("sj"), persist_state=P) if m > 1 else 0
            R.fig(surface(h, T, L.b[:, :, j].T, "Horizon", "Quantile", "Response"), f"Response of {L.y} over horizons and quantiles")
            R.fig(pl.heat(L.b[:, :, j].T, [str(a) for a in h], [f"{q:g}" for q in T], "Response", fmt=".3f", xtitle="Horizon", ytitle="Quantile", mid=0), "Map of the responses")
            Z = L.b[:, :, j] / L.se[:, :, j]
            R.fig(pl.heat(Z.T, [str(a) for a in h], [f"{q:g}" for q in T], "z statistic", -4, 4, fmt=".1f", xtitle="Horizon", ytitle="Quantile"), "Where is the response significant?", "Beyond ±1.96: significant at 5%.")
    with t["Tests of the responses"]:
        for j, n in enumerate(L.imp):
            A = L.tests(j)
            R.table(pd.DataFrame([[int(a[0]), a[1], a[3], a[4], a[6], a[7], a[9], a[10], a[12]] for a in A], columns=["Horizon", "No response", "p-value", "Same at all quantiles", "p-value ", "Symmetric", "p-value  ", "Lowest = highest", "p-value   "]), f"Wald tests at each horizon: {n}", "Joint covariance of all quantiles.")
            q = L.joint(j)
            if q:
                testtab(R, [qt.row(a, b, "sup-t, bootstrap", c, a) for a, b, c, _, _ in q] + [qt.row(a + ", mean square", d, "bootstrap", e, a) for a, _, _, d, e in q], f"All horizons together: {n}", "Whole units are drawn again; the same draw serves all horizons and quantiles.")
        if L.draws is None:
            R.note("Set the bootstrap in the further options to at least 100 draws for tests over all horizons together.")
        if len(T) > 1:
            b = L.b[:, -1, 0] - L.b[:, 0, 0]
            R.fig(pl.lines(h, [b], [f"{tl(T[-1])} minus {tl(T[0])}"], "Difference of the responses", "Periods after the shock", zero=True, markers=True), "Does the shock widen the distribution?", "Above zero the upper tail rises more than the lower tail.")
    if m > 1:
        with t["States, rises and falls"]:
            Q = pd.DataFrame(L.statediff(), columns=["First", "Second", "Horizon", "Quantile", "Difference", "Wald", "p-value"])
            R.table(Q, "Differences between the responses", "Wald tests with one degree of freedom.")
            for (a, b), g in Q.groupby(["First", "Second"], sort=False):
                R.fig(pl.heat(g.pivot(index="Quantile", columns="Horizon", values="p-value").to_numpy(), [str(v) for v in h], [f"{q:g}" for q in T], "p-value", 0, .2, xtitle="Horizon", ytitle="Quantile"), f"{a} against {b}", "Dark cells: the two responses differ.")
                ia, ib = L.imp.index(a), L.imp.index(b)
                f = pl.grid(1, min(3, len(T)), [tl(T[i]) for i in sorted({0, len(T) // 2, len(T) - 1})])
                for c_, i in enumerate(sorted({0, len(T) // 2, len(T) - 1})):
                    for v, col in ((ia, CAT[1]), (ib, CAT[4])):
                        pl.band(f, h, lo[:, i, v], hi[:, i, v], col, "", 1, c_ + 1)
                        f.add_scatter(x=h, y=L.b[:, i, v], mode="lines", name=L.imp[v], legendgroup=str(v), showlegend=c_ == 0, line=dict(color=col, width=2.4), hovertemplate="%{y:.3g}", row=1, col=c_ + 1)
                    f.add_hline(y=0, line=dict(color=GREY, width=1), row=1, col=c_ + 1)
                f.update_xaxes(title_text="Horizon")
                R.fig(pl.finish(f, 400, True), f"{a} and {b}")
    with t["Future distribution"]:
        un = sorted(set(L.data._id))
        u = st.selectbox("Unit ", [None] + un, format_func=lambda i: "Average unit" if i is None else x.unit(i), key=o.k("pu"), persist_state=P)
        g, e = guard(L.path, u)
        if g is None:
            st.info(e)
        else:
            Q, t0 = g
            f = go.Figure()
            for i in range(len(T) // 2):
                f.add_scatter(x=np.r_[h, h[::-1]], y=np.r_[Q[:, i], Q[::-1, len(T) - 1 - i]], fill="toself", line=dict(width=0), fillcolor=pl.rgba(CAT[0], .16 + .12 * i), name=f"{T[i]:g} to {T[len(T) - 1 - i]:g}", hoverinfo="skip")
            i = len(T) // 2
            f.add_scatter(x=h, y=Q[:, i], mode="lines+markers", line=dict(color=CAT[1], width=2.4), name=tl(T[i]), hovertemplate="%{y:.3g}")
            f.update_xaxes(title_text=f"Periods after {x.tlab(t0)}")
            f.update_yaxes(title_text=L.y)
            R.fig(pl.finish(f, 420, True), "Quantiles of the outcome ahead", "From the last complete period, " + ("mean over the units." if u is None else x.unit(u) + "."))
            if len(T) > 2:
                R.table(pd.DataFrame([[a] + [q[k] for k in ("median", "sd", "bowley", "var5", "es5", "up95", "long95")] for a, q in ((a, qt.dist(np.array(T), Q[a])) for a in h)], columns=["Horizon", "Median", "Std. dev.", "Skewness (Kelley)", "5% quantile", "Mean below it", "95% quantile", "Mean above it"]), "Risk at each horizon", "The 5% quantile of growth is the growth at risk.")
    with t["One horizon in detail"]:
        a = st.selectbox("Horizon ", list(h), key=o.k("dh"), persist_state=P)
        coeftab(R, L.F[a], f"All coefficients at horizon {a}", names=[n for n in L.F[a].names])
        process(R, L.F[a], names=L.imp)
    if z.get("po"):
        with t["After the model"]:
            a = st.selectbox("Horizon", list(z["po"]), key=o.k("ph"), persist_state=P)
            A, q = z["po"][a]
            if a and vc == "cluster":
                R.note("Residuals of horizon h overlap, so serial correlation is expected after horizon zero. Clustering by unit allows for it.")
            posttab(o, R, x, q["F"], A, q, L.names)
    with t["Before the model"]:
        if z["ex"]:
            testtab(R, z["ex"], "Is the impulse a surprise?", "Median regression of the impulse on the past. If the past predicts it, the lags in the projection remove that part; what is left should still be exogenous.", yes="Predictable", no="Not predictable")
        pretab(R, z.get("pre"))
    R.export()


# ============================================================ kinks
def gridtest(R, z, lab, ts, title, gx):
    A = z
    rows = [qt.row(tl(t), A["stat"][i], "sup, bootstrap", A["p"][i], "The slopes do not change") for i, t in enumerate(ts)] + [qt.row("All quantiles together", A["joint"][0], "sup, bootstrap", A["joint"][1], "The slopes do not change")]
    testtab(R, rows, title, "Largest value of the score process over all possible points, with random weights for the units. It needs no estimate of the point.", yes="They change", no="No change found")
    f = pl.grid(1, 1, None)
    for i, t in enumerate(ts):
        f.add_scatter(x=gx, y=A["path"][i], mode="lines", name=tl(t), line=dict(color=CAT[i % 8], width=2), hovertemplate="%{y:.3g}")
    f.update_xaxes(title_text=lab)
    f.update_yaxes(title_text="Score statistic")
    R.fig(pl.finish(f, 380, True), "The statistic along the possible points", "The peak shows where a change is most likely.")


def page_kink():
    x, o = start("kinkp", "Kinks at quantiles", "show_chart", "The effect of a variable changes slope at unknown points, without a jump, and the points may differ over the quantiles. Number of kinks, their intervals, and tests before and after.",
                 [D("Zhong, Wan and Zhang (2022)", "10.1080/07350015.2021.1901720"), D("Wan, Zhong, Zhang and Zou (2023)", "10.1111/biom.13667"), D("Zhang, Xie and Xiao (2025)", "10.1080/07474938.2025.2504110")], "xtptqr")
    with box(o):
        c = st.columns([1.1, 1.3, 1.8])
        yn = o.sel(c[0], "y", "Dependent variable", x.vars)
        qn = o.sel(c[1], "q", "Variable with kinks", [v for v in x.vars if v != yn])
        zn = o.multi(c[2], "z", "Other regressors", [v for v in x.vars if v not in (yn, qn)], [v for v in x.vars if v not in (yn, qn)][:2])
        c = st.columns([1.5, 1.4, 1.5, .8, .8])
        ts = taus(o, c[0], "0.1 0.25 0.5 0.75 0.9")
        K = o.sel(c[1], "K", "Number of kinks", {-1: "By the criterion, up to 3", 1: "1", 2: "2", 3: "3"})
        ef = o.sel(c[2], "eff", "Unit effects", EFFX)
        rp = int(o.int(c[3], "reps", "Bootstrap", 199, 99, 5000, step=100))
        tr = o.num(c[4], "trim", "Trimming", .1, .02, .3, step=.05)
        tests(o)

    def go_(cb):
        S, y, W = sample(x, yn, [qn] + zn)
        q, Z = W[:, 0], W[:, 1:]
        g = qnl.tgrid(q, tr, 60)
        z = dict(S=S, y=y, X=W, xs=[qn] + zn, g=g)
        z["test"] = qnl.scoretest(S, y, W, ts, qnl.kinkcols(q, g), ef, rp)
        cb(.2)
        z["k"] = qnl.kink(S, y, q, Z, qn, zn, ts, None if K < 0 else K, 3, ef, tr, cb=lambda v: cb(.2 + .5 * v))
        z["com"] = guard(qnl.commonkink, S, y, q, Z, ts, ef, tr, 25, 49)[0] if len(ts) > 1 else None
        z["lin"] = fq.dummies(S, y, W, [qn] + zn, ts) if ef == "dummies" else fq.pooled(S, y, W, [qn] + zn, ts)
        z["pre"] = pretests(x, yn, [qn] + zn, ts) if o.val["pre"] else None
        if o.val["po"]:
            t = max((len(a["t"]), i) for i, a in enumerate(z["k"]))[1]
            G = np.column_stack([q, qnl._K(q, z["k"][t]["t"]), Z]) if len(z["k"][t]["t"]) else W
            z["po"] = after(S, y, G, [qn] + [f"kink {j + 1}" for j in range(len(z["k"][t]["t"]))] + zn, [a["e"] for a in z["k"]], ts, ef == "dummies")
        return z
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Panel quantile regression with kinks"), r["out"]
    S, A, x = z["S"], z["k"], r["ctx"]
    groupcards(R, S, extra={"Kinks": ", ".join(f"{len(a['t'])}" for a in A)})
    lab = ["Kinks and slopes", "Is there a kink?", "Same place at all quantiles?"] + (["After the model"] if z.get("po") else []) + ["Before the model"]
    t = dict(zip(lab, st.tabs(lab, key=o.k("tabs"))))
    with t["Kinks and slopes"]:
        rows = [[tl(a["tau"]), j + 1, v, a["set"][j], f"[{cell(v - 1.96 * a['set'][j], 3)}, {cell(v + 1.96 * a['set'][j], 3)}]", 100 * float((a["q"] <= v).mean())] for a in A for j, v in enumerate(a["t"])]
        if rows:
            R.table(pd.DataFrame(rows, columns=["Quantile", "Kink", "Position", "Std. error", "95% interval", "Observations below, %"]), f"Kinks in the effect of {qn}")
        else:
            R.note("No kink at any quantile by the criterion: a straight line is enough.")
        R.table(pd.DataFrame([[tl(a["tau"]), "below the first kink" if not j and len(a["t"]) else "whole range" if not len(a["t"]) else f"after kink {j}", v, s, 2 * qt.NORM.sf(abs(v / s))] for a in A for j, (v, s) in enumerate(zip(a["slope"], a["slse"]))], columns=["Quantile", "Range", "Slope", "Std. error", "p-value"]), f"Slope of {qn} in each range")
        g = np.linspace(*np.percentile(A[0]["q"], [1, 99]), 200)
        f = go.Figure()
        for i, a in enumerate(A):
            k = len(a["t"])
            v = np.column_stack([g, qnl._K(g, a["t"])]) @ a["b"][:1 + k] if k else g * a["b"][0]
            f.add_scatter(x=g, y=v - v[0], mode="lines", name=tl(a["tau"]), line=dict(color=CAT[i % 8], width=2.6), hovertemplate="%{y:.3g}")
            for w in a["t"]:
                f.add_scatter(x=[w], y=[np.interp(w, g, v - v[0])], mode="markers", marker=dict(size=11, color=CAT[i % 8], line=dict(color="white", width=1.5)), showlegend=False, hovertemplate="kink %{x:.3g}<extra></extra>")
        f.update_xaxes(title_text=qn)
        f.update_yaxes(title_text=f"Effect on {r['val']['y']}, from the left end")
        R.fig(pl.finish(f, 440, True), f"Effect of {qn}", "Dots: kinks.")
        f = pl.grid(1, 1, None)
        for i, a in enumerate(A):
            u, l = a["prof"]
            f.add_scatter(x=u, y=l / l.min(), mode="lines", name=tl(a["tau"]), line=dict(color=CAT[i % 8], width=2), hovertemplate="%{y:.4f}")
        f.update_xaxes(title_text=f"Position of one kink in {qn}")
        f.update_yaxes(title_text="Check loss, lowest = 1")
        R.fig(pl.finish(f, 360, True), "How clear is the position?", "A sharp valley means a well-determined kink; a flat line means weak information.")
        nm = list(dict.fromkeys(n for a in A for n in a["names"]))
        nm = [n for n in nm if n != "Constant"]
        beta(R, "All coefficients", nm, [dict(zip(a["names"], a["b"])) for a in A], [dict(zip(a["names"], np.sqrt(np.maximum(np.diag(a["V"])[:len(a["b"])], 0)))) for a in A], ts, "The coefficient of a kink is the change of the slope there.")
        R.table(pd.DataFrame([[tl(a["tau"])] + [a["ic"].get(k, np.nan) for k in range(4)] + [100 * a["R1"]] for a in A], columns=["Quantile", "No kink", "1 kink", "2 kinks", "3 kinks", "Loss saved against a line, %"]), "Number of kinks", "Schwarz criterion; the lowest value decides.")
    with t["Is there a kink?"]:
        gridtest(R, z["test"], f"Possible kink in {qn}", ts, "Test of a straight line", z["g"])
    with t["Same place at all quantiles?"]:
        c = z["com"]
        if not c:
            st.info("Choose two quantiles or more.")
        else:
            testtab(R, [qt.row("Common kink", c["stat"], "bootstrap", c["p"], "One kink at the same place")], "Do all quantiles share one kink?", f"Common position {c['kink']:.4g}. 49 draws of random unit weights.", yes="Different places", no="Same place")
            R.fig(pl.caterpillar(np.array(c["each"], float), None, [tl(q) for q in ts], "", c["kink"], xtitle=qn), "Position when each quantile has one kink", "Line: the common position.")
    if z.get("po"):
        with t["After the model"]:
            posttab(o, R, x, z["po"]["F"], S, z["po"], z["xs"])
    with t["Before the model"]:
        pretab(R, z["pre"])
    R.export()


# ============================================================ thresholds
def page_jump():
    x, o = start("jumpp", "Thresholds at quantiles", "stairs", "Two regimes: the slopes change when a variable crosses an unknown value. The threshold, its interval and the effects may differ at each quantile.",
                 [D("Galvao, Kato, Montes-Rojas and Olmo (2014)", "10.1007/s10463-013-0418-9"), D("Hansen (1999)", "10.1016/S0304-4076(99)00025-1"), D("Hansen (2000)", "10.1111/1468-0262.00124")], "xtptqr")
    with box(o):
        c = st.columns([1.1, 1.2, 1.6, 1.6])
        yn = o.sel(c[0], "y", "Dependent variable", x.vars)
        rest = [v for v in x.vars if v != yn]
        qn = o.sel(c[1], "q", "Threshold variable", rest)
        xn = o.multi(c[2], "x", "Regressors with two effects", rest, rest[1:2] or rest[:1])
        zn = o.multi(c[3], "z", "Other regressors", [v for v in rest if v not in xn], [v for v in rest if v not in xn][:1])
        c = st.columns([1.5, 1.5, .9, .9])
        ts = taus(o, c[0], "0.1 0.25 0.5 0.75 0.9")
        ef = o.sel(c[1], "eff", "Unit effects", EFFX)
        rp = int(o.int(c[2], "reps", "Bootstrap", 199, 99, 5000, step=100))
        tr = o.num(c[3], "trim", "Trimming", .1, .02, .3, step=.05)
        tests(o)
    if not xn:
        return st.warning("Choose at least one regressor whose effect changes.")

    def go_(cb):
        al = list(dict.fromkeys([yn, qn] + xn + zn))
        S = Sample(x.df, al, True)
        y, q, X, Z = S.y(yn), S.y(qn), S.X(xn), S.X(zn) if zn else np.empty((S.n, 0))
        g = qnl.tgrid(q, tr, 60)
        z = dict(S=S, y=y, X=np.column_stack([X, Z]), xs=xn + zn, g=g, q=q)
        z["test"] = qnl.scoretest(S, y, z["X"], ts, qnl.jumpcols(q, X, g), ef, rp)
        cb(.25)
        z["j"] = qnl.jump(S, y, q, X, Z, xn, zn, qn, ts, ef, tr, cb=lambda v: cb(.25 + .5 * v))
        z["lin"] = fq.dummies(S, y, z["X"], z["xs"], ts) if ef == "dummies" else fq.pooled(S, y, z["X"], z["xs"], ts)
        z["pre"] = pretests(x, yn, z["xs"], ts) if o.val["pre"] else None
        if o.val["po"]:
            z["po"] = after(S, y, z["X"], z["xs"], [a["e"] for a in z["j"]], ts, ef == "dummies")
        return z
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Panel quantile threshold regression"), r["out"]
    S, A, x = z["S"], z["j"], r["ctx"]
    groupcards(R, S)
    lab = ["Threshold and effects", "Is there a threshold?"] + (["After the model"] if z.get("po") else []) + ["Before the model"]
    t = dict(zip(lab, st.tabs(lab, key=o.k("tabs"))))
    k = len(xn)
    with t["Threshold and effects"]:
        R.table(pd.DataFrame([[tl(a["tau"]), a["g"], f"[{cell(a['ci'][0], 3)}, {cell(a['ci'][1], 3)}]", 100 * a["share"], a["wald"][0], a["wald"][2], 100 * a["R1"]] for a in A], columns=["Quantile", f"Threshold in {qn}", "95% interval", "Observations below, %", "Equal effects, Wald", "p-value", "Loss saved against one regime, %"]), "Threshold at each quantile",
                "The interval inverts a likelihood ratio (Hansen 2000). The Wald test takes the threshold as known; use the tab Is there a threshold? to decide whether there is one.")
        beta(R, "Effects in the two regimes", [n for n in A[0]["names"] if n != "Constant"], [dict(zip(a["names"], a["b"])) for a in A], [dict(zip(a["names"], np.sqrt(np.maximum(np.diag(a["V"])[:len(a["b"])], 0)))) for a in A], ts)
        nc = min(3, k)
        nr = int(np.ceil(k / nc))
        f = pl.grid(nr, nc, xn)
        for j, n in enumerate(xn):
            for s, (l, c) in enumerate(((f"{qn} up to the threshold", CAT[4]), (f"{qn} above it", CAT[1]))):
                b = np.array([a["b"][s * k + j] for a in A])
                e = np.array([np.sqrt(a["V"][s * k + j, s * k + j]) for a in A])
                pl.band(f, ts, b - 1.96 * e, b + 1.96 * e, c, "", j // nc + 1, j % nc + 1)
                f.add_scatter(x=ts, y=b, mode="lines+markers", name=l, legendgroup=l, showlegend=j == 0, line=dict(color=c, width=2.4), hovertemplate="%{y:.3g}", row=j // nc + 1, col=j % nc + 1)
            f.add_hline(y=0, line=dict(color=GREY, width=1), row=j // nc + 1, col=j % nc + 1)
        f.update_xaxes(title_text="Quantile", row=nr)
        R.fig(pl.finish(f, 110 + 290 * nr, True), "Effects below and above the threshold", "Bands: 95%.")
        nc = min(3, len(A))
        nr = int(np.ceil(len(A) / nc))
        f = pl.grid(nr, nc, [tl(a["tau"]) for a in A])
        for i, a in enumerate(A):
            f.add_scatter(x=a["prof"][0], y=a["prof"][1], mode="lines", line=dict(color=CAT[0], width=2), showlegend=False, hovertemplate="%{x:.3g}: %{y:.3g}<extra></extra>", row=i // nc + 1, col=i % nc + 1)
            f.add_hline(y=a["cv"], line=dict(color=GREY, dash="dash"), row=i // nc + 1, col=i % nc + 1)
        f.update_xaxes(title_text=qn, row=nr)
        R.fig(pl.finish(f, 90 + 250 * nr, unified=False), "Likelihood ratio of the threshold", "The interval is where the line lies below the dashed 95% value.")
        g = np.array([a["g"] for a in A])
        f = go.Figure()
        f.add_scatter(x=ts, y=g, mode="lines+markers", line=dict(color=CAT[0], width=2.4), error_y=dict(type="data", symmetric=False, array=[a["ci"][1] - a["g"] for a in A], arrayminus=[a["g"] - a["ci"][0] for a in A], color=CAT[0]), showlegend=False, hovertemplate="%{y:.3g}<extra></extra>")
        f.update_xaxes(title_text="Quantile")
        f.update_yaxes(title_text=qn)
        R.fig(pl.finish(f, 340, unified=False), "Threshold over the quantiles", "Lines: 95% intervals.")
        i = st.selectbox("Units in the regimes at quantile", range(len(A)), len(A) // 2, format_func=lambda i: tl(A[i]["tau"]), key=o.k("ru"), persist_state=P)
        W = np.full((S.N, S.T), np.nan)
        W[S.id, S.t] = 1 + (z["q"] > A[i]["g"])
        R.fig(pl.heat(W, [x.tlab(v) for v in sorted(set(S.tt))], [x.unit(u) for u in S.ids], "Regime", 1, 2, text=False, height=max(340, min(900, 13 * S.N + 120))), "Regime of each unit and period")
    with t["Is there a threshold?"]:
        gridtest(R, z["test"], f"Possible threshold in {qn}", ts, "Test of one regime", z["g"])
    if z.get("po"):
        with t["After the model"]:
            posttab(o, R, x, z["po"]["F"], S, z["po"], z["xs"])
    with t["Before the model"]:
        pretab(R, z["pre"])
    R.export()


# ============================================================ breaks over time
def page_brk():
    x, o = start("brkp", "Breaks over time at quantiles", "content_cut", "Do the slopes change at unknown dates, how many times, and is it the same date in the tails and at the centre? Adaptive fused lasso, and a test before it.",
                 [D("Zhang, Zhu, Feng and He (2022)", "10.1002/cjs.11659"), D("Qu (2008)", "10.1016/j.jeconom.2008.08.006"), D("Oka and Qu (2011)", "10.1016/j.jeconom.2011.01.005")], "xtquantilebreak")
    with box(o):
        yn, xs = pick(o, x, nx=2, mx=6)
        c = st.columns([1.8, 1, 1, 1])
        ts = taus(o, c[0], "0.25 0.5 0.75")
        kp = o.num(c[1], "kap", "Power of the weights", 1., .5, 3., step=.5)
        rc = o.num(c[2], "rc", "Weight of the criterion", .5, .05, 3., step=.1, help="Larger values give fewer breaks.")
        rp = int(o.int(c[3], "reps", "Bootstrap of the test", 199, 99, 5000, step=100))
        tests(o)

    def go_(cb):
        S, y, X = sample(x, yn, xs)
        if not S.balanced:
            raise ModelError("The search for breaks needs a balanced panel. The data page can balance it.")
        d = np.arange(max(2, int(.1 * S.T)), S.T - max(1, int(.1 * S.T)) + 1)
        z = dict(S=S, y=y, X=X, xs=xs, d=d, test=qnl.scoretest(S, y, X, ts, qnl.breakcols(S, X, d), "dummies", rp))
        cb(.15)
        z["b"] = qnl.shrink(S, y, X, xs, ts, None, kp, rc, cb=lambda v: cb(.15 + .65 * v))
        z["pre"] = pretests(x, yn, xs, ts) if o.val["pre"] else None
        z["no"] = fq.dummies(S, y, X, xs, ts)
        if o.val["po"]:
            z["po"] = after(S, y, X, xs, [a["F"].U[0] for a in z["b"]], ts)
        return z
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Breaks in panel quantile regression"), r["out"]
    S, A, x = z["S"], z["b"], r["ctx"]
    P_ = [x.tlab(v) for v in sorted(set(S.tt))]
    groupcards(R, S, extra={"Breaks": ", ".join(str(len(a["breaks"])) for a in A)})
    lab = ["Breaks and regimes", "Is there a break?", "Choice of the penalty"] + (["After the model"] if z.get("po") else []) + ["Before the model"]
    t = dict(zip(lab, st.tabs(lab, key=o.k("tabs"))))
    with t["Breaks and regimes"]:
        R.table(pd.DataFrame([[tl(a["tau"]), len(a["breaks"]), ", ".join(P_[b] for b in a["breaks"]) or "none", ", ".join(f"{pval(e[2])}" for e in a["eq"]) or ""] for a in A], columns=["Quantile", "Breaks", "First period of the new regime", "Equal slopes before and after, p-values"]), "Breaks found", "The p-values take the dates as known.")
        rows = [[tl(a["tau"]), f"{P_[u]} to {P_[v - 1]}"] + [f"{cell(float(b))}{stars(2 * qt.NORM.sf(abs(b / s)))} ({cell(float(s), 3)})" for b, s in zip(a["b"][j], a["se"][j])] for a in A for j, (u, v) in enumerate(a["regimes"])]
        R.table(pd.DataFrame(rows, columns=["Quantile", "Regime"] + xs), "Slopes in each regime", "Clustered by unit. " + STAR)
        nc = min(3, len(xs))
        nr = int(np.ceil(len(xs) / nc))
        f = pl.grid(nr, nc, xs)
        for j in range(len(xs)):
            for i, a in enumerate(A):
                v = np.concatenate([np.full(e - s, a["b"][g, j]) for g, (s, e) in enumerate(a["regimes"])])
                f.add_scatter(x=P_, y=v, mode="lines", line=dict(color=CAT[i % 8], width=2.6, shape="hvh"), name=tl(a["tau"]), legendgroup=tl(a["tau"]), showlegend=j == 0, hovertemplate="%{y:.3g}", row=j // nc + 1, col=j % nc + 1)
                f.add_scatter(x=P_, y=a["path"][:, j], mode="lines", line=dict(color=CAT[i % 8], width=1, dash="dot"), opacity=.6, showlegend=False, hoverinfo="skip", row=j // nc + 1, col=j % nc + 1)
        R.fig(pl.finish(f, 110 + 290 * nr, True), "Slopes over time", "Solid: regimes. Dotted: slopes that may change in every period, with a very light penalty.")
        coeftab(R, z["no"], "For comparison: no breaks")
    with t["Is there a break?"]:
        gridtest(R, z["test"], "Possible first period of a new regime", ts, "Test of constant slopes", [P_[v] for v in z["d"]])
    with t["Choice of the penalty"]:
        f = pl.grid(1, 2, ["Number of breaks", "Criterion after re-estimation"])
        for i, a in enumerate(A):
            for c, k in ((1, 1), (2, 2)):
                v = np.where(np.isfinite(a["tab"][:, k]), a["tab"][:, k], np.nan)
                f.add_scatter(x=np.log10(a["tab"][:, 0]), y=v, mode="lines+markers", name=tl(a["tau"]), legendgroup=str(i), showlegend=c == 1, line=dict(color=CAT[i % 8], width=2), hovertemplate="%{y:.4g}", row=1, col=c)
        f.update_xaxes(title_text="log₁₀ λ")
        R.fig(pl.finish(f, 380, True), "Breaks along the penalty")
        R.table(pd.DataFrame([[tl(a["tau"]), ", ".join(P_[b] for b in k) or "none", v, "yes" if k == a["breaks"] else ""] for a in A for k, v in sorted(a["ic"].items(), key=lambda q: q[1])[:6]], columns=["Quantile", "Breaks", "Criterion", "Chosen"]), "The best sets of breaks at each quantile")
    if z.get("po"):
        with t["After the model"]:
            posttab(o, R, x, z["po"]["F"], S, z["po"], xs)
    with t["Before the model"]:
        pretab(R, z["pre"])
    R.export()


# ============================================================ latent groups of slopes
def page_grp():
    x, o = start("grpq", "Latent groups of slopes", "workspaces", "Units are sorted into groups that share the same slopes at a quantile. Nobody has to say in advance which unit belongs where, or how many groups there are.",
                 [D("Zhang, Wang and Zhu (2019)", "10.1016/j.jeconom.2019.04.005"), D("Galvao, Juhl, Montes-Rojas and Olmo (2018)", "10.1093/jjfinec/nbx016")], "")
    with box(o):
        yn, xs = pick(o, x, nx=2, mx=6)
        c = st.columns([1.8, 1.4, 1])
        ts = taus(o, c[0], "0.25 0.5 0.75")
        G = o.sel(c[1], "G", "Number of groups", {0: "By the criterion, up to 5"} | {i: str(i) for i in range(1, 9)})
        sr = int(o.int(c[2], "st", "Random starts", 8, 1, 200))
        tests(o)

    def go_(cb):
        S, y, X = sample(x, yn, xs)
        z = dict(S=S, y=y, X=X, xs=xs, g=[], ic=[])
        for i, t in enumerate(ts):
            C = {g: qnl.groups(S, y, X, xs, t, g, sr if g > 1 else 1) for g in (range(1, 6) if not G else [G])}
            z["ic"].append({g: a["ic"] for g, a in C.items()})
            z["g"].append(min(C.values(), key=lambda a: a["ic"]))
            cb(.8 * (i + 1) / len(ts))
        E = []
        for a in z["g"]:
            e = np.empty(S.n)
            for j in range(a["G"]):
                e[a["g"][S.id] == j] = a["F"][j].U[0]
            E.append(e)
        z["one"] = fq.dummies(S, y, X, xs, ts)
        z["hom"] = guard(lambda: qnl_hom(S, y, X, ts))[0]
        z["pre"] = pretests(x, yn, xs, ts) if o.val["pre"] else None
        if o.val["po"]:
            z["po"] = after(S, y, X, xs, E, ts)
        return z
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Latent groups in panel quantile regression"), r["out"]
    S, A, x = z["S"], z["g"], r["ctx"]
    groupcards(R, S, extra={"Groups": ", ".join(str(a["G"]) for a in A)})
    un = [x.unit(u) for u in S.ids]
    lab = ["Groups", "Units", "Before the grouping"] + (["After the model"] if z.get("po") else []) + ["Before the model"]
    t = dict(zip(lab, st.tabs(lab, key=o.k("tabs"))))
    with t["Groups"]:
        ks = sorted(z["ic"][0])
        R.table(pd.DataFrame([[tl(q)] + [c[k] for k in ks] + [a["G"]] for q, c, a in zip(ts, z["ic"], A)], columns=["Quantile"] + [f"{k} group{'s' if k > 1 else ''}" for k in ks] + ["In use"]), "Number of groups", "Information criterion; the lowest value decides.")
        rows = [[tl(q), g + 1, int((a["g"] == g).sum())] + [f"{cell(float(F.b[0, j]))}{stars(F.p[0, j])} ({cell(float(F.se[0, j]), 3)})" for j in range(len(xs))] for q, a in zip(ts, A) for g, F in enumerate(a["F"])]
        R.table(pd.DataFrame(rows, columns=["Quantile", "Group", "Units"] + xs), "Slopes of each group", "Errors clustered by unit take the groups as known. " + STAR)
        i = st.selectbox("Quantile of the figure", range(len(A)), len(A) // 2, format_func=lambda i: tl(ts[i]), key=o.k("gf"), persist_state=P)
        a = A[i]
        M = NS(b=np.array([F.b[0] for F in a["F"]]), se=np.array([F.se[0] for F in a["F"]]))
        from .common import dots
        R.fig(dots(M.b, M.se, [f"Group {g + 1}" for g in range(a["G"])], xs), f"Slopes of the groups, {tl(ts[i])}", "95% intervals.")
    with t["Units"]:
        R.table(pd.DataFrame({x.idv: un} | {tl(q): a["g"] + 1 for q, a in zip(ts, A)}), "Group of each unit", "Groups are numbered from the smallest to the largest slope of the first regressor.")
        W = np.array([a["g"] + 1 for a in A], float)
        R.fig(pl.heat(W, un, [f"{q:g}" for q in ts], "Group", 1, max(2, W.max()), text=False, height=280, ytitle="Quantile"), "Groups over the quantiles")
        if len(A) > 1:
            C = np.array([[np.mean((a["g"][:, None] == a["g"][None]) == (b["g"][:, None] == b["g"][None])) for b in A] for a in A])
            R.fig(pl.heat(C, [f"{q:g}" for q in ts], [f"{q:g}" for q in ts], "Rand index", 0, 1), "Do the quantiles give the same groups?", "Share of the pairs of units that are treated alike. One: identical groups.")
    with t["Before the grouping"]:
        if z["hom"]:
            testtab(R, z["hom"], "Same slopes in all units?", "Galvao, Juhl, Montes-Rojas and Olmo (2018). Groups make sense only when it rejects.", yes="Slopes differ", no="Same slopes")
        coeftab(R, z["one"], "One group: the same slopes for all units")
    if z.get("po"):
        with t["After the model"]:
            posttab(o, R, x, z["po"]["F"], S, z["po"], xs)
    with t["Before the model"]:
        pretab(R, z["pre"])
    R.export()


def qnl_hom(S, y, X, ts):
    from engine.depend import qslope
    return [qt.row(tl(a["tau"]), a["D"], "N(0,1)", a["pD"], "All units share the slopes") for a in qslope(S.cube(y), np.stack([S.cube(X[:, j]) for j in range(X.shape[1])], 2), ts, mean=True)]


# ============================================================ quantile on quantile
def qqfigs(R, z, xn, yn, lab="Effect"):
    B, T, H = z["b"], z["taus"], z["thetas"]
    R.fig(surface(H, T, B, f"Quantile of {xn}", f"Quantile of {yn}", lab), f"Effect of {xn} on {yn}, quantile on quantile")
    f = pl.heat(B, [f"{v:g}" for v in H], [f"{v:g}" for v in T], lab, text=len(T) * len(H) <= 130, fmt=".2f", xtitle=f"Quantile of {xn}", ytitle=f"Quantile of {yn}", height=460)
    f.update_yaxes(autorange=True)
    Z = np.abs(B / z["se"]) if np.isfinite(z["se"]).any() else None
    if Z is not None and len(T) * len(H) > 130:
        i, j = np.nonzero(Z > 1.96)
        f.add_scatter(x=[f"{H[a]:g}" for a in j], y=[f"{T[a]:g}" for a in i], mode="markers", marker=dict(symbol="star", size=6, color="white", line=dict(color="#33291a", width=.6)), hoverinfo="skip", showlegend=False)
    R.fig(f, "Map of the effects", "Stars: significant at 5%." if Z is not None and len(T) * len(H) > 130 else "")
    f = go.Figure(go.Contour(z=B, x=H, y=T, colorscale=pl.scale(), contours=dict(showlabels=True, labelfont=dict(size=11)), colorbar=dict(thickness=14)))
    f.update_xaxes(title_text=f"Quantile of {xn}")
    f.update_yaxes(title_text=f"Quantile of {yn}")
    R.fig(pl.finish(f, 460, unified=False), "Contour lines")


def grid19(o, c, k, label, v):
    return sorted(set(o.nums(c, k, label, v, lo=0, hi=1)))


G19 = " ".join(f"{v:.2f}".rstrip("0") for v in np.arange(.05, .96, .05))


def page_qq():
    x, o = start("qqp", "Quantile on quantile", "grid_on", "The effect of each quantile of the regressor on each quantile of the outcome: do low and high values of the regressor act on the low and the high part of the outcome in the same way?",
                 [D("Sim and Zhou (2015)", "10.1016/j.jbankfin.2015.01.013"), D("Sinha et al. (2023)", "10.1016/j.eneco.2023.107021")], "xtqqr")
    with box(o):
        c = st.columns([1.1, 1.2, 1.8])
        yn = o.sel(c[0], "y", "Dependent variable", x.vars)
        xn = o.sel(c[1], "x", "Regressor", [v for v in x.vars if v != yn])
        zn = o.multi(c[2], "z", "Controls", [v for v in x.vars if v not in (yn, xn)])
        c = st.columns(2)
        T = grid19(o, c[0], "taus", "Quantiles of the dependent variable", G19)
        H = grid19(o, c[1], "th", "Quantiles of the regressor", G19)
        c = st.columns([1.5, 1, 1, 1.4, 1])
        ef = o.sel(c[0], "eff", "Unit effects", {"canay": "Removed first (two-step)", "dummies": "At each quantile", "none": "None"})
        per = o.tog(c[1], "per", "Period effects too", off=ef != "canay")
        bw = o.num(c[2], "h", "Bandwidth", .1, .01, .5, step=.05, help="In ranks of the regressor. Small values follow the data closely and are noisy.")
        rf = o.sel(c[3], "ref", "Quantiles of the regressor", {"pooled": "Of the whole sample", "within": "Inside each unit"})
        G = int(o.int(c[4], "G", "Quantile groups", 4, 2, 10))
        tests(o)

    def go_(cb):
        S, y, W = sample(x, yn, [xn] + zn)
        z = dict(S=S, y=y, X=W, xs=[xn] + zn, q=qnl.qqr(S, y, W[:, 0], W[:, 1:], T, H, bw, ef, per, rf, cb=lambda v: cb(.7 * v)))
        t5 = [T[i] for i in np.unique(np.linspace(0, len(T) - 1, min(9, len(T))).round().astype(int))]
        z["t5"] = t5
        z["gr"] = guard(lambda: qnl.qqgroups(S, y, W[:, 0], W[:, 1:], t5, G, "dummies" if ef != "none" else "none", rf, zn=tuple(zn)))[0]
        z["fe"] = fq.dummies(S, y, W, [xn] + zn, t5) if ef != "none" else fq.pooled(S, y, W, [xn] + zn, t5)
        z["pre"] = pretests(x, yn, [xn] + zn, t5) if o.val["pre"] else None
        if o.val["po"]:
            z["lin"] = guard(qnl.scoretest, S, y, W, [t for t in t5 if .05 < t < .95] or [.5], qnl.kinkcols(W[:, 0], qnl.tgrid(W[:, 0])), ef, 199)[0]
            z["po"] = after(S, y, W, [xn] + zn, z["fe"].U, t5, ef != "none")
        return z
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Panel quantile-on-quantile regression"), r["out"]
    q, S, x = z["q"], z["S"], r["ctx"]
    groupcards(R, S, extra={"Pairs of quantiles": q["b"].size})
    lab = ["Surface", "Significance", "Check with quantile regression", "Quantile groups"] + (["After the model"] if z.get("po") else []) + ["Before the model"]
    t = dict(zip(lab, st.tabs(lab, key=o.k("tabs"))))
    with t["Surface"]:
        qqfigs(R, q, xn, yn)
        R.table(pd.DataFrame(np.column_stack([q["taus"], q["b"]]), columns=[f"{yn} \\ {xn}"] + [f"{v:g}" for v in q["thetas"]]), "Effects", f"Rows: quantiles of {yn}. Columns: quantiles of {xn}.", 2 if len(q["thetas"]) > 14 else 4)
        i = [int(np.argmin(np.abs(q["taus"] - v))) for v in (.1, .5, .9)]
        i = list(dict.fromkeys(i))
        R.fig(pl.lines(q["thetas"], [q["b"][k] for k in i], [f"{yn} at {tl(q['taus'][k])}" for k in i], "Effect", f"Quantile of {xn}", zero=True, bands=[(q["b"][k] - 1.96 * q["se"][k], q["b"][k] + 1.96 * q["se"][k]) for k in i]), "Cuts through the surface", "Bands: 95%.")
    with t["Significance"]:
        with np.errstate(all="ignore"):
            Z = q["b"] / q["se"]
        R.fig(pl.heat(Z, [f"{v:g}" for v in q["thetas"]], [f"{v:g}" for v in q["taus"]], "t statistic", -5, 5, text=False, xtitle=f"Quantile of {xn}", ytitle=f"Quantile of {yn}", height=460), "t statistics", "Clustered by unit; the first step is taken as known.")
        ok = np.isfinite(Z)
        R.table(pd.DataFrame([["Significant at 5%, %", 100 * np.mean(np.abs(Z[ok]) > 1.96)], ["Positive and significant, %", 100 * np.mean(Z[ok] > 1.96)], ["Negative and significant, %", 100 * np.mean(Z[ok] < -1.96)], ["Mean effect", np.nanmean(q["b"])], ["Smallest effect", np.nanmin(q["b"])], ["Largest effect", np.nanmax(q["b"])]], columns=["Summary", "Value"]), "The surface in numbers")
        R.fig(pl.heat(q["r2"], [f"{v:g}" for v in q["thetas"]], [f"{v:g}" for v in q["taus"]], "Pseudo R²", text=False, xtitle=f"Quantile of {xn}", ytitle=f"Quantile of {yn}", height=460), "Local fit")
    with t["Check with quantile regression"]:
        R.fig(pl.lines(q["taus"], [q["avg"], q["qr"]], ["Mean of the surface over the regressor", "Quantile regression"], "Effect", f"Quantile of {yn}", markers=True), "The surface against the quantile regression", "Sim and Zhou (2015): the mean of the surface along the quantiles of the regressor should be close to the quantile regression.")
        k = np.isfinite(q["avg"])
        R.table(pd.DataFrame({"Quantile": q["taus"], "Mean of the surface": q["avg"], "Quantile regression": q["qr"], "Std. error": q["qrse"], "Difference": q["avg"] - q["qr"]}), "Comparison", f"Correlation of the two lines: {np.corrcoef(q['avg'][k], q['qr'][k])[0, 1]:.3f}." if k.sum() > 2 else "")
        if z.get("lin"):
            a = z["lin"]
            tt = [v for v in z["t5"] if .05 < v < .95] or [.5]
            testtab(R, [qt.row(tl(v), a["stat"][i], "sup, bootstrap", a["p"][i], f"The effect of {xn} is the same at all its values") for i, v in enumerate(tt)] + [qt.row("All quantiles", a["joint"][0], "sup, bootstrap", a["joint"][1], "Same effect")], f"Does the effect depend on the level of {xn}?", "When it does not reject, an ordinary quantile regression is enough.", yes="It does", no="It does not")
    with t["Quantile groups"]:
        if z["gr"]:
            F, g = z["gr"]
            coeftab(R, F, f"{xn} in {r['val']['G']} groups", "Differences from the lowest group.")
            process(R, F, names=F.names[:r["val"]["G"] - 1])
    if z.get("po"):
        with t["After the model"]:
            R.note("Checks of the quantile regression with the same regressors.")
            posttab(o, R, x, z["fe"], S, z["po"], z["xs"])
    with t["Before the model"]:
        pretab(R, z["pre"])
    R.export()


def page_krls():
    x, o = start("krlsp", "Quantile on quantile, KRLS", "blur_circular", "A machine learning version: kernel regularised least squares on the part of the sample at each quantile of the regressor, then the quantiles of the pointwise effects.",
                 [D("Adebayo et al. (2024)", "10.1016/j.jclepro.2024.140832"), D("Hainmueller and Hazlett (2014)", "10.1093/pan/mpt019")], "xtqqkrls")
    with box(o):
        c = st.columns([1.1, 1.2, 1.8])
        yn = o.sel(c[0], "y", "Dependent variable", x.vars)
        xn = o.sel(c[1], "x", "Regressor", [v for v in x.vars if v != yn])
        zn = o.multi(c[2], "z", "Controls", [v for v in x.vars if v not in (yn, xn)])
        c = st.columns(2)
        T = grid19(o, c[0], "taus", "Quantiles of the effect", G19)
        H = grid19(o, c[1], "th", "Quantiles of the regressor", G19)
        c = st.columns([1.5, .8, 1, 1, 1])
        sb = o.sel(c[0], "sub", "Part of the sample", {"lower": "All values up to the quantile", "band": "Values around the quantile"})
        bw = o.num(c[1], "bw", "Half-width", .15, .02, .5, step=.05, off=sb == "lower")
        wi = o.tog(c[2], "wi", "Remove unit means", True)
        per = o.tog(c[3], "per", "Remove period means")
        rp = int(o.int(c[4], "reps", "Bootstrap (0: none)", 0, 0, 500, step=20))
        tests(o)

    def go_(cb):
        S, y, W = sample(x, yn, [xn] + zn)
        if S.n > 4000:
            raise ModelError("KRLS needs a matrix of all pairs of observations. Use at most 4000 observations.")
        z = dict(S=S, y=y, X=W, xs=[xn] + zn, q=qnl.qqkrls(S, y, W[:, 0], W[:, 1:], T, H, sb, bw, within=wi, per=per, reps=rp, cb=lambda v: cb(.7 * v)))
        from engine.lin import absorb
        M = np.column_stack([y, W])
        g = ([S.id] if wi else []) + ([S.t] if per else [])
        M = absorb(M, g) if g else M
        z["all"] = qnl.krls(M[:, 0], M[:, 1:])
        z["M"] = M
        z["b"] = np.linalg.lstsq(np.column_stack([M[:, 1:], np.ones(S.n)]), M[:, 0], rcond=None)[0][:-1]
        z["pre"] = pretests(x, yn, [xn] + zn, [.1, .25, .5, .75, .9]) if o.val["pre"] else None
        if o.val["po"]:
            e = z["all"]["e"]
            z["po"] = after(S, M[:, 0], M[:, 1:], z["xs"], np.array([e - np.quantile(e, q) for q in (.1, .5, .9)]), [.1, .5, .9], False)
        return z
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Panel quantile-on-quantile KRLS"), r["out"]
    q, S, a = z["q"], z["S"], z["all"]
    groupcards(R, S, extra={"R² of KRLS, whole sample": f"{a['r2']:.3f}"})
    t = st.tabs(["Surface", "Steps along the regressor", "Whole sample", "After the model", "Before the model"], key=o.k("tabs"))
    with t[0]:
        qqfigs(R, q, xn, yn, "Marginal effect")
        R.table(pd.DataFrame(np.column_stack([q["taus"], q["b"]]), columns=[f"{yn} \\ {xn}"] + [f"{v:g}" for v in q["thetas"]]), "Marginal effects", "", 2 if len(q["thetas"]) > 14 else 3)
        if np.isfinite(q["se"]).any():
            R.table(pd.DataFrame(np.column_stack([q["taus"], q["se"]]), columns=[f"{yn} \\ {xn}"] + [f"{v:g}" for v in q["thetas"]]), "Bootstrap standard errors", "", 2 if len(q["thetas"]) > 14 else 3)
    with t[1]:
        by = [(h, b) for h, b in zip(q["thetas"], q["by"]) if b]
        R.table(pd.DataFrame([[h, b["n"], b["avg"], b["se"], 2 * qt.NORM.sf(abs(b["avg"] / b["se"])), b["r2"]] for h, b in by], columns=[f"Quantile of {xn}", "Observations", "Mean effect", "Std. error", "p-value", "R²"]), "Average marginal effect at each step", "Standard errors of KRLS, which take the observations as independent.")
        A = np.array([[b["avg"], b["se"]] for _, b in by])
        hh = [h for h, _ in by]
        R.fig(pl.lines(hh, [A[:, 0]], ["Mean effect"], "Effect", f"Quantile of {xn}", bands=[(A[:, 0] - 1.96 * A[:, 1], A[:, 0] + 1.96 * A[:, 1])], zero=True, markers=True), "Average marginal effect", "Band: 95%.")
    with t[2]:
        p_ = 2 * qt.NORM.sf(np.abs(a["avg"] / a["se"]))
        Q = np.quantile(a["d"], [.25, .5, .75], axis=0)
        R.table(pd.DataFrame({"Regressor": z["xs"], "Mean effect": a["avg"], "Std. error": a["se"], "p-value": p_, "25% of the effects": Q[0], "Median effect": Q[1], "75% of the effects": Q[2], "Least squares": z["b"]}), "KRLS on the whole sample")
        f = pl.grid(1, 2, ["Pointwise effects", f"Effect along {xn}"])
        f.add_histogram(x=a["d"][:, 0], marker_color=CAT[0], nbinsx=40, showlegend=False, row=1, col=1)
        f.add_scatter(x=z["X"][:, 0], y=a["d"][:, 0], mode="markers", marker=dict(size=5, color=CAT[1], opacity=.45), showlegend=False, hovertemplate="%{x:.3g}: %{y:.3g}<extra></extra>", row=1, col=2)
        f.update_xaxes(title_text="Effect", row=1, col=1)
        f.update_xaxes(title_text=xn, row=1, col=2)
        R.fig(pl.finish(f, 380, unified=False), f"Marginal effects of {xn}")
        e = z["M"][:, 0] - z["M"][:, 1:] @ z["b"]
        R.note(f"KRLS explains {100 * a['r2']:.1f}% of the variation, least squares {100 * (1 - e.var() / z['M'][:, 0].var()):.1f}%. A small gain means that a straight line is enough.")
    with t[3]:
        st.caption("Residuals of KRLS on the whole sample, minus their own quantiles.")
        aftertab(o, R, r["ctx"], S, z.get("po"), z["xs"])
    with t[4]:
        pretab(R, z["pre"])
    R.export()


# ============================================================ treatment effects
QM = {"cic": "Changes in changes (Athey and Imbens 2006)", "panel": "Panel method (Callaway and Li 2019)", "copula": "Stable copula (Callaway, Li and Oka 2018)", "qdid": "Quantile difference in differences", "mdid": "Mean difference in differences"}


def page_qte():
    x, o = start("qtep", "Quantile treatment effects", "science", "What did a policy do to the low and the high end of the outcome among the treated? Several identifying assumptions side by side, with placebo effects before the policy.",
                 [D("Athey and Imbens (2006)", "10.1111/j.1468-0262.2006.00668.x"), D("Callaway and Li (2019)", "10.3982/QE935"), D("Callaway, Li and Oka (2018)", "10.1016/j.jeconom.2018.06.008")], "R: qte")
    bi = [v for v in x.vars if set(x.df[v].dropna().unique()) == {0, 1}]
    with box(o):
        c = st.columns([1.1, 1.3, 2.4])
        yn = o.sel(c[0], "y", "Outcome", [v for v in x.vars if v not in bi] or x.vars)
        if not bi:
            return st.warning("The treatment must be a variable with the values 0 and 1. The data have none.")
        dv = o.sel(c[1], "d", "Treatment, 0 or 1", bi, help="Zero before the policy and one after it for the treated units; or one in all periods for the treated units.")
        m = o.sel(c[2], "m", "Main method", QM)
        tt = sorted(set(x.df._t))
        g = x.df.dropna(subset=[dv])
        on = g[g[dv] == 1]._t.min()
        i0 = max(1, tt.index(on) - 1) if on in tt and g[g._t == on][dv].nunique() > 1 and tt.index(on) > 1 else len(tt) // 2
        c = st.columns([1, 1, .8, 1.6, .8])
        t0 = o.sel(c[0], "t0", "Last period before", {v: x.tlab(v) for v in tt[1:-1]}, index=min(i0, len(tt) - 2) - 1)
        t1 = o.sel(c[1], "t1", "Period after", {v: x.tlab(v) for v in tt if v > t0}, index=min(2, len([v for v in tt if v > t0]) - 1))
        w = int(o.int(c[2], "w", "Periods averaged", 1, 1, max(1, min(10, len(tt) // 3)), help="Means of the outcome over this number of periods on each side."))
        cv = o.multi(c[3], "x", "Covariates (propensity score)", [v for v in x.vars if v not in (yn, dv)], help="Values in the last period before the policy.")
        rp = int(o.int(c[4], "reps", "Bootstrap", 200, 50, 5000, step=50))
        ts = taus(o, st)

    def go_(cb):
        A = x.df.pivot(index="_id", columns="_t", values=yn)
        Dm = x.df.pivot(index="_id", columns="_t", values=dv)
        treat = Dm[t1] == 1
        same = ((Dm.max(1) == Dm.min(1))).all()
        keep = Dm[t1].notna() & (True if same else (Dm[t0] == 0))
        avg = lambda t, s: A[[t + s * k for k in range(w) if t + s * k in A.columns]].mean(axis=1, skipna=False)
        X = x.df[x.df._t == t0].set_index("_id")[cv].reindex(A.index) if cv else None
        ok = lambda *v: keep & np.logical_and.reduce([a.notna() for a in v]) & (X.notna().all(1) if cv else True)

        def one(b, a, z, how, reps, seed=1, cb=None):
            k = ok(a, b, z) if how == "panel" else ok(a, b)
            return qnl.qte(a[k].to_numpy(), b[k].to_numpy(), z[k].to_numpy() if how == "panel" else None, treat[k].to_numpy(), ts, how, X[k].to_numpy(float) if cv else None, reps, seed, cb=cb)
        y1, y0 = avg(t1, 1) if t1 + w - 1 <= tt[-1] else avg(t1, -1), avg(t0, -1)
        ym = A[t0 - 2 * w + 1] if w > 1 and t0 - 2 * w + 1 in A.columns else A[tt[max(tt.index(t0) - w, 0)]]
        z = dict(M={}, msg=[])
        for i, h in enumerate(QM):
            a, e = guard(one, y0, y1, ym, h, rp)
            if a:
                z["M"][h] = a
            else:
                z["msg"].append(f"{QM[h]}: {e}")
            cb(.5 * (i + 1) / len(QM))
        if m not in z["M"]:
            raise ModelError(z["msg"][0])
        ev = []
        L = [v for v in tt if v != t0]
        for i, v in enumerate(L):
            j = tt.index(t0)
            a = guard(one, A[t0], A[v], A[tt[max(j - 1, 0)]], m if m != "panel" else "cic", max(50, rp // 2))[0]
            if a:
                ev.append((v, a))
            cb(.5 + .5 * (i + 1) / len(L))
        k = ok(y1, y0)
        z.update(ev=ev, y1=y1[k].to_numpy(), y0=y0[k].to_numpy(), D=treat[k].to_numpy(bool), A=A, treat=treat[keep], bal=X[k].assign(D=treat[k]) if cv else None, n=int(k.sum()))
        return z
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Quantile effects of a treatment"), r["out"]
    x, V = r["ctx"], r["val"]
    a = z["M"][m]
    T = a["taus"]
    R.cards({"Treated units": a["n"][0], "Comparison units": a["n"][1], "Mean effect on the treated": f"{a['att']:.3g} ({a['attse']:.2g})", "Method": QM[m].split(" (")[0]})
    warnings(R, z["msg"])
    t = st.tabs(["Effects", "Tests", "All methods", "Period by period, placebo", "Distributions", "Before the model"], key=o.k("tabs"))
    with t[0]:
        R.table(pd.DataFrame({"Quantile": T, "Effect": a["e"], "Std. error": a["se"], "p-value": 2 * qt.NORM.sf(np.abs(a["e"] / a["se"])), "95% low": a["e"] - 1.96 * a["se"], "95% high": a["e"] + 1.96 * a["se"], "All quantiles, low": a["e"] - a["c"] * a["se"], "All quantiles, high": a["e"] + a["c"] * a["se"], "Treated": a["q1"], "Treated without the policy": a["q0"]}),
                f"Effect on the quantiles of {V['y']}", "Bootstrap of units within the two groups. The last interval holds for all quantiles together.")
        f = pl.grid(1, 1, None)
        pl.band(f, T, a["e"] - a["c"] * a["se"], a["e"] + a["c"] * a["se"], CAT[3], "All quantiles together", 1, 1, True)
        pl.band(f, T, a["e"] - 1.96 * a["se"], a["e"] + 1.96 * a["se"], CAT[0], "One quantile at a time", 1, 1, True)
        f.add_scatter(x=T, y=a["e"], mode="lines+markers", line=dict(color=pl.main()[0], width=2.6), name="Effect", hovertemplate="%{y:.3g}")
        f.add_hline(y=0, line=dict(color=GREY, width=1))
        f.add_hline(y=a["att"], line=dict(color="#6f624c", dash="dash"))
        f.update_xaxes(title_text="Quantile")
        f.update_yaxes(title_text="Effect on the treated")
        R.fig(pl.finish(f, 430, True), "Quantile treatment effects", "Bands: 95%. Dashed line: mean effect.")
    with t[1]:
        testtab(R, [qt.row(n, s, "sup-t, bootstrap", p, n) for n, s, p, _, _ in a["tests"]] + [qt.row(n + ", mean square", s, "bootstrap", p, n) for n, _, _, s, p in a["tests"]], "Tests over all quantiles", "The last two are tests of stochastic dominance.")
    with t[2]:
        M = z["M"]
        R.fig(pl.lines(T, [v["e"] for v in M.values()], [QM[h].split(" (")[0] for h in M], "Effect", "Quantile", zero=True, markers=True), "The same effect under different assumptions")
        R.table(pd.DataFrame([q for h, v in M.items() for q in ([QM[h].split(" (")[0]] + [cell(float(b), 3) for b in [*v["e"], v["att"]]], [""] + [f"({cell(float(s), 3)})" for s in [*v["se"], v["attse"]]])], columns=["Method"] + [tl(q) for q in T] + ["Mean"]), "All methods", "Standard errors in parentheses.")
        st.markdown("""- *Changes in changes*: the rank of a unit in its group may change, but the outcome without the policy is the same function of an unobserved characteristic in both groups.
- *Panel method*: the change of the outcome depends on its earlier level in the same way as one period before.
- *Stable copula*: the link between the change and the earlier level is the same in the two groups.
- *Quantile difference in differences*: each quantile would have moved in parallel; it depends on the unit of measurement.
- *Mean difference in differences*: the policy-free change is the same for all.""")
    with t[3]:
        ev = z["ev"]
        if ev:
            X = [x.tlab(v) for v, _ in ev]
            k = list(dict.fromkeys([0, len(T) // 2, len(T) - 1]))
            f = pl.grid(1, len(k), [tl(T[i]) for i in k])
            for c, i in enumerate(k):
                b, s = np.array([q["e"][i] for _, q in ev]), np.array([q["se"][i] for _, q in ev])
                f.add_scatter(x=X, y=b, mode="markers", marker=dict(size=8, color=[CAT[4] if v <= V["t0"] else CAT[1] for v, _ in ev]), error_y=dict(type="data", array=1.96 * s, color="#b9a878", thickness=1.3), showlegend=False, hovertemplate="%{x}: %{y:.3g}<extra></extra>", row=1, col=c + 1)
                f.add_hline(y=0, line=dict(color=GREY, width=1), row=1, col=c + 1)
            R.fig(pl.finish(f, 380, unified=False), "Effects period by period", f"Each period against {x.tlab(V['t0'])}. Before the policy the effects should be zero: these are the placebo tests. 95% intervals." + (" The panel method needs two earlier periods, so changes in changes are shown." if m == "panel" else ""))
            R.table(pd.DataFrame([[x.tlab(v), "before" if v < V["t0"] else "after"] + [f"{b:.3g}{stars(2 * qt.NORM.sf(abs(b / s)))}" for b, s in zip(q["e"], q["se"])] + [q["tests"][0][2]] for v, q in ev], columns=["Period", ""] + [tl(q) for q in T] + ["No effect at any quantile, p"]), "Placebo and dynamic effects", STAR)
            b = [q["tests"][0][2] for v, q in ev if v < V["t0"]]
            if b:
                R.note(f"Of {len(b)} periods before the policy, {sum(v < .05 for v in b)} show a placebo effect at 5%." + (" That speaks against the assumption of the method." if sum(v < .05 for v in b) > max(1, .15 * len(b)) else ""), "warning" if sum(v < .05 for v in b) > max(1, .15 * len(b)) else "info")
            R.fig(pl.heat(np.array([q["e"] for _, q in ev]).T, X, [f"{q:g}" for q in T], "Effect", text=False, xtitle="", ytitle="Quantile", mid=0), "Map of the effects over time")
    with t[4]:
        f = go.Figure()
        for q, n, c in ((z["y1"][z["D"]], "Treated, after", CAT[1]), (a["cf"], "Treated, without the policy", CAT[0])):
            if q is not None and len(q) > 4:
                s = np.sort(q)
                f.add_scatter(x=s, y=np.arange(1, len(s) + 1) / len(s), mode="lines", line=dict(color=c, width=2.4, shape="hv"), name=n)
        f.update_xaxes(title_text=V["y"])
        f.update_yaxes(title_text="Share of the units")
        R.fig(pl.finish(f, 400, True, unified=False), "Distribution with and without the policy")
        f = pl.grid(1, 2, ["Before", "After"])
        for c, v in enumerate((z["y0"], z["y1"])):
            for g_, n, col in ((z["D"], "Treated", CAT[1]), (~z["D"], "Comparison", CAT[4])):
                dg.density(f, pd.Series(v[g_]), col, n, 1, c + 1, c == 0)
        R.fig(pl.finish(f, 380, True, unified=False), "The two groups before and after")
    with t[5]:
        d = z["D"]
        from scipy import stats as ss
        rows = [["Outcome before", z["y0"][d].mean(), z["y0"][~d].mean(), (z["y0"][d].mean() - z["y0"][~d].mean()) / z["y0"].std(), ss.ks_2samp(z["y0"][d], z["y0"][~d])[1]]]
        if z["bal"] is not None:
            for v in cv:
                q = z["bal"][v].to_numpy(float)
                rows.append([v, q[d].mean(), q[~d].mean(), (q[d].mean() - q[~d].mean()) / max(q.std(), 1e-12), ss.ks_2samp(q[d], q[~d])[1]])
        R.table(pd.DataFrame(rows, columns=["Variable", "Mean, treated", "Mean, comparison", "Standardised difference", "Same distribution, p (Kolmogorov-Smirnov)"]), "Are the two groups alike before the policy?", "A standardised difference beyond ±0.25 is large.")
        A = z["A"].reindex(z["treat"].index)
        g_ = z["treat"]
        L = []
        for q in (.1, .5, .9):
            L += [(A[g_].quantile(q).to_numpy(), f"Treated, {q:g}"), (A[~g_].quantile(q).to_numpy(), f"Comparison, {q:g}")]
        f = go.Figure()
        for j, (v, n) in enumerate(L):
            f.add_scatter(x=[x.tlab(c) for c in A.columns], y=v, mode="lines", name=n, line=dict(color=CAT[1] if j % 2 == 0 else CAT[4], width=2.4, dash=("dot", "solid", "dash")[j // 2]), hovertemplate="%{y:.3g}")
        f.update_yaxes(title_text=V["y"])
        R.fig(pl.finish(f, 420, True), "Quantiles of the two groups over time", "Lines that move together before the policy support the comparison.")
    R.export()


# ============================================================ networks
def page_net():
    x, o = start("netp", "Network quantile autoregression", "share", "Each unit reacts to its neighbours: spillovers inside the period and one period later, at every quantile, and how a shock to one unit travels through the network.",
                 [D("Zhu, Wang, Wang and Härdle (2019)", "10.1016/j.jeconom.2019.04.034"), D("Xu, Wang, Shin and Zheng (2024)", "10.1080/07350015.2022.2093882")], "nqar, dnqr")
    gv = [v for v in x.vars if x.unit_const(v) and 2 <= x.df[v].nunique() <= max(3, len(x.ids) // 2)]
    with box(o):
        yn, xs = pick(o, x, nx=1)
        c = st.columns([1.5, 1.6, .8, 1.5])
        ts = taus(o, c[0], "0.1 0.25 0.5 0.75 0.9")
        hw = o.sel(c[1], "how", "Network", {"knn": "Units whose outcomes move together", "equal": "All units, equal weights"} | ({"group": "Units of the same group"} if gv else {}) | {"coord": "Units with similar characteristics", "file": "My own matrix"})
        k = int(o.int(c[2], "k", "Neighbours", 4, 1, 50, off=hw not in ("knn", "coord")))
        up = None
        if hw == "group":
            gr = o.sel(c[3], "g", "Group", gv)
        elif hw == "coord":
            co = o.multi(c[3], "co", "Characteristics (unit means)", x.vars, x.vars[1:3])
        elif hw == "file":
            up = c[3].file_uploader("Matrix: one row and column per unit", ["csv", "xlsx", "xls", "txt"], key=o.k("wf"))
        c = st.columns([1.6, 1, 1.6, 1.3])
        dy = o.sel(c[0], "dyn", "Spillover", {1: "Inside the period and lagged", 0: "Lagged only"})
        fe = o.tog(c[1], "fe", "Unit effects", True)
        iv = o.sel(c[2], "iv", "Instruments of the current spillover", {"wy23": "Neighbours of order 2 and 3", "wy2": "Neighbours of order 2", "wy3": "Neighbours of order 3"}, off=not dy)
        vc = o.sel(c[3], "vce", "Standard errors", {"iid": "Independent errors", "cluster": "Clustered by unit", "cs": "Robust to common shocks"})
        tests(o)

    def go_(cb):
        S, y, X = sample(x, yn, xs)
        if not S.balanced:
            raise ModelError("Network models need a balanced panel. The data page can balance it.")
        Y = S.cube(y)
        if hw == "file":
            if up is None:
                raise ModelError("Load the matrix first.")
            d = dt.read(up.name, up.getvalue(), 0, None, None)
            d = d.select_dtypes("number")
            if d.shape[1] == S.N + 1:
                d = d.iloc[:, 1:]
            if d.shape != (S.N, S.N):
                raise ModelError(f"The matrix has {d.shape[0]} rows and {d.shape[1]} columns; the sample has {S.N} units. Keep the order of the units of the data page.")
            W = qnet.rowstd(d.to_numpy(float))
        else:
            f = x.df.groupby("_id")
            W = qnet.weights(Y, hw, k, f[gr].first().reindex(S.ids).to_numpy() if hw == "group" else None, f[co].mean().reindex(S.ids).to_numpy(float) if hw == "coord" and co else None)
        F, O = qnet.netqr(S, y, X, xs, W, ts, bool(dy), fe, iv, vc, cb=lambda v: cb(.6 * v))
        z = dict(S=S, F=F, O=O, W=W, Y=Y)
        ps = []
        rg = np.random.default_rng(1)
        for q, a in zip(ts, O):                                                # Moran statistic of the scores, units permuted
            E = (q - (a["e"].reshape(S.N, -1) < 0)).T
            I = lambda A: (A * (A @ W.T)).sum() / (A * A).sum()
            v = I(E)
            b = np.array([I(E[:, rg.permutation(S.N)]) for _ in range(199)])
            A = E - E.mean(0)
            ps.append([tl(q), v, (1 + (np.abs(b - b.mean()) >= abs(v - b.mean())).sum()) / 200, float((a["e"] < 0).mean()), np.corrcoef(A[1:].ravel(), A[:-1].ravel())[0, 1]])
        z["ps"] = ps
        z["alt"] = {h: guard(qnet.netqr, S, y, X, xs, qnet.weights(Y, h, k), ts, bool(dy), fe, iv, vc)[0] for h in ("knn", "equal") if h != hw}
        z["pre"] = pretests(x, yn, xs, ts) if o.val["pre"] and xs else None
        if o.val["po"] and xs:
            E = np.array([a["e"].reshape(S.N, -1).T for a in O])
            z["po"] = aftercube(x.df, yn, xs, E, S.ids, S.ts[-E.shape[1]:], ts)
        return z
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Network quantile regression"), r["out"]
    F, O, S, x = z["F"], z["O"], z["S"], r["ctx"]
    un = [x.unit(u) for u in S.ids]
    W = z["W"]
    groupcards(R, S, extra={"Links": int((W > 0).sum()), "Density of the network": f"{100 * (W > 0).sum() / (S.N * (S.N - 1)):.1f}%"})
    lab = ["Coefficients", "Shocks through the network", "The network", "Stability and instruments", "After the model"] + (["Before the model"] if xs else [])
    t = dict(zip(lab, st.tabs(lab, key=o.k("tabs"))))
    with t["Coefficients"]:
        coeftab(R, F, f"{F.label}: {yn}", "Network, current: effect of the neighbours in the same period; network, lagged: one period later; own lag: persistence.")
        process(R, F, names=[n for n in F.names if n != "Constant"])
        if F.m > 1:
            testtab(R, qt.shifttests(F, [n for n in F.names if n != "Constant"]), "Are the effects the same at all quantiles?", "" if F.joint else "Quantiles are treated as independent.", yes="They change", no="Same")
    with t["Shocks through the network"]:
        c = st.columns([1.4, 1, 1])
        j = c[0].selectbox("Shock to", range(S.N), format_func=lambda i: un[i], key=o.k("sj"), persist_state=P)
        i = c[1].selectbox("Quantile", range(len(O)), len(O) // 2, format_func=lambda i: tl(ts[i]), key=o.k("sq"), persist_state=P)
        H = c[2].number_input("Horizon", 2, 60, 10, key=o.k("sh"), persist_state=P)
        G = qnet.netirf(O[i], j, H)
        od = np.argsort(-np.abs(G).max(0))[:12]
        f = go.Figure()
        for a, u in enumerate(od):
            f.add_scatter(x=np.arange(H + 1), y=G[:, u], mode="lines", name=un[u], line=dict(color=CAT[a % 8], width=3 if u == j else 1.8, dash="solid" if a < 8 else "dot"), hovertemplate="%{y:.3g}")
        f.update_xaxes(title_text="Periods after the shock")
        f.update_yaxes(title_text="Response")
        R.fig(pl.finish(f, 440, True), f"Shock of one unit to {un[j]}, {tl(ts[i])}", "The twelve strongest responses.")
        Q = [qnet.netirf(a, j, H) for a in O]
        R.fig(pl.lines(np.arange(H + 1), [q.sum(1) - q[:, j] for q in Q], [tl(q) for q in ts], "Sum over the other units", "Periods after the shock", zero=True), "Total spillover to the others at each quantile")
        tot = np.array([np.linalg.solve(np.eye(S.N) - O[i]["A"], O[i]["G0"])]) if O[i]["radius"] < 1 else None
        if tot is not None:
            M = tot[0]
            off = M - np.diag(np.diag(M))
            R.table(pd.DataFrame({x.idv: un, "Own long-run effect": np.diag(M), "Given to others": off.sum(0), "Received from others": off.sum(1), "Net": off.sum(0) - off.sum(1)}).sort_values("Given to others", ascending=False), f"Long-run spillovers, {tl(ts[i])}", "Response to a permanent shock of one unit.")
    with t["The network"]:
        R.fig(pl.network(W, un, True), "Links between the units", "Arrows run from the unit that reacts to the neighbours it follows.")
        R.fig(pl.heat(W, un, un, "Weight", 0, float(W.max()), text=False, height=max(420, min(850, 13 * S.N + 120))), "Weights", "Each row sums to one.")
        dgr = (W > 0).sum(0)
        R.table(pd.DataFrame({x.idv: un, "Followed by": dgr, "Follows": (W > 0).sum(1), "Weight received": W.sum(0)}).sort_values("Followed by", ascending=False), "Central units")
        A = {"Network in use": F} | {{"knn": "Units that move together", "equal": "Equal weights"}[h]: a[0] for h, a in z["alt"].items() if a}
        if len(A) > 1:
            side(R, A, "Other networks", [n for n in F.names if n != "Constant"], "How much do the results depend on the network?")
    with t["Stability and instruments"]:
        R.table(pd.DataFrame([[tl(q), a["radius"], "stable" if a["radius"] < 1 else "not stable", a["R1"]] + ([a["F"]] if dy else []) for q, a in zip(ts, O)], columns=["Quantile", "Largest root", "System", "Pseudo R²"] + (["First stage F"] if dy else [])), "Stability", "Roots below one: shocks fade." + (" An F below 10 means weak instruments: prefer the lagged spillover only." if dy else ""))
        if dy and O[0]["F"] < 10:
            R.note(f"The instruments of the current spillover are weak (F = {O[0]['F']:.1f}). Prefer the model with the lagged spillover only, or another network.", "warning")
        if dy:
            nc = min(3, len(O))
            nr = int(np.ceil(len(O) / nc))
            f = pl.grid(nr, nc, [tl(q) for q in ts])
            for a, q in enumerate(O):
                f.add_scatter(x=q["grid"], y=q["crit"], mode="lines", line=dict(color=CAT[0], width=2), showlegend=False, hovertemplate="%{x:.3g}: %{y:.3g}<extra></extra>", row=a // nc + 1, col=a % nc + 1)
                f.add_vline(x=float(F.b[a, 0]), line=dict(color=CAT[1], dash="dash"), row=a // nc + 1, col=a % nc + 1)
            R.fig(pl.finish(f, 90 + 240 * nr, unified=False), "Criterion of the current spillover", "The estimate is the lowest point: the instruments have no effect left there.")
    with t["After the model"]:
        R.table(pd.DataFrame(z["ps"], columns=["Quantile", "Moran statistic of the scores", "p-value", "Share below the fit", "Autocorrelation of the scores"]), "What is left along the network", "Moran: dependence along the network that the model has not explained; p-values from 199 permutations of the units.")
        if xs:
            aftertab(o, R, x, S, z.get("po"), xs)
    if xs:
        with t["Before the model"]:
            pretab(R, z["pre"])
    R.export()


# ============================================================ quantile GARCH
def page_garch():
    x, o = start("garq", "Quantile GARCH and value at risk", "query_stats", "Risk of many series together: the conditional quantile follows its own past volatility, and series with similar dynamics are grouped and estimated jointly. With backtests of the value at risk.",
                 [D("Zhu, Li, Zhang and Li (2026)", "10.1080/07350015.2025.2526418"), D("Xiao and Koenker (2009)", "10.1198/jasa.2009.tm09170"), D("Christoffersen (1998)", "10.2307/2527341")], "xtpanelgarch")
    short = len(set(x.df._t)) < 100
    with box(o):
        c = st.columns([1.4, 1.4, 1.6])
        if short:
            ex = o.tog(c[2], "ex", "Use the example of daily returns", True, help="Your panel has fewer than 100 periods. The example has 12 simulated markets and 500 days.")
        else:
            ex = False
        if ex:
            x = dt.Panel(pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample_data", "demo_returns.csv")), "market", "day")
            o.ctx = x
        v = o.sel(c[0], "v" + ("x" if ex else ""), "Returns", x.vars)
        q = o.sel(c[1], "tau", "Quantile", [.01, .025, .05, .1, .9, .95, .975, .99], index=2)
        c = st.columns(3)
        ga = o.tog(c[0], "g0", "Group the constants", True)
        gb = o.tog(c[1], "g1", "Group the shock effects", True)
        gc = o.tog(c[2], "g2", "Group the persistence", True)
    if short and not ex:
        return st.warning("Quantile GARCH needs at least 100 periods.")

    def go_(cb):
        S = Sample(x.df, [v], True)
        if not S.balanced:
            raise ModelError("This model needs a balanced panel.")
        Y = S.cube(S.y(v))
        a = qnet.qgarch(Y, float(q), (ga, gb, gc), cb=lambda w: cb(.9 * w))
        A = []
        for i in range(S.N):
            e = np.abs(Y[:, i])
            n = len(e)
            z = e - e.mean()
            r_ = np.array([(z[l:] * z[:-l]).sum() / (z @ z) for l in range(1, 11)])
            Q = n * (n + 2) * (r_ ** 2 / (n - np.arange(1, 11))).sum()
            A.append([Q, CHI2.sf(Q, 10), float(((Y[:, i] - Y[:, i].mean()) ** 4).mean() / Y[:, i].var() ** 2), r_[0]])
        return dict(S=S, Y=Y, a=a, bt=qnet.backtest(a["hit"], float(q), a["Q"], Y), arch=A, un=[x.unit(i) for i in S.ids], tl=[x.tlab(i) for i in sorted(set(S.tt))])
    r = run(o, go_, "Estimate")
    if not r:
        return
    R, z = report(o, r, "Panel quantile GARCH"), r["out"]
    a, Y, un = z["a"], z["Y"], z["un"]
    if ex:
        R.note("The simulated daily returns of 12 markets are used, not the panel of the data page.")
    B, tot = z["bt"]
    R.cards({"Series": Y.shape[1], "Periods": Y.shape[0], "Groups (ω, α, β)": ", ".join(str(int(g)) for g in a["g"]), "Violations": f"{100 * tot['rate']:.2f}% for {100 * tot['nominal']:g}%"})
    t = st.tabs(["Coefficients and groups", "Value at risk", "Backtests", "Before the model"], key=o.k("tabs"))
    with t[0]:
        se = np.sqrt(np.maximum(np.diag(a["V"]), 0))
        R.table(pd.DataFrame([[n, b, s, 2 * qt.NORM.sf(abs(b / s)) if s > 0 else np.nan] for n, b, s in zip(a["names"], a["th"], se)], columns=["Coefficient", "Estimate", "Std. error", "p-value"]), f"Joint estimates, {tl(q)}", "Quantile = ω + α × (|y(t-1)| + β |y(t-2)| + β² |y(t-3)| + ...).")
        R.table(pd.DataFrame({x.idv: un, "ω": a["P"][:, 0], "α": a["P"][:, 1], "β": a["P"][:, 2], "Group of ω": a["lab"][:, 0] + 1, "Group of α": a["lab"][:, 1] + 1, "Group of β": a["lab"][:, 2] + 1, "ω alone": a["P0"][:, 0], "α alone": a["P0"][:, 1], "β alone": a["P0"][:, 2]}), "Coefficients of each series", "Alone: estimated from that series only.")
        f = pl.grid(1, 3, ["ω", "α", "β"])
        for j in range(3):
            od = np.argsort(a["P0"][:, j])
            f.add_scatter(x=np.arange(1, len(un) + 1), y=a["P0"][od, j], mode="markers", name="Each series alone", showlegend=j == 0, text=[un[i] for i in od], marker=dict(size=9, color=[CAT[g % 8] for g in a["lab"][od, j]]), hovertemplate="%{text}: %{y:.3g}<extra></extra>", row=1, col=j + 1)
            f.add_scatter(x=np.arange(1, len(un) + 1), y=a["P"][od, j], mode="lines", name="Group estimate", showlegend=j == 0, line=dict(color="#33291a", width=1.6, shape="hvh"), hoverinfo="skip", row=1, col=j + 1)
        f.update_xaxes(title_text="Series, sorted")
        R.fig(pl.finish(f, 400, True, unified=False), "Groups found in the sorted coefficients", "Colours: groups.")
        R.table(pd.DataFrame([[("ω", "α", "β")[int(b[0])], b[1], int(b[2]), b[3]] for b in a["bic"]], columns=["Coefficient", "Threshold", "Groups", "Criterion"]), "Choice of the number of groups")
    with t[1]:
        i = st.selectbox("Series", range(len(un)), format_func=lambda i: un[i], key=o.k("sr"), persist_state=P)
        f = go.Figure()
        f.add_scatter(x=z["tl"], y=Y[:, i], mode="lines", name="Returns", line=dict(color="#c9b98f", width=1), hovertemplate="%{y:.3g}")
        f.add_scatter(x=z["tl"][1:], y=a["Q"][1:, i], mode="lines", name=f"Quantile {q:g}", line=dict(color=CAT[1], width=2), hovertemplate="%{y:.3g}")
        h = (Y[:, i] < a["Q"][:, i]) if q < .5 else (Y[:, i] > a["Q"][:, i])
        h[0] = False
        f.add_scatter(x=[z["tl"][k] for k in np.flatnonzero(h)], y=Y[h, i], mode="markers", name="Violations", marker=dict(size=7, color=CAT[6]), hovertemplate="%{y:.3g}")
        R.fig(pl.finish(f, 440, True), f"Returns and conditional quantile: {un[i]}")
        R.fig(pl.heat(a["Q"][1:].T, z["tl"][1:], un, "Quantile", text=False, height=max(320, 22 * len(un) + 120)), "Conditional quantiles of all series")
        nx = np.array([a["P"][k, 0] + a["P"][k, 1] * (np.abs(Y[-1, k]) + a["P"][k, 2] * (a["Q"][-1, k] - a["P"][k, 0]) / (a["P"][k, 1] or np.nan)) for k in range(len(un))])
        g = [(Y[1:, k][h_]).mean() if (h_ := (Y[1:, k] < a["Q"][1:, k]) if q < .5 else (Y[1:, k] > a["Q"][1:, k])).any() else np.nan for k in range(len(un))]
        R.table(pd.DataFrame({x.idv: un, "Last quantile": a["Q"][-1], "Next period": nx, "Mean return beyond the quantile": g}), "Value at risk for the next period")
    with t[2]:
        R.table(pd.DataFrame([[un[i], 100 * b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8]] for i, b in enumerate(B)] + [["All series", 100 * tot["rate"], tot["uc"], tot["p"]] + [np.nan] * 6], columns=[x.idv, "Violations, %", "Coverage", "p-value", "Independence", "p-value ", "Both", "p-value  ", "Dynamic quantile", "p-value   "]), "Backtests", "Kupiec (1995), Christoffersen (1998), Engle and Manganelli (2004). None should reject.")
        R.fig(pl.heat(B[:, [2, 4, 6, 8]].T, un, ["Coverage", "Independence", "Both", "Dynamic quantile"], "p-value", 0, .2, text=False, height=280), "p-values of the backtests", "Dark cells reject; colours stop at 0.2.")
        R.fig(pl.bars(un, [100 * B[:, 0]], "Violations, %"), "Violations of each series", f"Nominal: {100 * tot['nominal']:g}%.")
    with t[3]:
        R.table(pd.DataFrame([[u] + v for u, v in zip(un, z["arch"])], columns=[x.idv, "Ljung-Box of |y|, 10 lags", "p-value", "Kurtosis", "First autocorrelation of |y|"]), "Is there volatility to model?", "If the size of the returns is not autocorrelated, a constant quantile is enough.")
        R.fig(pl.panels(np.asarray(z["tl"]), [Y[:, k] for k in range(min(9, len(un)))], un[:9], "Return", ""), "The series")
    R.export()
