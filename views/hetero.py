"""Distribution of dynamics over the units."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import hetdyn as hd
from engine.base import ModelError
from ui import plots as pl
from ui.kit import Opt, advanced, header, panel, report, run
from .common import CAT, D, LEV, guard, warnings

P = [.05, .1, .25, .5, .75, .9, .95]


def page_hetdyn():
    x = panel()
    o = Opt("hd", x)
    header("Heterogeneous dynamics", "insights", "How the mean, the variance and the persistence of a variable differ between units. No model is imposed, and the bias of short series is removed by the jackknife.",
           ", ".join([D("Okui and Yanagi (2019)", "10.1016/j.jeconom.2019.04.036"), D("Okui and Yanagi (2020)", "10.1093/ectj/utz019")]), "phmoment, phkd, phecdf (R: panelhetero)")
    with st.container(border=True, key="opt_hd"):
        c = st.columns([2, 2])
        vs = o.multi(c[0], "v", "Variables", x.vars, x.vars[:1])
        ms = o.multi(c[1], "ms", "Bias correction", list(hd.METHODS), list(hd.METHODS), names=hd.METHODS)
        c = st.columns(4)
        kv = int(o.int(c[0], "kv", "Order of the autocovariance (0: variance)", 0, 0, 12))
        kr = int(o.int(c[1], "kr", "Order of the autocorrelation", 1, 1, 12))
        B = int(o.int(c[2], "B", "Bootstrap samples of units", 500, 100, 10000, step=100))
        lv = o.sel(c[3], "lv", "Confidence level", LEV)
        with advanced("Further options"):
            c = st.columns(4)
            dm = o.tog(c[0], "dm", "Remove cross-section means", False, help="Subtracts the mean of each period: removes shocks common to all units.")
            bw = o.num(c[1], "bw", "Bandwidth multiplier", 1., .2, 5., step=.1, help="Times the plug-in bandwidth of Sheather and Jones.")
            ng = int(o.int(c[2], "ng", "Points on each curve", 101, 21, 401, step=10))
            sd = int(o.int(c[3], "seed", "Random seed", 1, 0))
    if not vs or not ms:
        st.warning("Choose at least one variable and one method.")
        st.stop()

    def go(cb):
        out, msg = {}, []
        for i, v in enumerate(vs):
            z, e = guard(hd.wide, x.df, v, dm)
            if z is None:
                msg.append(e if e.startswith(v) else f"{v}: {e}")
                continue
            Y, ids, lost = z
            W = hd.draws(len(Y), B, sd)
            M = {}
            for m in ms:
                S, e = guard(hd.splits, Y, kv, kr, m)
                if S is None:
                    msg.append(f"{v}: {e}")
                    continue
                q = S[0][1]
                M[m] = dict(mom=hd.moments(S, W, lv), cdf=[hd.cdf(S, j, W, hd.grid(q[:, j], ng), lv) for j in range(3)], q=[hd.quantiles(S, j, W, P, lv) for j in range(3)],
                            kd=[hd.density(S, j, hd.grid(q[:, j], ng), bw * hd.bandwidth(q[:, j]), lv) for j in range(3)])
            if M:
                out[v] = dict(M=M, Q=hd.quantities(Y, kv, kr), ids=ids, lost=lost, T=Y.shape[1])
            cb((i + 1) / len(vs))
        if not out:
            raise ModelError(" ".join(dict.fromkeys(msg)))
        return dict(out=out, msg=list(dict.fromkeys(msg)))
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    R = report(o, r, "Heterogeneous dynamics")
    warnings(R, z["msg"])
    L = V["lv"]
    N3 = ["Mean", "Variance" if V["kv"] == 0 else f"Autocovariance, order {V['kv']}", f"Autocorrelation, order {V['kr']}"]
    lab = [a.replace("autocovariances", "variances").replace("autocovariance", "variance") if V["kv"] == 0 else a for a in hd.MOMENTS]
    for t, (v, d) in zip(st.tabs(list(z["out"]), key=o.k("tabs")), z["out"].items()):
        with t:
            R.cards({"Units": len(d["ids"]), "Periods": d["T"], "Units left out": d["lost"]})
            if d["lost"]:
                R.note(f"{v}: {d['lost']} units with missing periods were left out.")
            M = d["M"]
            R.table(pd.DataFrame([[lab[i], hd.METHODS[m], a["mom"]["b"][i], a["mom"]["se"][i], a["mom"]["lo"][i], a["mom"]["hi"][i]] for i in range(9) for m, a in M.items()],
                                 columns=["Quantity", "Bias correction", "Estimate", "Std. error", f"{L}% low", f"{L}% high"]), f"Moments of the distribution over units: {v}", f"Standard errors and intervals from {V['B']} bootstrap samples of units. The spread between the rows of one quantity shows the bias of short series. Jackknife estimates of a variance can fall below zero, and of a correlation outside -1 and 1, by sampling error.")
            f = pl.grid(1, 3, N3)
            g = pl.grid(1, 3, N3)
            for j in range(3):
                for i, (m, a) in enumerate(M.items()):
                    for h, c in ((f, a["kd"][j]), (g, a["cdf"][j])):
                        if i == len(M) - 1:
                            pl.band(h, c["x"], c["lo"], c["hi"], pl.rgba(CAT[i], .2), f"{L}% interval, {hd.METHODS[m].lower()}", 1, j + 1, j == 0)
                        h.add_scatter(x=c["x"], y=c["f"], mode="lines", line=dict(color=CAT[i], width=2.4), name=hd.METHODS[m], legendgroup=m, showlegend=j == 0, row=1, col=j + 1)
            f.update_yaxes(rangemode="tozero")
            R.fig(pl.finish(f, 400, True, unified=False), f"Density over the units: {v}", "Kernel densities of the unit-specific quantities. A narrow density supports a common value.")
            R.fig(pl.finish(g, 400, True, unified=False), f"Distribution function over the units: {v}", "Share of units with a value below the horizontal axis.")
            R.table(pd.DataFrame([[N3[j], hd.METHODS[m], f"{100 * p:g}%", a["q"][j]["q"][i], a["q"][j]["se"][i], a["q"][j]["lo"][i], a["q"][j]["hi"][i]] for j in range(3) for m, a in M.items() for i, p in enumerate(P)],
                                 columns=["Quantity", "Bias correction", "Quantile", "Estimate", "Std. error", f"{L}% low", f"{L}% high"]), f"Quantiles over the units: {v}", "From the bias-corrected distribution functions.", show=len(M) == 1)
            s = np.unique(np.linspace(0, V["ng"] - 1, 11).astype(int))
            for key, ti, no in (("kd", "Density", "The interval uses the spread of the contributions of the units."), ("cdf", "Distribution function", "Pointwise bootstrap intervals.")):
                R.table(pd.DataFrame([[N3[j], hd.METHODS[m], a[key][j]["x"][i], a[key][j]["f"][i], a[key][j]["lo"][i], a[key][j]["hi"][i]] for j in range(3) for m, a in M.items() for i in s],
                                     columns=["Quantity", "Bias correction", "Value", ti, f"{L}% low", f"{L}% high"]), f"{ti} at chosen values: {v}", no, show=False)
            R.table(pd.DataFrame([[N3[j], next(iter(M.values()))["kd"][j]["h"]] for j in range(3)], columns=["Quantity", "Bandwidth"]), f"Bandwidths: {v}", show=False)
            un = pd.DataFrame(d["Q"], columns=N3)
            un.insert(0, x.idv, [x.unit(i) for i in d["ids"]])
            f = pl.grid(1, 3, [f"{N3[0]} and {N3[1].lower()}", f"{N3[0]} and {N3[2].lower()}", f"{N3[1]} and {N3[2].lower()}"])
            for k, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
                f.add_scatter(x=d["Q"][:, a], y=d["Q"][:, b], mode="markers", text=un[x.idv], hovertemplate="%{text}: %{x:.3f}, %{y:.3f}<extra></extra>", marker=dict(color=CAT[k], size=7, opacity=.75), showlegend=False, row=1, col=k + 1)
                f.update_xaxes(title_text=N3[a], row=1, col=k + 1)
                f.update_yaxes(title_text=N3[b], row=1, col=k + 1)
            R.fig(pl.finish(f, 400, unified=False), f"The units: {v}", "One point for each unit, without bias correction.")
            R.table(un, f"Values of each unit: {v}", "Without bias correction.", show=False)
    R.export()
