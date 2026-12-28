"""Description of the panel before any model."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from ui import diag as dg, plots as pl
from ui.kit import P, Opt, header, panel, report, run
from . import units as un
from .common import CAT


def page_explore():
    x = panel()
    o = Opt("exp", x)
    header("Explore the panel", "travel_explore", "Where does the variation come from: differences between units, or changes over time? Every unit on its own, all units together, groups, correlation matrices, dependence between units, missing and outlying values.", "", "xtsum, xttab, xtline, xtpretest summary, xtcd2, pwcorr; R: panelView, plotmeans, coplot")
    with st.container(border=True, key="opt_exp"):
        c = st.columns([1, 2.4])
        y = o.sel(c[0], "y", "Main variable", x.vars)
        xs = o.multi(c[1], "x", "Compared with", [v for v in x.vars if v != y], [v for v in x.vars if v != y][:3], mx=8)
        c = st.columns(3)
        wh = o.num(c[0], "w", "Outlier limit, times the interquartile range", 1.5, 1., 6., step=.5)
        gv = [v for v in x.vars if x.unit_const(v) and 2 <= x.df[v].nunique() <= 8]
        o.sel(c[1], "lab", "Groups of units", {"q": "Four groups by the mean of the main variable"} | {v: v for v in gv}, index=1 if gv else 0, help="Variables that are constant in each unit and have at most eight values can form the groups.")
    r = run(o, lambda cb: dict(dep=un.depcalc(x, [y] + xs)), "Describe")
    if not r:
        return
    V = r["val"]
    y, xs = V["y"], V["x"]
    vs = [y] + xs
    R = report(o, r, "Description of the panel")
    d = x.df[["_id", "_t"] + vs].replace([np.inf, -np.inf], np.nan)
    ids, ts = np.unique(d._id), np.arange(d._t.min(), d._t.max() + 1)
    Bm, Ct = d.groupby("_id")[vs].mean(), d.groupby("_id")[vs].count()
    Wd = d[vs] - Bm.reindex(d._id).to_numpy() + d[vs].mean().to_numpy()
    full = len(ids) * len(ts)
    R.cards({"Units": len(ids), "Periods": len(ts), "Rows": len(d), "Cells of the full grid that are filled": f"{100 * len(d) / full:.1f}%"})
    t = st.tabs(["Variation", "Distributions", "Each unit", "All units together", "Groups", "Correlation matrix", "Relations", "Dependence", "Missing values", "Outliers"], key=o.k("tabs"))
    with t[0]:
        rows = []
        for v in vs:
            a, n = d[v].dropna(), Ct[v]
            for k, s, m in (("Overall", a, a.mean()), ("Between units", Bm[v].dropna(), a.mean()), ("Within units", Wd[v].dropna(), a.mean())):
                rows.append([v if k == "Overall" else "", k, m if k == "Overall" else np.nan, s.std(), s.min(), s.max(), f"{len(a)} rows" if k == "Overall" else f"{(n > 0).sum()} units" if k[0] == "B" else f"{n[n > 0].mean():.1f} periods on average"])
        q = pd.DataFrame(rows, columns=["Variable", "Variation", "Mean", "Std. deviation", "Minimum", "Maximum", "Number"])
        R.table(q.assign(Mean=[f"{m:.4f}" if np.isfinite(m) else "" for m in q.Mean]), "Variation between and within units", "Within values are deviations from the unit mean plus the overall mean, as in xtsum. Fixed effects use only the within variation; random effects use both.", numbers=q)
        s = np.array([[Bm[v].std(), Wd[v].std()] for v in vs])
        sh = s ** 2 / np.maximum((s ** 2).sum(1, keepdims=True), 1e-300)
        f = pl.bars(vs, [100 * sh[:, 0], 100 * sh[:, 1]], "Share of the variance, %", names=["Between units", "Within units"])
        f.update_layout(barmode="stack")
        R.fig(f, "Where the variation comes from", "Shares of the sum of the between and the within variance.")
        rows = []
        for v in vs:
            a = dg.acf((d[v] - Bm[v].reindex(d._id).to_numpy()).dropna().to_numpy(), d._id[d[v].notna()], d._t[d[v].notna()], min(4, len(ts) - 2)) if len(ts) > 3 else np.empty((0, 2))
            rk = d.pivot(index="_id", columns="_t", values=v)
            sp = [stats.spearmanr(rk[a_], rk[b_], nan_policy="omit")[0] for a_, b_ in zip(rk.columns, rk.columns[1:]) if rk[[a_, b_]].dropna().shape[0] > 3 and rk[a_].nunique() > 1]
            rows.append([v] + [float(a[j, 0]) if j < len(a) else np.nan for j in range(3)] + [float(np.mean(sp)) if sp else np.nan])
        R.table(pd.DataFrame(rows, columns=["Variable", "Within autocorrelation, lag 1", "Lag 2", "Lag 3", "Stability of ranks"]), "Persistence", "Autocorrelations of deviations from the unit means; they are biased downwards in short panels. Stability of ranks: mean rank correlation between one period and the next.", 3)
    with t[1]:
        nc = min(3, len(vs))
        f = pl.grid(int(np.ceil(len(vs) / nc)), nc, vs)
        for j, v in enumerate(vs):
            for i, (a, n) in enumerate(((d[v], "Overall"), (Bm[v], "Between units"), (Wd[v], "Within units"))):
                dg.density(f, a, CAT[i], n, j // nc + 1, j % nc + 1, j == 0, i == 0)
            f.add_vline(x=d[v].mean(), line=dg.AX, row=j // nc + 1, col=j % nc + 1)
        R.fig(pl.finish(f, 100 + 270 * int(np.ceil(len(vs) / nc)), True, unified=False), "Distributions", "Kernel densities. Dashed line: mean.")
        def jb(a):
            a = a.dropna()
            q = stats.jarque_bera(a)
            return [len(a), a.mean(), a.median(), a.std(), a.skew(), a.kurt() + 3, float(q[0]), float(q[1])]
        R.table(pd.DataFrame([[v] + jb(d[v]) for v in vs], columns=["Variable", "Observations", "Mean", "Median", "Std. deviation", "Skewness", "Kurtosis", "Jarque-Bera", "p-value"]), "Shape of the distributions", "The Jarque-Bera p-value treats the rows as independent.", 3)
        v = st.selectbox("Variable", vs, key=o.k("bx"), persist_state=P)
        od = Bm[v].sort_values().index
        R.fig(dg.box([d.loc[d._id == i, v].dropna() for i in od], [x.unit(i) for i in od], v, xtitle="Units, from the lowest to the highest mean"), f"{v} in each unit")
        R.fig(dg.box([d.loc[d._t == a, v].dropna() for a in ts], [x.tlab(a) for a in ts], v), f"{v} in each period")
    with t[2]:
        un.eachunit(R, o, x, d, vs)
    with t[3]:
        v = st.selectbox("Variable ", vs, key=o.k("mv"), persist_state=P)
        R.fig(pl.series(x, v, list(ids), x.time), f"{v}: paths of all units", "Thin lines: units. Dark line: mean over the units.")
        R.fig(un.fan(x, d, v), f"{v}: spread of the units over time")
        a = d.groupby("_t")[v].agg(["mean", "std", "count"]).reindex(ts)
        b = d.groupby("_id")[v].agg(["mean", "std", "count"]).sort_values("mean")
        R.fig(dg.means([x.tlab(i) for i in ts], a["mean"], a["std"] / np.sqrt(a["count"]), f"Mean of {v}", ref=d[v].mean()), f"{v}: mean of each period", "95% intervals over the units. Dashed line: overall mean. Shared movements call for period effects.")
        R.fig(dg.means([x.unit(i) for i in b.index], b["mean"], b["std"] / np.sqrt(b["count"]), f"Mean of {v}", "Units", ref=d[v].mean(), line=False), f"{v}: mean of each unit", "95% intervals over the periods. Different levels call for unit effects.")
        R.fig(pl.panels(x.time(ts), [a["std"].to_numpy(), (a["std"] / a["mean"].abs()).to_numpy()], ["Standard deviation over units", "Coefficient of variation"], nc=2, zero=False), f"{v}: dispersion over time", "A falling dispersion is called sigma convergence.")
        w = d.pivot(index="_id", columns="_t", values=v).reindex(index=ids, columns=ts)
        R.fig(pl.heat(w.to_numpy(), [x.tlab(i) for i in ts], [x.unit(i) for i in ids], v, text=False, height=max(320, min(900, 14 * len(ids) + 120))), f"{v}: every unit and period", "Empty cells are missing.")
    with t[4]:
        un.groups(R, o, x, d, vs, V["lab"])
    with t[5]:
        un.matrices(R, o, d, vs, Bm, Wd)
    with t[7]:
        un.dependence(R, o, x, r["out"]["dep"])
    with t[6]:
        if not xs:
            st.info("Choose at least one variable to compare with.")
        if xs:
            nm = [x.unit(i) for i in d._id]
            it = []
            for v in xs[:6]:
                it += [(f"{v}: raw data", d[v], d[y], v, nm), (f"{v}: unit means", Bm[v], Bm[y], v, [x.unit(i) for i in Bm.index]), (f"{v}: within units", Wd[v], Wd[y], v, nm)]
            R.fig(dg.cloud([tuple(np.asarray(b) if j in (1, 2) else b for j, b in enumerate(i)) for i in it], y), f"{y} against each variable", "The curve is a smooth local fit. When the three columns differ, the unit effects are correlated with the variable.")
            rows = []
            for v in xs:
                g = d[[v, y]].dropna()
                l, q = np.polyfit(g[v], g[y], 1), np.polyfit(g[v] - g[v].mean(), g[y], 2)
                R2 = lambda e: 1 - (e ** 2).sum() / ((g[y] - g[y].mean()) ** 2).sum()
                w = Wd[[v, y]].dropna()
                rows.append([v, l[0], R2(g[y] - np.polyval(l, g[v])), q[0], R2(g[y] - np.polyval(q, g[v] - g[v].mean())), np.polyfit(Bm[v], Bm[y], 1)[0] if Bm[v].std() > 0 else np.nan, np.polyfit(w[v], w[y], 1)[0] if w[v].std() > 1e-10 else np.nan])
            R.table(pd.DataFrame(rows, columns=["Variable", "Slope, raw data", "R², line", "Coefficient of the square", "R², with the square", "Slope between units", "Slope within units"]), f"Simple relations with {y}")
            k = len(vs)
            f = pl.grid(k, k, None)
            for i in range(k):
                for j in range(k):
                    if i == j:
                        dg.density(f, d[vs[i]], CAT[i % 8], vs[i], i + 1, j + 1, False)
                    else:
                        g = d[[vs[j], vs[i]]].dropna()
                        dg.dots(f, g[vs[j]].to_numpy()[::max(1, len(g) // 1200)], g[vs[i]].to_numpy()[::max(1, len(g) // 1200)], CAT[i % 8], i + 1, j + 1, size=4, op=.45)
                    if i == k - 1:
                        f.update_xaxes(title_text=vs[j], row=k, col=j + 1)
                    if j == 0:
                        f.update_yaxes(title_text=vs[i], row=i + 1, col=1)
            f.update_xaxes(showticklabels=False)
            f.update_yaxes(showticklabels=False)
            R.fig(pl.finish(f, 130 + 150 * k, unified=False), "All pairs of variables", "Diagonal: density of the variable.")
    with t[8]:
        m = [int(full - d[v].notna().sum()) for v in vs]
        R.table(pd.DataFrame([[v, full, full - a, a, 100 * a / full, "complete" if a == 0 else "low" if a < .05 * full else "moderate" if a < .2 * full else "high"] for v, a in zip(vs, m)], columns=["Variable", "Cells of the grid", "Present", "Missing", "Missing, %", "Level"]), "Missing values", "Out of all units times all periods. Low: under 5%. High: 20% or more.", 2)
        w = np.zeros((len(ids), len(ts)))
        a = d.assign(n=d[vs].isna().sum(axis=1)).pivot(index="_id", columns="_t", values="n").reindex(index=ids, columns=ts)
        w = a.fillna(len(vs)).to_numpy()
        if w.any():
            R.fig(pl.heat(w, [x.tlab(i) for i in ts], [x.unit(i) for i in ids], "Missing variables", 0, len(vs), text=False, height=max(320, min(900, 14 * len(ids) + 120))), "Where values are missing", "Number of the chosen variables without a value.")
        pt = a.notna().astype(int).apply(lambda s: "".join("1" if b else "." for b in s), axis=1).value_counts()
        R.table(pd.DataFrame([[k, int(b), 100 * b / len(ids)] for k, b in pt.head(12).items()], columns=["Pattern of the periods (1: present)", "Units", "%"]), "Participation patterns", "The twelve most frequent, as in xtdescribe.", 1)
    with t[9]:
        rows, L = [], []
        for v in vs:
            for k, a in (("Overall", d[v]), ("Within units", Wd[v])):
                a1, a3 = a.quantile(.25), a.quantile(.75)
                q = V["w"] * (a3 - a1)
                b = (a < a1 - q) | (a > a3 + q)
                rows.append([v, k, a1, a3, a3 - a1, a1 - q, a3 + q, int(b.sum()), 100 * b.sum() / max(a.notna().sum(), 1)])
                L += [[v, k, x.unit(d._id[i]), x.tlab(d._t[i]), d[v][i], "high" if a[i] > a3 else "low"] for i in a.index[b]]
        R.table(pd.DataFrame(rows, columns=["Variable", "Values", "First quartile", "Third quartile", "Interquartile range", "Lower limit", "Upper limit", "Outliers", "Outliers, %"]), "Outlying values by the interquartile range", f"Limit: {V['w']:g} times the range beyond the quartiles. The within rows find values that are unusual for their own unit.")
        if L:
            R.table(pd.DataFrame(L, columns=["Variable", "Values", x.idv, x.tv, "Value", "Side"]).head(500), "List of outlying values", show=True)
        R.note("Influence on the estimates is measured on the page Outliers and influence.")
    R.export()
