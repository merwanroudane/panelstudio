"""Look at the data before any model: every unit, all units together, within and between, correlations, heterogeneity over units and over time."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import variation as va
from ui import diag as dg, plots as pl
from ui.kit import P, Opt, header, panel
from ui.report import Report, cell, stars
from . import units as un
from .common import CAT, dec

GREY, DARK = un.GREY, pl.INK
SHOW = {"lev": "Values", "wit": "Deviations from the unit mean (within)", "dif": "First differences", "std": "Standardised in each unit", "idx": "Index, first period = 100"}


def start(key, title, icon, text, stata, one=False):
    """Header, choice of the variables (shared by the pages of this group) and the report."""
    x = panel()
    o = Opt("look", x)
    header(title, icon, text, "", stata)
    if not x.vars:
        st.warning("The data have no numeric variable.")
        st.stop()
    box = st.container(border=True, key="opt_" + key)
    with box:
        vs = o.multi(st, "vars", "Variables", x.vars, x.vars[:4], mx=9, help="The choice is kept on all pages of the group Look at the data. The first variable is the main one, on the vertical axis of the scatter plots.")
    if not vs:
        st.info("Choose at least one variable.")
        st.stop()
    d = x.df[["_id", "_t"] + vs].copy()
    return x, o, box, vs, d


def rep(key, title, x, o):
    return Report(key, title, {"Units": f"{x.idv}, {x.df._id.nunique()}", "Periods": f"{x.tv}, {x.tlab(x.df._t.min())} to {x.tlab(x.df._t.max())}"} | dict(o.lab))


def after(*links):
    st.markdown("**Continue with**")
    for c, (k, l) in zip(st.columns(len(links)), links):
        c.page_link(st.session_state["pages"][k], label=l, icon=":material/arrow_forward:")


def change(d, v, how):
    g = d.groupby("_id")[v]
    if how == "wit":
        return d[v] - g.transform("mean")
    if how == "dif":
        return g.diff().where(d.groupby("_id")._t.diff() == 1)
    if how == "std":
        return (d[v] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    if how == "idx":
        return 100 * d[v] / g.transform("first").replace(0, np.nan)
    return d[v]


def paths(f, x, d, v, color, r=None, c=None, show=False, name="Units", top=400):
    """Paths of all units as one thin line with breaks; many units are thinned out."""
    ids = d._id.unique()
    if len(ids) > top:
        ids = np.sort(np.random.default_rng(0).choice(ids, top, False))
    X, Y, N = [], [], []
    for i, a in d[d._id.isin(ids)].groupby("_id"):
        s = a.set_index("_t")[v].reindex(np.arange(a._t.min(), a._t.max() + 1))
        X += list(x.time(s.index)) + [None]
        Y += list(s) + [np.nan]
        N += [x.unit(i)] * (len(s) + 1)
    f.add_scatter(x=X, y=Y, text=N, mode="lines", line=dict(color=color, width=1), name=name, legendgroup=name, showlegend=show, hovertemplate="%{text}: %{y:.4g}<extra></extra>", connectgaps=False, row=r, col=c)


def gridfor(n, titles, nc=2, h=290):
    nc = min(nc, n)
    nr = int(np.ceil(n / nc))
    return pl.grid(nr, nc, titles), nr, nc, 110 + h * nr


# ================================================================== every unit
def page_units():
    x, o, box, vs, d = start("lunits", "Figures of every unit", "grid_view", "One small figure for each unit, for the variable of your choice, then all variables of the unit together, and the relation with the regressors unit by unit.", "xtline, twoway by()")
    ids = list(np.unique(d._id))
    with box:
        c = st.columns([1.2, 1.7, 1, 1.5])
        v = o.sel(c[0], "v", "Variable to draw", vs)
        how = o.sel(c[1], "how", "Show", SHOW)
        n = o.sel(c[2], "n", "Units in a figure", {12: "12", 24: "24", 48: "48", 0: "All"}, index=1) or len(ids)
        k = int(np.ceil(len(ids) / n))
        nm = {a: f"{x.unit(ids[a * n])} to {x.unit(ids[min((a + 1) * n, len(ids)) - 1])}" for a in range(k)}
        a = o.sel(c[3], f"part{n}_{k}", "Which units", nm)
        c = st.columns(3)
        same = o.tog(c[0], "same", "Same vertical axis", help="Switch on to compare the levels of the units, off to see the movements of each unit.")
        mean = o.tog(c[1], "mean", "Mean over all units in grey", True)
    pick = ids[a * n:(a + 1) * n]
    R = rep("lunits", "Figures of every unit", x, o)
    e = d.assign(**{v: change(d, v, how)})
    lab = v if how == "lev" else f"{v}, {SHOW[how].lower()}"
    R.fig(un.small(x, e, v, pick, same=same, mean=mean), f"{lab}: every unit on its own", f"{nm[a]}. " + ("Grey: mean over all units. " if mean else "") + "Dotted: mean of the unit. The export holds the units shown here.")
    if len(vs) > 1:
        z = d.copy()
        for w in vs:
            z[w] = change(d, w, "std")
        nc = 4
        nr = int(np.ceil(len(pick) / nc))
        f = pl.make_subplots(nr, nc, subplot_titles=[x.unit(i) for i in pick], horizontal_spacing=.04, vertical_spacing=min(.13, .5 / nr))
        for j, i in enumerate(pick):
            q = z[z._id == i].set_index("_t").reindex(np.arange(d._t.min(), d._t.max() + 1))
            for m, w in enumerate(vs):
                f.add_scatter(x=x.time(q.index), y=q[w], mode="lines", line=dict(color=CAT[m % 8], width=1.8), name=w, legendgroup=w, showlegend=j == 0, hovertemplate="%{y:.3g}<extra>" + w + "</extra>", row=j // nc + 1, col=j % nc + 1)
        f.update_yaxes(nticks=4)
        f.update_xaxes(nticks=4)
        R.fig(pl.finish(f, 110 + (170 if nr > 1 else 230) * nr, True, unified=False), "All variables of each unit", "Every variable has mean zero and standard deviation one in each unit, so that variables of different size share one axis.")
        w = st.selectbox(f"Relation of {vs[0]} with", vs[1:], key=o.k("rel"), persist_state=P)
        R.fig(un.fits(x, d, vs[0], w, pick), f"{vs[0]} against {w}: every unit on its own", "Lines of the units that differ much from the common slope point to different slopes. The page Heterogeneity compares all of them.")
    R.table(un.unitstats(x, d, v, [u for u in vs if u != v][:4]), f"{v}: description of every unit", "Trend: slope of a straight line in time; its p-value ignores serial correlation.", 3)
    R.export()
    after(("lall", "All units together"), ("lwb", "Within and between"))


# ================================================================== all units
def page_all():
    x, o, box, vs, d = start("lall", "All units together", "stacked_line_chart", "The paths of all units in one figure, with the mean and the median, the spread of the units over time, and a map of all units and periods.", "xtline, overlay; R: panelView")
    ids, ts = np.unique(d._id), np.arange(d._t.min(), d._t.max() + 1)
    with box:
        c = st.columns([1.4, 2])
        v = o.sel(c[0], "v", "Variable to draw", vs, help="For the larger figures. The first figure shows all chosen variables.")
        hi = o.multi(c[1], "hi", "Units to highlight", list(ids), [], names={i: x.unit(i) for i in ids}, mx=8)
    R = rep("lall", "All units together", x, o)
    f, nr, nc, h = gridfor(len(vs), vs)
    for j, w in enumerate(vs):
        r, c = j // nc + 1, j % nc + 1
        paths(f, x, d, w, "rgba(199,130,20,.28)", r, c, j == 0)
        g = d.groupby("_t")[w].agg(["mean", "median"])
        for q, col, ds in (("mean", DARK, None), ("median", CAT[1], "dash")):
            f.add_scatter(x=x.time(g.index), y=g[q], mode="lines", line=dict(color=col, width=2.5, dash=ds), name=q.capitalize() + " over units", legendgroup=q, showlegend=j == 0, hovertemplate="%{y:.4g}", row=r, col=c)
    R.fig(pl.finish(f, h, True, unified=False), "All units and all variables", "Thin lines: units. A mean far from the median is the work of a few units.")
    f = go.Figure()
    paths(f, x, d, v, "rgba(199,130,20,.30)" if not hi else "rgba(150,140,120,.22)", show=True)
    for j, i in enumerate(hi):
        a = d[d._id == i]
        f.add_scatter(x=x.time(a._t), y=a[v], mode="lines+markers", line=dict(color=CAT[(j + 2) % 8], width=2.4), marker=dict(size=5), name=x.unit(i), hovertemplate="%{y:.4g}")
    g = d.groupby("_t")[v].agg(["mean", "median"])
    f.add_scatter(x=x.time(g.index), y=g["mean"], mode="lines", line=dict(color=DARK, width=2.8), name="Mean over units", hovertemplate="%{y:.4g}")
    f.add_scatter(x=x.time(g.index), y=g["median"], mode="lines", line=dict(color=CAT[1], width=2.4, dash="dash"), name="Median over units", hovertemplate="%{y:.4g}")
    f.update_yaxes(title_text=v)
    R.fig(pl.finish(f, 460, True, unified=False), f"{v}: paths of all units", f"{len(ids)} units." + (" The figure draws 400 of them." if len(ids) > 400 else "") + " Move over a line to see its unit.")
    R.fig(un.fan(x, d, v), f"{v}: spread of the units over time", "Bands that widen over time mean that the units move apart.")
    w = d.pivot(index="_id", columns="_t", values=v).reindex(index=ids, columns=ts)
    w = w.loc[w.mean(1).sort_values().index]
    R.fig(pl.heat(w.to_numpy(), [x.tlab(i) for i in ts], [x.unit(i) for i in w.index], v, text=False, height=max(320, min(900, 14 * len(ids) + 120))), f"{v}: every unit and period", "Units sorted by their mean. Empty cells are missing.")
    q = d.groupby("_t")[v].quantile([.1, .25, .5, .75, .9]).unstack()
    a = d.groupby("_t")[v].agg(["count", "mean", "std", "min", "max"])
    R.table(pd.DataFrame({x.tv: [x.tlab(i) for i in a.index], "Units": a["count"].to_numpy(), "Mean": a["mean"].to_numpy(), "Std. deviation": a["std"].to_numpy(), "Minimum": a["min"].to_numpy(), "10%": q[.1].to_numpy(), "Median": q[.5].to_numpy(), "90%": q[.9].to_numpy(), "Maximum": a["max"].to_numpy()}), f"{v}: description of every period", "", 3)
    R.export()
    after(("lwb", "Within and between"), ("lhet", "Heterogeneity"))


# ================================================================== within and between
def withinfig(x, d, vs):
    """Deviations from the unit means over time."""
    f, nr, nc, h = gridfor(len(vs), vs)
    for j, v in enumerate(vs):
        r, c = j // nc + 1, j % nc + 1
        e = d[["_id", "_t"]].assign(**{v: change(d, v, "wit")})
        s = e[v].std()
        g = e.groupby("_t")[v].mean()
        t = x.time(g.index)
        pl.band(f, t, np.full(len(g), -s), np.full(len(g), s), pl.rgba(CAT[3], .22), "One within standard deviation", r, c, j == 0)
        paths(f, x, e, v, pl.rgba(CAT[4], .38), r, c, j == 0, "Deviation of each unit from its own mean")
        f.add_scatter(x=t, y=g, mode="lines", line=dict(color=DARK, width=2.6), name="Mean deviation", showlegend=j == 0, hovertemplate="%{y:.4g}", row=r, col=c)
        f.add_hline(y=0, line=dg.AX, row=r, col=c)
    return pl.finish(f, h, True, unified=False)


def betweenfig(x, d, vs):
    """Unit means from low to high, with the range of each unit."""
    f, nr, nc, h = gridfor(len(vs), vs)
    for j, v in enumerate(vs):
        r, c = j // nc + 1, j % nc + 1
        a = va.centre(d, v, "_id").dropna(subset=["mean"]).sort_values("mean")
        k = np.arange(1, len(a) + 1)
        n = [x.unit(i) for i in a.index]
        f.add_scatter(x=k, y=a["mean"], mode="markers", marker=dict(size=7 if len(a) <= 100 else 4, color=CAT[0], line=dict(color="white", width=.6)), text=n, name="Mean of the unit", showlegend=j == 0,
                      error_y=dict(type="data", symmetric=False, array=a["max"] - a["mean"], arrayminus=a["mean"] - a["min"], color="rgba(120,105,75,.45)", thickness=1.1, width=0), hovertemplate="%{text}: %{y:.4g}<extra></extra>", row=r, col=c)
        f.add_hline(y=d[v].mean(), line=dg.AX, row=r, col=c)
        f.update_xaxes(title_text="Units, from the lowest to the highest mean", row=r, col=c)
        if len(a) <= 20:
            f.update_xaxes(tickvals=k, ticktext=n, tickangle=-60, row=r, col=c)
    return pl.finish(f, h + 40, True, unified=False)


def threeviews(x, d, y, v):
    """Overall, between and within scatter plots with straight lines."""
    V = va.views(d, y, v)
    N = ["Overall", "Between units", "Within units"]
    L = {k: va.line(*V[k][:3]) for k in V}
    f = pl.grid(1, 3, [f"{k}: slope {cell(L[k][0], 3)}" for k in N])
    for j, k in enumerate(N):
        a, b, _, i = V[k]
        dg.dots(f, np.asarray(a), np.asarray(b), CAT[(0, 1, 4)[j]], 1, j + 1, [x.unit(q) for q in i], size=5 if len(a) > 300 else 7, op=.45 if len(a) > 300 else .7)
        if np.isfinite(L[k][0]):
            e = np.array([np.min(a), np.max(a)])
            f.add_scatter(x=e, y=L[k][2] + L[k][0] * e, mode="lines", line=dict(color=DARK, width=2.4), showlegend=False, hoverinfo="skip", row=1, col=j + 1)
        f.update_xaxes(title_text=v, row=1, col=j + 1)
    f.update_yaxes(title_text=y, col=1)
    return pl.finish(f, 400, unified=False), L


def sumtable(d, vs):
    B, _, W = va.parts(d, vs)
    C = d.groupby("_id")[vs].count()
    rows = []
    for v in vs:
        n = C[v][C[v] > 0]
        for k, s in (("Overall", d[v]), ("Between", B[v]), ("Within", W[v])):
            s = s.dropna()
            rows.append([v if k == "Overall" else "", k, d[v].mean() if k == "Overall" else np.nan, d[v].median() if k == "Overall" else np.nan, s.std(), s.min(), s.max(), f"N = {len(s)}" if k == "Overall" else f"n = {len(n)}" if k == "Between" else f"T = {n.mean():.4g}" + ("" if n.nunique() == 1 else " (mean)")])
    return pd.DataFrame(rows, columns=["Variable", "Variation", "Mean", "Median", "Std. deviation", "Minimum", "Maximum", "Observations"])


def blank(q, cols):
    return q.assign(**{c: [cell(m) if np.isfinite(m) else "" for m in q[c]] for c in cols})


def page_wb():
    x, o, box, vs, d = start("lwb", "Within and between", "swap_vert", "How much of each variable is a lasting difference between units, and how much is change within a unit over time? Fixed effects use only the second part.", "xtsum, xtreg be, xtreg fe")
    R = rep("lwb", "Within and between", x, o)
    q = sumtable(d, vs)
    R.table(blank(q, ["Mean", "Median"]), "Overall, between and within", "Between: means of the units. Within: deviations from the unit mean plus the overall mean, as in xtsum.", numbers=q)
    T = {v: va.twoway(*[d.dropna(subset=[v])[k] for k in (v, "_id", "_t")]) for v in vs}
    sh = 100 * np.array([T[v]["share"] for v in vs])
    f = pl.bars(vs, list(sh.T), "Share of the variance, %", names=["Between units", "Common changes over time", "Within units, own changes"], colors=[CAT[0], CAT[1], CAT[4]])
    f.update_layout(barmode="stack")
    R.fig(f, "Where the variation comes from", "Shares of the total sum of squares: unit effects first, then period effects, then the rest.")
    R.table(pd.DataFrame([[v, *(100 * T[v]["share"]), T[v]["icc"]] for v in vs], columns=["Variable", "Between units, %", "Common changes over time, %", "Own changes of the units, %", "Intraclass correlation"]), "Decomposition of the variance", "Intraclass correlation: correlation of two values of the same unit. Close to one: the variable hardly changes within units.", 2)
    st.markdown("#### Within units")
    R.fig(withinfig(x, d, vs), "Within: change of every unit around its own mean", "A variable with flat lines has little within variation, and fixed effects estimate its coefficient imprecisely.")
    st.markdown("#### Between units")
    R.fig(betweenfig(x, d, vs), "Between: mean of every unit", "Dots: means of the units. Vertical lines: from the lowest to the highest value of the unit. Dashed: overall mean.")
    B, _, W = va.parts(d, vs)
    f, nr, nc, h = gridfor(len(vs), vs, 3, 270)
    for j, v in enumerate(vs):
        for i, (a, n) in enumerate(((d[v], "Overall"), (B[v], "Between"), (W[v], "Within"))):
            dg.density(f, a, CAT[(2, 0, 4)[i]], n, j // nc + 1, j % nc + 1, j == 0, i == 0)
    R.fig(pl.finish(f, h, True, unified=False), "Distributions: overall, between and within", "Kernel densities around the same overall mean.")
    if len(vs) > 1:
        st.markdown(f"#### The relation of {vs[0]} with the other variables")
        rows = []
        for v in vs[1:]:
            f, L = threeviews(x, d, vs[0], v)
            R.fig(f, f"{vs[0]} and {v}: overall, between and within", "Different slopes between and within mean that the unit effects are related to the variable: random effects are then in doubt.")
            rows += [[v] + [f"{cell(L[k][0])}{stars(2 * va.stats.norm.sf(abs(L[k][0] / L[k][1]))) if L[k][1] > 0 else ''} ({cell(L[k][1])})" if np.isfinite(L[k][0]) else "–" for k in L]]
        R.table(pd.DataFrame(rows, columns=["Variable", "Overall", "Between units", "Within units", "First differences"]), f"Simple slopes of {vs[0]} in four views", "Regressions with one regressor. Conventional standard errors in parentheses. *** p<0.01, ** p<0.05, * p<0.10.")
    n = [x.unit(i) for i in B.index]
    R.table(pd.DataFrame({x.idv: n} | {v: B[v].to_numpy() for v in vs}), "Between table: mean of every unit", "", 3)
    S = d.groupby("_id")[vs].std().reindex(B.index)
    R.table(pd.DataFrame({x.idv: n} | {v: S[v].to_numpy() for v in vs}), "Within table: standard deviation of every unit", "", 3)
    R.export()
    after(("lcorr", "Correlation matrices"), ("lhet", "Heterogeneity"), ("effects", "Pooled, fixed or random?"))


# ================================================================== correlation
def page_corr():
    x, o, box, vs, d = start("lcorr", "Correlation matrices", "grid_on", "The correlation of the variables overall, between units, within units and in first differences, then unit by unit and period by period.", "pwcorr, spearman, xtsum; R: corrplot")
    R = rep("lcorr", "Correlation matrices", x, o)
    if len(vs) < 2:
        st.info("Choose at least two variables.")
        return
    B, _, W = va.parts(d, vs)
    un.matrices(R, o, d, vs, B, W)
    k = len(vs)
    f = pl.grid(k, k, None)
    for i in range(k):
        for j in range(k):
            if i == j:
                dg.density(f, d[vs[i]], CAT[i % 8], vs[i], i + 1, j + 1, False)
            else:
                g = d[[vs[j], vs[i]]].dropna()
                s = max(1, len(g) // 1200)
                dg.dots(f, g[vs[j]].to_numpy()[::s], g[vs[i]].to_numpy()[::s], CAT[i % 8], i + 1, j + 1, size=4, op=.45)
            if i == k - 1:
                f.update_xaxes(title_text=vs[j], row=k, col=j + 1)
            if j == 0:
                f.update_yaxes(title_text=vs[i], row=i + 1, col=1)
    f.update_xaxes(showticklabels=False)
    f.update_yaxes(showticklabels=False)
    R.fig(pl.finish(f, 130 + 150 * k, unified=False), "All pairs of variables", "Diagonal: density of the variable.")
    st.markdown(f"#### Does the correlation with {vs[0]} differ between units and over time?")
    c = {b: pd.DataFrame({v: {i: (a[vs[0]].corr(a[v]) if a[[vs[0], v]].dropna().shape[0] > 3 and a[v].std() > 1e-12 and a[vs[0]].std() > 1e-12 else np.nan) for i, a in d.groupby(b)} for v in vs[1:]}) for b in ("_id", "_t")}
    q = c["_id"].dropna(how="all")
    if len(q):
        q = q.loc[q[q.columns[0]].sort_values().index]
        R.fig(pl.heat(q.to_numpy(), vs[1:], [x.unit(i) for i in q.index], "Correlation", -1, 1, text=len(q) <= 40, height=max(320, min(1000, 20 * len(q) + 120))), f"Correlation with {vs[0]} in every unit", "Computed over the periods of each unit. Trends raise these correlations.")
    q = c["_t"].dropna(how="all")
    if len(q) > 1:
        R.fig(pl.lines(x.time(q.index), [q[v] for v in q], list(q), f"Correlation with {vs[0]}", zero=True, markers=len(q) <= 40), f"Correlation with {vs[0]} in every period", "Computed over the units of each period.")
    rows = [[v, lab] + [float(s.mean()), float(s.median()), float(s.min()), float(s.max()), 100 * float((s > 0).mean())] for v in vs[1:] for b, lab in (("_id", "Units"), ("_t", "Periods")) for s in [c[b][v].dropna()] if len(s)]
    if rows:
        R.table(pd.DataFrame(rows, columns=["Variable", "Over", "Mean", "Median", "Minimum", "Maximum", "Positive, %"]), f"Summary of the correlations with {vs[0]}", "", 3)
    R.export()
    after(("collin", "Multicollinearity"), ("lhet", "Heterogeneity"))


# ================================================================== heterogeneity
def centrefig(x, d, vs, by, how, sort=False):
    """Mean with its interval and median with its quartiles, for every unit or every period."""
    f, nr, nc, h = gridfor(len(vs), vs)
    un_ = by == "_id"
    for j, v in enumerate(vs):
        r, c = j // nc + 1, j % nc + 1
        a = va.centre(d, v, by).dropna(subset=["mean"])
        if sort:
            a = a.sort_values("median" if how == "median" else "mean")
        k = np.arange(1, len(a) + 1) if un_ else x.time(a.index)
        n = [x.unit(i) if un_ else x.tlab(i) for i in a.index]
        mode = "markers" if un_ else "lines+markers"
        sz = 7 if len(a) <= 60 else 4
        if how != "median":
            f.add_scatter(x=k, y=a["mean"], mode=mode, marker=dict(size=sz, color=CAT[0]), line=dict(color=CAT[0], width=1.9), text=n, name="Mean, 95% interval", legendgroup="m", showlegend=j == 0,
                          error_y=dict(type="data", array=1.96 * a.se.fillna(0), color=pl.rgba(CAT[0], .5), thickness=1.3, width=2 if len(a) <= 60 else 0), hovertemplate="%{text}: mean %{y:.4g}<extra></extra>", row=r, col=c)
        if how != "mean":
            f.add_scatter(x=k, y=a["median"], mode=mode, marker=dict(size=sz, color=CAT[1], symbol="diamond"), line=dict(color=CAT[1], width=1.9, dash="dash"), text=n, name="Median, middle 50%" if how == "median" or not un_ else "Median", legendgroup="q", showlegend=j == 0,
                          error_y=dict(type="data", symmetric=False, array=a.q3 - a["median"], arrayminus=a["median"] - a.q1, color=pl.rgba(CAT[1], .38), thickness=1.3, width=2 if len(a) <= 60 else 0) if how == "median" or not un_ else None, hovertemplate="%{text}: median %{y:.4g}<extra></extra>", row=r, col=c)
        f.add_hline(y=d[v].median() if how == "median" else d[v].mean(), line=dg.AX, row=r, col=c)
        if un_ and len(a) <= 20:
            f.update_xaxes(tickvals=k, ticktext=n, tickangle=-60, row=r, col=c)
        elif un_:
            f.update_xaxes(title_text="Units, from low to high" if sort else "Units, in the order of the data", row=r, col=c)
    return pl.finish(f, h + (40 if un_ else 0), True, unified=False)


def slopefig(x, S, y, v, by):
    s = S.dropna(subset=["b"])
    t = va.stats.t.isf(.025, np.maximum(s.n - 2, 1))
    m, md = s.b.mean(), s.b.median()
    f = go.Figure()
    if by == "_id":
        s = s.assign(w=t * s.se).sort_values("b")
        k = np.arange(1, len(s) + 1)
        n = [x.unit(i) for i in s.k]
        f.add_scatter(x=k, y=s.b, mode="markers", text=n, marker=dict(size=8 if len(s) <= 60 else 5, color=CAT[0]), error_y=dict(type="data", array=s.w, color=pl.rgba(CAT[0], .45), thickness=1.3, width=0), name="Slope of the unit, 95% interval", hovertemplate="%{text}: %{y:.4g}<extra></extra>")
        if len(s) <= 40:
            f.update_xaxes(tickvals=k, ticktext=n, tickangle=-60)
        else:
            f.update_xaxes(title_text="Units, from the lowest to the highest slope")
    else:
        k = x.time(s.k)
        pl.band(f, k, s.b - t * s.se, s.b + t * s.se, pl.main()[1], "95% interval", show=True)
        f.add_scatter(x=k, y=s.b, mode="lines+markers", line=dict(color=CAT[0], width=2.2), marker=dict(size=6), name="Slope of the period", hovertemplate="%{y:.4g}")
    e = [k[0], k[-1]]
    f.add_scatter(x=e, y=[m, m], mode="lines", line=dict(color=DARK, width=1.8), name=f"Mean of the slopes {cell(m, 3)}", hoverinfo="skip")
    f.add_scatter(x=e, y=[md, md], mode="lines", line=dict(color=CAT[1], width=1.8, dash="dash"), name=f"Median of the slopes {cell(md, 3)}", hoverinfo="skip")
    f.add_hline(y=0, line=dict(color="#8a7a5c", width=1, dash="dot"))
    f.update_yaxes(title_text=f"Slope of {v}")
    return pl.finish(f, 420, True, unified=False)


def page_het():
    x, o, box, vs, d = start("lhet", "Heterogeneity over units and over time", "scatter_plot", "Do the units differ in their level, their spread and their slopes? Do the periods? By the mean, by the median, or both, with figures and tests.", "xtsum, oneway, kwallis, median, robvar, anova; R: gplots plotmeans")
    with box:
        c = st.columns([1.5, 1.2, 1.3])
        how = o.seg(c[0], "how2", "Centre", {"both": "Both", "mean": "Mean", "median": "Median"}, default="both")
        v = o.sel(c[1], "v", "Variable for the box plots", vs)
        so = o.tog(c[2], "sort", "Sort the units", True)
    R = rep("lhet", "Heterogeneity over units and over time", x, o)
    ids, ts = np.unique(d._id), np.unique(d._t)
    word = {"both": "mean and median", "mean": "mean", "median": "median"}[how]
    t = st.tabs([":material/groups: Over units", ":material/timeline: Over time", ":material/apps: Units and time together", ":material/show_chart: Slopes", ":material/fact_check: Tests"], key=o.k("httabs"))
    with t[0]:
        R.fig(centrefig(x, d, vs, "_id", how, so), f"Heterogeneity over units: {word}", ("Interval of the mean: 95%, over the periods. " if how != "median" else "") + ("Lines around the median: middle 50% of the periods. " if how == "median" else "") + "Dashed: overall " + ("median" if how == "median" else "mean") + ". Different levels call for unit effects.")
        od = d.groupby("_id")[v].median().dropna().sort_values().index if so else ids
        R.fig(dg.box([d.loc[d._id == i, v].dropna() for i in od], [x.unit(i) for i in od], v, 430, "Units, from the lowest to the highest median" if so else "Units"), f"{v}: box plot of every unit", "The line in the box is the median.")
        a = va.centre(d, v, "_id")
        R.table(pd.DataFrame({x.idv: [x.unit(i) for i in a.index], "Periods": a["count"].to_numpy(), "Mean": a["mean"].to_numpy(), "Std. error": a.se.to_numpy(), "Median": a["median"].to_numpy(), "First quartile": a.q1.to_numpy(), "Third quartile": a.q3.to_numpy(), "Std. deviation": a["std"].to_numpy(), "Mean minus median": (a["mean"] - a["median"]).to_numpy()}), f"{v}: mean and median of every unit", "", 3)
    with t[1]:
        R.fig(centrefig(x, d, vs, "_t", how), f"Heterogeneity over time: {word}", ("Interval of the mean: 95%, over the units. " if how != "median" else "") + ("Lines around the median: middle 50% of the units. " if how != "mean" else "") + "Dashed: overall " + ("median" if how == "median" else "mean") + ". Shared movements call for period effects.")
        R.fig(dg.box([d.loc[d._t == i, v].dropna() for i in ts], [x.tlab(i) for i in ts], v, 430), f"{v}: box plot of every period", "The line in the box is the median.")
        f, nr, nc, h = gridfor(len(vs), vs, 3, 240)
        for j, w in enumerate(vs):
            a = va.centre(d, w, "_t")
            for s, n, k in ((a["std"], "Standard deviation", 0), ((a.q3 - a.q1) / 1.349, "Interquartile range / 1.349", 1)):
                f.add_scatter(x=x.time(a.index), y=s, mode="lines", line=dict(color=CAT[k], width=2, dash="dash" if k else None), name=n, legendgroup=n, showlegend=j == 0, hovertemplate="%{y:.4g}", row=j // nc + 1, col=j % nc + 1)
        R.fig(pl.finish(f, h, True, unified=False), "Differences between the units over time", "Falling lines: the units become more alike. The interquartile range is scaled to equal the standard deviation of a normal distribution, and it ignores extreme units.")
        a = va.centre(d, v, "_t")
        R.table(pd.DataFrame({x.tv: [x.tlab(i) for i in a.index], "Units": a["count"].to_numpy(), "Mean": a["mean"].to_numpy(), "Std. error": a.se.to_numpy(), "Median": a["median"].to_numpy(), "First quartile": a.q1.to_numpy(), "Third quartile": a.q3.to_numpy(), "Std. deviation": a["std"].to_numpy(), "Mean minus median": (a["mean"] - a["median"]).to_numpy()}), f"{v}: mean and median of every period", "", 3)
    with t[2]:
        w = d.pivot(index="_id", columns="_t", values=v)
        w = w.loc[w.median(1).sort_values().index]
        L = [x.tlab(i) for i in w.columns]
        N = [x.unit(i) for i in w.index]
        hh = max(340, min(900, 14 * len(N) + 120))
        mid = d[v].median() if how == "median" else d[v].mean()
        R.fig(pl.heat((w - mid).to_numpy(), L, N, "Difference", text=False, height=hh, mid=0), f"{v}: difference from the overall {'median' if how == 'median' else 'mean'}", "Rows that keep one colour: lasting differences between units. Columns that share a colour: common periods.")
        z = w.to_numpy(float)
        if how == "median":                                       # median polish
            z = z - np.nanmedian(z)
            for _ in range(20):
                z = z - np.nanmedian(z, 1, keepdims=True)
                z = z - np.nanmedian(z, 0, keepdims=True)
        else:
            for _ in range(200):
                z = z - np.nanmean(z, 1, keepdims=True)
                z = z - np.nanmean(z, 0, keepdims=True)
        m = np.nanquantile(abs(z), .99) or 1
        R.fig(pl.heat(z, L, N, "What is left", -m, m, text=False, height=hh, mid=0), f"{v}: what is left without unit and period effects", ("Unit and period medians removed in turn (median polish). " if how == "median" else "Two-way residuals. ") + "Blocks of one colour: units that react differently to the same periods.")
    with t[3]:
        if len(vs) < 2:
            st.info("Choose at least two variables: the slopes are those of the first variable on each of the others.")
        else:
            u = st.selectbox(f"Slope of {vs[0]} on", vs[1:], key=o.k("sl"), persist_state=P)
            S = {b: va.slopes(d, vs[0], u, b) for b in ("_id", "_t")}
            for b, ti, no in (("_id", "every unit", "One simple regression over time for each unit. Intervals that do not overlap point to different slopes."), ("_t", "every period", "One simple regression over the units for each period. It compares units, not changes within them.")):
                if S[b].b.notna().sum() > 1:
                    R.fig(slopefig(x, S[b], vs[0], u, b), f"{vs[0]} on {u}: slope of {ti}", no)
                else:
                    st.info(f"The slopes of {ti} cannot be computed for {u}.")
            rows = []
            for w in vs[1:]:
                for b, n in (("_id", "Units"), ("_t", "Periods")):
                    s = va.slopes(d, vs[0], w, b).dropna(subset=["b"])
                    if len(s) > 1:
                        p = 2 * va.stats.t.sf(abs(s.b / s.se), np.maximum(s.n - 2, 1))
                        rows.append([w, n, len(s), s.b.mean(), s.b.median(), s.b.std(), s.b.min(), s.b.max(), 100 * float((s.b > 0).mean()), 100 * float((p < .05).mean())])
            if rows:
                R.table(pd.DataFrame(rows, columns=["Regressor", "Over", "Regressions", "Mean slope", "Median slope", "Std. deviation", "Minimum", "Maximum", "Positive, %", "Significant at 5%, %"]), f"Slopes of {vs[0]} over units and over time", "Regressions with one regressor. The page Slope homogeneity tests equal slopes with all regressors together.", 3)
    with t[4]:
        rows = []
        for w in vs:
            q = va.twoway(*[d.dropna(subset=[w])[k] for k in (w, "_id", "_t")])
            for k, n in (("unit", "Units, given the periods"), ("time", "Periods, given the units")):
                F, a, b, p = q[k]
                rows.append([w if k == "unit" else "", n, F, f"{a}, {b}", p, "Heterogeneous" if p < .05 else dec(p, yes="", no="No difference found")])
        R.table(pd.DataFrame(rows, columns=["Variable", "Effects of", "F", "Degrees of freedom", "p-value", "At 5%"]), "Two-way analysis of variance", "Tests the effects of units and of periods together, each given the other.", 3)
        for by, n in (("_id", "units"), ("_t", "periods")):
            rows = []
            for w in vs:
                L = va.equal(d, w, by)
                fr = va.friedman(d, w, *(("_id", "_t") if by == "_t" else ("_t", "_id")))
                if fr:
                    L.append([f"Friedman, {'units' if by == '_t' else 'periods'} as blocks", fr[0], str(fr[1]), fr[2], f"Same level in all {n}"])
                rows += [[w if j == 0 else ""] + r + ["Heterogeneous" if r[3] < .05 else dec(r[3], yes="", no="No difference found")] for j, r in enumerate(L)]
            if rows:
                R.table(pd.DataFrame(rows, columns=["Variable", "Test", "Statistic", "Degrees of freedom", "p-value", "Null hypothesis", "At 5%"]), f"Heterogeneity over {n}: mean, median and variance", "", 3)
            else:
                st.info(f"The tests over {n} need at least two values in each group.")
        R.note("These tests treat the rows as independent. Serial correlation makes the tests over units reject too often, and dependence between units does the same to the tests over periods. Read them together with the figures. The Friedman test over periods allows for lasting differences between the units.")
    R.export()
    after(("slopes", "Slope homogeneity"), ("csd", "Cross-section dependence"), ("effects", "Pooled, fixed or random?"))
