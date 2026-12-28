"""Further analysis of an estimated model: figures and tables shared by the estimator pages."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from engine import explain as ex
from engine.robustness import _partial
from ui import diag as dg, plots as pl
from ui.kit import P
from .common import CAT, cell, guard, pval, warnings

INK = pl.INK


def precision(R, o, r, key="", title=""):
    """Joint region of two coefficients, their correlations, and the power of the tests."""
    ok = [i for i, n in enumerate(r.names) if n != "Constant" and np.isfinite(r.b[i]) and np.isfinite(r.se[i])]
    if not ok:
        return
    nm = [r.names[i] for i in ok]
    b, s = r.b[ok], np.asarray(r.se)[ok]
    V = r.V[np.ix_(ok, ok)]
    if len(ok) > 1:
        c = st.columns(2)
        i = c[0].selectbox("Horizontal", range(len(nm)), format_func=lambda a: nm[a], key=o.k("elx" + key), persist_state=P)
        j = c[1].selectbox("Vertical", range(len(nm)), index=1, format_func=lambda a: nm[a], key=o.k("ely" + key), persist_state=P)
        if i != j:
            f = pl.grid(1, 1, None)
            for l, c_ in ((.95, CAT[0]), (.8, CAT[1])):
                a, z = ex.ellipse(b[[i, j]], V[np.ix_([i, j], [i, j])], l)
                f.add_scatter(x=a, y=z, mode="lines", fill="toself", fillcolor=pl.rgba(c_, .14), line=dict(color=c_, width=2.2), name=f"{l:.0%} region", hoverinfo="skip")
            f.add_scatter(x=[b[i]], y=[b[j]], mode="markers", marker=dict(size=11, color=INK), name="Estimate", hovertemplate="%{x:.4g}, %{y:.4g}<extra></extra>")
            f.add_hline(y=0, line=dg.AX), f.add_vline(x=0, line=dg.AX)
            f.update_xaxes(title_text=nm[i]), f.update_yaxes(title_text=nm[j])
            W = float(b[[i, j]] @ np.linalg.pinv(V[np.ix_([i, j], [i, j])]) @ b[[i, j]])
            R.fig(pl.finish(f, 420, True, unified=False), f"Joint confidence region: {nm[i]} and {nm[j]}{title}", f"Both zero: χ²(2) = {W:.3f}, p-value {pval(stats.chi2.sf(W, 2))}. A narrow, tilted region means that the data separate the two effects poorly.")
        R.fig(pl.heat(V / np.outer(s, s), nm, nm, "Correlation", -1, 1, text=len(nm) <= 14), f"Correlations of the estimates{title}")
    df = np.broadcast_to(np.asarray(r.df, float), r.b.shape)[ok]
    md = [ex.power(s[a], df[a], np.array([b[a]])) for a in range(len(nm))]
    R.table(pd.DataFrame([[nm[a], b[a], s[a], m, abs(b[a]) / m, 100 * float(p[0])] for a, (p, m) in enumerate(md)], columns=["Regressor", "Coefficient", "Std. error", "Smallest effect found with 80% power", "Estimate / that effect", "Power at the estimate, %"]), f"Precision of the design{title}", "Two-sided test at 5%. The fourth column depends only on the standard error: it tells which effects this sample could miss. Power at the estimate repeats the p-value in another form; it is not evidence.")
    z = np.linspace(-6, 6, 161)
    f = pl.lines([], [[]], [""], "Power, %", "True effect")
    f.data = []
    a = st.selectbox("Power of the test of", range(len(nm)), format_func=lambda k: nm[k], key=o.k("pw" + key), persist_state=P) if len(nm) > 1 else 0
    f.add_scatter(x=z * s[a], y=100 * ex.power(s[a], df[a], z * s[a])[0], mode="lines", line=dict(color=CAT[2], width=2.6), showlegend=False, hovertemplate="effect %{x:.4g}: %{y:.0f}%<extra></extra>")
    f.add_hline(y=80, line=dg.AX)
    f.add_vline(x=float(b[a]), line=dict(color=CAT[3], width=2), annotation_text="Estimate")
    R.fig(pl.finish(f, 360, unified=False), f"Power for {nm[a]}{title}", "Dashed line: 80%.")


def explain(R, x, o, S, y, X, names, m="fe", ylab="y"):
    """Partial relations, importance, variance parts, growth accounting, interactions, unit fits. m: pool, fe or two."""
    A = [guard(_partial, S, y, X, j, m)[0] for j in range(len(names))]
    ok = [j for j, a in enumerate(A) if a is not None and np.std(a[1]) > 1e-9]
    if not ok:
        warnings(R, ["No regressor varies once the effects are removed."])
        return
    un = np.array([x.unit(i) for i in S.ids])
    k = min(3, len(ok))
    nr = int(np.ceil(len(ok[:9]) / k))
    f, h = pl.grid(nr, k, [names[j] for j in ok[:9]]), pl.grid(nr, k, [names[j] for j in ok[:9]])
    b = np.zeros(len(names))
    for a, j in enumerate(ok):
        ry, rx, i = A[j]
        b[j] = rx @ ry / (rx @ rx)
        if a >= 9:
            continue
        r_, c_ = a // k + 1, a % k + 1
        dg.dots(f, rx, ry, CAT[a % 8], r_, c_, un[i])
        z = np.array([rx.min(), rx.max()])
        f.add_scatter(x=z, y=b[j] * z, mode="lines", line=dict(color=INK, width=2.4), name="Model", showlegend=a == 0, hoverinfo="skip", row=r_, col=c_)
        q = dg.smooth(rx, ry)
        f.add_scatter(x=q[:, 0], y=q[:, 1], mode="lines", line=dict(color=CAT[3], width=1.8, dash="dot"), name="Smooth curve", showlegend=a == 0, hoverinfo="skip", row=r_, col=c_)
        mx, my, s, _ = ex.bins(rx, ry, 15 if len(rx) > 150 else 8)
        h.add_scatter(x=mx, y=my, mode="markers", error_y=dict(type="data", array=1.96 * s, thickness=1.2, width=3), marker=dict(size=8, color=CAT[a % 8]), showlegend=False, hovertemplate="%{x:.4g}, %{y:.4g}<extra></extra>", row=r_, col=c_)
        h.add_scatter(x=mx, y=b[j] * mx, mode="lines", line=dict(color=INK, width=2), showlegend=False, hoverinfo="skip", row=r_, col=c_)
    f.update_yaxes(title_text=ylab, col=1)
    R.fig(pl.finish(f, 110 + 290 * nr, True, unified=False), "Partial relation with each regressor", "The effects and the other regressors are taken out of both axes. The slope of the solid line is the coefficient; the dotted curve shows a relation that is not linear.")
    R.fig(pl.finish(h, 110 + 270 * nr, unified=False), "Partial relation in groups of equal size", "Each point is the mean of one group of rows, with a 95% interval. Points off the line show where the linear form fails.")
    q, e = guard(ex.importance, S, y, X, m)
    if q:
        s = q["share"]
        R.table(pd.DataFrame({"Regressor": names, "Standardised coefficient": q["beta"], "Alone": s[:, 1], "Added last": s[:, 2], "Average share": s[:, 0], "Share of R², %": 100 * s[:, 0] / max(q["r2"], 1e-300)}), "Importance of the regressors", f"R² after removing the effects: {q['r2']:.4f}. Average share: mean contribution over all orders of entry (Shapley, or LMG).")
        g = np.argsort(-np.nan_to_num(s[:, 0]))
        R.fig(pl.bars([names[j] for j in g], [100 * s[g, 0] / max(q["r2"], 1e-300)], "Share of the R², %"), "Share of each regressor in the explained variation")
    elif e:
        warnings(R, [e])
    v, e = guard(ex.variance, S, y, X, b)
    if v:
        L, d = v
        R.table(pd.DataFrame([[a, 100 * c] for a, c in L] + [["Total", 100 * sum(c for _, c in L)]], columns=["Part", "Share of the variance, %"]), f"Decomposition of the variance of {ylab}", f"Slopes of the model, with unit and period effects computed from the rest. Correlation of the unit effects with the fitted part: {d['corr']:.3f}.", 2)
        R.fig(pl.bars([a for a, _ in L], [[100 * c for _, c in L]], "Share of the variance, %"), "Parts of the variance", "Covariances can be negative: high unit effects then go with low fitted values.")
        ai, fi = np.bincount(S.id, d["a"]) / S.Ti, np.bincount(S.id, d["fit"]) / S.Ti
        if S.N > 4 and np.ptp(fi) > 0:
            R.fig(dg.cloud([("Unit effects and fitted part", fi, ai, "Mean of the fitted part", list(un))], "Unit effect"), "Are the effects related to the regressors?", "Random effects suppose no relation.")
            f = pl.grid(1, 2, ["Distribution", "Normal quantiles"])
            dg.density(f, ai - ai.mean(), CAT[4], "Unit effects", 1, 1, False)
            dg.qq(f, ai, 1, 2)
            R.fig(pl.finish(f, 360, unified=False), "Distribution of the unit effects", f"Shapiro-Wilk p-value {pval(stats.shapiro(ai)[1]) if S.N <= 5000 else '–'}.")
    g, e = guard(ex.contributions, S, y, X, b)
    if g:
        from plotly.graph_objects import Figure
        dy, C, rest = g
        f, tx = Figure(), [x.tlab(a) for a in S.ts]
        for j, n in enumerate(names):
            f.add_bar(x=tx, y=C[:, j], name=n, marker_color=CAT[j % 8], hovertemplate="%{y:.4g}")
        f.add_bar(x=tx, y=rest, name="Not explained", marker_color="#cfc4a8", hovertemplate="%{y:.4g}")
        f.add_scatter(x=tx, y=dy, mode="lines+markers", name=f"Change of {ylab}", line=dict(color=INK, width=2.4), hovertemplate="%{y:.4g}")
        f.update_layout(barmode="relative")
        f.update_xaxes(type="category")
        f.update_yaxes(title_text="Change since the first period")
        R.fig(pl.finish(f, 420, True), f"What moved {ylab}", "Mean change of the units since the first period, split by the coefficients of the model.")
        R.table(pd.DataFrame(np.column_stack([dy, C, rest]), columns=["Total change"] + list(names) + ["Not explained"]).assign(Period=tx)[["Period", "Total change"] + list(names) + ["Not explained"]], "Contributions to the change", show=False)
    if len(ok):
        c = st.columns(2)
        j = c[0].selectbox("Marginal effect of", ok, format_func=lambda a: names[a], key=o.k("mej"), persist_state=P)
        z = c[1].selectbox("depending on", range(len(names)), index=int(ok[0] == 0 and len(names) > 1), format_func=lambda a: names[a] + (" (square)" if a == j else ""), key=o.k("mez"), persist_state=P)
        g_ = np.linspace(*np.quantile(X[:, z], [.02, .98]), 60)
        q, e = guard(ex.margins, S, y, X, j, z, g_)
        if q:
            me, se, (bi, si, pi) = q
            f = pl.lines(g_, [me], [names[j]], f"Effect of {names[j]}", names[z], bands=[(me - 1.96 * se, me + 1.96 * se)], zero=True)
            v = X[:, z]
            f.add_scatter(x=np.quantile(v, np.linspace(.02, .98, 80)), y=np.full(80, float((me - 1.96 * se).min())), mode="markers", marker=dict(symbol="line-ns", size=8, line=dict(width=1, color=INK)), showlegend=False, hoverinfo="skip")
            R.fig(f, f"Effect of {names[j]} at each value of {names[z]}", f"Unit effects model with {'the square' if j == z else 'an interaction'} added: coefficient {cell(bi)}, standard error {cell(si)}, p-value {pval(pi)}. Band: 95%. Marks: distribution of {names[z]}.")
        elif e:
            warnings(R, [e])
    paths(R, x, o, S, y, X, b, ylab)


def paths(R, x, o, S, y, X, b, ylab):
    """Observed and fitted paths of chosen units, unit effects included."""
    u = y - X @ b
    a = np.bincount(S.id, u) / S.Ti
    fit = X @ b + a[S.id]
    r = np.array([np.sqrt(np.mean((y - fit)[S.id == i] ** 2)) for i in range(S.N)])
    od = np.argsort(-r)
    pk = st.segmented_control("Units shown", ["Worst fit", "Best fit"], default="Worst fit", key=o.k("fitu"), required=True, persist_state=P)
    s = (od if pk == "Worst fit" else od[::-1])[:9]
    f = pl.grid(int(np.ceil(len(s) / 3)), min(3, len(s)), [x.unit(S.ids[i]) for i in s])
    for j, i in enumerate(s):
        g = S.id == i
        t = x.time(S.tt[g])
        f.add_scatter(x=t, y=y[g], mode="lines+markers", name="Observed", line=dict(color=CAT[0], width=2), marker=dict(size=4), showlegend=j == 0, row=j // 3 + 1, col=j % 3 + 1)
        f.add_scatter(x=t, y=fit[g], mode="lines", name="Fitted", line=dict(color=CAT[3], width=2, dash="dash"), showlegend=j == 0, row=j // 3 + 1, col=j % 3 + 1)
    R.fig(pl.finish(f, 100 + 210 * int(np.ceil(len(s) / 3)), True), f"Observed and fitted paths: {pk.lower()}", "Unit effects are included in the fitted values.")
    R.table(pd.DataFrame({x.idv: [x.unit(S.ids[i]) for i in od], "Root mean squared error": r[od], f"Std. deviation of {ylab}": [y[S.id == i].std() for i in od], "Unit effect": a[od] - a.mean()}), "Fit by unit", show=False)


def ivfigs(R, x, o, S, y, X2, X1, Z, n2, nz, ylab):
    """First-stage and reduced-form relations of each instrument, with unit effects and the exogenous regressors removed."""
    un = np.array([x.unit(i) for i in S.ids])
    W = np.column_stack([Z, X1]) if X1.shape[1] else Z
    A, B = [], []
    for j, z in enumerate(nz[:6]):
        for q, (v, n) in enumerate([(X2[:, k], n2[k]) for k in range(len(n2))] + [(y, ylab)]):
            r = guard(_partial, S, v, W, j, "fe")[0]
            if r is not None and np.std(r[1]) > 1e-9:
                (B if n == ylab else A).append((f"{n} on {z}", r[1], r[0], z, un[r[2]]))
    if A:
        R.fig(dg.cloud(A[:9], "Endogenous regressor"), "First stage in pictures", "Unit effects, exogenous regressors and the other instruments removed. A flat cloud is a weak instrument.")
    if B:
        R.fig(dg.cloud(B[:9], ylab), "Reduced form: outcome and instruments", "With one instrument, the estimate is the slope here divided by the slope of the first stage.")
        s = lambda a: float(a[1] @ a[2] / (a[1] @ a[1]))
        if len(n2) == 1:
            R.table(pd.DataFrame([[a[3], s(a), s(b), s(b) / s(a) if abs(s(a)) > 1e-12 else np.nan] for a, b in zip(A, B)], columns=["Instrument", "First-stage slope", "Reduced-form slope", "Ratio"]), "Estimate implied by each instrument", "Ratios that are far apart suggest that the instruments do not measure the same effect, or that one is not valid.")
