"""Pictures before the model: every unit alone, all units together, groups of units, correlation matrices, dependence between the units."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from engine import depend as dp
from engine.base import cube
from ui import diag as dg, plots as pl
from ui.kit import P
from ui.report import cell
from .common import CAT, guard, pc, stars

GREY = "#b3a789"
LINES = "0.05 0.25 0.75 0.95"


# ================================================================== every unit alone
def small(x, d, v, ids, nc=4, same=False, mean=True):
    """One panel for each unit: its path, its own mean and the mean over all units."""
    nr = int(np.ceil(len(ids) / nc))
    f = pl.make_subplots(nr, nc, subplot_titles=[x.unit(i) for i in ids], horizontal_spacing=.04, vertical_spacing=min(.13, .5 / nr))
    m = d.groupby("_t")[v].mean()
    for j, i in enumerate(ids):
        r, c = j // nc + 1, j % nc + 1
        a = d.loc[d._id == i, ["_t", v]].set_index("_t")[v].reindex(np.arange(d._t.min(), d._t.max() + 1))
        if mean:
            f.add_scatter(x=x.time(m.index), y=m, mode="lines", line=dict(color=GREY, width=1.4), name="Mean over units", showlegend=j == 0, hoverinfo="skip", row=r, col=c)
        f.add_scatter(x=x.time(a.index), y=a, mode="lines+markers", line=dict(color=CAT[0], width=2), marker=dict(size=4), name="The unit", showlegend=j == 0, hovertemplate="%{y:.4g}<extra>" + x.unit(i) + "</extra>", row=r, col=c)
        if a.notna().any():
            f.add_hline(y=a.mean(), line=dict(color=CAT[1], width=1, dash="dot"), row=r, col=c)
    if same:
        a = d.loc[d._id.isin(ids), v]
        g = .04 * (a.max() - a.min() or 1)
        f.update_yaxes(range=[a.min() - g, a.max() + g])
    f.update_yaxes(nticks=4)
    f.update_xaxes(nticks=4)
    return pl.finish(f, 110 + (170 if nr > 1 else 230) * nr, True, unified=False)


def fits(x, d, y, v, ids, nc=4):
    """One scatter plot for each unit with its own line and the common within slope."""
    nr = int(np.ceil(len(ids) / nc))
    f = pl.make_subplots(nr, nc, subplot_titles=[x.unit(i) for i in ids], horizontal_spacing=.05, vertical_spacing=min(.13, .5 / nr))
    g = d[["_id", y, v]].dropna()
    w = g[[y, v]] - g.groupby("_id")[[y, v]].transform("mean")
    b = (w[y] * w[v]).sum() / (w[v] ** 2).sum() if (w[v] ** 2).sum() > 0 else np.nan
    own = ref = True
    for j, i in enumerate(ids):
        r, c = j // nc + 1, j % nc + 1
        a = g[g._id == i]
        f.add_scatter(x=a[v], y=a[y], mode="markers", marker=dict(size=6, color=CAT[0], opacity=.75), showlegend=False, hovertemplate="%{x:.4g}, %{y:.4g}<extra></extra>", row=r, col=c)
        if len(a) > 2 and a[v].std() > 0:
            e = np.array([a[v].min(), a[v].max()])
            f.add_scatter(x=e, y=np.polyval(np.polyfit(a[v], a[y], 1), e), mode="lines", line=dict(color=CAT[1], width=2.2), name="Line of the unit", showlegend=own, hoverinfo="skip", row=r, col=c)
            f.add_scatter(x=e, y=a[y].mean() + b * (e - a[v].mean()), mode="lines", line=dict(color=GREY, width=1.6, dash="dash"), name="Common slope, fixed effects", showlegend=ref, hoverinfo="skip", row=r, col=c)
            own = ref = False
    f.update_yaxes(nticks=4)
    f.update_xaxes(nticks=4)
    return pl.finish(f, 110 + (180 if nr > 1 else 240) * nr, True, unified=False)


def unitstats(x, d, v, others):
    rows = []
    for i, g in d.groupby("_id"):
        a = g[["_t", v] + others].dropna(subset=[v])
        s = a[v]
        tr = stats.linregress(a._t, s) if len(a) > 2 else None
        l = s.set_axis(a._t).reindex(np.arange(a._t.min(), a._t.max() + 1)) if len(a) else s
        ac = l.corr(l.shift()) if len(a) > 4 and s.std() > 0 else np.nan
        rows.append([x.unit(i), len(a), s.mean(), s.std(), s.min(), s.max(), tr.slope if tr else np.nan, tr.pvalue if tr else np.nan, ac] + [a[v].corr(a[w]) if len(a) > 2 and a[w].std() > 0 and s.std() > 0 else np.nan for w in others])
    return pd.DataFrame(rows, columns=[x.idv, "Periods", "Mean", "Std. deviation", "Minimum", "Maximum", "Trend per period", "p (trend)", "Autocorrelation, lag 1"] + [f"Correlation with {w}" for w in others])


def eachunit(R, o, x, d, vs):
    ids = list(np.unique(d._id))
    c = st.columns([1.3, 1, 1.5, 1.2])
    v = c[0].selectbox("Variable to draw", vs, key=o.k("uv"), persist_state=P)
    n = c[1].selectbox("Units in a figure", [12, 24, 48, 0], format_func=lambda k: str(k) if k else "All", key=o.k("un"), persist_state=P) or len(ids)
    k = int(np.ceil(len(ids) / n))
    names = [f"{x.unit(ids[a * n])} to {x.unit(ids[min((a + 1) * n, len(ids)) - 1])}" for a in range(k)]
    a = c[2].selectbox("Which units", range(k), format_func=lambda a: names[a] if a < k else "", key=o.k(f"up{n}"), persist_state=P)
    same = c[3].toggle("Same vertical axis", False, key=o.k("us"), persist_state=P, help="Switch on to compare the levels of the units. Switch off to see the movements of each unit.")
    pick = ids[a * n:(a + 1) * n]
    R.fig(small(x, d, v, pick, same=same), f"{v}: every unit on its own", f"{names[a]}. Grey: mean over all units. Dotted: mean of the unit. The export holds the units shown here.")
    if len(vs) > 1:
        w = st.selectbox("Relation with", [u for u in vs if u != vs[0]], key=o.k("uw"), persist_state=P)
        R.fig(fits(x, d, vs[0], w, pick), f"{vs[0]} against {w}: every unit on its own", "Lines of the units that differ much from the common slope point to different slopes: see the page Slope homogeneity.")
    R.table(unitstats(x, d, v, [u for u in vs if u != v][:4]), f"{v}: description of every unit", "Trend: slope of a straight line in time; its p-value ignores serial correlation.", 3)
    i = st.selectbox("All variables of one unit", ids, format_func=x.unit, key=o.k("ui"), persist_state=P)
    nc = min(3, len(vs))
    f = pl.grid(int(np.ceil(len(vs) / nc)), nc, vs)
    for j, u in enumerate(vs):
        r, c = j // nc + 1, j % nc + 1
        q = d.groupby("_t")[u].quantile([.1, .5, .9]).unstack()
        s = d.loc[d._id == i, ["_t", u]].dropna()
        t = x.time(q.index)
        pl.band(f, t, q[.1], q[.9], pl.rgba(CAT[0], .16), "Middle 80% of the units", r, c, j == 0)
        f.add_scatter(x=t, y=q[.5], mode="lines", line=dict(color=GREY, width=1.6), name="Median unit", showlegend=j == 0, hovertemplate="%{y:.4g}", row=r, col=c)
        f.add_scatter(x=x.time(s._t), y=s[u], mode="lines+markers", line=dict(color=CAT[1], width=2.2), marker=dict(size=5), name=x.unit(i), showlegend=j == 0, hovertemplate="%{y:.4g}", row=r, col=c)
    R.fig(pl.finish(f, 110 + 250 * int(np.ceil(len(vs) / nc)), True, unified=False), f"{x.unit(i)} within the panel")


# ================================================================== all units and groups
def fan(x, d, v):
    q = d.groupby("_t")[v].quantile([.05, .25, .5, .75, .95]).unstack()
    t = x.time(q.index)
    f = go.Figure()
    pl.band(f, t, q[.05], q[.95], pl.rgba(CAT[0], .13), "Middle 90% of the units", show=True)
    pl.band(f, t, q[.25], q[.75], pl.rgba(CAT[0], .28), "Middle 50%", show=True)
    f.add_scatter(x=t, y=q[.5], mode="lines", line=dict(color=CAT[0], width=2.6), name="Median", hovertemplate="%{y:.4g}")
    f.add_scatter(x=t, y=d.groupby("_t")[v].mean(), mode="lines", line=dict(color=CAT[1], width=2, dash="dash"), name="Mean", hovertemplate="%{y:.4g}")
    f.update_yaxes(title_text=v)
    return pl.finish(f, 400, True)


def grouping(x, d, y, lab):
    """Group name of each unit, and whether the groups come from the main variable."""
    if lab != "q":
        g = x.df.groupby("_id")[lab].first().dropna()
        return g.map(lambda a: f"{lab} = {a:g}" if isinstance(a, (int, float, np.number)) else f"{lab} = {a}"), [f"{lab} = {a:g}" if isinstance(a, (int, float, np.number)) else f"{lab} = {a}" for a in sorted(g.unique())], False
    m = d.groupby("_id")[y].mean().dropna()
    k = min(4, max(2, len(m) // 3))
    n = ["Low", "Middle low", "Middle high", "High"] if k == 4 else ["Low", "Middle", "High"] if k == 3 else ["Low", "High"]
    return pd.Series(np.array(n)[np.minimum((m.rank(method="first").to_numpy() - 1) * k // len(m), k - 1).astype(int)], index=m.index), n, True


def welch(L):
    n, m, s = (np.array([h(a) for a in L]) for h in (len, np.mean, lambda a: np.var(a, ddof=1)))
    if (n < 2).any() or (s <= 0).any():
        return np.nan, np.nan
    w, k = n / s, len(L)
    c = (w * m).sum() / w.sum()
    a = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    F = (w * (m - c) ** 2).sum() / (k - 1) / (1 + 2 * (k - 2) * a / (k * k - 1))
    return F, stats.f.sf(F, k - 1, (k * k - 1) / (3 * a))


def groups(R, o, x, d, vs, lab):
    g, order, own = grouping(x, d, vs[0], lab)
    order = [a for a in order if (g == a).any()]
    st.caption("Groups: a quarter of the units each, by their mean of " + vs[0] + ". Choose a variable at the top of the page to use your own groups." if own else f"Groups: the values of {lab}.")
    e = d[d._id.isin(g.index)].assign(_g=lambda a: a._id.map(g))
    nc = min(2, len(vs))
    f = pl.grid(int(np.ceil(len(vs) / nc)), nc, vs)
    for j, v in enumerate(vs):
        for i, a in enumerate(order):
            m = e[e._g == a].groupby("_t")[v].mean()
            f.add_scatter(x=x.time(m.index), y=m, mode="lines+markers", name=a, legendgroup=a, showlegend=j == 0, line=dict(color=CAT[i % 8], width=2.2), marker=dict(size=5), hovertemplate="%{y:.4g}", row=j // nc + 1, col=j % nc + 1)
    R.fig(pl.finish(f, 110 + 270 * int(np.ceil(len(vs) / nc)), True), "Mean of each group over time", "Parallel lines support common period effects. Lines that move apart ask for effects of the periods inside each group.")
    U = e.groupby("_id")[vs].mean()
    ug = g.reindex(U.index)
    f = pl.grid(int(np.ceil(len(vs) / nc)), nc, vs)
    for j, v in enumerate(vs):
        for i, a in enumerate(order):
            f.add_box(y=U.loc[ug == a, v], name=a, marker_color=CAT[i % 8], boxpoints="all", jitter=.4, pointpos=0, marker_size=4, line_width=1.6, legendgroup=a, showlegend=j == 0, row=j // nc + 1, col=j % nc + 1)
    f.update_xaxes(showticklabels=False)
    R.fig(pl.finish(f, 110 + 270 * int(np.ceil(len(vs) / nc)), True, unified=False), "Unit means in each group", "One dot for each unit.")
    rows = []
    for v in vs:
        for i, a in enumerate(order):
            q = e[e._g == a]
            w = q[v] - q.groupby("_id")[v].transform("mean")
            rows.append([v if i == 0 else "", a, int((ug == a).sum()), int(q[v].notna().sum()), q[v].mean(), U.loc[ug == a, v].std(), w.std(), q[v].min(), q[v].max()])
    R.table(pd.DataFrame(rows, columns=["Variable", "Group", "Units", "Rows", "Mean", "Std. deviation between units", "Std. deviation within units", "Minimum", "Maximum"]), "Description of the groups")
    rows = []
    for v in vs:
        L = [U.loc[ug == a, v].dropna().to_numpy() for a in order]
        L = [a for a in L if len(a)]
        if (own and v == vs[0]) or len(L) < 2 or sum(map(len, L)) <= len(L) or np.ptp(np.concatenate(L)) == 0:
            continue
        F, W, K = guard(stats.f_oneway, *L)[0], welch(L), guard(stats.kruskal, *L)[0]
        p = W[1] if np.isfinite(W[1]) else F[1] if F else np.nan
        rows.append([v] + (list(F) if F else [np.nan] * 2) + list(W) + (list(K) if K else [np.nan] * 2) + ["Groups differ" if p < .05 else "No clear difference"])
    if rows:
        R.table(pd.DataFrame(rows, columns=["Variable", "ANOVA F", "p (F)", "Welch F", "p (Welch)", "Kruskal-Wallis", "p (K-W)", "At 5% (Welch)"]), "Do the groups have the same mean?",
                "Computed on the unit means, one value for each unit, so that serial correlation does no harm." + (f" {vs[0]} is left out because it forms the groups." if own else ""), 3)
    if len(vs) > 1:
        rows = []
        for a in order:
            q = e[e._g == a][["_id"] + vs].dropna()
            w = q[vs] - q.groupby("_id")[vs].transform("mean")
            Z = w[vs[1:]].to_numpy()
            ok = len(q) > q._id.nunique() + len(vs) and np.linalg.matrix_rank(Z) == Z.shape[1]
            rows.append([a, len(q)] + (list(np.linalg.lstsq(Z, w[vs[0]].to_numpy(), rcond=None)[0]) if ok else [np.nan] * (len(vs) - 1)))
        R.table(pd.DataFrame(rows, columns=["Group", "Rows"] + vs[1:]), f"Fixed-effects slopes in each group: {vs[0]}", "One regression for each group. Tests of equal slopes are on the pages Pooled, fixed or random? and Slope homogeneity.")


# ================================================================== correlation matrices
def cmat(d, lost=0, rank=False):
    """Correlations and p-values; lost: degrees of freedom used by the unit means."""
    k = d.shape[1]
    r, p = np.eye(k), np.zeros((k, k))
    A = d.to_numpy(float)
    for i in range(k):
        for j in range(i):
            g = np.isfinite(A[:, i]) & np.isfinite(A[:, j])
            a, b = A[g, i], A[g, j]
            v = g.sum() - 2 - lost
            q = np.nan
            if g.sum() > 2 and np.ptp(a) > 1e-12 and np.ptp(b) > 1e-12:
                q = np.corrcoef(*((stats.rankdata(a), stats.rankdata(b)) if rank else (a, b)))[0, 1]
            r[i, j] = r[j, i] = q
            p[i, j] = p[j, i] = 2 * stats.t.sf(abs(q) * np.sqrt(v / max(1 - q * q, 1e-300)), v) if v > 0 and np.isfinite(q) else np.nan
    return r, p


def matrices(R, o, d, vs, Bm, Wd):
    if len(vs) < 2:
        st.info("Choose at least one variable to compare with.")
        return
    k = st.segmented_control("Correlation", ["Pearson", "Spearman (ranks)"], default="Pearson", key=o.k("cm"), persist_state=P) or "Pearson"
    rk = k != "Pearson"
    q = d.sort_values(["_id", "_t"])
    D = q[vs].diff()[((q._id.diff() == 0) & (q._t.diff() == 1)).to_numpy()]
    S = {"Overall": (d[vs], 0), "Between units (means)": (Bm[vs], 0), "Within units": (Wd[vs], d._id.nunique()), "First differences": (D, 0)}
    C = {n: cmat(a, l, rk) for n, (a, l) in S.items()}
    f = pl.make_subplots(2, 2, subplot_titles=list(S), horizontal_spacing=.12, vertical_spacing=.16)
    for j, (n, (r, p)) in enumerate(C.items()):
        T = [[f"{round(r[a, b], 2) + 0.:.2f}{stars(p[a, b]) if a != b else ''}" if np.isfinite(r[a, b]) else "" for b in range(len(vs))] for a in range(len(vs))]
        f.add_heatmap(z=r, x=vs, y=vs, coloraxis="coloraxis", text=T, texttemplate="%{text}" if len(vs) <= 7 else None, xgap=2, ygap=2, hovertemplate="%{y} / %{x}: %{z:.3f}<extra></extra>", row=j // 2 + 1, col=j % 2 + 1)
    f.update_yaxes(autorange="reversed", type="category")
    pl.finish(f, 190 + 2 * max(170, 52 * len(vs)), unified=False)
    f.update_layout(coloraxis=dict(colorscale=pl.scale(), cmin=-1, cmax=1, colorbar=dict(title=dict(text="Correlation", side="right"), thickness=14, outlinewidth=0)))
    f.update_yaxes(showgrid=False)
    R.fig(f, f"Correlation matrices, {k.split()[0]}", "The same pairs of variables in four views. A pair that is strong between units and weak within them reflects lasting differences, which fixed effects remove.")
    for n, (r, p) in C.items():
        q = pd.DataFrame([[vs[i]] + [f"{round(r[i, j], 3) + 0.:.3f}{stars(p[i, j])}" if j < i else "1" if i == j else "" for j in range(len(vs))] for i in range(len(vs))], columns=["Variable"] + vs)
        R.table(q, f"Correlation matrix: {n.lower()}", "*** p<0.01, ** p<0.05, * p<0.10. The p-values treat the rows as independent." if n == "Overall" else "The p-values allow for the estimated unit means." if n[0] == "W" else "", numbers=pd.DataFrame(r, index=vs, columns=vs).reset_index())
        R.table(pd.DataFrame([[vs[i]] + [cell(p[i, j], 3) if i != j else "" for j in range(len(vs))] for i in range(len(vs))], columns=["Variable"] + vs), f"p-values of the correlations: {n.lower()}", show=False)
    z = [(abs(C["Between units (means)"][0][i, j] - C["Within units"][0][i, j]), i, j) for i in range(len(vs)) for j in range(i)]
    z = [a for a in z if np.isfinite(a[0])]
    if z:
        a, i, j = max(z)
        R.note(f"Largest gap between the two kinds of variation: {vs[i]} and {vs[j]}, {C['Between units (means)'][0][i, j]:.2f} between units and {C['Within units'][0][i, j]:.2f} within them.")


# ================================================================== dependence between the units
def csdtab(R, res, title, note=""):
    """Tests in rows, series in columns. res: name -> output of depend.csd."""
    N = list(res)
    lab = list(dict.fromkeys(a[0] for n in N for a in res[n]["rows"]))
    T = {"Test": lab + ["Mean correlation", "Mean absolute correlation"]}
    for n in N:
        w = {a[0]: a for a in res[n]["rows"]}
        T[n] = [pc(w[a][1], w[a][2]) if a in w else "–" for a in lab] + [cell(res[n]["mean"], 3), cell(res[n]["abs"], 3)]
    R.table(pd.DataFrame(T), title, note)


def exptab(R, a, title="Exponent of cross-section dependence"):
    R.table(pd.DataFrame([[n, w["a"], w["se"], w["a"] - 1.96 * w["se"], w["a"] + 1.96 * w["se"], "strong" if w["a"] - 1.96 * w["se"] > .5 else "weak" if w["a"] + 1.96 * w["se"] < .5 else "between"] for n, w in a.items()],
                         columns=["Series", "Exponent α", "Std. error", "95% lower", "95% upper", "Dependence"]), title, "α = 1: a factor that reaches all units. α below 0.5: weak dependence.")


def similar(C):
    """Order of the units that puts correlated ones side by side."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    A = 1 - np.nan_to_num(C)
    A = (A + A.T) / 2
    np.fill_diagonal(A, 0)
    return leaves_list(linkage(squareform(np.maximum(A, 0), checks=False), "average")) if len(C) > 2 else np.arange(len(C))


def unitcorr(R, C, un, n, sort=False):
    """Heatmap, histogram and mean correlation of each unit."""
    un = np.array(un, dtype=object)
    if len(C) > 150:
        st.caption("The figure shows the first 150 units; the tests use all of them.")
    q = np.arange(min(len(C), 150))
    q = q[similar(C[np.ix_(q, q)])] if sort else q
    R.fig(pl.heat(C[np.ix_(q, q)], un[q], un[q], "Correlation", -1, 1, text=len(q) <= 14, height=min(900, max(400, 22 * len(q) + 120))), f"Correlations between units: {n}", "Units with similar movements stand side by side." if sort else "")
    u = C[np.triu_indices(len(C), 1)]
    if np.isfinite(u).sum() > 5:
        R.fig(pl.hists([u], ["Pairwise correlations"], "Correlation"), f"Distribution of the correlations: {n}", "Under independence the distribution is centred on zero.")


def depcalc(x, vs, seed=1):
    """All tests for the levels and the first differences of the variables."""
    A, ids, _ = cube(x.df.replace([np.inf, -np.inf], np.nan), vs)
    out = {}
    for k, h in (("Levels", lambda e: e), ("First differences", lambda e: np.diff(e, axis=0))):
        t, a, msg = {}, {}, []
        for v in vs:
            e = h(A[v])
            e = e[np.isfinite(e).any(1)]
            g = np.nanstd(e, axis=0) > 1e-12 if len(e) else np.zeros(len(ids), bool)
            if len(e) < 4 or g.sum() < 3:
                msg.append(f"{v}: too few periods or no change over time")
                continue
            q, m = guard(dp.csd, e[:, g], 1, 30, seed)
            if q is None:
                msg.append(f"{v}: {m}")
                continue
            t[v] = q | dict(units=ids[g])
            b = guard(dp.exponent, e[:, g], .1)[0]
            if b:
                a[v] = b
        out[k] = (t, a, msg)
    return out


def dependence(R, o, x, z):
    note = "p-values in parentheses. H0 of LM and scaled LM: no dependence. H0 of the CD tests: weak dependence. LM tests over-reject when there are many units and few periods."
    for k, (t, a, msg) in z.items():
        if t:
            csdtab(R, t, f"Tests of cross-sectional dependence: {k.lower()}", note if k == "Levels" else "Trending series look dependent even when the units have nothing in common. The differences remove the trend, so trust them more when the variables trend.")
        for m in msg:
            st.caption(f"{k}, {m}.")
    a = {f"{v}, {k.lower()}": b for k, (_, q, _) in z.items() for v, b in q.items()}
    if a:
        exptab(R, a)
    t = {(k, v): q for k, (g, _, _) in z.items() for v, q in g.items()}
    if not t:
        return
    c = st.columns([2, 1.4])
    s = c[0].selectbox("Correlations between units of", list(t), format_func=lambda a: f"{a[1]}, {a[0].lower()}", key=o.k("dv"), persist_state=P)
    so = c[1].toggle("Put similar units together", True, key=o.k("ds"), persist_state=P)
    q = t[s]
    n = f"{s[1]}, {s[0].lower()}"
    un = [x.unit(i) for i in q["units"]]
    unitcorr(R, q["R"], un, n, so)
    C = np.where(np.eye(len(un), dtype=bool), np.nan, q["R"])
    ok = np.isfinite(C).any(1)
    m = np.full(len(un), np.nan)
    m[ok] = np.nanmean(C[ok], 1)
    T = pd.DataFrame({x.idv: un, "Mean correlation with the others": m, "Mean absolute correlation": [np.nanmean(abs(C[i])) if ok[i] else np.nan for i in range(len(un))], "Closest unit": [un[int(np.nanargmax(C[i]))] if ok[i] else "–" for i in range(len(un))], "Correlation with it": [np.nanmax(C[i]) if ok[i] else np.nan for i in range(len(un))]})
    R.table(T.sort_values("Mean correlation with the others", ascending=False), f"Dependence of every unit: {n}", "", 3)
    R.note("Dependence that matters for a model is that of its residuals. The page Cross-sectional dependence tests the residuals of fixed effects, mean group and other models.")
