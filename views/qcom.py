"""Pieces shared by the quantile pages: options, tables over the quantiles, tests before and after the model, distributions."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import depend as dp, feqr as fq, qtests as qt, static as sm, unitroot as ur
from engine.base import ModelError
from engine.lin import Sample, absorb
from ui import diag as dg, plots as pl
from ui.colors import CAT
from ui.kit import P, Opt, advanced, header, panel, report, run
from ui.report import cell, pval, stars
from .common import D, compare, dec, dots, groupcards, guard, pick, testtab, unit_tab, warnings

NINE = "0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9"
FEV = {"cluster": "Clustered by unit", "robust": "Robust to heteroskedasticity", "iid": "Independent observations", "cs": "Robust to common shocks", "two": "Clustered by unit and period", "boot": "Bootstrap of units", "wboot": "Random weights by unit"}
STAR = "*** p<0.01, ** p<0.05, * p<0.10."


def tl(t):
    return "Mean" if t is None else f"τ = {t:g}"


def taus(o, c, v=NINE, key="taus"):
    return sorted(set(o.nums(c, key, "Quantiles", v, lo=0, hi=1, help="Numbers between 0 and 1. Symmetric quantiles with 0.5 among them allow the test of symmetry.")))


def coeftab(R, F, title, note="", names=None):
    """Regressors in rows, quantiles in columns, standard errors below."""
    js = [F.names.index(n) for n in (names or F.names)]
    B, S, p = F.b, F.se, F.p
    rows = []
    for j in js:
        rows.append([F.names[j]] + [cell(float(b)) + stars(q) for b, q in zip(B[:, j], p[:, j])])
        if np.isfinite(S[:, j]).any():
            rows.append([""] + [f"({cell(float(s))})" if np.isfinite(s) else "" for s in S[:, j]])
    if getattr(F, "R1", None) is not None:
        rows.append(["Pseudo R²"] + [cell(float(v), 3) for v in F.R1])
    num = pd.DataFrame([dict(Quantile=t, Regressor=F.names[j], Coefficient=B[i, j], SE=S[i, j], z=B[i, j] / S[i, j], p=p[i, j]) for j in js for i, t in enumerate(F.taus)])
    R.table(pd.DataFrame(rows, columns=["Regressor"] + [tl(t) for t in F.taus]), title, (note + " " if note else "") + (F.vlab + ". " if F.vlab else "") + "Standard errors in parentheses. " + STAR, numbers=num)


def ols(S, y, X, xs, per=False):
    return sm.within(S, y, X, list(xs), effects="two" if per else "id")


def process(R, F, title="Coefficients over the quantiles", mean=None, names=None, note="Bands: 95%."):
    """Quantile process of every coefficient; dashed line: the effect on the mean."""
    nm = names or [F.names[j] for j in F.slopes()]
    if F.m < 2 or not nm:
        j = [F.names.index(n) for n in nm]
        if j:
            R.fig(pl.caterpillar(F.b[0, j], F.se[0, j], nm, "", None, None), title, "95% intervals.")
        return
    nm = nm[:12]
    j = [F.names.index(n) for n in nm]
    f = pl.qcoef(F.taus, F.b[:, j].T, F.se[:, j].T, nm, 1.96)
    if mean is not None:
        for a, n in enumerate(nm):
            if n in mean:
                f.add_hline(y=mean[n], line=dict(color=pl.main()[2], width=1.7, dash="dash"), row=a // min(3, len(nm)) + 1, col=a % min(3, len(nm)) + 1)
    R.fig(f, title, note + (" Dashed line: fixed effects at the mean." if mean else ""))
    if len(nm) > 1 and F.m > 2:
        with np.errstate(all="ignore"):
            Z = (F.b / F.se)[:, j].T
        if np.isfinite(Z).any():
            m = float(np.clip(np.nanmax(np.abs(Z)), 3, 12))
            R.fig(pl.heat(Z, [f"{t:g}" for t in F.taus], nm, "z statistic", -m, m, fmt=".1f", xtitle="Quantile"), "Strength of the effects over the quantiles", "z statistics; beyond ±1.96 the effect is significant at 5%.")


def surface(x, y, Z, xt="", yt="", zt="", height=560):
    """Three-dimensional surface with the colour map of the sidebar."""
    n = pl.S["size"]
    f = go.Figure(go.Surface(x=x, y=y, z=np.asarray(Z, float), colorscale=pl.scale(), colorbar=dict(thickness=14, len=.65, tickfont=dict(size=n - 2)), contours=dict(z=dict(show=True, usecolormap=True, project_z=True, width=1)),
                             hovertemplate=xt + " %{x:.3g}<br>" + yt + " %{y:.3g}<br>" + zt + " %{z:.4g}<extra></extra>"))
    ax = lambda t: dict(title=dict(text=t, font=dict(size=n)), tickfont=dict(size=n - 3), backgroundcolor="rgba(255,250,235,.6)", gridcolor="#eadfc4", showbackground=True)
    f.update_layout(scene=dict(xaxis=ax(xt), yaxis=ax(yt), zaxis=ax(zt), camera=dict(eye=dict(x=1.55, y=-1.55, z=.95)), aspectratio=dict(x=1.1, y=1.1, z=.75)))
    f = pl.finish(f, height, unified=False)
    f.update_layout(margin=dict(l=0, r=0, t=10, b=0))
    return f


# --------------------------------------------------------------- before the model
def pretests(x, y, xs, ts, cb=None):
    """The checks that come before any panel quantile model; kept for the session, because they depend only on the data and the quantiles."""
    ss = st.session_state
    key = (y, tuple(xs), tuple(ts), ss.get("sample_sig"))
    if ss.get("pre_cache", (None,))[0] == key:
        return ss["pre_cache"][1]
    S = Sample(x.df, [y] + list(xs), True)
    Y, X = S.y(y), S.X(list(xs))
    q3 = [t for t in ts if .05 <= t <= .95] or [.5]
    if len(q3) > 5:
        q3 = [q3[i] for i in np.unique(np.linspace(0, len(q3) - 1, 5).round().astype(int))]
    out = dict(taus=q3, need=guard(qt.needq, S, Y, X, list(xs), q3), eff=guard(qt.effects, S, Y, X, list(xs), q3), msg=[])
    if S.balanced and S.T >= 8 and S.N >= 3:
        C, Z = S.cube(Y), np.stack([S.cube(X[:, j]) for j in range(X.shape[1])], 2)
        out["csd"] = guard(dp.csdq, C, Z, q3) if S.n * (S.N + X.shape[1]) < 4e6 else (None, "The panel is too large for the test on this page.")
        out["slope"] = guard(dp.qslope, C, Z, q3, mean=True)
        u = {}
        if S.T >= 15:
            for v in [y] + list(xs):
                A = S.cube(S.y(v))
                g = guard(ur.qcips, A, [.25, .5, .75], "c", 1, 60)[0] if A.std(1).min() > 0 and A.std(0).min() > 0 else None
                h = guard(ur.qcips, np.diff(A, axis=0), [.25, .5, .75], "c", 1, 60)[0] if g else None
                u[v] = (g, h)
        out["ur"] = u
    else:
        out["msg"].append("Dependence between units, equality of the slopes and unit roots at quantiles need a balanced panel with at least 8 periods. The data page can balance the panel.")
    ss["pre_cache"] = (key, out)
    return out


def pretab(R, z):
    """Tables of the checks before the model."""
    if not z:
        st.info("Switch on the tests before the model in the options.")
        return
    warnings(R, z["msg"])
    a, e = z["need"]
    rows = []
    if a:
        testtab(R, a["rows"], "Are quantiles needed?", "If dispersion moves with the regressors, or the slopes differ over the quantiles, a regression for the mean hides part of the effect. Tests of dispersion are clustered by unit.")
        p = [r["p"] for r in a["rows"][:5]]
        rows.append(["Are quantiles needed?", min(1, min(p) * len(p)), "Effects change over the distribution: use several quantiles", "Effects look alike: the median tells the story, and quantiles add robustness to outliers"])
    a, e = z["eff"]
    if a:
        R.table(pd.DataFrame([[tl(r["tau"]), r["lr"], r["df"], r["p"], r["mund"], int(r["mdf"]), r["mp"], 100 * r["gain"]] for r in a["rows"]],
                             columns=["Quantile", "LR, no unit effects", "df", "p-value", "Mundlak test", "df ", "p-value ", "Check loss saved, %"]), "Unit effects at each quantile",
                "First test: no unit effects (Koenker and Machado 1999). With few periods it rejects too often. Second test: the effects are unrelated to the regressors, from the unit means added to the regression (quantile version of Mundlak 1978), clustered by unit.")
        p = [r["mp"] for r in a["rows"]]
        rows.append(["Unit effects related to the regressors?", min(1, np.nanmin(p) * len(p)), "Keep unit effects in the model", "Random effects or pooled quantile regression are possible"])
    a, e = z.get("csd", (None, None))
    if a:
        A = a["table"]
        R.table(pd.DataFrame([[tl(r[0]), r[1], r[2], r[3], r[4]] for r in A] + [["All quantiles", *a["joint"]]], columns=["Quantile", "T", "p-value", "T, corrected", "p-value "]), "Dependence between units at each quantile",
                "Demetrescu, Hosseinkouchack and Rodrigues (2023). H0: no dependence. The corrected version suits few periods.")
        rows.append(["Dependence between units?", a["joint"][3], "Use errors robust to common shocks, interactive effects or cross-section averages", "Clustering by unit is enough"])
    a, e = z.get("slope", (None, None))
    if a:
        R.table(pd.DataFrame([[tl(r["tau"]), r["S"], r["pS"], r["D"], r["pD"]] for r in a], columns=["Quantile", "Swamy S", "p-value", "Standardised D", "p-value "]), "Same slopes in all units, at each quantile",
                "Galvao, Juhl, Montes-Rojas and Olmo (2018). H0: all units share the slopes. Both statistics need many periods.")
        p = [r["pD"] for r in a]
        rows.append(["Same slopes in all units?", min(1, np.nanmin(p) * len(p)), "Look at the unit slopes, mean group or latent groups", "Common slopes are acceptable"])
    if z.get("ur"):
        L, g = [], z["ur"]
        for v, (a, b) in g.items():
            for lab, w in (("Level", a), ("First difference", b)):
                if w:
                    L.append([v, lab] + [f"{s:.3f}{stars(p)} ({pval(p)})" for s, p in zip(w["stat"], w["p"])])
        if L:
            R.table(pd.DataFrame(L, columns=["Variable", "Series", "τ = 0.25", "τ = 0.5", "τ = 0.75"]), "Unit roots at quantiles", "Quantile CIPS (Yang, Wei and Cai 2022), constant, one lag, simulated p-values in parentheses (60 draws). H0: unit root. More options: page Unit roots at quantiles.")
            bad = [v for v, (a, b) in g.items() if a and a["p"][1] > .1]
            rows.append(["Unit roots?", np.nan, "", "Unit root not rejected at the median: " + (", ".join(bad) if bad else "none") + (". Consider the long-run models" if bad else "")])
    for k, l in (("need", "Need for quantiles"), ("eff", "Unit effects"), ("csd", "Dependence"), ("slope", "Slopes")):
        if z.get(k, (1, None))[1]:
            R.note(f"{l}: {z[k][1]}", "warning")
    if rows:
        R.table(pd.DataFrame([[a, p, (y if np.isfinite(p) and p < .05 else n)] for a, p, y, n in rows], columns=["Question", "Smallest p-value, corrected", "What it means"]), "Summary before the model", "Bonferroni correction over the quantiles.")
    if z["need"][0] and z["need"][0]["F"].m > 1:
        a = z["need"][0]
        e = a["e"]
        f = pl.grid(1, 2, ["Residuals within units", "Normal quantile plot"])
        dg.density(f, e, CAT[0], "Residuals", 1, 1, False)
        g = np.linspace(e.min(), e.max(), 200)
        f.add_scatter(x=g, y=np.exp(-.5 * (g / e.std()) ** 2) / e.std() / np.sqrt(2 * np.pi), mode="lines", line=dict(color="#6f624c", dash="dash", width=1.5), showlegend=False, hoverinfo="skip", row=1, col=1)
        dg.qq(f, e, 1, 2)
        R.fig(pl.finish(f, 340, unified=False), "Shape of the residuals before quantile regression", f"Dashed: normal density. Skewness {a['shape']['skew']:.2f}, kurtosis {a['shape']['kurt']:.2f}.")


# ---------------------------------------------------------------- after the model
def residuals(F, S, y, X, xs):
    if getattr(F, "U", None) is not None and len(F.U[0]) == S.n:
        return F.U
    j = [F.names.index(n) for n in xs]
    a = F.alpha[:, S.id] if F.alpha is not None else 0
    c = F.b[:, F.names.index("Constant")][:, None] if "Constant" in F.names else 0
    return y - F.b[:, j] @ X.T - a - c


def posttests(F, S, y, X, xs, eff=True, reps=199, est="fe", cb=None, inf=True, lags=3):
    """Checks at the lowest, the middle and the highest quantile, and the estimates without one unit."""
    U = residuals(F, S, y, X, xs)
    ix = sorted({0, int(np.argmin(np.abs(F.taus - .5))), F.m - 1})
    out = {}
    for n, i in enumerate(ix):
        out[i] = guard(qt.post, S, y, X, list(xs), U[i], float(F.taus[i]), eff, lags, reps)
        if cb:
            cb((n + 1) / len(ix) * .8)
    L = {}
    if inf and S.N <= 150 and S.N > 3:
        for i in ix:
            L[i] = guard(qt.loo, S, y, X, float(F.taus[i]), est)[0]
    q = guard(lambda: fq.parts(S, y, X)["qi"])[0]
    return dict(post=out, loo=L, U=U, q=None if q is None else np.array([q(t)[0] for t in F.taus]))


def posttab(o, R, x, F, S, z, xs, base=None, key="poq"):
    """Residual checks at a chosen quantile."""
    P_ = z["post"]
    ix = list(P_)
    rows = []
    for i in ix:
        a, e = P_[i]
        if a:
            for r in a["rows"]:
                rows.append((r["test"], i, r["p"]))
        else:
            R.note(f"{tl(F.taus[i])}: {e}", "warning")
    if not rows:
        return
    T = list(dict.fromkeys(r[0] for r in rows))
    M = {(a, i): p for a, i, p in rows}
    R.table(pd.DataFrame([[t] + [M.get((t, i), np.nan) for i in ix] for t in T], columns=["Test, p-values"] + [f"p at {tl(F.taus[i])}" for i in ix]), "Checks after the model",
            "Scores: τ minus the indicator of a negative residual. Serial correlation: reject and the clustered or bootstrap errors are needed, or lags in the model. Dependence: reject and errors robust to common shocks, period effects or factors are needed. Form: reject and squares, interactions, kinks or breaks are missing.")
    i = st.selectbox("Quantile of the checks", ix, len(ix) // 2, format_func=lambda i: tl(F.taus[i]), key=o.k(key), persist_state=P)
    a = P_[i][0]
    if not a:
        return
    testtab(R, a["rows"], f"Checks at {tl(F.taus[i])}", f"Share of the observations below the fit: {a['cover']:.3f}.")
    R.fig(dg.pvals(a["rows"]), f"All p-values at {tl(F.taus[i])}")
    f = pl.grid(1, 3, ["Share below the fit, by period", "Autocorrelation of the scores", "Correlation of the scores between units"])
    t = [x.tlab(v) for v in sorted(set(S.tt))]
    f.add_scatter(x=t, y=a["period"], mode="lines+markers", line=dict(color=CAT[0], width=2), showlegend=False, hovertemplate="%{x}: %{y:.3f}<extra></extra>", row=1, col=1)
    f.add_hline(y=float(F.taus[i]), line=dict(color="#8a7a5c", dash="dash"), row=1, col=1)
    f.add_bar(x=list(range(1, len(a["ac"]) + 1)), y=a["ac"], marker_color=CAT[1], showlegend=False, hovertemplate="lag %{x}: %{y:.3f}<extra></extra>", row=1, col=2)
    f.add_hline(y=0, line=dict(color="#8a7a5c", width=1), row=1, col=2)
    C = np.ma.corrcoef(np.ma.masked_invalid(a["scores"]), rowvar=False).filled(np.nan)
    c = C[np.triu_indices(len(C), 1)]
    f.add_histogram(x=c[np.isfinite(c)], marker_color=CAT[4], nbinsx=30, showlegend=False, row=1, col=3)
    R.fig(pl.finish(f, 340, unified=False), f"Scores at {tl(F.taus[i])}")
    pr = {k: v for k, v in a["proc"].items() if len(v[0]) > 1}
    if pr:
        nm = list(pr)
        nc = min(3, len(nm))
        nr = int(np.ceil(len(nm) / nc))
        f = pl.grid(nr, nc, [n.replace(" (He and Zhu 2003)", "").replace(" (Qu 2008)", "").replace(" at an unknown date", "") for n in nm])
        for j, n in enumerate(nm):
            g, s, c = pr[n]
            g = [x.tlab(int(v) + S.tt.min()) for v in g] if n.startswith("Break") else g
            f.add_scatter(x=g, y=s, mode="lines", line=dict(color=CAT[j % 8], width=2), showlegend=False, hovertemplate="%{y:.3f}<extra></extra>", row=j // nc + 1, col=j % nc + 1)
            f.add_scatter(x=g, y=c, mode="lines", line=dict(color="#8a7a5c", width=1.4, dash="dash"), showlegend=False, hoverinfo="skip", row=j // nc + 1, col=j % nc + 1)
        R.fig(pl.finish(f, 90 + 250 * nr, unified=False), "Where the model misses", "Size of the score process at each point. Dashed: 95% limit at that single point; the test uses the largest value.")


def infltab(o, R, x, F, S, z, xs, key="inq"):
    L = {i: v for i, v in z["loo"].items() if v is not None}
    if not L:
        st.info("The estimates without one unit are computed for panels with 4 to 150 units.")
        return
    c = st.columns(2)
    i = c[0].selectbox("Quantile ", list(L), len(L) // 2, format_func=lambda i: tl(F.taus[i]), key=o.k(key), persist_state=P)
    j = c[1].selectbox("Coefficient ", range(len(xs)), format_func=lambda j: xs[j], key=o.k(key + "j"), persist_state=P)
    un = [x.unit(a) for a in S.ids]
    B = L[i]
    k = F.names.index(xs[j])
    s = F.se[i, k]
    d = (B - B.mean(0)) / np.maximum(F.se[i, [F.names.index(n) for n in xs]], 1e-300)
    b0 = float(np.median(B[:, j]))
    R.fig(pl.caterpillar(B[:, j], None, un, "", b0, (b0 - 1.96 * s, b0 + 1.96 * s) if np.isfinite(s) else None), f"{xs[j]} without one unit, {tl(F.taus[i])}", "Each dot: the estimate when that unit is left out. Band: 95% interval of the full sample.")
    o_ = np.argsort(-np.abs(d).max(1))[:15]
    R.table(pd.DataFrame([[un[a]] + list(B[a]) + [np.abs(d[a]).max()] for a in o_], columns=[x.idv] + list(xs) + ["Largest change, standard errors"]), "The most influential units", "Slopes when the unit is left out.")


def shape_tab(o, R, F, S, y, X, xs, z):
    """Tests across the quantiles."""
    if F.m < 2:
        st.info("Choose two quantiles or more.")
        return
    rows = qt.shifttests(F, list(xs)) if F.joint else []
    if rows:
        testtab(R, rows, "Is the effect the same over the quantiles?", "Wald tests with the joint covariance of all quantiles. Rejecting means that the regressor changes the shape of the distribution, not only its place.", yes="Effect changes", no="Same effect")
        s = [(n, F.symmetric([F.names.index(n)])) for n in xs]
        s = [(n, v) for n, v in s if v]
        if s:
            testtab(R, [qt.row(n, v[0], f"χ²({v[1]})", v[2], "b(τ) + b(1 - τ) = 2 b(0.5)") for n, v in s], "Is the effect symmetric around the median?", "Newey and Powell (1987).", yes="Not symmetric", no="Symmetric")
        if z and z.get("q") is not None and F.m > 2 and getattr(F, "q", None) is None:      # true by construction for the quantiles via moments
            q = qt.lsform(F, z["q"], list(xs))
            if q:
                testtab(R, q, "Does a location-scale model describe the effects?", "H0: the slopes move with one common quantile function, the condition of the quantiles via moments. That function is taken as given.", yes="Form rejected", no="Form accepted")
    else:
        d = []
        for n in xs:
            j = F.names.index(n)
            for a, b in ((0, F.m - 1),) + (((0, F.m // 2), (F.m // 2, F.m - 1)) if F.m > 2 else ()):
                e = F.b[b, j] - F.b[a, j]
                d.append([n, f"{F.taus[b]:g} minus {F.taus[a]:g}", e, abs(e) / np.sqrt(F.se[a, j] ** 2 + F.se[b, j] ** 2)])
        R.table(pd.DataFrame(d, columns=["Regressor", "Quantiles", "Difference", "|z|, no correlation"]), "Differences between quantiles", "The quantiles were estimated one by one, so their covariance is not available. The last column treats them as independent, which usually makes it conservative.")
    q = qt.process(F, list(xs))
    if q:
        R.table(pd.DataFrame([[a, h, ks, p1, cm, p2, dec(min(p1, p2) * 2, yes="Reject", no="Not rejected")] for a, _, ks, p1, cm, p2, h in q], columns=["Regressor", "Null hypothesis", "KS", "p-value", "CvM", "p-value ", "At 5%"]), "Tests over the whole range of quantiles",
                "KS: largest absolute t statistic over the quantiles (Kolmogorov-Smirnov). CvM: mean of the squared t statistics (Cramér-von Mises). p-values are simulated from the joint covariance of all quantiles (Chernozhukov, Fernández-Val and Melly 2013). The decision allows for two tests (Bonferroni).")
    r = []
    for n in xs:
        w = F.wald([F.pick(i, F.names.index(n)) for i in range(F.m)])
        r.append(qt.row(n, w[0], f"χ²({w[1]})", w[2], "No effect at any quantile"))
    testtab(R, r, "Is there an effect anywhere on the distribution?", "" if F.joint else "Quantiles are treated as independent.", yes="Effect", no="No effect")
    if X is None:
        return
    f = go.Figure()
    for j, n in enumerate(xs[:8]):
        k = F.names.index(n)
        f.add_scatter(x=F.taus, y=F.b[:, k] * X[:, j].std() / max(y.std(), 1e-300), mode="lines+markers", name=n, line=dict(color=CAT[j % 8], width=2.2), hovertemplate="%{y:.3f}")
    f.add_hline(y=0, line=dict(color="#8a7a5c", width=1))
    f.update_xaxes(title_text="Quantile")
    f.update_yaxes(title_text="Standardised coefficient")
    R.fig(pl.finish(f, 400, True), "Which regressor matters most, and where?", "Effect of one standard deviation of the regressor, in standard deviations of the dependent variable.")


def effect_tab(o, R, x, F, S):
    """Unit effects at each quantile."""
    A = F.alpha
    if A is None or A.shape[1] != S.N:
        st.info("This model has no unit effects.")
        return
    un = [x.unit(i) for i in S.ids]
    i = st.selectbox("Quantile", range(F.m), F.m // 2, format_func=lambda i: tl(F.taus[i]), key=o.k("ef"), persist_state=P)
    R.fig(pl.caterpillar(A[i], None, un, "", float(np.mean(A[i])), xtitle="Unit effect"), f"Unit effects, {tl(F.taus[i])}", "Line: mean over the units.")
    if F.m > 1 and np.abs(A - A[:1]).max() > 1e-9:
        f = go.Figure()
        for j in range(S.N):
            f.add_scatter(x=F.taus, y=A[:, j], mode="lines", line=dict(color="rgba(120,100,60,.25)", width=1), showlegend=False, name=un[j], hovertemplate=un[j] + ": %{y:.3g}<extra></extra>")
        for q, c, n in ((.1, CAT[4], "10% of the units"), (.5, CAT[0], "Median unit"), (.9, CAT[1], "90% of the units")):
            f.add_scatter(x=F.taus, y=np.quantile(A, q, axis=1), mode="lines", line=dict(color=c, width=3), name=n)
        f.update_xaxes(title_text="Quantile")
        f.update_yaxes(title_text="Unit effect")
        R.fig(pl.finish(f, 420, True, unified=False), "Unit effects over the quantiles", "Parallel lines mean that the effects only shift the distribution.")
        C = np.corrcoef(A)
        R.fig(pl.heat(C, [f"{t:g}" for t in F.taus], [f"{t:g}" for t in F.taus], "Correlation", max(-1, float(C.min()) - .02), 1), "Correlation of the unit effects between quantiles")
    R.table(pd.DataFrame({x.idv: un} | {tl(t): A[k] for k, t in enumerate(F.taus)}), "Unit effects")


def dist_tab(o, R, x, F, S, y, X, xs, yn):
    """Conditional distribution at chosen values of the regressors, and how it moves with one of them."""
    if F.m < 3:
        st.info("Choose at least three quantiles to describe the distribution.")
        return
    jx = [F.names.index(n) for n in xs]
    A = F.alpha if F.alpha is not None and F.alpha.shape[1] == S.N else None
    A = getattr(F, "means", A) if A is None else A
    c0 = F.b[:, F.names.index("Constant")] if "Constant" in F.names else np.asarray(getattr(F, "c0", np.zeros(F.m)))
    if A is None and "Constant" not in F.names and not hasattr(F, "c0"):
        c0 = np.array([np.quantile(y - X @ F.b[i, jx], t) for i, t in enumerate(F.taus)])
    with st.container(border=True, key=f"opt_{o.page}_dist"):
        c = st.columns([1.4, 1.4, 1, 1])
        v = c[0].selectbox("Regressor that moves", range(len(xs)), format_func=lambda j: xs[j], key=o.k("dv"), persist_state=P)
        u = c[1].selectbox("Unit", [None] + list(range(S.N)) if A is not None else [None], format_func=lambda i: "Average unit" if i is None else x.unit(S.ids[i]), key=o.k("du"), persist_state=P)
        lo = c[2].number_input("From percentile", 1, 99, 10, key=o.k("dl"), persist_state=P)
        hi = c[3].number_input("To percentile", 1, 99, 90, key=o.k("dh"), persist_state=P)
    a = (A.mean(1) if u is None else A[:, u]) if A is not None else 0
    x0 = X.mean(0) if u is None else X[S.id == u].mean(0)
    H = {}
    for n, p in ((f"{xs[v]} at percentile {lo}", lo), (f"{xs[v]} at its median", 50), (f"{xs[v]} at percentile {hi}", hi)):
        w = x0.copy()
        w[v] = np.percentile(X[:, v], p)
        H[n] = (qt.dist(F.taus, F.b[:, jx] @ w + a + c0), w[v])
    f = go.Figure()
    for j, (n, (d, _)) in enumerate(H.items()):
        f.add_scatter(x=d["x"], y=d["f"], mode="lines", name=n, line=dict(color=CAT[(4, 0, 1)[j]], width=2.6), fill="tozeroy", fillcolor=pl.rgba(CAT[(4, 0, 1)[j]], .13), hovertemplate="%{x:.3g}<extra></extra>")
    f.update_xaxes(title_text=yn)
    f.update_yaxes(title_text="Density", showticklabels=False)
    R.fig(pl.finish(f, 420, True, unified=False), f"Conditional distribution of {yn}", "Densities implied by the estimated quantiles; beyond the lowest and the highest quantile the tails follow the normal shape. Other regressors at their means.")
    R.table(pd.DataFrame([[n, w, d["mean"], d["median"], d["sd"], d["iqr"], d["bowley"], d["var5"], d["es5"], d["up95"], d["long95"]] for n, (d, w) in H.items()],
                         columns=["Scenario", "Value", "Mean", "Median", "Std. dev.", "IQR", "Skewness", "5% quantile", "Mean below", "95% quantile", "Mean above"]), "Location, dispersion, skewness and tails of the distribution",
            "IQR: interquartile range. Skewness: Kelley's measure, from the quantiles. The means beyond the 5% and 95% quantiles are the expected shortfall and longrise of the growth-at-risk literature (Adrian, Boyarchenko and Giannone 2019).")
    g = np.linspace(*np.percentile(X[:, v], [2, 98]), 25)
    Q = np.array([F.b[:, jx] @ np.r_[x0[:v], q, x0[v + 1:]] + a + c0 for q in g]).T
    R.fig(surface(g, F.taus, np.sort(Q, 0), xs[v], "Quantile", yn), f"Quantiles of {yn} over {xs[v]}")
    f = go.Figure()
    for i, t in enumerate(F.taus):
        f.add_scatter(x=g, y=Q[i], mode="lines", name=tl(t), line=dict(color=pl.scale()[int(round(i / max(F.m - 1, 1) * (len(pl.scale()) - 1) * .92))][1], width=2.2), hovertemplate="%{y:.4g}")
    f.update_xaxes(title_text=xs[v])
    f.update_yaxes(title_text=yn)
    R.fig(pl.finish(f, 420, True), f"Fitted quantiles along {xs[v]}")
    B = F.b[:, jx]
    q, cr = qt.crossing(B, (A if A is not None else np.zeros((F.m, S.N))) + np.asarray(c0)[:, None], X, S.id)
    if cr > 0:
        R.note(f"For {100 * cr:.1f}% of the observations a higher fitted quantile lies below a lower one. The figures use rearranged quantiles (Chernozhukov, Fernández-Val and Galichon 2010)." + (" With such a share, use fewer quantiles." if cr > .2 else ""), "warning" if cr > .2 else "info")


def show(o, r, R, z, extra=(), eff=True, mean=True, title=None):
    """All the standard tabs of a model page. z: S, F, y, X, xs, pre, po, plus what the extra tabs need. extra: list of (label, function(R, z))."""
    x, V = r["ctx"], r["val"]
    S, F, xs, yn = z["S"], z["F"], z["xs"], z.get("yn", V["y"])
    m = {} if not mean else dict(zip(xs, guard(lambda: ols(S, z["y"], z["X"], xs).b)[0] if guard(lambda: ols(S, z["y"], z["X"], xs).b)[0] is not None else []))
    groupcards(R, S, extra={"Model": F.label} if getattr(F, "label", None) else None)
    lab = ["Coefficients"] + [e[0] for e in extra] + ["Over the quantiles", "Distribution"] + (["Unit effects"] if F.alpha is not None else []) + (["After the model", "Influence"] if z.get("po") else []) + ["Before the model"]
    t = dict(zip(lab, st.tabs(lab, key=o.k("tabs"))))
    with t["Coefficients"]:
        coeftab(R, F, title or f"{getattr(F, 'label', 'Quantile regression')}: {yn}")
        process(R, F, mean=m)
        if z.get("coef"):
            z["coef"](R, z)
    for l, f in extra:
        with t[l]:
            f(R, z)
    with t["Over the quantiles"]:
        shape_tab(o, R, F, S, z["y"], z["X"], xs, z.get("po"))
    with t["Distribution"]:
        dist_tab(o, R, x, F, S, z["y"], z["X"], xs, yn)
    if "Unit effects" in t:
        with t["Unit effects"]:
            effect_tab(o, R, x, F, S)
    if z.get("po"):
        with t["After the model"]:
            posttab(o, R, x, F, S, z["po"], xs)
        with t["Influence"]:
            infltab(o, R, x, F, S, z["po"], xs)
    with t["Before the model"]:
        pretab(R, z.get("pre"))
    R.export()


def finishrun(x, o, z, cb, eff=True, est="fe", post=True, inf=True):
    """Adds the tests before and after the model to the results of a page."""
    v = o.val
    if v.get("pre"):
        z["pre"] = pretests(x, v["y"], z["xs0"] if "xs0" in z else z["xs"], [float(t) for t in z["F"].taus])
    if v.get("po") and post:
        z["po"] = posttests(z["F"], z["S"], z["y"], z["X"], z["xs"], eff, est=est, cb=cb, inf=inf)
    return z


def testopts(o):
    c = st.columns(2)
    o.tog(c[0], "pre", "Tests before the model", True, help="Need for quantiles, unit effects, dependence between units, equality of slopes, unit roots at quantiles.")
    o.tog(c[1], "po", "Tests after the model", True, help="Coverage, serial correlation, dependence, functional form, breaks, influence of each unit.")


def vceopt(o, c, kinds=("cluster", "robust", "iid", "cs", "two", "boot", "wboot"), index=0, key="vce"):
    return o.sel(c, key, "Standard errors", {k: FEV[k] for k in kinds}, index=index)


def sample(x, y, xs):
    S = Sample(x.df, [y] + list(xs), True)
    return S, S.y(y), S.X(list(xs))


# ------------------------------------------------------------ checks for models without one coefficient vector
def after(S, y, X, xs, E, ts, eff=True, cb=None):
    """Residual checks for models without a common coefficient vector."""
    from types import SimpleNamespace as NS
    F = NS(U=np.asarray(E), taus=np.asarray(ts, float), m=len(ts), alpha=None)
    z = posttests(F, S, y, X, xs, eff, inf=False, cb=cb)
    z["F"], z["S"] = F, S
    return z


def aftertab(o, R, x, S, z, xs):
    if not z:
        st.info("The tests after the model are switched off.")
    else:
        posttab(o, R, x, z["F"], z.get("S", S), z, xs)


def shiftU(S, y, X, B, ts):
    """Residuals of given slopes when every unit has its own intercept at each quantile."""
    U = []
    for b, t in zip(B, ts):
        e = y - X @ b
        a = np.array([np.quantile(v, t, method="inverted_cdf") for v in np.split(e, np.cumsum(S.Ti)[:-1])])
        U.append(e - a[S.id])
    return np.array(U)


def unitwise(S, y, X, ts):
    """Residuals of one quantile regression in each unit."""
    from engine.ipm import plain
    U = np.empty((len(ts), S.n))
    for r in np.split(np.arange(S.n), np.cumsum(S.Ti)[:-1]):
        Z = np.column_stack([X[r], np.ones(len(r))])
        for i, t in enumerate(ts):
            U[i, r] = y[r] - Z @ plain(y[r], Z, t)
    return np.where(np.abs(U) < 1e-8 * max(np.abs(y).max(), 1), 0, U)


def aftercube(df, y, xs, E, ids, tt, ts, cb=None):
    """Checks for models that lose the first periods. E: quantiles x periods x units, NaN where a row is not used; tt: calendar codes of the periods."""
    E = np.asarray(E, float)
    ok = np.isfinite(E).all(0)
    j, i = np.nonzero(ok)
    d = pd.DataFrame({"_id": np.asarray(ids)[i], "_t": np.asarray(tt)[j], "_r": np.arange(len(i))}).merge(df[["_id", "_t", y] + list(xs)], on=["_id", "_t"]).dropna()
    S = Sample(d, [y] + list(xs) + ["_r"], True)
    r = S.y("_r").astype(int)
    return after(S, S.y(y), S.X(list(xs)), xs, E[:, j[r], i[r]], ts, cb=cb)
