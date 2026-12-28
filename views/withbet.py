"""Within and between: where the information of a regression comes from. Poolability of units and periods."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from engine import static as sm, tests as ts
from engine.lin import absorb, crude, gmean
from engine.lsdv import holm
from ui import diag as dg, plots as pl
from .common import CAT, dots, guard, pval, testtab, warnings


def _res(v, Z):
    return v if Z.shape[1] == 0 else v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]


def withbet(R, x, S, y, X, xs, ylab):
    """Tables and figures of the within and between relations behind pooled and random-effects estimates."""
    if (S.Ti < 2).all():
        st.caption("Every unit has one period only.")
        return
    un = [x.unit(i) for i in S.ids]
    q = lambda a: a - gmean(a, S.id)
    # sums of squares
    rows = []
    for n, v in [(ylab, y)] + [(n, X[:, j]) for j, n in enumerate(xs)]:
        d = v - v.mean()
        T, W, B = d @ d, ((q(v[:, None])) ** 2).sum(), ((gmean(v, S.id) - v.mean()) ** 2).sum()
        P = ((gmean(v, S.t) - v.mean()) ** 2).sum()
        rows.append([n, T, B, W, 100 * B / T, 100 * W / T, 100 * P / T])
    sh = np.array([[r[4], r[5]] for r in rows])
    R.table(pd.DataFrame(rows, columns=["Variable", "Total sum of squares", "Between units", "Within units", "Between, %", "Within, %", "Shared by all units over time, %"]), "Within and between sums of squares",
            "Total = between + within. Fixed effects use only the within part, the between estimator only the between part. A regressor with a small within share gives imprecise fixed effects.")
    f = pl.bars([r[0] for r in rows], [sh[:, 0], sh[:, 1]], "Share of the variation, %", names=["Between units", "Within units"])
    f.update_layout(barmode="stack")
    R.fig(f, "Within and between variation")
    # estimators
    E = {"Between": lambda: sm.between(S, y, X, xs), "Pooled OLS": lambda: sm.pooled(S, y, X, xs, vce="cluster"), "Random effects": lambda: sm.random(S, y, X, xs, vce="cluster"), "Within (fixed effects)": lambda: sm.within(S, y, X, xs, vce="cluster")}
    M, msg = {}, []
    for k, g in E.items():
        r, e = guard(g)
        if r is None:
            msg.append(f"{k}: {e}")
        else:
            M[k] = r
    B, V = [np.array([[getattr(r, a)[r.names.index(n)] if n in r.names else np.nan for n in xs] for r in M.values()]) for a in ("b", "se")]
    # within = between: unit means added to the random-effects design (Mundlak 1978), clustered
    Z = np.column_stack([q(X), gmean(X, S.id), np.ones(S.n)])
    k = len(xs)
    A = np.linalg.pinv(Z.T @ Z, hermitian=True)
    b = A @ Z.T @ y
    C = A @ crude(Z * (y - Z @ b)[:, None], S.id) @ A * S.N / (S.N - 1)
    vary = (np.ptp(q(X), axis=0) > 1e-9 * np.maximum(X.std(0), 1e-300)) & (np.ptp(gmean(X, S.id), axis=0) > 1e-9 * np.maximum(X.std(0), 1e-300))
    d = b[:k] - b[k:2 * k]
    se = np.sqrt(np.maximum(np.diag(C)[:k] + np.diag(C)[k:2 * k] - 2 * np.diag(C[:k, k:2 * k]), 0))
    z = np.where(vary & (se > 0), d / np.where(se > 0, se, 1), np.nan)
    T = pd.DataFrame({"Regressor": xs})
    for i, n in enumerate(M):
        T[n] = [f"{B[i, j]:.4f} ({V[i, j]:.4f})" if np.isfinite(B[i, j]) else "–" for j in range(k)]
    T["Within = between, z"], T["p-value"] = z, 2 * stats.norm.sf(np.abs(z))
    R.table(T, f"Within, between and mixed estimates: {ylab}", "Standard errors in parentheses, clustered by unit except for the between estimator. Pooled OLS and random effects are mixtures of the first and the last estimator. A small p-value says that the two differ, so the unit effects are related to the regressor.")
    R.fig(dots(B, V, list(M), xs), "Within, between and mixed estimates", "Dots: estimates. Lines: 95% intervals.")
    if vary.any():
        D = d[vary]
        Vd = C[:k, :k] + C[k:2 * k, k:2 * k] - C[:k, k:2 * k] - C[k:2 * k, :k]
        w = float(D @ np.linalg.pinv(Vd[np.ix_(vary, vary)], hermitian=True) @ D)
        testtab(R, [ts.rchi("All within and between coefficients are equal (Mundlak)", w, int(vary.sum()), "Within and between effects are equal", "Clustered by unit")], "Can within and between information be mixed?", yes="Do not mix: fixed effects", no="Mixing accepted: random effects")
    # exact pictures of the coefficients
    use = [j for j in range(k) if vary[j]][:6]
    if use:
        f = pl.grid(len(use), 2, [t for j in use for t in (f"Between: {xs[j]}", f"Within: {xs[j]}")])
        nm = [un[i] for i in S.id]
        for r, j in enumerate(use, 1):
            o = [i for i in range(k) if i != j]
            for c, (v, Q, tx, s) in enumerate(((gmean(y, S.id, False), gmean(X, S.id, False), un, 8), (q(y[:, None])[:, 0], q(X), nm, 5)), 1):
                Q1 = np.column_stack([Q[:, o], np.ones(len(v))])
                a, h = _res(Q[:, j], Q1), _res(v, Q1)
                if a @ a < 1e-12 * max(X[:, j] @ X[:, j], 1e-300):
                    continue
                dg.dots(f, a, h, CAT[1 if c == 1 else 0], r, c, tx, s, .75 if c == 1 else .4)
                g = np.array([a.min(), a.max()])
                f.add_scatter(x=g, y=g * (a @ h) / (a @ a), mode="lines", line=dict(color=pl.INK, width=2.4), showlegend=False, hovertemplate=f"slope {(a @ h) / (a @ a):.4g}<extra></extra>", row=r, col=c)
        R.fig(pl.finish(f, 90 + 270 * len(use), unified=False), f"{ylab}: between and within relations", "Left: unit means, one dot per unit. Right: deviations from the unit means, one dot per observation. The other regressors are held constant in both, so the slopes of the lines are the coefficients of the between and of the fixed-effects model.")
    # own line of every unit
    if S.N <= 60 and (S.Ti >= 3).any() and use:
        nc = min(3, len(use))
        f = pl.grid(int(np.ceil(len(use) / nc)), nc, [xs[j] for j in use])
        for h, j in enumerate(use):
            r, c = h // nc + 1, h % nc + 1
            v = X[:, j]
            for i in range(S.N):
                m = S.id == i
                if m.sum() < 3 or np.ptp(v[m]) == 0:
                    continue
                g = np.array([v[m].min(), v[m].max()])
                p = np.polyfit(v[m], y[m], 1)
                f.add_scatter(x=g, y=np.polyval(p, g), mode="lines", line=dict(color=CAT[0], width=1.3), opacity=.55, name="One unit", legendgroup="u", showlegend=h == 0 and i == 0, hovertemplate=f"{un[i]}: slope {p[0]:.4g}<extra></extra>", row=r, col=c)
            g = np.array([v.min(), v.max()])
            for a, e, co, t in ((gmean(v, S.id, False), gmean(y, S.id, False), CAT[1], "Between units"), (v, y, pl.INK, "Pooled")):
                f.add_scatter(x=g, y=np.polyval(np.polyfit(a, e, 1), g), mode="lines", line=dict(color=co, width=3, dash="solid" if t[0] == "B" else "dash"), name=t, legendgroup=t, showlegend=h == 0, hoverinfo="skip", row=r, col=c)
        R.fig(pl.finish(f, 90 + 300 * int(np.ceil(len(use) / nc)), True, unified=False), "The line of every unit", "One regressor at a time. When the unit lines run in another direction than the between line, pooled OLS mixes two different relations.")
    warnings(R, msg)


def poolshow(R, x, S, q, brief=False):
    """Tables and figures of the poolability tests; brief leaves out the rows that the Hsiao table already shows."""
    testtab(R, q["units"][2:] if brief else q["units"], "Poolability over units", "Roy-Zellner is the Chow test after the random-effects transformation, for errors that share a unit effect. The Chow test then rejects too often.", yes="Do not pool", no="Pooling accepted")
    testtab(R, q["periods"], "Poolability over periods", "Are the coefficients stable over time? If only the tests that include the intercepts reject, period effects are enough.", yes="Do not pool", no="Pooling accepted")
    nm = q["names"]
    if q["by"]:
        b, s = q["by"]["b"], q["by"]["se"]
        t = np.asarray(S.ts)
        f = pl.panels(x.time(t), list(b), nm, bands=[(b[j] - 1.96 * s[j], b[j] + 1.96 * s[j]) for j in range(len(nm))], nc=min(2, len(nm)))
        for j in range(len(nm)):
            f.add_hline(y=q["by"]["b0"][j], line=dg.AX, row=j // min(2, len(nm)) + 1, col=j % min(2, len(nm)) + 1)
        R.fig(f, "Coefficients of every period", "Unit and period effects included; bands are 95% intervals with errors clustered by unit. Dashed line: one coefficient for all periods.")
        T = pd.DataFrame({"Period": [x.tlab(a) for a in t]})
        for j, n in enumerate(nm):
            T[n], T[f"Std. error, {n}"] = b[j], s[j]
        R.table(T, "Coefficients of every period")
    if q["each"]:
        p = holm([e[2] for e in q["each"]])
        o = np.argsort([e[2] for e in q["each"]], kind="stable")[:25]
        T = pd.DataFrame({x.idv: [x.unit(S.ids[q["each"][i][0]]) for i in o], "F": [q["each"][i][1] for i in o], "p-value": [q["each"][i][2] for i in o], "p-value, Holm": p[o]})
        for j, n in enumerate(nm[:4]):
            T[f"{n}: unit"], T[f"{n}: others"] = [q["each"][i][3][j] for i in o], [q["each"][i][4][j] for i in o]
        R.table(T, "Which units do not fit the others?", f"Slopes of one unit against the common slopes of all other units, own intercepts. The {len(o)} units with the smallest p-values; Holm's correction allows for {len(p)} tests. {int((p < .05).sum())} units differ at 5%.")
        F = np.array([e[1] for e in q["each"]])
        R.fig(pl.caterpillar(F[o], None, [x.unit(S.ids[q["each"][i][0]]) for i in o], "F", xtitle="F statistic of the unit against all others"), "Units that do not fit the others", "Large values: the slopes of the unit are far from those of the others.")
    warnings(R, q["msg"])


def feorre(R, x, S, h):
    """Fixed or random effects: all tests, one decision, the regressors and the units behind it. h is the output of ts.hausman."""
    A, w = h
    testtab(R, A, "Fixed or random effects?", "All tests ask whether the unit effects are related to the regressors. The clustered Mundlak test is the main one: it allows unequal variances and serial correlation. The first four need independent errors with one variance.", yes="Fixed effects", no="Random effects")
    P = {a["test"]: a["p"] for a in A}
    p, r = P.get("Mundlak test, clustered by unit", np.nan), P.get("Robust Hausman, outliers downweighted", np.nan)
    ok = [v for v in P.values() if np.isfinite(v)]
    if np.isfinite(p):
        t = f"Decision at 5%: {'fixed effects' if p < .05 else 'random effects are acceptable'} (clustered Mundlak test, p {'' if p < .001 else '= '}{pval(p)}). {sum(v < .05 for v in ok)} of {len(ok)} tests prefer fixed effects."
        if np.isfinite(r) and (r < .05) != (p < .05):
            t += " The version that gives outliers less weight says the opposite, so a few unusual rows drive the result: look at the units below."
        if S.N < 60:
            t += " With fewer than about 60 units the clustered tests reject somewhat too often; add the bootstrap version on the page with the specification tests."
        R.note(t)
    m = w["mund"]
    z = m["b"] / m["se"]
    T = pd.DataFrame({"Regressor": w["names"], "Fixed effects": w["fe"], "Std. error": w["sefe"], "Random effects": w["re"], "Std. error ": w["sere"], "Difference": np.array(w["fe"]) - w["re"], "Std. error of the difference": w["sd"]})
    R.table(T, "Coefficients compared by the Hausman test")
    R.table(pd.DataFrame({"Regressor": m["names"], "Coefficient of the unit mean": m["b"], "Std. error, clustered": m["se"], "z": z, "p-value": 2 * stats.norm.sf(np.abs(z)), "Related to the unit effects?": ["yes" if abs(a) > 1.96 else "no" for a in z]}),
            "Which regressors are related to the unit effects? (Mundlak regression)", "Unit means of the regressors added to the random-effects model. A coefficient of zero means that random effects suit that regressor. If only some differ, use correlated random effects or Hausman-Taylor.")
    R.fig(dots(np.array([w["fe"], w["re"]]), np.array([w["sefe"], w["sere"]]), ["Fixed effects", "Random effects"], list(w["names"])), "Fixed and random effects side by side", "Dots: estimates. Lines: 95% intervals. Clear gaps point to fixed effects.")
    q = w["infl"]
    if q is not None and np.isfinite(q).sum() > 5:
        full = next(a["stat"] for a in A if a["test"].startswith("Mundlak test, clus"))
        c = stats.chi2.ppf(.95, len(m["names"]))
        o = np.argsort(-np.abs(np.nan_to_num(q - full)))[:20]
        un = [x.unit(S.ids[i]) for i in o]
        f = pl.caterpillar(q[o], None, un, "χ²", mean=full, xtitle="Clustered Mundlak statistic without the unit")
        f.add_vline(x=c, line=dict(color=pl.INK, dash="dash", width=1.4), annotation_text="5% critical value")
        flip = int(((q > c) != (full > c)).sum())
        R.fig(f, "Does one unit decide?", f"The test after leaving out one unit; the 20 units with the largest effect. Solid line: all units. Leaving out one unit changes the decision in {flip} of {S.N} cases.")
        R.table(pd.DataFrame({x.idv: un, "Statistic without the unit": q[o], "Change": q[o] - full, "p-value without the unit": stats.chi2.sf(q[o], len(m["names"]))}), "Units that drive the decision")
