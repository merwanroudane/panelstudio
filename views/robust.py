"""Breaks in the slopes, and the robustness of one coefficient."""
import numpy as np
import pandas as pd
from plotly.graph_objects import Figure, Scatter
from scipy.stats import norm
import streamlit as st
from engine import breaks as bk, robustness as rb
from engine.base import ModelError, cube
from ui import diag as dg, plots as pl
from ui.kit import P, Opt, advanced, header, panel, report, run
from ui.report import cell
from .common import CAT, D, dec, dots, groupcards, guard, pick, pval, smp, stars, warnings

INK = pl.INK


# ==================================================================== breaks
def page_breaks():
    x = panel()
    o = Opt("brk", x)
    header("Structural breaks", "content_cut", "Do the slopes of the fixed-effects model change at some date? The dates are unknown: the page searches for them, counts them and estimates the model in each regime.",
           ", ".join([D("Bai and Perron (1998)", "10.2307/2998540"), D("Karavias, Narayan and Westerlund (2023)", "10.1080/07350015.2022.2053690"), D("Ditzen, Karavias and Westerlund (2025)", "10.1002/jae.3097")]), "xtbreak, xtpretest breaks")
    with st.container(border=True, key="opt_brk"):
        y, xs = pick(o, x, nx=2, xlab="Regressors")
        c = st.columns(4)
        sh = o.multi(c[0], "sh", "Slopes that may change", xs, xs)
        mm = o.int(c[1], "mm", "Largest number of breaks", 2, 1, 5)
        tr = o.num(c[2], "trim", "Shortest regime, share of the periods", .15, .05, .4, step=.05)
        pe = o.tog(c[3], "pe", "Period effects", help="Takes common shocks out. Without them a common shock can look like a break.")
        c = st.columns(4)
        nb = o.sel(c[0], "nb", "Breaks in the estimates", {"seq": "Number found by the sequential test", "bic": "Number with the smallest BIC"} | {i: f"{i}" for i in range(1, int(mm) + 1)})
        kn = o.sel(c[1], "known", "Known date to test", {None: "None"} | {int(t): f"after {x.tlab(t)}" for t in np.unique(x.df._t)[1:-1]}, help="Tests a break right after this period, as in the Chow test.")
        rp = o.int(c[2], "reps", "Bootstrap replications", 199, 49, 1999, step=50)
        sd = o.int(c[3], "seed", "Random seed", 1, 0)
        ro = o.tog(st, "ro", "Clustered covariance", True, help="Allows heteroskedastic and autocorrelated errors inside the units.")

    def go(cb):
        if not sh:
            raise ModelError("Choose at least one slope that may change.")
        A, ids, t = cube(x.df, [y] + xs)
        f = lambda v: np.stack([A[k].T for k in v], -1)
        rest = [v for v in xs if v not in sh]
        B = bk.Breaks(A[y].T, f(sh), f(rest) if rest else None, tr, pe)
        r = bk.test(B, int(mm), int(rp), int(sd), ro, cb)
        n = r["chosen"] if nb == "seq" else min(r["ic"], key=lambda a: a[2])[0] if nb == "bic" else int(nb)
        n = min(n, max(r["dates"]))
        d = r["dates"][n]
        q = B.fit(d)
        ci = bk.interval(B, d, int(rp), int(sd)) if d else None
        k = None
        if kn is not None:
            w = np.where(np.asarray(t)[B.per] == kn)[0]
            if not len(w) or w[0] >= B.T - 1:
                raise ModelError("The known date is outside the sample.")
            s, g = B.wald((int(w[0]),), robust=ro), np.random.default_rng(int(sd))
            z = B.fit(())
            Y = (z["X"] @ z["b"])[:, None] + (z["e"][:, :, None] * np.where(g.random((B.N, int(rp))) < .5, -1., 1.)[:, None]).reshape(B.N * B.T, -1)
            b = bk._fast(B, [(int(w[0]),)], ro)(Y)[0]
            k = (float(s), float((1 + (b >= s).sum()) / (len(b) + 1)), float(np.quantile(b, .95)))
        return dict(r=r, n=n, d=d, b=q["b"], V=q["V"], ci=ci, known=k, per=np.asarray(t)[B.per], N=B.N, T=B.T, obs=B.n, h=B.h, one=B.fit(()), k=B.k)
    r = run(o, go, "Search for breaks")
    if not r:
        return
    z, V = r["out"], r["val"]
    q, per, sh = z["r"], z["per"], V["sh"]
    lab = lambda j: x.tlab(per[j])
    R = report(o, r, "Structural breaks")
    R.cards({"Units": z["N"], "Periods": z["T"], "Observations": z["obs"], "Shortest regime": f"{z['h']} periods", "Breaks used": z["n"], "Dates": ", ".join(lab(j) for j in z["d"]) or "none"})
    if z["T"] < 10:
        R.note("With so few periods each regime rests on a handful of years. Read the dates as hints.", "warning")
    t = st.tabs(["Tests", "Estimates by regime", "Search"], key=o.k("tabs"))
    with t[0]:
        R.table(pd.DataFrame([[f"No break against {b}", s, p, c, dec(p, yes="Break", no="No break")] for _, b, s, p, c in q["rows"]], columns=["Test", "F statistic", "Bootstrap p-value", "Critical value, 5%", "At 5%"]), "Tests of breaks at unknown dates",
                "Largest F statistic over the possible dates. p-values and critical values come from a wild bootstrap by unit that repeats the search, so they also hold for few periods.")
        if q["seq"]:
            R.table(pd.DataFrame([[f"{a} against {b}", s, p, c, dec(p, yes="One more break", no="Stop here")] for a, b, s, p, c in q["seq"]], columns=["Number of breaks", "F statistic", "Bootstrap p-value", "Critical value, 5%", "At 5%"]), "Sequential test of the number of breaks", f"The test stops at {q['chosen']} break{'s' if q['chosen'] != 1 else ''}.")
        if z["known"]:
            s, p, c = z["known"]
            R.table(pd.DataFrame([[f"after {x.tlab(V['known'])}", s, p, c, dec(p, yes="Break", no="No break")]], columns=["Known date", "F statistic", "Bootstrap p-value", "Critical value, 5%", "At 5%"]), "Break at a known date")
        R.table(pd.DataFrame([[m, ", ".join(lab(j) for j in q["dates"][m]) or "–", s, a, b] for m, s, a, b in q["ic"]], columns=["Breaks", "Last period before each break", "Residual sum of squares", "BIC", "AIC"]), "Models with different numbers of breaks", "Dates with the smallest sum of squared residuals. The smallest criterion is preferred.")
    e = [0] + [j + 1 for j in z["d"]] + [z["T"]]
    reg = [f"{lab(a)} to {lab(b - 1)}" for a, b in zip(e, e[1:])]
    b, se = z["b"].reshape(-1, z["k"]), np.sqrt(np.diag(z["V"])).reshape(-1, z["k"])
    with t[1]:
        from scipy.stats import t as td
        rows = []
        for j, n in enumerate(sh):
            for a, g in enumerate(reg):
                p = 2 * td.sf(abs(b[a, j] / se[a, j]), z["N"] - 1)
                rows.append([n if a == 0 else "", g, b[a, j], se[a, j], b[a, j] / se[a, j], p])
            s0 = float(np.sqrt(z["one"]["V"][j, j]))
            rows.append(["", "all periods", float(z["one"]["b"][j]), s0, float(z["one"]["b"][j]) / s0, 2 * td.sf(abs(float(z["one"]["b"][j]) / s0), z["N"] - 1)])
        R.table(pd.DataFrame(rows, columns=["Slope", "Regime", "Coefficient", "Std. error", "t", "p-value"]), "Slopes in each regime", "Fixed effects constant over the regimes, standard errors clustered by unit.")
        if z["d"]:
            lo, hi, Dr = z["ci"]
            R.table(pd.DataFrame([[f"Break {i + 1}", lab(j), x.tlab(per[min(j + 1, len(per) - 1)]), f"{lab(int(lo[i]))} to {lab(int(hi[i]))}", 100 * float((Dr[:, i] == j).mean())] for i, j in enumerate(z["d"])], columns=["Break", "Last period of the old regime", "First period of the new regime", "95% interval of the last old period", "Same date in the bootstrap, %"]), "Dates of the breaks", "", 1)
            M = np.array([[z["b"][(a + 1) * z["k"] + j] - z["b"][a * z["k"] + j] for j in range(z["k"])] for a in range(len(z["d"]))])
            sd_ = np.array([[np.sqrt(max(z["V"][(a + 1) * z["k"] + j, (a + 1) * z["k"] + j] + z["V"][a * z["k"] + j, a * z["k"] + j] - 2 * z["V"][(a + 1) * z["k"] + j, a * z["k"] + j], 0)) for j in range(z["k"])] for a in range(len(z["d"]))])
            R.table(pd.DataFrame([[sh[j], f"Break {a + 1}", M[a, j], sd_[a, j], 2 * td.sf(abs(M[a, j] / sd_[a, j]), z["N"] - 1)] for j in range(z["k"]) for a in range(len(z["d"]))], columns=["Slope", "At", "Change", "Std. error", "p-value"]), "Change of each slope")
        k = min(2, len(sh))
        f = pl.grid(int(np.ceil(len(sh) / k)), k, sh)
        X = x.time(per)
        for j in range(len(sh)):
            r_, c_ = j // k + 1, j % k + 1
            v, s = np.concatenate([np.full(e[a + 1] - e[a], b[a, j]) for a in range(len(reg))]), np.concatenate([np.full(e[a + 1] - e[a], se[a, j]) for a in range(len(reg))])
            f.add_scatter(x=X, y=v + 1.96 * s, mode="lines", line=dict(width=0, shape="hvh"), showlegend=False, hoverinfo="skip", row=r_, col=c_)
            f.add_scatter(x=X, y=v - 1.96 * s, mode="lines", line=dict(width=0, shape="hvh"), fill="tonexty", fillcolor=pl.rgba(CAT[j % 8], .18), showlegend=False, hoverinfo="skip", row=r_, col=c_)
            f.add_scatter(x=X, y=v, mode="lines", line=dict(color=CAT[j % 8], width=2.6, shape="hvh"), showlegend=False, hovertemplate="%{x}: %{y:.4g}<extra></extra>", row=r_, col=c_)
            f.add_hline(y=float(z["one"]["b"][j]), line=dg.AX, row=r_, col=c_)
        R.fig(pl.finish(f, 100 + 300 * int(np.ceil(len(sh) / k)), unified=False), "Slopes over time", "Steps: slope of each regime with its 95% interval. Dashed line: one slope for all periods.")
    with t[2]:
        if q["curve"]:
            c, s, bs = q["curve"]
            f = Figure(Scatter(x=x.time(per[c]), y=s, mode="lines+markers", line=dict(color=CAT[0], width=2.4), name="F statistic", hovertemplate="%{y:.3f}"))
            f.add_hline(y=float(np.quantile(bs, .95)), line=dg.AX, annotation_text="5% critical value of the largest F")
            f.update_yaxes(title_text="F statistic", rangemode="tozero")
            R.fig(pl.finish(f, 380), "F statistic of one break at each date", "The peak marks the most likely date.")
            R.fig(pl.hists([bs], ["Bootstrap"], "Largest F without a break").add_vline(x=float(s.max()), line=dict(color=CAT[3], width=2.4), annotation_text="Sample"), "Distribution of the largest F when there is no break")
        if z["d"]:
            _, _, Dr = z["ci"]
            f = Figure()
            for i in range(Dr.shape[1]):
                u, n = np.unique(Dr[:, i], return_counts=True)
                f.add_bar(x=[lab(a) for a in u], y=100 * n / len(Dr), name=f"Break {i + 1}", marker_color=CAT[i], hovertemplate="%{x}: %{y:.1f}%<extra></extra>")
            f.update_xaxes(type="category", categoryorder="array", categoryarray=[lab(a) for a in range(z["T"])])
            f.update_yaxes(title_text="Share of the bootstrap samples, %")
            R.fig(pl.finish(f, 340, True, unified=False), "Estimated dates in the bootstrap samples", "A narrow distribution means that the date is well determined.")
    R.export()


# ================================================================ robustness
def _ref(V, x):
    S = smp(x, [V["y"]] + V["x"])
    r = rb.est(S, S.y(V["y"]), S.X(V["x"]), V["x"], V["m"])
    j = r.names.index(V["main"])
    if not np.isfinite(r.b[j]):
        raise ModelError(f"{V['main']} does not vary once the effects are removed. Choose another regressor or another model.")
    return S, r, j


def page_robust():
    x = panel()
    o = Opt("rob", x)
    header("Robustness of one coefficient", "verified", "One coefficient under many choices: every set of controls, other effects, without each unit and period, over moving windows, by group, after random reassignment, and with omitted variables.",
           ", ".join([D("Simonsohn, Simmons and Nelson (2020)", "10.1038/s41562-020-0912-z"), D("Oster (2019)", "10.1080/07350015.2016.1227711"), D("Efron (1987)", "10.1080/01621459.1987.10478410")]), "psacalc, ritest, bootstrap, rolling; R: specr, fwildclusterboot")
    with st.container(border=True, key="opt_rob"):
        c = st.columns([1, 1, 2])
        y = o.sel(c[0], "y", "Dependent variable", x.vars)
        rest = [v for v in x.vars if v != y]
        mn = o.sel(c[1], "main", "Coefficient of interest", rest)
        ct = o.multi(c[2], "ct", "Controls", [v for v in rest if v != mn], [v for v in rest if v != mn][:3], mx=10)
        c = st.columns([1.2, 2, 1, 1])
        m = o.sel(c[0], "m", "Reference model", {"fe": "Unit effects", "two": "Unit and period effects", "pool": "Pooled", "fd": "First differences"})
        ms = o.multi(c[1], "ms", "Models in the specification curve", rb.FE, ["pool", "fe", "two", "fd"])
        rp = o.int(c[2], "reps", "Random draws", 499, 99, 9999, step=100, help="For the bootstrap and the placebo test.")
        sd = o.int(c[3], "seed", "Random seed", 1, 0)
        with advanced("More choices"):
            c = st.columns(4)
            ys = o.multi(c[0], "ys", "Other measures of the outcome", [v for v in rest if v != mn and v not in ct])
            T = x.df._t.nunique()
            w = o.int(c[1], "w", "Length of the windows", max(3, T // 2), 2, max(3, T))
            z = o.sel(c[2], "z", "Groups by", {None: "None"} | {v: v for v in x.vars if v != y}, index=1 + [v for v in x.vars if v != y].index(mn))
            qn = o.int(c[3], "qn", "Quantile groups", 3, 2, 5, help="For variables with more than eight values. Units are grouped by their mean.")
            c = st.columns(4)
            vs = o.multi(c[0], "vces", "Standard errors in the curve", {"cluster": "Clustered by unit", "robust": "Heteroskedasticity-robust", "dk": "Driscoll-Kraay"}, ["cluster"])
            rm = o.num(c[1], "rmax", "Largest R², times that of the full model", 1.3, 1.01, 5., step=.1, help="Oster proposes 1.3.")
            fs = o.num(c[2], "fs", "Forecasts start after, share of the periods", .6, .3, .9, step=.05)
            sg = o.sel(c[3], "sg", "Expected sign", {0: "None", 1: "Positive", -1: "Negative"})

    def go(cb):
        V = dict(y=y, x=[mn] + ct, m=m, main=mn)
        S, r, j = _ref(V, x)
        Y, X = S.y(y), S.X([mn] + ct)
        J = [("sp", lambda: rb.specs(x.df, [y] + ys, mn, ct, ms or [m], vs or ["cluster"], seed=int(sd))), ("lu", lambda: rb.leave(x.df, y, [mn] + ct, mn, m)), ("lt", lambda: rb.leave(x.df, y, [mn] + ct, mn, m, "_t")),
             ("ro", lambda: rb.windows(x.df, y, [mn] + ct, mn, m, int(w))), ("ex", lambda: rb.windows(x.df, y, [mn] + ct, mn, m, int(w), True)), ("gr", lambda: rb.groups(x.df, y, [mn] + ct, mn, m, z, int(qn)) if z else None),
             ("pl", lambda: rb.placebo(S, Y, X, 0, m, int(rp), int(sd))), ("bo", lambda: rb.boot(S, Y, X, 0, m, int(rp), int(sd))), ("os", lambda: rb.oster(S, Y, X, 0, m, rm)), ("fc", lambda: rb.forecast(x.df, y, [mn] + ct, max(3, int(np.ceil(fs * S.T)))))]
        out = {}
        for i, (k, f) in enumerate(J):
            out[k] = guard(f)
            cb((i + 1) / len(J))
        A = rb._partial(S, Y, X, 0, m)
        return dict(S=S, b=float(r.b[j]), se=float(r.se[j]), p=float(np.asarray(r.p)[j]), o=out, av=A)
    r = run(o, go, "Run the analysis")
    if not r:
        return
    Z, V = r["out"], r["val"]
    S, b, se, O, mn = Z["S"], Z["b"], Z["se"], Z["o"], V["main"]
    R = report(o, r, f"Robustness of the coefficient of {mn}")
    groupcards(R, S, extra={"Reference estimate": f"{cell(b)}{stars(Z['p'])}", "Std. error": se})
    lo, hi = b - 1.96 * se, b + 1.96 * se

    def level(f, **k):
        f.add_hline(y=b, line=dg.AX, **k)
        f.add_hrect(y0=lo, y1=hi, fillcolor=pl.rgba("#8a7a5c", .12), line_width=0, **k)
        return f
    t = st.tabs(["Specification curve", "Leave one out", "Windows", "Groups", "Bootstrap and placebo", "Omitted variables", "Forecasts", "Summary"], key=o.k("tabs"))
    share = {}
    with t[0]:
        q, e = O["sp"]
        if q:
            q, tot = q
            q = sorted(q, key=lambda a: a["b"])
            B, E, pp = np.array([a["b"] for a in q]), np.array([a["se"] for a in q]), np.array([a["p"] for a in q])
            d = V["sg"] or np.sign(np.median(B))
            ok = (pp < .05) & (np.sign(B) == d)
            share["Specifications with the same sign, %"] = 100 * float((np.sign(B) == d).mean())
            share["Specifications with the same sign and significant at 5%, %"] = 100 * float(ok.mean())
            fac = {}
            for a in V["ct"]:
                fac[f"Control: {a}"] = [a in s["controls"] for s in q]
            for a in dict.fromkeys(s["model"] for s in q):
                fac[f"Model: {rb.FE[a]}"] = [s["model"] == a for s in q]
            for k, n in (("y", "Outcome"), ("vce", "Errors")):
                u = list(dict.fromkeys(s[k] for s in q))
                if len(u) > 1:
                    for a in u:
                        fac[f"{n}: {a}"] = [s[k] == a for s in q]
            from plotly.subplots import make_subplots
            f = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.03, row_heights=[.58, .42])
            xx = np.arange(1, len(q) + 1)
            for g, c, n in ((pp >= .05, "#9a8c70", "Not significant at 5%"), ((pp < .05) & (B > 0), CAT[2], "Positive, significant"), ((pp < .05) & (B < 0), CAT[3], "Negative, significant")):
                if g.any():
                    f.add_scatter(x=xx[g], y=B[g], mode="markers", name=n, marker=dict(size=max(4, min(9, 500 / len(q))), color=c), error_y=dict(type="data", array=1.96 * E[g], thickness=1, width=0, color=pl.rgba(c, .45)), hovertemplate="%{y:.4g}<extra></extra>", row=1, col=1)
            f.add_hline(y=0, line=dict(color="#8a7a5c", width=1.2), row=1, col=1)
            for i, (k, g) in enumerate(fac.items()):
                g = np.array(g)
                f.add_scatter(x=xx[g], y=[k] * int(g.sum()), mode="markers", marker=dict(symbol="line-ns", size=9, line=dict(width=max(1, min(5, 300 / len(q))), color=INK)), showlegend=False, hoverinfo="skip", row=2, col=1)
            f.update_yaxes(title_text=f"Coefficient of {mn}", row=1, col=1)
            f.update_yaxes(autorange="reversed", row=2, col=1)
            f.update_xaxes(title_text="Specifications, from the smallest to the largest estimate", row=2, col=1)
            R.fig(pl.finish(f, 420 + 24 * len(fac), True, unified=False), "Specification curve", f"{len(q)} models on the same rows" + (f", drawn at random from {tot}" if tot > len(q) else "") + ". Marks below show which choices belong to each estimate. Lines: 95% intervals.")
            R.table(pd.DataFrame([[len(q), np.median(B), B.min(), B.max(), 100 * (B > 0).mean(), 100 * ((B > 0) & (pp < .05)).mean(), 100 * ((B < 0) & (pp < .05)).mean()]], columns=["Models", "Median", "Smallest", "Largest", "Positive, %", "Positive and significant, %", "Negative and significant, %"]), "Summary of the specification curve")
            L = np.column_stack([np.ones(len(q))] + [np.array(v, float) for k, v in fac.items() if k.startswith("Control")])
            rows = [[k, int(np.sum(v)), B[np.array(v)].mean(), B[~np.array(v)].mean() if not all(v) else np.nan, 100 * (pp[np.array(v)] < .05).mean()] for k, v in fac.items() if any(v)]
            R.table(pd.DataFrame(rows, columns=["Choice", "Models with it", "Mean estimate with it", "Mean estimate without it", "Significant with it, %"]), "Which choices matter", "A large difference between the two means shows the choice on which the result depends.")
            R.table(pd.DataFrame([[a["y"], rb.FE[a["model"]], ", ".join(a["controls"]) or "none", a["vce"], a["b"], a["se"], a["p"]] for a in q], columns=["Outcome", "Model", "Controls", "Errors", "Coefficient", "Std. error", "p-value"]), "All specifications", show=False)
        else:
            warnings(R, [e])
    with t[1]:
        for k, n, lb in (("lu", "unit", x.unit), ("lt", "period", x.tlab)):
            q, e = O[k]
            if q is None or not len(q):
                warnings(R, [e])
                continue
            q = q[np.argsort(q[:, 1])]
            f = dg.means([f"{lb(int(a))} " for a in q[:, 0]], q[:, 1], q[:, 2], f"Coefficient of {mn}", f"Left out {n}", line=False)
            R.fig(level(f), f"Estimates without each {n}", "Lines: 95% intervals. Dashed line and band: all rows.")
            z_ = q[:, 1] / q[:, 2]
            s = (np.sign(q[:, 1]) != np.sign(b)) | ((np.abs(z_) < 1.96) != (abs(b / se) < 1.96))
            share[f"Estimates without one {n}: sign or significance changes"] = f"{int(s.sum())} of {len(q)}"
            g = np.argsort(-np.abs(q[:, 1] - b))[:10]
            R.table(pd.DataFrame({f"Left out {n}": [lb(int(a)) for a in q[g, 0]], "Coefficient": q[g, 1], "Std. error": q[g, 2], "Change": q[g, 1] - b, "Change, standard errors": (q[g, 1] - b) / se}), f"The {n}s that move the estimate most")
    with t[2]:
        for k, n, tx in (("ro", "Moving window", "Each point uses the window that ends in that period."), ("ex", "Growing window", "Each point uses all periods up to that one.")):
            q, e = O[k]
            if q is None:
                warnings(R, [e])
                continue
            X = [x.tlab(int(a)) for a in q[:, 1]]
            R.fig(level(dg.means(X, q[:, 2], q[:, 3], f"Coefficient of {mn}", "Last period of the window")), n, f"{tx} Window: {int(V['w'])} periods" + (" at the start." if k == "ex" else ".") + " Dashed line and band: all periods.")
            R.table(pd.DataFrame({"From": [x.tlab(int(a)) for a in q[:, 0]], "To": X, "Coefficient": q[:, 2], "Std. error": q[:, 3], "Observations": q[:, 4].astype(int)}), f"{n}: estimates")
    with t[3]:
        q, e = O["gr"]
        if q:
            A, (s, df, p) = q
            R.table(pd.DataFrame([[a, c, d, 2 * norm.sf(abs(c / d)), n, k] for a, c, d, n, k in A], columns=["Group", "Coefficient", "Std. error", "p-value", "Units", "Observations"]), f"Estimates by group of {V['z']}", f"Test of equal coefficients: χ²({df}) = {s:.3f}, p-value {pval(p)}.")
            R.fig(pl.caterpillar(np.array([a[1] for a in A] + [b]), np.array([a[2] for a in A] + [se]), [a[0] for a in A] + ["All units"], mn, b, (lo, hi), xtitle=f"Coefficient of {mn}"), "Groups side by side", "Lines: 95% intervals. Band: all units.")
            share["Test of equal coefficients over the groups, p-value"] = p
        else:
            st.info(e or "Choose a grouping variable under More choices.")
    with t[4]:
        q, e = O["bo"]
        if q:
            R.table(pd.DataFrame([[k, a, c, "no" if a <= 0 <= c else "yes"] for k, (a, c) in q["ci"].items()] + [["Clustered standard error", lo, hi, "no" if lo <= 0 <= hi else "yes"]], columns=["Interval", "Lower limit", "Upper limit", "Excludes zero"]), "95% intervals from the bootstrap of units", f"Standard error {q['se']:.4g}, estimated bias {q['bias']:.4g}, {len(q['B'])} draws of whole units.")
            f = pl.hists([q["B"]], ["Bootstrap estimates"], f"Coefficient of {mn}")
            f.add_vline(x=b, line=dict(color=INK, width=2.4), annotation_text="Estimate")
            for a in q["ci"]["Percentile"]:
                f.add_vline(x=float(a), line=dg.AX)
            R.fig(f, "Bootstrap distribution", "Dashed lines: 95% percentile interval.")
            a = q["ci"]["Bias corrected and accelerated"]
            share["Bootstrap interval (bias corrected)"] = f"{a[0]:.4g} to {a[1]:.4g}"
        else:
            warnings(R, [e])
        q, e = O["pl"]
        if q:
            f = pl.hists([q["T"]], ["Placebo"], "t statistic")
            f.add_vline(x=q["t"], line=dict(color=CAT[3], width=2.6), annotation_text="Sample")
            R.fig(f, "Placebo test", f"The {'series of ' + mn + ' are ' + q['how'] if 'series' in q['how'] else 'test uses ' + q['how']}, {len(q['T'])} times. Share of draws with a larger |t|: p = {pval(q['p'])}.")
            share["Placebo p-value"] = q["p"]
        else:
            warnings(R, [e])
        ry, rx, i = Z["av"]
        f = pl.grid(1, 1, None)
        dg.dots(f, rx, ry, CAT[0], 1, 1, [x.unit(S.ids[a]) for a in i], 7)
        a = np.array([rx.min(), rx.max()])
        f.add_scatter(x=a, y=b * a, mode="lines", line=dict(color=INK, width=2.4), showlegend=False, hoverinfo="skip")
        f.update_xaxes(title_text=f"{mn}, other regressors and effects removed")
        f.update_yaxes(title_text=f"{V['y']}, other regressors and effects removed")
        R.fig(pl.finish(f, 420, unified=False), "Partial relation", "The slope of the line is the reference estimate. A few distant points that carry the line are a warning.")
    with t[5]:
        q, e = O["os"]
        if q:
            R.table(pd.DataFrame([["Without controls", q["b0"], q["r0"]], ["With controls", q["b1"], q["r1"]], ["Adjusted for omitted variables, equal selection", q["beta"], q["rmax"]]], columns=["Estimate", "Coefficient", "R²"]), "Selection on omitted variables", "The effects of the reference model are removed first. The adjusted value supposes that omitted variables are related to the regressor as strongly as the controls.")
            R.cards({"Selection that would remove the effect": f"{q['delta']:.3f}", "Range of the coefficient": f"{min(q['b1'], q['beta']):.4g} to {max(q['b1'], q['beta']):.4g}", "Range excludes zero": "yes" if q["b1"] * q["beta"] > 0 else "no"})
            R.note("The first number says how strong the omitted variables must be, compared with the controls, to bring the coefficient to zero. A value above 1, or a negative one, speaks for a stable result.")
            share["Selection that would remove the effect"] = q["delta"]
        else:
            warnings(R, [e])
    with t[6]:
        q, e = O["fc"]
        if q:
            A, F = q
            act, tt = A[:, 0], A[:, 2]
            rm = {k: np.sqrt(np.mean((act - v) ** 2)) for k, v in F.items()}
            base = rm["Unit mean"]
            d = pd.DataFrame([[k, float(np.mean(act - v)), rm[k], float(np.mean(np.abs(act - v))), rm[k] / base, 1 - (rm[k] / base) ** 2] for k, v in F.items()], columns=["Method", "Mean error", "Root mean squared error", "Mean absolute error", "Relative to the unit mean", "R² out of sample"]).sort_values("Root mean squared error")
            R.table(d, "Forecasts of the next period", f"{len(act)} forecasts over {len(np.unique(tt))} periods. Each uses only earlier periods for the estimates, with the regressors of the forecast period known.")
            u = np.unique(tt)
            f = pl.lines([x.tlab(S.ts[int(a)]) for a in u], [[np.sqrt(np.mean((act - v)[tt == a] ** 2)) for a in u] for v in F.values()], list(F), "Root mean squared error")
            R.fig(f, "Forecast errors by period")
        else:
            warnings(R, [e])
    with t[7]:
        R.table(pd.DataFrame([[k, v if isinstance(v, str) else cell(v, 3)] for k, v in share.items()], columns=["Check", "Result"]), "Summary of the robustness checks")
    R.export()
