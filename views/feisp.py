"""Fixed effects with individual-specific slopes: estimates, tests against fixed and random effects, slopes of the units."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from engine import feis as fs
from engine.base import ModelError
from engine.lin import absorb
from ui import plots as pl
from ui.kit import Opt, P, advanced, header, panel, report, run
from ui.report import cell
from .common import CAT, D, LEV, coefs, dec, dotsm, groupcards, guard, models, pick, pval, rowdata, smp, testtab, unit_tab, warnings

TREND = {"~t": "Linear trend", "~t2": "Quadratic trend"}
PN = {"feis_fe": "FEIS against fixed effects", "feis_re": "FEIS against random effects", "fe_re": "Fixed against random effects"}
GREY = "#b3a789"


def page_feis():
    x = panel()
    o = Opt("feis", x)
    header("Fixed effects with individual slopes", "ssid_chart", "Ordinary fixed effects remove the level of each unit. This model also removes a slope of its own, such as a growth path that differs between units, and tests whether that is needed.",
           ", ".join([D("Wooldridge (2005)", "10.1162/0034653053970320"), D("Brüderl and Ludwig (2015)", "10.4135/9781446288146.n15"), D("Rüttenauer and Ludwig (2023)", "10.1177/0049124120926211"), D("Arellano (1993)", "10.1016/0304-4076(93)90040-C")]), "xtfeis, xtart, xtbsht; R: feisr")
    with st.container(border=True, key="opt_feis"):
        y, xs = pick(o, x, nx=3, xlab="Regressors with a common slope")
        S0 = list(TREND) + [v for v in x.vars if v != y]
        sl = o.multi(st, "sl", "Variables with a slope of their own in every unit", S0, ["~t"], names={v: TREND.get(v, v) for v in S0}, help="A trend lets every unit grow at its own pace. A variable listed here is taken out of the common regressors.")
        c = st.columns(4)
        vc = o.sel(c[0], "vce", "Standard errors", {"cluster": "Clustered by unit", "iid": "Conventional"})
        pe = o.tog(c[1], "pe", "Period effects", help="Adds a dummy for every period.")
        rp = int(o.int(c[2], "reps", "Bootstrap samples", 200, 0, 5000, step=100, help="For the bootstrapped Hausman tests. Whole units are drawn. Zero leaves them out."))
        lv = o.sel(c[3], "lev", "Confidence level, %", LEV, index=1)
        with advanced():
            c = st.columns([1.5, 1, 1, 1])
            kp = o.multi(c[0], "keep", "Test only these coefficients (empty: all)", xs)
            co = o.tog(c[1], "const", "Unit constants", True, help="Without them only the slopes differ between the units.")
            cl = o.sel(c[2], "cl", "Cluster on another variable", [None] + [v for v in x.vars if v != y and x.unit_const(v)], off=vc == "iid", help="Must be constant within every unit.")
            sd = int(o.int(c[3], "seed", "Random seed", 1, 0))

    def go(cb):
        zs = [v for v in sl if v not in TREND]
        q = [v for v in xs if v not in zs]
        if not q:
            raise ModelError("At least one regressor must keep a common slope.")
        S = smp(x, [y] + q + zs + ([cl] if cl else []))
        t = (S.tt - S.tt.min()).astype(float)
        Z = np.column_stack([t if v == "~t" else t ** 2 if v == "~t2" else S.y(v) for v in sl]) if sl else np.empty((S.n, 0))
        r = fs.fit(S, S.y(y), S.X(q), Z, q, [TREND.get(v, v) for v in sl], co, pe, vc, S.y(cl) if cl else None)
        cb(.2)
        k = [v for v in kp if v in q] or None
        msg = []
        riv, m1 = guard(fs.rivals, r)
        a, m2 = guard(fs.art, r, k)
        b, m3 = guard(fs.bsht, r, rp, sd, k, lambda u: cb(.2 + .8 * u)) if rp >= 20 else (None, None)
        for lab, m in (("Fixed and random effects", m1), ("Artificial regression tests", m2), ("Bootstrapped tests", m3)):
            if m:
                msg.append(f"{lab}: {m}")
        return dict(r=r, riv=riv or {}, art=a, bs=b, hom=guard(fs.homogeneity, r)[0] if sl else [], msg=msg, xs=q, moved=[v for v in xs if v in zs])
    w = run(o, go, "Estimate")
    if not w:
        return
    z, V = w["out"], w["val"]
    r, xs, Q = z["r"], z["xs"], z["r"].S
    R = report(o, w, "Fixed effects with individual slopes")
    warnings(R, z["msg"])
    groupcards(R, Q, extra={"Units left out": r.out_units})
    if r.out_units:
        R.note(f"{r.out_units} unit{'s have' if r.out_units > 1 else ' has'} fewer than {r.q + 1} periods and cannot support {r.q} own coefficient{'s' if r.q > 1 else ''}. All models use the remaining {Q.N} units.")
    if z["moved"]:
        R.note(f"Slope of its own in every unit, so no common coefficient: {', '.join(z['moved'])}.")
    if r.dropped:
        R.note(f"Left out, because the unit-specific part explains them fully: {', '.join(r.dropped)}.")
    M = {"FEIS": r} | ({"Fixed effects": z["riv"]["fe"], "Random effects": z["riv"]["re"]} if z["riv"] else {})
    t = st.tabs(["Estimates", "Are own slopes needed?", "Slopes of the units", "What the slopes remove"], key=o.k("tabs"))
    zt = ", ".join(v.lower() if v in TREND.values() else v for v in r.znames) or "constants only"
    with t[0]:
        se = "Clustered standard errors" if r.vce != "iid" else "Conventional standard errors"
        models(R, M, f"Models of {V['y']}", f"FEIS: every unit has its own {'constant and ' if r.const else ''}slope for: {zt}. {se}{', period effects included' if r.period else ''}.", [("Own slopes per unit", {"FEIS": str(len(r.znames)), "Fixed effects": "0", "Random effects": "0"}), ("R², transformed data", {"FEIS": cell(r.r2w, 3)} | ({"Fixed effects": cell(z["riv"]["fe"].r2["within"], 3)} if z["riv"] else {}))])
        dotsm(R, M, "Estimates by model", [v for v in xs if v in r.names][:9])
        R.table(coefs(r, V["lev"]), "FEIS in detail")
        if r.ape is not None:
            a, s = r.ape, r.spread
            T = coefs(a, V["lev"]).rename(columns={"Regressor": "Unit-specific term", "Coefficient": "Average"})
            R.table(T, "Average of the unit-specific coefficients", "Average partial effects. The standard errors count the differences between units and the estimation of the common coefficients.")
    with t[1]:
        A, reg, by = z["art"] if z["art"] else ([], {}, {})
        B, bb, _ = z["bs"] if z["bs"] else ([], {}, {})
        pv = {k: A[i]["p"] for i, k in enumerate(fs.PAIRS)} if A else {}
        if pv and np.isfinite(pv["feis_fe"]):
            if pv["feis_fe"] < .05:
                m = f"Decision at 5%: use FEIS. The coefficients change once every unit has its own slope ({zt}) (p {'' if pv['feis_fe'] < .001 else '= '}{pval(pv['feis_fe'])})."
            elif pv["fe_re"] < .05:
                m = "Decision at 5%: ordinary fixed effects are enough. Own slopes do not change the coefficients, but the unit effects are related to the regressors."
            else:
                m = "Decision at 5%: neither own slopes nor fixed effects change the coefficients, so random effects are acceptable."
            if B and np.isfinite(B[0]["p"]) and (B[0]["p"] < .05) != (pv["feis_fe"] < .05):
                m += " The bootstrapped test says the opposite: report both."
            R.note(m)
        testtab(R, A, "Artificial regression tests", "Hausman tests in regression form (xtart): the part of each regressor that the unit's own line predicts, or its unit mean, is added to a random-effects model and tested." + (" Only the chosen coefficients are tested." if V["keep"] else ""))
        if B:
            R.table(pd.DataFrame({"Test": [q["test"] for q in B], "Statistic": [q["stat"] for q in B], "Distribution": [q["dist"] for q in B], "p-value": [q["p"] for q in B], "p-value, bootstrap distribution": [q.get("boot", np.nan) for q in B], "At 5%": [dec(q["p"]) for q in B], "Null hypothesis": [q["h0"] for q in B]}),
                    "Bootstrapped Hausman tests", f"Covariance of the difference from {V['reps']} samples of whole units (xtbsht).")
        testtab(R, z["hom"], "Do the slopes differ between the units?", "Slopes may differ without any harm to fixed effects. The tests above show whether the difference biases the coefficients.")
        if bb:
            k = st.selectbox("Pair of models", list(bb), format_func=PN.get, key=o.k("pair"), persist_state=P)
            q = bb[k]
            a, b = (fs.MODELS[m] for m in fs.PAIRS[k])
            R.table(pd.DataFrame({"Regressor": q["names"], a: q["p"], b: q["q"], "Difference": q["d"], "Bootstrap std. error": q["se"], "z": q["d"] / q["se"], "p-value": 2 * stats.norm.sf(np.abs(q["d"] / q["se"]))}), f"Which coefficients change? {PN[k]}")
            f = pl.hists([q["E"][:, j] for j in range(min(9, len(q["names"])))], q["names"][:9], "Difference between the models")
            for j in range(min(9, len(q["names"]))):
                f.add_vline(x=0, line=dict(color=pl.INK, dash="dash", width=1.4), row=j // 3 + 1, col=j % 3 + 1)
            R.fig(f, f"Bootstrap distribution of the difference: {PN[k]}", "A distribution that lies on one side of zero (dashed) shows a systematic difference.")
        if reg:
            k = st.selectbox("Regression behind the test", list(reg), format_func=PN.get, key=o.k("reg"), persist_state=P)
            C = coefs(reg[k], V["lev"])
            R.table(C[np.isfinite(C["Coefficient"]) & ~C["Regressor"].astype(str).str.startswith("Period ")], f"Regression behind the test: {PN[k]}", "Random-effects model with the added terms. The coefficients of the regressors equal those of the first model of the pair in balanced panels.")
    with t[2]:
        ok = np.isfinite(r.B).all(1)
        if r.spread is None or not len(r.znames):
            st.info("Choose a variable with its own slopes to see this part.")
        else:
            s = r.spread
            R.table(pd.DataFrame({"Unit-specific term": r.wnames, "Average": r.ape.b, "Std. deviation over units": s["sd"], "Part due to sampling error": s["noise"], "Std. deviation without it": s["net"], "Positive, %": 100 * s["pos"], "Different from zero at 5%, %": 100 * s["sig"]}),
                    "Spread of the unit-specific coefficients", "With few periods much of the spread is estimation error. The last standard deviation takes it out.")
            R.fig(pl.hists([r.B[ok, j] for j in range(len(r.znames))], r.znames, "Slope of the unit"), "Distribution of the slopes over the units")
            unit_tab(o, R, x, Q.ids, r.wnames, r.B, r.Bse, r.ape.b, r.ape.se, "Coefficients of every unit", "uc")
            c = st.columns(2)
            jz = c[0].selectbox("Own slope of", range(len(r.znames)), format_func=lambda i: r.znames[i], key=o.k("jz"), persist_state=P)
            jx = c[1].selectbox("Regressor", range(len(xs)), format_func=lambda i: xs[i], key=o.k("jx"), persist_state=P)
            a, b = r.Cx[ok, jz, jx], r.B[ok, jz]
            if a.std() > 0:
                f = pl.go.Figure()
                f.add_scatter(x=a, y=b, mode="markers", marker=dict(size=9, color=CAT[0], opacity=.75, line=dict(color="white", width=1)), text=[x.unit(i) for i in Q.ids[ok]], hovertemplate="%{text}: %{x:.4g}, %{y:.4g}<extra></extra>", showlegend=False)
                e = np.array([a.min(), a.max()])
                f.add_scatter(x=e, y=np.polyval(np.polyfit(a, b, 1), e), mode="lines", line=dict(color=CAT[1], width=2.4), showlegend=False, hoverinfo="skip")
                f.update_xaxes(title_text=f"Slope of {xs[jx]} on {r.znames[jz]}, by unit")
                f.update_yaxes(title_text=f"Own slope of {V['y']}")
                c, p = stats.pearsonr(a, b)
                R.fig(pl.finish(f, 400, unified=False), f"Where the bias of fixed effects comes from: {xs[jx]}", f"Correlation {c:.3f} (p {'' if p < .001 else '= '}{pval(p)}). Fixed effects are biased when units whose {V['y']} follows {r.znames[jz].lower() if r.znames[jz] in TREND.values() else r.znames[jz]} more steeply also have a {xs[jx]} that does.")
    with t[3]:
        W = absorb(np.column_stack([r.y, r.X]), [Q.id])
        sh = lambda A: (A ** 2).sum(0)
        T = np.column_stack([r.yt, r.Xt])
        nm = [V["y"]] + xs
        tot = sh(np.column_stack([r.y, r.X]) - np.column_stack([r.y, r.X]).mean(0))
        L = pd.DataFrame({"Variable": nm, "Between units, %": 100 * (1 - sh(W) / tot), "Taken out by the own slopes, %": 100 * (sh(W) - sh(T)) / tot, "Left for the estimate, %": 100 * sh(T) / tot})
        if z["riv"]:
            f1, k = z["riv"]["fe"], [None] + [r.se[r.names.index(v)] / z["riv"]["fe"].se[z["riv"]["fe"].names.index(v)] if v in r.names else None for v in xs]
            L["Std. error, FEIS over fixed effects"] = np.array(k, float)
        R.table(L, "Variation that each step uses", "Shares of the total variation. The slopes protect against bias at the price of variation, so standard errors usually grow.")
        un = list(range(Q.N))
        k = st.multiselect("Units in the figure", un, un[:8], format_func=lambda i: x.unit(Q.ids[i]), max_selections=12, key=o.k("un"), persist_state=P)
        if k:
            nc = min(4, len(k))
            nr = int(np.ceil(len(k) / nc))
            f = pl.make_subplots(nr, nc, subplot_titles=[x.unit(Q.ids[i]) for i in k], horizontal_spacing=.05, vertical_spacing=min(.16, .5 / nr))
            for j, i in enumerate(k):
                g = Q.id == i
                q = dict(row=j // nc + 1, col=j % nc + 1)
                f.add_scatter(x=x.time(Q.tt[g]), y=r.y[g], mode="lines+markers", line=dict(color=CAT[0], width=2), marker=dict(size=5), name="Observed", showlegend=j == 0, hovertemplate="%{y:.4g}<extra></extra>", **q)
                f.add_scatter(x=x.time(Q.tt[g]), y=(r.y - r.yt)[g], mode="lines", line=dict(color=CAT[1], width=2.2), name="Own constant and slope" if r.const else "Own slope", showlegend=j == 0, hoverinfo="skip", **q)
                f.add_scatter(x=x.time(Q.tt[g]), y=np.full(g.sum(), r.y[g].mean()), mode="lines", line=dict(color=GREY, width=1.6, dash="dash"), name="Own constant only", showlegend=j == 0, hoverinfo="skip", **q)
            f.update_xaxes(nticks=4)
            f.update_yaxes(nticks=4)
            R.fig(pl.finish(f, 110 + (180 if nr > 1 else 240) * nr, True, unified=False), f"{V['y']}: what is removed from every unit", "Dashed: removed by fixed effects. Solid line: removed by FEIS. The model explains the distance from that line.")
        v = st.selectbox("Partial regression of", range(len(xs)), format_func=lambda i: xs[i], key=o.k("pr"), persist_state=P)
        f = pl.grid(1, 2, ["Fixed effects", "FEIS"])
        for j, A in enumerate((W, T)):
            O = np.delete(A[:, 1:], v, 1)
            u = A[:, [0, 1 + v]] - (O @ np.linalg.lstsq(O, A[:, [0, 1 + v]], rcond=None)[0] if O.shape[1] else 0)
            f.add_scatter(x=u[:, 1], y=u[:, 0], mode="markers", marker=dict(size=5, color=CAT[0], opacity=.45), showlegend=False, hovertemplate="%{x:.4g}, %{y:.4g}<extra></extra>", row=1, col=j + 1)
            if (u[:, 1] ** 2).sum() > 0:
                e = np.array([u[:, 1].min(), u[:, 1].max()])
                s = (u[:, 0] @ u[:, 1]) / (u[:, 1] @ u[:, 1])
                f.add_scatter(x=e, y=s * e, mode="lines", line=dict(color=CAT[1], width=2.6), showlegend=False, hovertemplate=f"slope {s:.4g}<extra></extra>", row=1, col=j + 1)
        f.update_xaxes(title_text=xs[v])
        f.update_yaxes(title_text=V["y"], row=1, col=1)
        R.fig(pl.finish(f, 400, unified=False), f"{V['y']} and {xs[v]} after both transformations", "Other regressors held constant. Period effects and the common slope of the trend are not removed here, so the lines can differ a little from the table.")
        R.table(rowdata(x, Q, **({f"{n}, transformed": T[:, j] for j, n in enumerate(nm)})), "Transformed data", "Each variable minus the part explained by the unit's own constant and slopes. Least squares on these columns gives the FEIS coefficients.")
    R.export()
