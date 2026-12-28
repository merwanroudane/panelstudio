"""Which family of panel models fits the data: a few tests from every family, and what they point to."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import cointeg as ci, depend as dp, dynx, qtests as qt, unitroot as ur
from engine.base import cube
from engine.lin import Sample
from ui.kit import Opt, header, panel, report, run
from ui.report import cell, pval
from .common import D, arr, dec, guard, pick


def _order(A):
    """Order of integration by CIPS (IPS when CIPS is not available), with the statistics."""
    out = []
    for f in (0, 1):
        S = np.diff(A, axis=0) if f else A
        S = S[np.isfinite(S).any(1)]
        c, i = guard(ur.cips, S, "c", 1)[0], guard(ur.ips, S, "c", 1)[0]
        ok = ur.cipsp(c, "c") in ("< 0.01", "< 0.05") if c else bool(i and i["p"] < .05)
        out.append((c["cips"] if c else np.nan, i["p"] if i else np.nan, ok, bool(c or i)))
    a, b = out
    return dict(rows=out, d=None if not a[3] else 0 if a[2] else 1 if b[2] else 2)


def _cause(y, z, d):
    """Dumitrescu-Hurlin test that z helps to predict y; variables with a unit root in differences."""
    f = lambda a: np.diff(a, axis=0) if d else a[1:]
    Y, Z = f(y), f(z)
    g = np.isfinite(Y).any(1) & np.isfinite(Z).any(1)
    return dp.dh(Y[g], Z[g], 2, 0, "BIC")


def page_which():
    x = panel()
    o = Opt("which", x)
    header("Which family?", "alt_route", "Static or dynamic, ARDL, quantile, or VAR? One run of the tests that separate the families. The advice follows fixed rules, shown below; the question of the study comes first.",
           ", ".join([D("Pesaran (2015)", "10.1080/07474938.2014.956623"), D("Pesaran (2007)", "10.1002/jae.951"), D("Westerlund (2007)", "10.1111/j.1468-0084.2007.00477.x"), D("Dumitrescu and Hurlin (2012)", "10.1016/j.econmod.2012.02.014")]))
    with st.container(border=True, key="opt_which"):
        y, xs = pick(o, x, nx=3)

    def go(cb):
        A, _, _ = cube(x.df, [y] + xs)
        Y, X, ids, t = arr(x.df, y, xs)
        S = Sample(x.df, [y] + xs, True)
        T, N = int(np.median(np.isfinite(Y).sum(0))), Y.shape[1]
        z = dict(T=T, N=N, dy=guard(lambda: dynx.lsdv(dynx.Prep(x.df, y, xs, 1)))[0])
        z["ur"] = {n: _order(a) for n, a in A.items()} if T >= 10 else {}
        cb(.4)
        E = dp.resid(Y, X, "fe")
        z["cd"] = guard(dp.csd, E[np.isfinite(E).any(1)], 1)[0]
        z["de"] = guard(dp.delta, Y, X)[0]
        z["we"] = guard(ci.westerlund, Y, X, "c", 1, 0, w=3)[0] if T >= 15 else None
        cb(.6)
        z["q"] = guard(qt.needq, S, S.y(y), S.X(xs), xs, [.1, .25, .5, .75, .9])[0]
        cb(.85)
        z["ca"] = {}
        if T >= 10:
            for n in xs:
                d = any((z["ur"].get(v) or {}).get("d") for v in (y, n))
                z["ca"][n] = guard(_cause, A[y], A[n], d)[0], guard(_cause, A[n], A[y], d)[0]
        return z
    r = run(o, go, "Test and advise")
    if not r:
        return
    z = r["out"]
    pg, T, N = st.session_state["pages"], z["T"], z["N"]
    R = report(o, r, "Which family of panel models")
    rho = float(z["dy"].b[0]) if z["dy"] else np.nan
    od = {n: q["d"] for n, q in z["ur"].items()}
    i1, i2 = [n for n, d in od.items() if d == 1], [n for n, d in od.items() if d == 2]
    cd = next((a for a in z["cd"]["rows"] if a[0].startswith("CD (")), None) if z["cd"] else None
    dep = bool(cd and cd[2] < .05)
    de = z["de"]["rows"][1] if z["de"] else None
    het = bool(de and de[2] < .05)
    we = [a[3] for a in z["we"]["rows"]] if z["we"] else []
    co = sum(p < .05 for p in we) >= 2
    qs = [a for a in z["q"]["rows"] if a["test"].startswith(("Absolute residuals on the regressors", "Equal slopes", "Scale function"))] if z["q"] else []
    nq = sum(a["p"] < .05 for a in qs)
    back = [n for n, (_, b) in z["ca"].items() if b and b["pt"] < .05]
    F = []                                                      # question, finding, advice, pages
    if T < 20:
        F.append(("Static and dynamic", "First choice", f"{T} periods for each unit are few. " + (f"The past of the outcome matters (coefficient {rho:.2f}, itself biased downwards), so use GMM or a bias correction." if rho > .3 else "Start with fixed or random effects.") + (f" Unit root tests find little evidence of stationarity in {', '.join(i1 + i2)}, but they have little power in short panels; compare with a model in differences." if i1 or i2 else ""), "gmm" if rho > .3 else "effects"))
    elif not i1 and not i2:
        F.append(("Static and dynamic", "First choice", "No variable shows a unit root, so a static regression is not spurious. " + (f"The lagged outcome has a coefficient of {rho:.2f}: add the dynamics." if rho > .3 else "The tests for pooled, fixed or random effects come next."), "bias" if rho > .3 else "effects"))
    else:
        F.append(("Static and dynamic", "With care", f"{', '.join(i1 + i2)} may have a unit root. A static regression in levels needs a cointegrating relation; otherwise work with stationary transformations.", "guide"))
    if T < 20:
        F.append(("Panel ARDL", "Not advised", f"With {T} periods the regressions of each unit are unreliable. If a long run is the question, use the pooled bias corrections.", "abias"))
    elif i2:
        F.append(("Panel ARDL", "Check first", f"{', '.join(i2)} may be of order two, which no ARDL model accepts. Look at the unit root tests, or transform the variable.", "unitroot"))
    else:
        w = "The variables are I(1)" if len(i1) == len(od) else "The variables are a mixture of I(0) and I(1)" if i1 else "All variables look I(0), which the model also accepts"
        F.append(("Panel ARDL", "First choice" if i1 and co else "Possible", w + (", and the error-correction tests point to a long-run relation. " if co else f". Only {sum(p < .05 for p in we)} of {len(we)} error-correction tests reject the absence of a long-run relation, so start with the cointegration page. " if we else ". Start with the cointegration page. ")
                  + ("The units are dependent: use the versions with cross-section averages." if dep else "PMG" + (", MG" if het else ", DFE") + " and the Hausman test."), ("csardl" if dep else "ardl") if co or not i1 else "coint"))
    if qs:
        F.append(("Panel quantile", "First choice" if nq >= 2 else "Possible" if nq else "Not needed", f"{nq} of {len(qs)} tests say that the effects change over the distribution." + (" A regression for the mean hides part of the result." if nq else " The mean describes the effects well."), "need" if nq else "mmqr"))
    if z["ca"]:
        F.append(("Panel VAR", "Possible" if back else "Not needed", (f"{y} helps to predict {', '.join(back)}: the effects run in both directions. A system treats all variables as endogenous and shows the responses to shocks." if back else f"No sign that {y} feeds back to the regressors. One equation is enough, unless the responses to shocks are the question."),
                  ("vrank" if co else "vgmm" if T < 25 else "pvec") if back else "vlp"))
    R.cards({"Units": N, "Median periods": T, "Lagged outcome": cell(rho, 2), "Unit roots": f"{len(i1) + len(i2)} of {len(od)}" if od else "–", "Dependence": f"p {pval(cd[2])}" if cd else "–", "Slopes differ": f"p {pval(de[2])}" if de else "–"})
    st.markdown("#### Where to go")
    for i, (f, g, t, k) in enumerate(F):
        with st.container(border=True, key=f"adv{i}"):
            c = st.columns([1.3, 1, 4.2, 1.1], vertical_alignment="center")
            c[0].markdown(f"**{f}**")
            c[1].markdown({"First choice": ":green-badge[First choice]", "Possible": ":blue-badge[Possible]", "With care": ":orange-badge[With care]", "Check first": ":orange-badge[Check first]"}.get(g, f":gray-badge[{g}]"))
            c[2].markdown(t)
            c[3].page_link(pg[k], label="Open", icon=":material/arrow_forward:")
    R.items += [("note", f"{f} ({g.lower()}): {t}") for f, g, t, _ in F]
    if dep or het:
        R.note(" ".join((["The units are dependent. In every family choose the version with common factors, cross-section averages or errors robust to dependence."] if dep else []) + (["The slopes differ between units. Compare pooled results with mean group results."] if het else [])))
    if od:
        nm = {0: "I(0)", 1: "I(1)", 2: "possibly I(2)", None: "–"}
        R.table(pd.DataFrame([[n] + [q["rows"][0][0], q["rows"][1][0], q["rows"][0][1], q["rows"][1][1], nm[q["d"]]] for n, q in z["ur"].items()], columns=["Variable", "CIPS, level", "CIPS, difference", "IPS p-value, level", "IPS p-value, difference", "Order"]),
                "Order of integration", "Constant, one lag. The order follows CIPS at 5%, or IPS when CIPS is not available.")
    rows = ([["Dependence", cd[0], cd[1], cd[2], "Weak dependence between units"]] if cd else []) + ([["Slopes", de[0], de[1], de[2], "Equal slopes"]] if de else []) + [["Long run", f"Westerlund {a[0]}", a[1], a[3], "No cointegration"] for a in (z["we"]["rows"] if z["we"] else [])]
    rows += [["Distribution", a["test"], a["stat"], a["p"], a["h0"]] for a in qs]
    for n, (a, b) in z["ca"].items():
        rows += [["Direction", f"{p} → {q}", w["zt"], w["pt"], "No Granger causality"] for p, q, w in ((n, y, a), (y, n, b)) if w]
    if rows:
        R.table(pd.DataFrame([a[:4] + [dec(a[3])] + a[4:] for a in rows], columns=["Question", "Test", "Statistic", "p-value", "At 5%", "Null hypothesis"]), "The tests behind the advice", "Each family has a page that repeats these tests with all their options.")
    with st.expander("Rules behind the advice"):
        st.markdown("- Fewer than 20 periods: static and dynamic models; no regressions unit by unit.\n- Coefficient of the lagged outcome above 0.3: a dynamic model.\n- At least one I(1) variable, none of order two: panel ARDL, after a cointegration test. At least two of the four Westerlund tests must reject.\n"
                    "- Two or more of three tests reject (dispersion moves with the regressors, equal slopes over the quantiles, scale function): quantile models.\n- The outcome Granger-causes a regressor (Dumitrescu and Hurlin, up to two lags, differences when a variable has a unit root): panel VAR.\n"
                    "- Pesaran CD below 5%: versions for dependent units. Adjusted Delta below 5%: mean group versions.\n\nThe tests are not independent, and several families can suit the same data.")
    R.export()
