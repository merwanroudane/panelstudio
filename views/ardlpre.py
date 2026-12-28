"""Tests before the model: dependence, slopes, unit roots, cointegration, lags, and the guide to the model."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import cointeg as ci, depend as dp, ecm, johansen as jo, unitroot as ur
from engine.base import CHI2, IC_NAMES, ModelError, bai_ng, cube, pca
from ui import plots as pl
from ui.kit import Opt, P, advanced, header, panel, report, run
from ui.report import cell
from .ardlcommon import DETS, D, arr, compare, dec, guard, lagopts, long, pc, pick, unit_tab, warnings

RES = {"none": "The variables themselves", "fe": "Residuals of fixed effects", "twoway": "Residuals of two-way fixed effects", "pooled": "Residuals of pooled OLS", "mg": "Residuals of unit regressions (MG)", "cce": "Residuals of unit regressions with averages (CCE)"}


def seed(o, c, reps, lab="Bootstrap replications", key="reps", lo=0):
    a = o.int(c[0], key, lab, reps, lo, 20000, step=50)
    return int(a), int(o.int(c[1], "seed", "Random seed", 1, 0))


URB = {"lm": "LM tests with 0, 1 or 2 breaks per unit", "pkpss": "Stationarity test with several breaks per unit", "fpanic": "PANIC with Fourier terms (smooth breaks)", "qcips": "Quantile CIPS", "fixedT": "Fixed-T tests (short panels)", "missing": "Short panels with missing values and a common break", "mixed": "Share of units with a unit root"}


# ============================================================ cointegration
CT = {"pedroni": ("Pedroni (1999, 2004)", "No cointegration"), "kao": ("Kao (1999)", "No cointegration"), "vratio": ("Variance ratio (Westerlund 2005)", "No cointegration"), "westerlund": ("Error-correction tests (Westerlund 2007)", "No cointegration"),
      "cce": ("CCE residuals, CADF (Banerjee and Carrion-i-Silvestre 2017)", "No cointegration"), "durbinh": ("Durbin-Hausman (Westerlund 2008)", "No cointegration"), "lmboot": ("LM with bootstrap (Westerlund and Edgerton 2007)", "Cointegration"),
      "cusum": ("CUSUM (Westerlund 2005)", "Cointegration"), "hkr": ("Autocovariance test (Hadri, Kurozumi and Rao 2015)", "Cointegration"), "bounds": ("Panel bounds test (Banerjee and Carrion-i-Silvestre 2026)", "No cointegration")}
CB = {"edgerton": ("LM tests with a break (Westerlund and Edgerton 2008)", "No cointegration"), "breakcoint": ("Factors and breaks (Banerjee and Carrion-i-Silvestre 2015)", "No cointegration"), "cadfb": ("CCE residuals with common breaks (Banerjee and Carrion-i-Silvestre 2025)", "No cointegration"),
      "adfmin": ("Minimum statistics, one break (Westerlund 2006)", "No cointegration"), "omay": ("Nonlinear error correction (Omay, Emirmahmutoglu and Denaux 2017)", "No cointegration"),
      "olayeni": ("Fractional Fourier and nonlinear (Olayeni, Tiwari and Wohar 2021)", "No cointegration"), "multi": ("Multicointegration of flows and stocks (Berenguer-Rico and Carrion-i-Silvestre 2006)", "No multicointegration")}


def _coint(o, x, T, default, opts, title):
    y, xs = pick(o, x)
    ts = o.multi(st, "tests", "Tests", list(T), default, names={k: a[0] for k, a in T.items()})
    if not ts:
        st.warning("Choose at least one test.")
        st.stop()
    c = st.columns(5)
    d = o.sel(c[0], "det", "Deterministic terms", DETS)
    cr, p = lagopts(o, c[1], c[2])
    rp = int(o.int(c[3], "reps", "Bootstrap replications", 199, 0, 10000, step=50))
    sd = int(o.int(c[4], "seed", "Random seed", 1, 0))
    k = opts(o, ts)
    return y, xs, ts, d, cr, p, rp, sd, k


def _cshow(o, x, r, T, title):
    z = r["out"]
    R = report(o, r, title)
    warnings(R, z["msg"])
    rows = []
    for k, a in z["o"].items():
        for w in a["rows"]:
            pv = [v for v in w[2:] if isinstance(v, (float, np.floating, int))]
            p = pv[-1] if pv else np.nan
            h = T[k][1]
            rows.append([T[k][0], w[0], h, w[1], p, a.get("crit") or ("–" if not np.isfinite(p) else ("Cointegration" if (p < .05) != (h == "Cointegration") else "No cointegration") if "Multi" not in T[k][0] else dec(p))])
    if not rows:
        return R, z
    d = pd.DataFrame(rows, columns=["Test", "Statistic", "H0", "Value", "p-value", "Conclusion at 5%"])
    same = d["H0"].nunique() == 1
    R.table(d.drop(columns="H0") if same else d, title, (f"H0 of every test: {rows[0][2].lower()}. " if same else "") + "Bootstrap p-values where the test has them. " + " ".join(z["notes"]))
    pro = [q[5] for q in rows if q[5] in ("Cointegration", "No cointegration")]
    if len(pro) > 1:
        st.caption(f"{sum(q == 'Cointegration' for q in pro)} of {len(pro)} statistics point to cointegration.")
    k = st.selectbox("Unit statistics of", [k for k, a in z["o"].items() if a.get("units")], format_func=lambda k: T[k][0], key=o.k("us"), persist_state=P)
    if k:
        a = z["o"][k]
        d = {n: np.asarray(v) for n, v in a["units"].items()}
        n = len(z["ids"])
        d = {q: v for q, v in d.items() if v.ndim == 1 and len(v) == n}
        if d:
            un = [x.unit(i) for i in z["ids"]]
            t = pd.DataFrame({x.idv: un} | d)
            b = a.get("breaks")
            if b is not None and len(np.atleast_1d(b)) == n and k in ("edgerton", "adfmin"):
                t["Break after"] = [x.tlab(int(z["t"][int(j)])) if np.isfinite(j) and 0 <= j < len(z["t"]) else "–" for j in np.atleast_1d(b)]
            R.table(t, f"{T[k][0]}: results by unit")
            f = next((q for q in d if q not in ("Lags", "Leads", "p", "k")), None)
            if f:
                R.fig(pl.caterpillar(d[f], None, un, f, float(np.nanmean(d[f])), xtitle=f), f"{T[k][0]}: {f} by unit")
        if a.get("dist") is not None and np.ndim(a["dist"]) == 1:
            f = pl.hists([a["dist"]], ["Bootstrap distribution"], "Statistic")
            f.add_vline(x=float(a["rows"][0][1]), line=dict(color="#c0392b", width=2.4))
            R.fig(f, f"{T[k][0]}: bootstrap distribution", "Red line: the statistic of the data.")
    return R, z


def page_coint():
    x = panel()
    o = Opt("coint", x)
    header("Cointegration", "link", "Is there a long-run relation between the variables? Ten families of tests on one page, with a summary of their conclusions.",
           ", ".join([D("Pedroni (2004)", "10.1017/S0266466604203073"), D("Kao (1999)", "10.1016/S0304-4076(98)00023-2"), D("Westerlund (2007)", "10.1111/j.1468-0084.2007.00477.x"), D("Westerlund (2008)", "10.1002/jae.967")]), "xtcointtest, xtpedroni, xtwest, xtcadfcoint, xtdhcoint")

    def opts(o, ts):
        k = {}
        with advanced("Options of the tests"):
            c = st.columns(4)
            k["dm"] = o.tog(c[0], "dm", "Remove period means (Pedroni, Kao, variance ratio)")
            k["wl"] = o.tog(c[1], "wl", "Westerlund: choose lags and leads by AIC")
            k["q"] = int(o.int(c[2], "q", "Westerlund: leads", 0, 0, 6))
            k["w"] = int(o.int(c[3], "w", "Westerlund: kernel width", 3, 1, 30))
            c = st.columns(4)
            k["est"] = o.sel(c[0], "est", "CCE: slopes", {"pooled": "Pooled", "mg": "Mean group", "individual": "By unit"})
            k["r"] = int(o.int(c[1], "r", "CCE and bounds: factors (0: automatic)", 0, 0, 10))
            k["bm"] = o.sel(c[2], "bm", "Bounds: critical values", {"surface": "Response surface", "asymptotic": "Asymptotic"})
            k["km"] = int(o.int(c[3], "km", "Largest number of factors", 5, 1, 12))
        return k
    with st.container(border=True, key="opt_coint"):
        y, xs, ts, d, cr, p, rp, sd, k = _coint(o, x, CT, ["pedroni", "kao", "westerlund", "cce", "durbinh"], opts, "")

    def go(cb):
        Yb, eb = guard(ci.data, x.df, y, xs)
        Y, X, ids, t = arr(x.df, y, xs)
        out, msg, notes = {}, [], []
        m = 1 if d == "c" else 2
        F = {"pedroni": lambda Y, X: ci.pedroni(Y, X, d, p, cr, demean=k["dm"]), "kao": lambda Y, X: ci.kao(Y, X, max(p, 1), demean=k["dm"]), "vratio": lambda Y, X: ci.vratio(Y, X, d, k["dm"]),
             "westerlund": lambda Y, X: ci.westerlund(Y, X, d, max(p, 1), k["q"], 0 if k["wl"] else None, 0 if k["wl"] else None, k["w"], rp, sd, cb=cb),
             "cce": lambda Y, X: ci.cadfcoint(Y, X, m, k["est"], k["r"] or None, p, cr), "durbinh": lambda Y, X: ci.durbinh(Y, X, k["km"]), "lmboot": lambda Y, X: ci.lmboot(Y, X, d, reps=max(rp, 99), seed=sd, cb=cb),
             "cusum": lambda Y, X: ci.cusum(Y, X, d), "hkr": lambda Y, X: ci.hkr(Y, X, d), "bounds": lambda Y, X: ci.bounds(Y, X, m, k["r"] or None, None if cr != "fixed" else p, "BIC" if cr in ("fixed", "tstat") else cr, k["bm"])}
        for n in ts:
            if n not in ("pedroni", "kao", "westerlund") and Yb is None:
                msg.append(f"{CT[n][0]}: {eb}")
                continue
            a, e = guard(F[n], *((Yb[0], Yb[1]) if Yb is not None else (Y, X)))
            if e:
                msg.append(f"{CT[n][0]}: {e}")
                continue
            if n == "cce":
                a["rows"] = [["Mean CADF statistic", a["stat"]]]
                a["crit"] = "Cointegration" if a["stat"] < a["cv"][.05] else "No cointegration"
                notes.append("CCE residuals: critical values " + ", ".join(f"{100 * l:g}%: {v:.3f}" for l, v in sorted(a["cv"].items())) + ".")
            if n == "bounds":
                a["rows"] = [["Mean t statistic", a["stat"]]]
                a["crit"] = a["decision"][2].capitalize()
                notes.append(f"Bounds at 5%: {a['cv'][2][0]:.3f} for I(0) and {a['cv'][2][1]:.3f} for I(1) regressors.")
            out[n] = a
        return dict(o=out, msg=msg, notes=notes, ids=Yb[2] if Yb is not None else ids, t=t)
    r = run(o, go, "Run the tests")
    if not r:
        return
    R, z = _cshow(o, x, r, CT, "Panel cointegration tests")
    if "bounds" in z["o"]:
        a = z["o"]["bounds"]
        R.table(pd.DataFrame([[l, c[0], c[1], q] for l, c, q in zip(("1%", "2.5%", "5%", "10%"), a["cv"], a["decision"])], columns=["Level", "I(0) bound", "I(1) bound", "Decision"]), "Panel bounds test", f"Statistic {a['stat']:.3f}, {a['r']} averages used as factors.")
    if "hkr" in z["o"]:
        a = z["o"]["hkr"]["path"]
        R.fig(pl.lines(a[:, 0], [a[:, 1]], ["Statistic"], "Statistic", "Autocovariance lag K", markers=True), "Autocovariance test over the lag K")
    R.export()
    st.page_link(st.session_state["pages"]["lags"], label="Next: lag orders", icon=":material/arrow_forward:")


def page_cointb():
    x = panel()
    o = Opt("cointb", x)
    header("Cointegration: breaks, Fourier, nonlinear", "polyline", "Tests that let the long-run relation shift at a date, change smoothly, or adjust in a nonlinear way.",
           ", ".join([D("Westerlund and Edgerton (2008)", "10.1111/j.1468-0084.2008.00513.x"), D("Banerjee and Carrion-i-Silvestre (2015)", "10.1002/jae.2348"), D("Omay, Emirmahmutoglu and Denaux (2017)", "10.1016/j.econlet.2017.05.017")]), "xtbreakcoint, xtcadfcoint, xtnonlincoint, xtmulticointgrat, xtccecoint, xtpcointegwe, xtpcointegboot")

    def opts(o, ts):
        k = {}
        with advanced("Options of the tests"):
            c = st.columns(4)
            k["we"] = o.sel(c[0], "we", "Westerlund-Edgerton: break in", {"level": "Level", "regime": "Level and slopes", "none": "None"})
            k["bc"] = o.sel(c[1], "bc", "Factors and breaks: model", {3: "Constant, level shift", 4: "Trend, level shift", 5: "Trend with a common break", 1: "Constant, no break", 2: "Trend, no break"})
            k["m"] = o.sel(c[2], "m", "CCE residuals: common breaks", [1, 2])
            k["km"] = int(o.int(c[3], "km", "Largest number of factors", 5, 1, 12))
            c = st.columns(4)
            k["slope"] = o.tog(c[0], "sl", "CCE: slopes change at the breaks")
            k["trim"] = o.num(c[1], "trim", "Trimming", .15, .05, .3, step=.01)
            k["step"] = o.num(c[2], "step", "Fourier step", .1, .05, 1., step=.05)
            k["ap"] = o.sel(c[3], "ap", "Multicointegration", {"factors": "Common factors", "indep": "Independent units"})
        return k
    with st.container(border=True, key="opt_cointb"):
        y, xs, ts, d, cr, p, rp, sd, k = _coint(o, x, CB, ["edgerton", "breakcoint", "omay"], opts, "")

    def go(cb):
        Y, X, ids, t = ci.data(x.df, y, xs)
        out, msg, notes = {}, [], []
        rr = max(rp, 49)
        F = {"edgerton": lambda: ci.edgerton(Y, X, k["we"], None if cr != "fixed" else p, None, k["trim"], k["km"]), "breakcoint": lambda: ci.breakcoint(Y, X, k["bc"], k["km"], max(p, 1), "tstat" if cr == "fixed" else cr, k["trim"]),
             "cadfb": lambda: ci.cadfcoint(Y, X, 3 if d == "c" else 4, "pooled", None, p, cr, k["m"], k["trim"], k["slope"]), "adfmin": lambda: ci.adfmin(Y, X, d, max(p, 1), k["trim"]),
             "omay": lambda: ci.omay(Y, X, max(p, 1), 1, d == "t", rr, sd, cb), "olayeni": lambda: ci.olayeni(Y, X, max(p, 1), k["step"], d == "t", rr, seed=sd, cb=cb),
             "multi": lambda: ci.multi(np.diff(Y, axis=0), np.diff(X, axis=0), d, k["ap"], k["km"], max(p, 1), "BIC" if cr in ("fixed", "tstat") else cr)}
        for n in ts:
            a, e = guard(F[n])
            if e:
                msg.append(f"{CB[n][0]}: {e}")
                continue
            if n == "cadfb":
                s = guard(ci.simcadf, a, rr, sd, cb, p=p)[0]
                a = s or a
                a["rows"] = [["Mean CADF statistic", a["stat"]] + ([a["p"]] if "p" in a else [])]
                notes.append("CCE residuals: break after " + ", ".join(x.tlab(int(t[int(b)])) for b in a["breaks"]) + "; simulated p-value.")
            if n == "breakcoint" and a.get("mq"):
                notes.append(f"Factors: {a['k']}, common stochastic trends: {a['trends']}.")
            if n == "multi":
                notes.append("Multicointegration takes the variables as stocks and their changes as flows.")
            out[n] = a
        return dict(o=out, msg=msg, notes=notes, ids=ids, t=t)
    r = run(o, go, "Run the tests", "The Fourier test searches many frequencies in every replication and is the slowest.")
    if not r:
        return
    R, z = _cshow(o, x, r, CB, "Cointegration tests with breaks and nonlinearity")
    if "cadfb" in z["o"] and z["o"]["cadfb"].get("path") is not None and np.ndim(z["o"]["cadfb"]["path"]) == 2:
        a = np.asarray(z["o"]["cadfb"]["path"], float)
        R.fig(pl.lines(x.time(z["t"][a[:, 0].astype(int)]), [a[:, 1]], ["SSR"], "Sum of squared residuals"), "Search of the common break date")
    if "olayeni" in z["o"]:
        s = z["o"]["olayeni"]["seq"]
        R.table(pd.DataFrame([[a[0], a[1], a[2]] for a in s], columns=["Step", "Statistic", "p-value"]), "Sequential panel selection", "The unit with the strongest evidence leaves the panel at each step.")
    R.export()


def page_rank():
    x = panel()
    o = Opt("arank", x)
    header("Cointegration rank", "device_hub", "Johansen-type tests of the number of long-run relations. One relation is what a single-equation ARDL model assumes.",
           ", ".join([D("Larsson, Lyhagen and Löthgren (2001)", "10.1111/1368-423X.00059"), D("Breitung (2005)", "10.1081/ETC-200067895"), D("Karaman Örsal and Arsova (2017)", "10.1016/j.ecosta.2016.10.001")]), "xtpvarcoint, xtpb (PME)")
    M = {"JO": "Johansen trace (LR-bar, Choi)", "BR": "Breitung two-step", "SL": "Saikkonen-Lütkepohl", "CAIN": "CAIN (correlated units)"}
    with st.container(border=True, key="opt_arank"):
        v = o.multi(st, "vars", "Variables, in levels", x.vars, x.vars[:3])
        c = st.columns(5)
        m = o.sel(c[0], "m", "Test", M)
        sl = m in ("SL", "CAIN")
        ty = o.sel(c[1], "tsl" if sl else "ty", "Deterministic terms", {"SL_mean": "Constant", "SL_trend": "Trend"} if sl else jo.CASES, index=0 if sl else 2)
        L = int(o.int(c[2], "L", "Lags in levels", 2, 1, 12))
        nf = int(o.int(c[3], "nf", "Common factors to remove", 0, 0, 10, off=m not in ("SL", "JO")))
        q = int(o.int(c[4], "q", "Sub-periods of PME", 2, 2, 10, help="Pooled minimum eigenvalue estimator of the number of long-run relations."))
    if len(v) < 2:
        st.warning("Choose at least two variables.")
        st.stop()

    def go(cb):
        from engine import longrun as lr
        d = x.df[["_id", "_t"] + v].dropna()
        S = [(i, g) for i, g in d.groupby("_id") if len(g) > (L + 1) * len(v) + 5 and (g._t.diff().dropna() == 1).all()]
        if len(S) < 2:
            raise ModelError("The test needs at least two units without gaps and with enough periods.")
        Y = [g[v].to_numpy().T for _, g in S]
        z = jo.pcoint(Y, [L] * len(Y), m, ty, factors=nf if m in ("SL", "JO") else 0)
        return z | dict(ids=[i for i, _ in S], pme=guard(lr.pme, x.df, v, q)[0])
    r = run(o, go, "Run the tests")
    if not r:
        return
    z, v = r["out"], r["val"]["vars"]
    K = len(v)
    H = ["r = 0"] + [f"r ≤ {k}" for k in range(1, K)]
    seq = lambda p: next((k for k, a in enumerate(p) if not a < .05), K)
    un = [x.unit(i) for i in z["ids"]]
    R = report(o, r, "Cointegration rank")
    if "stat" in z:
        R.cards({"Units": len(un)} | {f"Rank by {n}": seq(z["p"][j]) for j, n in enumerate(z["names"])} | ({"Rank by PME": z["pme"]["r"]} if z["pme"] else {}))
        R.table(pd.DataFrame({"H0: rank": H} | {n: [pc(a, b) for a, b in zip(z["stat"][j], z["p"][j])] for j, n in enumerate(z["names"])}), "Panel rank tests", "p-values in parentheses. The rank is the first one that is not rejected at 5%.")
    R.fig(pl.heat(z["P"].T, H, un, "p-value", 0, 1, height=max(260, 24 * len(un) + 90), text=len(un) <= 40, xtitle="Null hypothesis"), "p-values by unit")
    a = z["pme"]
    if a:
        R.table(pd.DataFrame({"Eigenvalue": np.arange(1, len(a["ev"]) + 1), "Value": a["ev"], "Of the correlation matrix": a["er"], "Below the threshold": ["yes" if e < a["thr"] else "no" for e in a["er"]]}), "Pooled minimum eigenvalue estimator", f"Chudik, Pesaran and Smith. Threshold {a['thr']:.3f}; long-run relations found: {a['r']}.")
    R.export()


# ===================================================================== lags
def page_lags():
    x = panel()
    o = Opt("lags", x)
    header("Lag orders and Fourier frequency", "straighten", "Information criteria choose the lags of the dependent variable (p) and of each regressor (q), unit by unit. The most frequent order is the usual choice for the PMG estimator.",
           D("Pesaran, Shin and Smith (1999)", "10.1080/01621459.1999.10474156"), "ardl, xtpmg, xtpfardl")
    with st.container(border=True, key="opt_lags"):
        y, xs = pick(o, x)
        c = st.columns(5)
        cr = o.sel(c[0], "crit", "Criterion", ["BIC", "AIC"])
        pm, qm = int(o.int(c[1], "pm", "Largest p", 3, 1, 8)), int(o.int(c[2], "qm", "Largest q", 3, 0, 8))
        fr = o.tog(c[3], "frac", "Fractional frequencies", help="Grid 0.1, 0.2, ... instead of whole frequencies.")
        km = o.int(c[4], "km", "Largest Fourier frequency", 3, 1, 5)
        a = o.multi(st, "asym", "Split into increases and decreases", xs)

    def go(cb):
        L = ecm.lagselect(x.df, y, xs, tuple(a), pm, qm, cr)
        g = np.round(np.arange(.1, km + .01, .1), 1) if fr else np.arange(1, int(km) + 1)
        p, w, q = max(int(L["mode"][0]), 1), [int(v) for v in L["mode"][1:]], []
        for v in xs:                                   # both parts of a split regressor share one order
            n = 2 if v in a else 1
            q.append(max(w[:n]))
            w = w[n:]
        return dict(L=L, k=guard(ecm.choose_k, x.df, y, xs, list(g), p=p, q=q, asym=tuple(a)), g=g)
    r = run(o, go, "Choose the lags")
    if not r:
        return
    z = r["out"]
    L = z["L"]
    R = report(o, r, "Lag orders")
    R.cards({"Most frequent order": "ARDL(" + ", ".join(str(int(v)) for v in L["mode"]) + ")", "Mean order": ", ".join(f"{n} {v:.2f}" for n, v in zip(L["names"], L["mean"])), "Units": len(L["units"])} | ({"Fourier frequency": f"{z['k'][0][0]:g}"} if z["k"][0] else {}))
    U = np.array(list(L["units"].values()))
    R.table(pd.DataFrame({x.idv: [x.unit(i) for i in L["units"]]} | {n: U[:, j].astype(int) for j, n in enumerate(L["names"])}), "Chosen lags by unit", f"{r['val']['crit']}. p: lags of {r['val']['y']} in levels.")
    m = int(U.max()) + 1
    R.fig(pl.bars([str(i) for i in range(m)], [[(U[:, j] == i).sum() for i in range(m)] for j in range(U.shape[1])], "Units", "Lags", L["names"]), "How often each lag is chosen")
    if z["k"][0]:
        R.fig(pl.lines(z["g"], [z["k"][0][1]], ["SSR"], "Sum of squared residuals", "Fourier frequency k", markers=True), "Choice of the Fourier frequency", "The frequency with the smallest sum of squared residuals.")
    elif z["k"][1]:
        R.note(z["k"][1], "warning")
    R.export()


# ==================================================================== guide
def page_guide():
    x = panel()
    o = Opt("aguide", x)
    header("Which ARDL model?", "alt_route", "Runs the main pre-tests on your variables and points to the ARDL family that fits the results. The advice follows fixed rules, shown below; theory and the question of the study come first.", "")
    with st.container(border=True, key="opt_aguide"):
        y, xs = pick(o, x)

    def go(cb):
        v = [y] + xs
        Y, X, ids, t = arr(x.df, y, xs)
        A, _, _ = cube(x.df, v)
        o_ = {}
        for i, n in enumerate(v):
            q = []
            for f in (0, 1):
                S = np.diff(A[n], axis=0) if f else A[n]
                S = S[np.isfinite(S).any(1)]
                q.append((guard(ur.cips, S, "c", 1)[0], guard(ur.ips, S, "c", 1)[0]))
            o_[n] = q
            cb((i + 1) / len(v) / 2)
        E = dp.resid(Y, X, "fe")
        E = E[np.isfinite(E).any(1)]
        M = dp.resid(Y, X, "mg")
        return dict(ur=o_, cd=dp.csd(E, 1), a=guard(dp.exponent, E)[0], d=guard(dp.delta, Y, X)[0], dg=guard(dp.diag, Y, X, "fe", 2, 0)[0], br=guard(dp.breaks, Y, X)[0], jb=dp.unitdiag(M),
                    we=guard(ci.westerlund, Y, X, "c", 1, 0, w=3)[0], T=int(np.median(np.isfinite(Y).sum(0))), N=Y.shape[1])
    r = run(o, go, "Test and advise")
    if not r:
        return
    z = r["out"]
    pg = st.session_state["pages"]
    R = report(o, r, "Pre-tests and advice")
    S, I2 = [], []
    for n, q in z["ur"].items():
        c = [ur.cipsp(a[0], "c") if a[0] else "–" for a in q]
        s = [a[1]["p"] if a[1] else np.nan for a in q]
        st0, st1 = [v in ("< 0.01", "< 0.05") or "0.01 to 0.05" in v for v in c]
        g = "I(0)" if st0 else "I(1)" if st1 else "possibly I(2)"
        I2 += [n] if g == "possibly I(2)" else []
        S.append([n, pc(q[0][0]["cips"], c[0]) if q[0][0] else "–", pc(q[1][0]["cips"], c[1]) if q[1][0] else "–", cell(float(s[0]), 3), cell(float(s[1]), 3), g])
    cdp = [a for a in z["cd"]["rows"] if a[0].startswith("CD (")][0]
    dep = cdp[2] < .05
    het = z["d"] and z["d"]["rows"][1][2] < .05
    T, N = z["T"], z["N"]
    nb = np.nanmean(z["br"][:, 0] > 8.68) if z["br"] is not None else 0
    non = np.nanmean(z["jb"][:, 6] < .05)
    ho = {a[1]: a for a in z["dg"]["rows"]} if z["dg"] else {}
    A = []
    if I2:
        A.append(("Check first", f"{', '.join(I2)} may be of order two. No ARDL model accepts such a variable: transform it or leave it out.", None))
    if T < 15:
        A.append(("Short panel", f"Only {T} periods. Mean group estimators need more; look at the bias-corrected family.", "abias"))
    if dep:
        A.append(("Main model", "The units are dependent" + (" and their slopes differ" if het else "") + f": use CS-ARDL or CS-DL{' with mean group averages' if het else ', pooled'}. With I(1) common factors the CCE estimators stay valid.", "csardl"))
        A.append(("Compare with", "The pooled Bewley and System PMG estimators as a benchmark without averages.", "longrun"))
    else:
        A.append(("Main model", "No strong dependence: PMG" + (", MG" if het else ", DFE") + " with the Hausman test.", "ardl"))
    if T < 40 and T >= 15:
        A.append(("Bias", f"With {T} periods the long-run estimates of dynamic models are biased. Use the jackknife or another correction.", "abias"))
    if nb > .5:
        A.append(("Breaks", f"{100 * nb:.0f}% of the units show a level break. Add Fourier terms (smooth breaks) or estimate common break dates.", "fardl"))
    if non > .3:
        A.append(("Distribution", f"The residuals are not normal in {100 * non:.0f}% of the units. The quantile family shows the whole distribution.", "qardl"))
    A.append(("Asymmetry", "If increases and decreases may act differently, split the regressor in the nonlinear ARDL and test for symmetry.", "nardl"))
    if N <= 20 and T >= 30:
        A.append(("Few units", "With few units the SUR-ARDL model gives a bounds test and long-run effects for each one.", "surardl"))
    R.cards({"Units": N, "Median periods": T, "CD": pc(cdp[1], cdp[2]), "Adjusted Delta": pc(z["d"]["rows"][1][1], z["d"]["rows"][1][2]) if z["d"] else "–", "Exponent α": cell(z["a"]["a"], 2) if z["a"] else "–"})
    st.markdown("#### Advice")
    for i, (h, t, k) in enumerate(A):
        with st.container(border=True, key=f"adv{i}"):
            c = st.columns([1, 4.4, 1.6], vertical_alignment="center")
            c[0].markdown(f"**{h}**")
            c[1].markdown(t)
            if k:
                c[2].page_link(pg[k], label="Open", icon=":material/arrow_forward:")
    R.items += [("note", f"{h}: {t}") for h, t, _ in A]
    R.table(pd.DataFrame(S, columns=["Variable", "CIPS, level", "CIPS, difference", "IPS p, level", "IPS p, difference", "Order by CIPS"]), "Order of integration", "Constant, one lag. p-value ranges in parentheses.")
    rows = [["Cross-section dependence", cdp[0], cdp[1], cdp[2]]] + ([["Slope homogeneity", a[0], a[1], a[2]] for a in z["d"]["rows"]] if z["d"] else []) + ([["No cointegration", f"Westerlund {a[0]}", a[1], a[-1]] for a in z["we"]["rows"]] if z["we"] else [])
    rows += [["No serial correlation", a[1], a[2], a[4]] for a in ho.values() if a[1].startswith("Wooldridge")] + [["Equal variances", a[1], a[2], a[4]] for a in ho.values() if a[1].startswith("Modified")]
    R.table(pd.DataFrame([a + [dec(a[3])] for a in rows], columns=["Null hypothesis or aspect", "Test", "Statistic", "p-value", "At 5%"]), "Other pre-tests", "Dependence and slopes are tested on the static long-run regression.")
    with st.expander("Rules behind the advice"):
        st.markdown("- CD test on fixed-effects residuals below 5%: cross-section averages.\n- Adjusted Delta below 5%: mean group instead of pooled slopes.\n- Median T below 40: bias corrections; below 15: short panel.\n- A level break (sup-Wald above 8.68) in more than half of the units: Fourier terms or breaks.\n- Jarque-Bera rejects in more than 30% of the units: quantile models.\n- At most 20 units and at least 30 periods: SUR-ARDL.")
    R.export()
