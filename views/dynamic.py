"""Dynamic panel models: GMM, factors and selected instruments, bias corrections, likelihood, estimators without instruments, tests."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import depend as dp, dyn as dy, dynpost as dq, dynx as dx, tests as ts
from engine.base import ModelError
from ui import diag as dg, plots as pl
from ui.kit import Opt, P, advanced, header, panel, report, run
from ui.report import cell
from . import insight
from .common import CAT, D, LEV, coefs, dec, dotsm, guard, models, pc, pick, pval, testtab, unit_tab, warnings

FAM = {"diff": "Difference GMM (Arellano-Bond)", "sys": "System GMM (Blundell-Bond)", "fod": "GMM in forward orthogonal deviations", "sysfod": "System GMM with forward deviations", "as": "Nonlinear GMM (Ahn-Schmidt)", "asiid": "Nonlinear GMM, equal variances (Ahn-Schmidt)", "cp": "Nonlinear GMM, predetermined regressors (Chudik-Pesaran)", "ah": "Anderson-Hsiao (one lag as instrument)", "own": "My own list of instruments"}
STEPS = {"two": "Two steps", "one": "One step", "iter": "Iterated", "cue": "Continuously updated"}
VCES = {"wc": "Windmeijer correction", "dc": "Doubly corrected (Hwang, Kang and Lee)", "robust": "Robust, uncorrected", "iid": "Conventional"}
MISS = "The data in this page are used as they are: units need at least three periods in a row."


def dynpick(o, x, exo=True, nx=2, lags=True, xl=True):
    """Outcome, regressors, lag orders."""
    c = st.columns([1, 2, .8, .9] if xl else [1, 2, .8])
    y = o.sel(c[0], "y", "Dependent variable", x.vars)
    rest = [v for v in x.vars if v != y]
    xs = o.multi(c[1], "x", "Regressors", rest, rest[:nx])
    p = int(o.int(c[2], "p", "Lags of the outcome", 1, 1, 6, off=not lags))
    q = int(o.int(c[3], "q", "Lags of the regressors", 0, 0, 6)) if xl else 0
    return y, xs, p, {v: (0, q) for v in xs}


def cards(R, r, extra=None):
    N = getattr(r, "N", None)
    R.cards({"Units": int(N) if N else "–", "Observations": int(r.n)} | (extra or {}))


def names_ok(M):
    """Period effects are left out of the comparison tables."""
    out = {}
    for k, r in M.items():
        out[k] = keep(r, [i for i, n in enumerate(r.names) if not n.startswith("Period ")])
    return out


def keep(r, i):
    import copy
    q = copy.copy(r)
    q.names, q.b, q.V, q.scale = [r.names[a] for a in i], r.b[i], r.V[np.ix_(i, i)], r.scale[i]
    q.df = r.df if np.ndim(r.df) == 0 else np.asarray(r.df)[i]
    return q


def persistence(R, r, title="Persistence and long-run effects"):
    a = guard(dy.longrun, r)[0]
    if not a:
        return
    s = a[0][1]
    d = pd.DataFrame([[n, b, s_, 2 * ts.stats.norm.sf(abs(b / s_)) if s_ > 0 else np.nan] for n, b, s_ in a], columns=["Quantity", "Estimate", "Std. error", "p-value"])
    hl = np.log(.5) / np.log(s) if 0 < s < 1 else np.nan
    R.table(d, title, "Long run: effect of a permanent change of one unit, coefficients divided by one minus the sum of the autoregressive ones. Delta method." + (f" Half-life of a shock: {hl:.1f} periods." if np.isfinite(hl) else ""))
    p = len(r.ylags)
    H = 12
    ph = r.b[:p]
    base = {}
    for i, n in enumerate(r.names):
        if i not in r.ylags and n != "Constant" and not n.startswith("Period "):
            import re
            m = re.match(r"(.+?) \(lag (\d+)\)$", n)
            v, l = (m[1], int(m[2])) if m else (n, 0)
            base.setdefault(v, {})[l] = r.b[i]
    if not base or not s < 1:
        return
    Y = []
    for v, w in base.items():
        z = np.zeros(H + 1)
        for h in range(H + 1):
            z[h] = sum(w.get(l, 0) for l in range(h + 1)) + sum(ph[j] * z[h - 1 - j] for j in range(p) if h - 1 - j >= 0)
        Y.append(z)
    k = list(base)[:8]
    R.fig(pl.panels(np.arange(H + 1), Y[:8], k, "Effect", "Periods after a permanent change"), "Dynamic multipliers", "Effect on the outcome of a permanent increase of one unit.")


def bounds(df, y, x, p, xl, te):
    """Pooled and dummy-variable estimates: the interval in which the autoregressive coefficient should lie."""
    from engine.lin import Res
    Q = dx.Prep(df, y, x, p, xl, te)
    W = np.column_stack([Q.W, np.ones(Q.n)])
    b = np.linalg.lstsq(W, Q.y, rcond=None)[0]
    e = Q.y - W @ b
    A = np.linalg.inv(W.T @ W)
    from engine.lin import crude
    r = Res(Q.names + ["Constant"], b, A @ crude(W * e[:, None], Q.id) @ A * Q.N / (Q.N - 1), Q.N - 1, n=Q.n)
    return r, dx.lsdv(Q)


# ====================================================================== GMM
def page_gmm():
    x = panel()
    o = Opt("gmm", x)
    header("Dynamic panel GMM", "sync_alt", "Lagged outcome, unit effects and few periods: instruments come from the past of the variables themselves. Difference, system, orthogonal-deviation and nonlinear GMM, with every standard option.",
           ", ".join([D("Arellano and Bond (1991)", "10.2307/2297968"), D("Blundell and Bond (1998)", "10.1016/S0304-4076(98)00009-8"), D("Ahn and Schmidt (1995)", "10.1016/0304-4076(94)01641-C"), D("Windmeijer (2005)", "10.1016/j.jeconom.2004.02.005"), D("Roodman (2009)", "10.1111/j.1468-0084.2008.00542.x"), D("Magazzini and Calzolari (2020)", "10.1080/07474938.2019.1690194")]), "xtabond2, xtdpdgmm, xtdpdgmmfe, xtdpdserial, xtdynestimb")
    with st.container(border=True, key="opt_gmm"):
        y, xs, p, xl = dynpick(o, x)
        fam = o.multi(st, "fam", "Estimators", list(FAM), ["diff", "sys"], names=FAM)
        c = st.columns(3)
        en = o.multi(c[0], "en", "Endogenous regressors", xs, [v for v in xs if v == "rd"], help="Correlated with the shock of the same period: instruments start at lag 2.")
        pr = o.multi(c[1], "pr", "Predetermined regressors", [v for v in xs if v not in en], [v for v in xs if v not in en], help="Correlated with past shocks only: instruments start at lag 1. The remaining regressors are strictly exogenous.")
        iv = o.multi(c[2], "iv", "Outside instruments", [v for v in x.vars if v != y and v not in xs], [v for v in ("taxcredit",) if v in x.vars and v not in xs])
        st.markdown("**Instruments**")
        c = st.columns(4)
        cl = o.tog(c[0], "col", "Collapse", True, help="One column for each lag instead of one for each lag and period. The main remedy against too many instruments.")
        ml = int(o.int(c[1], "ml", "Curtail: deepest lag used (0: all lags)", 4, 0, 60, help="Older lags add instruments that are weak and overfit the endogenous regressors."))
        ma = int(o.int(c[2], "ma", "Serial correlation allowed in the errors, order", 0, 0, 4, help="Zero: none. With order q the instruments start q lags deeper, so they stay valid when the errors follow a moving average of order q."))
        bo = o.tog(c[3], "bo", "Backward deviations", False, help="With forward deviations only: the instruments become deviations from their own past mean (Hayakawa).")
        c = st.columns(4)
        pc_ = o.tog(c[0], "pca", "Principal components", False, help="Replaces the lagged instruments by their main components.")
        nc = int(o.int(c[1], "nc", "Number of components (0: eigenvalues of one or more)", 0, 0, 200, off=not pc_))
        te = o.tog(c[2], "te", "Period effects", True)
        dm = o.tog(c[3], "dm", "Remove cross-section means", False, off=te, help="Subtracts the mean of each period from every variable instead of period dummies.")
        st.markdown("**Estimation**")
        c = st.columns(4)
        sp = o.sel(c[0], "steps", "Steps", STEPS)
        wm = o.sel(c[1], "wm", "First-step weighting matrix", dy.WEIGHTS, help="Changes one-step estimates, and two-step ones in small samples.")
        ra = o.num(c[2], "ra", "Variance of unit effects over errors", 0., 0., 1e4, step=.5, help="Used by the first-step matrix for the equation in levels.")
        ce = o.tog(c[3], "ce", "Centred optimal weighting matrix", False)
        c = st.columns(4)
        vc = o.sel(c[0], "vce", "Standard errors", VCES)
        cu = [v for v in x.vars if x.unit_const(v)]
        gv = o.sel(c[1], "cv", "Clusters", {None: "Units"} | {v: v for v in cu}, help="Larger groups of units: any variable that is constant over time. The number of groups should be clearly above the number of instruments.")
        sm = o.tog(c[2], "sm", "Small-sample statistics", False)
        rs = o.tog(c[3], "rs", "Rescale the transformed errors", True, help="Keeps the variance of the errors in orthogonal deviations and deviations from means.")
        with advanced("Tests and further options"):
            c = st.columns(4)
            ar = int(o.int(c[0], "ar", "Arellano-Bond tests up to order", 3, 1, 8))
            sc = o.sel(c[1], "sc", "Portmanteau serial-correlation tests", {0: "All moments", 1: "Collapsed over periods", 2: "Collapsed over periods and distances"}, index=1)
            nb = o.sel(c[2], "nb", "Sample size in the selection criteria", {"units": "Units", "clusters": "Clusters", "obs": "Observations"})
            hq = o.num(c[3], "hq", "Hannan-Quinn factor", 1.01, 1.0001, 5., step=.1)
            c = st.columns(4)
            sn = o.tog(c[0], "sens", "Sensitivity to the number of instruments", True, help="Repeats the first estimator with every depth of lags, collapsed and not.")
            sh = o.tog(c[1], "half", "Split-panel bias correction", help="Splits the units in two halves several times to remove the bias from many instruments.")
            ns = int(o.int(c[2], "ns", "Number of splits", 5, 1, 50, off=not sh))
            zz = o.multi(st, "tiv", "Variables constant over time, estimated in a second stage", [v for v in x.vars if v not in xs and v != y and x.unit_const(v)], help="Sequential regression with corrected standard errors.")
        own = None
        if "own" in fam:
            st.markdown("**Own instruments.** Each row is one block of moment conditions.")
            d0 = pd.DataFrame([dict(Variable=y, Equation="First differences", Type="By lag", From=2, To=4, Collapsed=True, Differenced=False, Backward=False)] + [dict(Variable=v, Equation="First differences", Type="By lag", From=1, To=3, Collapsed=True, Differenced=False, Backward=False) for v in xs] + [dict(Variable=y, Equation="Levels", Type="By lag", From=1, To=1, Collapsed=True, Differenced=True, Backward=False)])
            inv = {v: k for k, v in dy.MODELS.items()}
            own = st.data_editor(d0, num_rows="dynamic", hide_index=True, width="stretch", key=o.k("own" + y + "".join(xs)), column_config={"Variable": st.column_config.SelectboxColumn(options=x.vars, required=True), "Equation": st.column_config.SelectboxColumn(options=list(inv), required=True),
                                 "Type": st.column_config.SelectboxColumn(options=["By lag", "Standard", "Equal variances"], required=True, help="Standard: one column, as for an exogenous regressor. Equal variances: linear moments of Ahn and Schmidt, valid when the error variance is constant over time; choose the lagged outcome through From lag 1."), "Backward": st.column_config.CheckboxColumn("Backward deviations", help="For forward deviations only."), "From": st.column_config.NumberColumn("From lag", min_value=0, step=1), "To": st.column_config.NumberColumn("To lag", min_value=0, step=1)})
            o.val["own"], o.lab["Own instruments"] = own.to_json(), "; ".join(f"{a.Variable}, {a.Equation}, lags {a.From} to {a.To}" for a in own.itertuples())
    if not fam:
        st.warning("Choose at least one estimator.")
        st.stop()

    def blocks(f, cl=cl, ml=ml):
        L = ml or None
        if f == "own":
            B = []
            for a in own.dropna().itertuples():
                if a.To < a.From:
                    raise ModelError("In the list of instruments, the last lag is below the first.")
                B.append(dict(var=a.Variable, lags=(int(a.From), int(a.To)), model=inv[a.Equation], collapse=bool(a.Collapsed), diff=bool(a.Differenced), bodev=bool(a.Backward) and inv[a.Equation] == "fod", kind={"By lag": "gmm", "Standard": "iv", "Equal variances": "iid"}[a.Type]))
            return B
        m = "fod" if "fod" in f else "diff"
        s = (1 if m == "fod" else 2) + ma
        up = lambda a: (a, a if f == "ah" else None if L is None else max(L, a))
        g = dict(model=m, collapse=cl or f == "ah", bodev=bo and m == "fod")
        ex = [v for v in xs if v not in en and v not in pr]
        B = [dict(var=y, lags=up(s), **g)] + [dict(var=v, lags=up(s), **g) for v in en] + [dict(var=v, lags=up(s - 1), **g) for v in pr]
        B += [dict(var=v, lags=(0, xl.get(v, (0, 0))[1]), model=m, kind="iv", diff=m == "diff") for v in ex + iv]
        if f.startswith("sys"):
            g = dict(model="level", diff=True)
            B += [dict(var=v, lags=(1 + ma, 1 + ma), collapse=cl, **g) for v in [y] + en] + [dict(var=v, lags=(ma, ma), collapse=cl, **g) for v in pr] + [dict(var=v, lags=(0, 0), kind="iv", **g) for v in ex + iv]
        return B

    def fit(d, f, st_=None, **k):
        """One estimator on a data set; k overrides the instrument choices."""
        nl = {"as": dict(kind="noserial", collapse=k.get("cl", cl), lag=1 + ma), "asiid": dict(kind="iid", collapse=k.get("cl", cl)), "cp": dict(kind="predetermined", collapse=k.get("cl", cl))}.get(f)
        if ma and f in ("asiid", "cp"):
            raise ModelError("its nonlinear moments need errors without serial correlation.")
        w = st_ or sp
        return dy.model(d, y, xs, p, xl, blocks(f, **k), te, True, dm and not te, "two" if nl and w in ("cue", "one") else w, vc, sm, ce, nl, ra, "level" if f.startswith("sys") or f == "own" else "diff" if "fod" not in f else "fod", weights=wm, pca=nc if pc_ else None, cluster=gv, scale=rs)

    def sensitivity(f, cb):
        T = len(set(x.df._t))
        a = 2 + ma + (0 if "fod" not in f else -1)
        out = []
        G = [(c, L) for c in (True, False) for L in [l for l in range(a, min(T - 1, a + 7) + 1)]]
        for i, (c, L) in enumerate(G):
            r = guard(fit, x.df, f, cl=c, ml=L)[0]
            if r is not None:
                q = dy.overid(r)["Hansen"]
                out.append([c, L, int(r.L), float(r.b[0]), float(r.se[0]), q[2], dy.abond(r, (2,))[0][2], bool(r.L > r.C)])
            cb(i / len(G))
        return out

    def go(cb):
        if not xs and len(fam) == 0:
            raise ModelError("Choose an estimator.")
        M, msg, H, Z2 = {}, [], {}, {}
        for i, f in enumerate(fam):
            est = lambda d, f=f: fit(d, f)
            r, m = guard(est, x.df)
            if r is None:
                msg.append(f"{FAM[f]}: {m}")
                continue
            M[FAM[f]] = r
            if sh:
                h, m = guard(lambda: dx.halves(x.df, est, ns))
                if h:
                    H[FAM[f]] = h
                else:
                    msg.append(f"{FAM[f]}, split-panel correction: {m}")
            if zz:
                q, m = guard(dx.stage2, x.df, r, list(zz), list(zz))
                if q:
                    Z2[FAM[f]] = q
                else:
                    msg.append(f"{FAM[f]}, second stage: {m}")
            cb(.7 * (i + 1) / len(fam))
        if not M:
            raise ModelError(" ".join(msg))
        f0 = next((f for f in fam if FAM[f] in M and f not in ("own", "ah")), None)
        S = sensitivity(f0, lambda v: cb(.7 + .3 * v)) if sn and f0 else []
        W = {k: guard(dy.strength, q)[0] for k, q in M.items() if not q.nl}
        return dict(M=M, msg=msg, H=H, Z2=Z2, S=S, f0=f0, W=W, bd=guard(bounds, x.df, y, xs, p, xl, te)[0])
    r = run(o, go, "Estimate", MISS)
    if not r:
        return
    z, V = r["out"], r["val"]
    M = z["M"]
    R = report(o, r, "Dynamic panel GMM")
    warnings(R, z["msg"])
    q0 = next(iter(M.values()))
    cards(R, q0, {"Instruments": ", ".join(str(int(q.L)) for q in M.values()), "Lags of the outcome": V["p"]})
    if max(q.L for q in M.values()) > q0.C:
        R.note(f"There are more instruments than {'units' if not V['cv'] else 'clusters'} in at least one model. The Hansen test then loses its power, and two-step estimates lean towards least squares. Collapse the instruments, curtail their lags or use principal components.", "warning")
    ar_ = {k: {a[0]: a for a in guard(dy.abond, q, range(1, int(V["ar"]) + 1))[0] or []} for k, q in M.items()}
    ov = {k: dy.overid(q) for k, q in M.items()}
    foot = [("Units", {k: str(int(q.N)) for k, q in M.items()})] + ([("Clusters", {k: str(int(q.C)) for k, q in M.items()})] if V["cv"] else []) + [("Instruments", {k: str(int(q.L)) for k, q in M.items()})]
    foot += [(f"AR({m}), p-value", {k: pval(a[m][2]) if m in a else "–" for k, a in ar_.items()}) for m in (1, 2)]
    foot += [("Hansen test, p-value", {k: pval(a["Hansen"][2]) if a.get("Hansen") and a["Hansen"][1] > 0 else "–" for k, a in ov.items()}), ("Period effects", {k: "yes" if V["te"] else "no" for k in M})]
    t = st.tabs(["Estimates", "Specification tests", "Instrument problems", "Instrument subsets", "Compare models", "Dynamics", "Residuals", "More"], key=o.k("tabs"))
    with t[0]:
        C = names_ok(M)
        if z["bd"]:
            po, ls = (keep(q, [i for i, n in enumerate(q.names) if not n.startswith("Period ")]) for q in z["bd"])
            C = {"Pooled OLS": po} | C | {"Dummy variables (LSDV)": ls}
        models(R, C, f"Dynamic model of {V['y']}", f"{STEPS[V['steps']]}. {VCES[V['vce']]}.", foot)
        if z["bd"]:
            a, b = sorted((float(z["bd"][1].b[0]), float(z["bd"][0].b[0])))
            bad = [k for k, q in M.items() if not a - 1.96 * q.se[0] <= q.b[0] <= b + 1.96 * q.se[0]]
            R.note(f"The first autoregressive coefficient should lie between LSDV ({a:.3f}, biased downwards) and pooled OLS ({b:.3f}, biased upwards)." + (f" It lies clearly outside in: {', '.join(bad)}." if bad else " All estimates agree with these bounds, sampling error included."))
        dotsm(R, C, "Estimates by estimator")
        k = st.selectbox("Details of", list(M), key=o.k("det"), persist_state=P)
        R.table(coefs(M[k]), k)
    with t[1]:
        rows = []
        for k, q in M.items():
            rows += [dict(test=f"{k}: AR({m})", stat=a[1], dist="N(0,1)", p=a[2], h0=f"No autocorrelation of order {m} in the differenced errors", note="rejection expected" if m == 1 else "") for m, a in ar_[k].items()]
        testtab(R, rows, "Arellano-Bond tests", "First-order autocorrelation in differences is expected. The second order must not be significant.")
        rows = []
        for k, q in M.items():
            for a in ("Hansen", "Updated", "Sargan"):
                b = ov[k][a]
                if b[1] > 0 and np.isfinite(b[2]):
                    rows.append(ts.rchi(f"{k}: {a}", b[0], b[1], "The overidentifying restrictions hold", {"Hansen": "", "Updated": "weights updated once more", "Sargan": "valid only with equal variances"}[a]))
            u = guard(dy.underid, q)[0] if not q.nl else None
            if u:
                rows.append(ts.rchi(f"{k}: underidentification (Kleibergen-Paap)", u[0], u[1], "The instruments do not identify the model"))
        testtab(R, rows, "Overidentification and identification", "A Hansen p-value close to one is a sign of too many instruments, not of a good model.")
        rows = []
        for k, q in M.items():
            for kd, nm in (("pm", "levels against changes (Jochmans)"), ("diff", "changes against changes"), ("sdiff", "changes against longer differences")):
                a = guard(dy.serial, q.e, q.M.X, q.psi, kd, None, V["sc"], None, q.M.grp)[0]
                if a and a[1] > 0:
                    rows.append(ts.rchi(f"{k}: {nm}", a[0], a[1], "No autocorrelation of any order in the errors"))
        testtab(R, rows, "Portmanteau tests of serial correlation", "They look at all orders at once and stay informative when the Arellano-Bond tests are weak.")
        rows = []
        for k, q in M.items():
            if any(b["model"] == "level" for b in q.M.blocks):
                rows += [dict(test=f"{k}: AR({m}) in levels", stat=a, dist="N(0,1)", p=b, h0="No autocorrelation in the level errors", note="rejection expected with unit effects") for m, a, b in guard(dy.abond, q, (1, 2), "level")[0] or []]
            i = [j for j, n in enumerate(q.names) if n != "Constant" and not n.startswith("Period ")]
            for n, ix in (("All regressors", i), ("Period effects", [j for j, n in enumerate(q.names) if n.startswith("Period ")])):
                if ix:
                    a = q.wald(ix)
                    rows.append(dict(test=f"{k}: {n.lower()}", stat=a[0], dist=f"F({a[1]}, {a[2]:.0f})" if np.isfinite(a[2]) else f"χ²({a[1]})", p=a[3], h0="The coefficients are zero", note=""))
        testtab(R, rows, "Further tests", yes="Rejected", no="Not rejected")
        rows, mm = [], []
        for k, q in M.items():
            if any(b["model"] == "level" and b.get("diff") for b in q.M.blocks):
                a, e = guard(dy.meanstat, q)
                if a:
                    rows.append(ts.rchi(k, a["stat"], a["df"], "The unit effects do not affect the first differences", "" if a["exact"] else "collapsed moments"))
                else:
                    mm.append(f"Mean stationarity, {k}: {e}")
        if rows:
            testtab(R, rows, "Lagrange multiplier test of mean stationarity (Magazzini and Calzolari)", "System GMM is valid only when the starting values lie on the long-run mean of each unit. A rejection speaks for difference GMM. The test has more power than the difference in Hansen statistics, and rejects somewhat too often with few units. Instruments of strictly exogenous regressors in levels are taken as valid.", yes="System GMM not valid", no="Not rejected")
        for m in mm:
            R.note(m)
    with t[2]:
        problems(R, z, V, M)
    with t[3]:
        k = st.selectbox("Model", [a for a, q in M.items() if not q.nl] or ["–"], key=o.k("dh"), persist_state=P)
        if k in M:
            q = M[k]
            yb = np.isin(q.M.own, [j for j, b in enumerate(q.M.blocks) if b.get("name") == V["y"]])
            a = dy.diffhansen(q)
            f = lambda L: pd.DataFrame([[n, m, s, c, pv, d, e, pd_] for n, m, s, c, pv, d, e, pd_ in L], columns=["Instruments", "Number", "Hansen without them", "df", "p-value", "Difference", "df ", "p (difference)"])
            R.table(f(a), f"Difference-in-Hansen tests: {k}", "Small p-values of the difference speak against the instruments in the row. A dash: the remaining instruments do not identify the model.")
            a = guard(dy.diffhansen, q, [("All instruments built from the lagged outcome", yb)])[0]
            if a and np.isfinite(a[0][7]):
                b = a[0]
                testtab(R, [ts.rchi("Sarafidis, Yamagata and Robertson", b[5], b[6], "Errors independent between units, apart from period effects")], "Error dependence between units", "Difference in Hansen for the instruments built from the lagged outcome. They lose their validity when the errors are dependent; the test needs regressors whose own instruments stay valid.", yes="Dependence", no="No dependence")
            d = pd.DataFrame({"Instrument": q.M.nm})
            with st.expander(f"All {len(d)} instruments"):
                st.dataframe(d, hide_index=True, width="stretch", height=300)
    with t[4]:
        contrast(R, V, M)
    with t[5]:
        k = st.selectbox("Model ", list(M), key=o.k("dyn"), persist_state=P)
        persistence(R, M[k])
    with t[6]:
        k = st.selectbox("Residuals of", list(M), key=o.k("rsid"), persist_state=P)
        q = M[k]
        u, e = dy.parts(q)
        g = np.where(np.isfinite(u))[0]
        R.fig(pl.hists([u[g], e[np.isfinite(e)]], ["Unit effects", "Errors"], "Value"), f"Unit effects and errors: {k}", "Unit effect: mean residual of the unit. Error: the rest.")
        a, b = np.where(np.isfinite(e))
        R.table(pd.DataFrame({x.idv: [x.unit(q.M.P.ids[i]) for i in a], x.tv: [x.tlab(t) for t in q.M.P.ts[b]], V["y"]: q.M.y[a, b], "Fitted value": q.M.y[a, b] - q.e[a, b], "Unit effect": u[a], "Error": e[a, b]}), f"Fitted values and residuals: {k}", show=False)
        if len(a) > 10:
            i_, t_ = np.asarray(q.M.P.ids)[a], np.asarray(q.M.P.ts)[b]
            R.fig(dg.dashboard((q.M.y - q.e)[a, b], e[a, b], i_, t_, lambda v: [x.tlab(c) for c in v]), f"Residuals at a glance: {k}", "Errors in levels without the unit means. Subtracting the means creates a small negative correlation over time in short panels.")
        residcd(R, x, q.e, q.M.P.ids)
        st.markdown("#### Precision")
        insight.precision(R, o, q)
    with t[7]:
        for k, h in z["H"].items():
            i = [j for j, n in enumerate(h.names) if not n.startswith("Period ")]
            R.table(pd.DataFrame({"Regressor": [h.names[j] for j in i], "GMM": h.raw[i], "Bias corrected": h.b[i], "Std. error": h.se[i], "Lowest split": h.splits.min(0)[i], "Highest split": h.splits.max(0)[i]}), f"Split-panel correction: {k}", "Twice the full estimate minus the mean of two half samples of units, averaged over the splits.")
        for k, h in z["Z2"].items():
            R.table(coefs(h), f"Second stage, variables constant over time: {k}", "Standard errors include the uncertainty of the first stage. The variables are assumed to be uncorrelated with the unit effects.")
        if not z["H"] and not z["Z2"]:
            st.info("Switch on the split-panel correction, or choose variables constant over time, under Tests and further options.")
    R.export()


def problems(R, z, V, M):
    """Too many instruments, weak instruments, principal components."""
    d = pd.DataFrame([[k, int(q.L), int(q.C), q.L / q.C, len(q.names), int(q.M.dropped), "too many" if q.L > q.C else "many" if q.L > .5 * q.C else "acceptable"] for k, q in M.items()], columns=["Model", "Instruments", "Units or clusters", "Ratio", "Coefficients", "Collinear, dropped", "Count"])
    R.table(d, "Number of instruments", "Rule of thumb: fewer instruments than units, and preferably far fewer.", 3)
    rows = []
    for k, w in z["W"].items():
        for a in w or []:
            if "error" in a:
                R.note(f"{k}, {a['eq'].lower()}: strength not computed. {a['error']}")
                continue
            rows += [[k, a["eq"], n, f, p, r2, float(sh), float(sw)] for n, f, p, r2, sh, sw in a["first"]]
    if rows:
        R.table(pd.DataFrame(rows, columns=["Model", "Equation", "Regressor", "First-stage F", "p-value", "Partial R²", "Shea R²", "Conditional F (Sanderson-Windmeijer)"]), "Strength of the instruments", "First stage of each transformed equation on its own, clustered by unit. A conditional F below 10 points to weak instruments: the estimate then leans towards the biased LSDV or pooled estimate.")
        R.table(pd.DataFrame([[k, a["eq"], a["L"], float(a["kp"]), float(a["cd"]), float(a["lm"]), f"χ²({a['df']})", float(a["lmp"])] for k, w in z["W"].items() for a in w or [] if "error" not in a], columns=["Model", "Equation", "Instruments", "Kleibergen-Paap F", "Cragg-Donald F", "Underidentification LM", "Distribution", "p-value"]), "Weak identification and underidentification by equation", "H0 of the LM test: the instruments do not identify the coefficients of this equation.")
    for k, q in M.items():
        c = q.M.pca
        if c:
            w = c["values"]
            m = min(len(w), 40)
            f = pl.bars([str(i + 1) for i in range(m)], [w[:m]], "Eigenvalue", "Component")
            f.add_hline(y=1, line=dict(color="#555", dash="dash", width=1.3))
            R.fig(f, f"Principal components of the instruments: {k}", f"{c['n']} of {c['of']} components kept; they carry {100 * c['share']:.1f}% of the variance. Kaiser-Meyer-Olkin measure: {c['kmo']:.3f} (above 0.6 the components summarise the instruments well).")
    if z["S"]:
        d = pd.DataFrame(z["S"], columns=["c", "Deepest lag", "Instruments", "Coefficient", "Std. error", "Hansen p-value", "AR(2) p-value", "m"])
        nm = f"{FAM[z['f0']]}: {next(iter(M.values())).names[0]}"
        f = pl.grid(1, 2, ["Autoregressive coefficient", "Hansen p-value"])
        for i, (c, n) in enumerate(((True, "Collapsed"), (False, "Not collapsed"))):
            a = d[d.c == c]
            f.add_scatter(x=a["Instruments"], y=a["Coefficient"], error_y=dict(type="data", array=1.96 * a["Std. error"], thickness=1.2), mode="markers", marker=dict(color=CAT[i], size=9), name=n, customdata=a[["Deepest lag"]], hovertemplate="%{x} instruments, deepest lag %{customdata[0]}: %{y:.4f}<extra></extra>", row=1, col=1)
            f.add_scatter(x=a["Instruments"], y=a["Hansen p-value"], mode="markers", marker=dict(color=CAT[i], size=9), name=n, showlegend=False, row=1, col=2)
        if z["bd"]:
            for q, n in zip(z["bd"], ("Pooled OLS", "LSDV")):
                f.add_hline(y=float(q.b[0]), line=dict(color="#8a7a5c", dash="dash", width=1.3), annotation_text=n, row=1, col=1)
        f.add_hline(y=.05, line=dict(color="#555", dash="dash", width=1.3), row=1, col=2)
        f.update_xaxes(title_text="Number of instruments")
        R.fig(pl.finish(f, 400, unified=False), f"Sensitivity to the instruments, {nm}", "Each point is one combination of collapsing and curtailing. The estimate should not drift towards LSDV as instruments are added, and a Hansen p-value that climbs to one shows a test without power.")
        d.insert(0, "Collapsed", ["yes" if c else "no" for c in d.c])
        d["More instruments than units"] = ["yes" if c else "no" for c in d.m]
        R.table(d.drop(columns=["c", "m"]), f"Sensitivity to collapsing and curtailing, {nm}")


def contrast(R, V, M):
    """Selection criteria, and tests between pairs of models."""
    d = [[k, int(q.n), float(q.H), int(q.L), len(q.names)] + [float(a) for a in dy.mmsc(q, V["nb"], V["hq"]).values()] for k, q in M.items()]
    R.table(pd.DataFrame(d, columns=["Model", "Observations", "Hansen J", "Moments", "Coefficients", "MMSC-AIC", "MMSC-BIC", "MMSC-HQIC"]), "Model and moment selection criteria (Andrews and Lu)", "Smaller is better, for models of the same outcome and sample.", 3)
    if len(M) < 2:
        st.info("Choose at least two estimators to test one against the other.")
        return
    from itertools import combinations
    rows, r2 = [], []
    for (a, p), (b, q) in combinations(M.items(), 2):
        h = guard(dy.hausman, p, q)[0]
        if h:
            rows.append(ts.rchi(f"{a} against {b}", h[0], h[1], "Same coefficients in both models"))
        n = guard(dy.nested, p, q)[0]
        if n and n[0] >= 0:
            r2.append(ts.rchi(f"{a} against {b}", n[0], n[1], "The additional moments are valid"))
    if rows:
        testtab(R, rows, "Generalised Hausman tests", "They need neither model to be efficient. A rejection says that at least one of the two is inconsistent.", yes="Different", no="Not different")
    if r2:
        testtab(R, r2, "Difference between Hansen statistics", "Meaningful only when the moments of one model include all moments of the other, as with difference and system GMM.", yes="Additional moments rejected", no="Not rejected")


def residcd(R, x, e, ids):
    """Dependence tests on N x T residuals."""
    E = np.asarray(e).T
    E = E[np.isfinite(E).any(1)]
    g = np.isfinite(E).sum(0) >= 3
    c, m = guard(dp.csd, E[:, g], 1)
    if not c:
        st.info(m)
        return
    rows = [[a, b, p, dec(p, yes="Dependence", no="Not rejected")] for a, b, p in c["rows"]]
    for a, b, d, p in dq.ranks(np.asarray(e)) or []:
        rows.append([a, b, p, dec(p, yes="Dependence", no="Not rejected")])
    R.table(pd.DataFrame(rows, columns=["Test", "Statistic", "p-value", "At 5%"]), "Residual dependence between units", f"H0: independence (CD: weak dependence). Mean correlation {c['mean']:.3f}. These residuals contain the unit effect; the tests work with correlations and remove its mean.")
    un = [x.unit(ids[i]) for i in np.where(g)[0]]
    if len(un) <= 60:
        R.fig(pl.heat(c["R"], un, un, "Correlation", -1, 1, text=len(un) <= 14, height=max(400, 20 * len(un) + 120)), "Residual correlations")
    u = c["R"][np.triu_indices(len(c["R"]), 1)]
    R.fig(pl.hists([u], ["Pairwise correlations"], "Correlation"), "Distribution of the residual correlations")


# ============================================================ factors, lasso
FX = {"ivdf": "Defactored IV, pooled", "ivdfmg": "Defactored IV, mean group", "fg": "GMM with factor proxies", "abl": "Arellano-Bond with lasso-selected instruments"}


def page_factor():
    x = panel()
    o = Opt("gfx", x)
    header("Common factors and selected instruments", "hub", "Dynamic models when common shocks hit the units with different force, and when there are so many instruments that the data should choose.",
           ", ".join([D("Norkute, Sarafidis, Yamagata and Cui (2021)", "10.1016/j.jeconom.2020.04.008"), D("Juodis and Sarafidis (2022)", "10.1080/07350015.2020.1766469"), D("Kripfganz and Sarafidis (2021)", "10.1177/1536867X211045558")]), "xtivdfreg, xtgmmfa, xtabondlasso")
    with st.container(border=True, key="opt_gfx"):
        y, xs, p, xl = dynpick(o, x)
        es = o.multi(st, "est", "Estimators", list(FX), ["ivdf", "ivdfmg"], names=FX)
        c = st.columns(4)
        zl = int(o.int(c[0], "zl", "Lags of the regressors as instruments", 1, 0, 8, help="Defactored IV."))
        km = int(o.int(c[1], "km", "Largest number of factors", 3, 0, 10, help="Defactored IV. The number is chosen by the eigenvalue ratio."))
        fe = o.sel(c[2], "eff", "Effects removed first", {"id": "Unit", "two": "Unit and period"}, help="Defactored IV.")
        ho = int(o.int(c[3], "sd", "Random seed", 1, 0))
        c = st.columns(4)
        px = o.multi(c[0], "px", "Factor proxies: means over units of", [y] + xs, xs, help="GMM with factor proxies.")
        pa = int(o.int(c[1], "past", "Lags of these means", 1, 0, 4))
        fs = o.sel(c[2], "fs", "Steps", {"two": "Two", "one": "One"}, index=1, help="GMM with factor proxies. Two steps need many more units than moments.")
        fo = int(o.int(c[3], "folds", "Folds of the cross-fitting (0: none)", 5, 0, 20, help="Lasso-selected instruments. Cross-fitting removes the bias that selection creates."))
        sp = int(o.int(st.columns(4)[0], "sp", "Repetitions of the cross-fitting", 5, 1, 50))
    if not xs:
        st.warning("These estimators need at least one regressor.")
        st.stop()

    def go(cb):
        M, msg = {}, []
        for i, e in enumerate(es):
            f = {"ivdf": lambda: dx.ivdf(x.df, y, xs, p, xl, zl, km, effects=fe), "ivdfmg": lambda: dx.ivdf(x.df, y, xs, p, xl, zl, km, mean_group=True, effects=fe), "fg": lambda: dx.factorgmm(x.df, y, xs, p, xl, list(px), steps=fs, past=pa),
                 "abl": lambda: dx.ablasso(x.df, y, xs, p, xl, fo, sp, ho, cb=cb)}[e]
            r, m = guard(f)
            if r is None:
                msg.append(f"{FX[e]}: {m}")
            else:
                M[FX[e]] = r
            cb((i + 1) / len(es))
        if not M:
            raise ModelError(" ".join(msg) or "Choose at least one estimator.")
        b = guard(bounds, x.df, y, xs, p, xl, False)[0]
        if b:
            M["Dummy variables (LSDV)"] = b[1]
        return dict(M=M, msg=msg)
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    M = z["M"]
    R = report(o, r, "Dynamic models with common factors")
    warnings(R, z["msg"])
    q0 = next(iter(M.values()))
    cards(R, q0)
    J = {k: f"{q.J[0]:.3f} ({pval(q.J[2])})" for k, q in M.items() if isinstance(getattr(q, "J", None), tuple) and q.J[1] > 0}
    models(R, M, f"Dynamic model of {V['y']}", "", [("Overidentification (p)", J)] if J else [])
    dotsm(R, M, "Estimates by estimator")
    for k, q in M.items():
        if hasattr(q, "rx"):
            R.note(f"{k}: {max(np.atleast_1d(q.rx))} factor{'s' if max(np.atleast_1d(q.rx)) != 1 else ''} in the regressors, {int(q.ru)} in the errors.")
            if q.F.shape[1]:
                R.fig(pl.panels([x.tlab(a) for a in q.ts], [q.F[:, j] for j in range(q.F.shape[1])], [f"Factor {j + 1}" for j in range(q.F.shape[1])], "Factor"), f"Factors in the regressors: {k}")
            if getattr(q, "units", None) is not None and hasattr(q.units, "shape"):
                a = np.asarray(q.units)
                if a.ndim == 2 and a.shape[1] == len(q.names):
                    R.fig(pl.hists([a[:, j] for j in range(a.shape[1])], q.names, "Unit coefficient"), "Distribution of the unit coefficients")
        if hasattr(q, "nuisance"):
            R.note(f"{k}: {q.moments} moments, {q.nuisance} extra coefficients for the covariances between instruments and loadings, {q.proxies} proxies with the constant." + (f" More moments than units ({q.moments} against {q.N}): the estimate is unreliable. Use fewer periods, one proxy or no lags of the means." if q.moments > q.N else ""))
        if hasattr(q, "picked"):
            R.note(f"{k}: {q.picked:.1f} instruments kept per period on average, over {q.periods} periods." + (" The method needs many units: with fewer than about 500 the estimate can be far off, without cross-fitting downwards and with it upwards." if len(q.S.ids if hasattr(q, "S") else x.df._id.unique()) < 500 else ""))
    k = st.selectbox("Details of", list(M), key=o.k("det"), persist_state=P)
    R.table(coefs(M[k]), k)
    persistence(R, M[k])
    R.export()


# ============================================================ bias corrected
BC = {"bcmm": "Bias-corrected method of moments", "ah": "LSDVC, start: Anderson-Hsiao", "ab": "LSDVC, start: Arellano-Bond", "bb": "LSDVC, start: Blundell-Bond", "bcfe": "Bootstrap-corrected LSDV (Everaert-Pozzi 2007)", "qml": "Quasi-maximum likelihood", "sem": "ML with the unit effect in the likelihood (SEM)"}


def page_bias():
    x = panel()
    o = Opt("bc", x)
    header("Bias correction and maximum likelihood", "balance", "Fixed effects are biased in short dynamic panels. These estimators keep their precision and remove the bias, without any instruments.",
           ", ".join([D("Breitung, Kripfganz and Hayakawa (2022)", "10.1016/j.ecosta.2021.07.001"), D("Kiviet (1995)", "10.1016/0304-4076(94)01643-E"), D("Bruno (2005)", "10.1177/1536867X0500500401"), D("Everaert and Pozzi (2007)", "10.1016/j.jedc.2006.04.006"), D("De Vos, Everaert and Ruyssen (2015)", "10.1177/1536867X1501500404"), D("Hsiao, Pesaran and Tahmiscioglu (2002)", "10.1016/S0304-4076(01)00143-9"), D("Williams, Allison and Moral-Benito (2018)", "10.1177/1536867X1801800201")]), "xtdpdbc, xtlsdvc, xtbcfe, xtdpdqml, xtdpdml")
    with st.container(border=True, key="opt_bc"):
        y, xs, p, xl = dynpick(o, x)
        es = o.multi(st, "est", "Estimators", list(BC), ["bcmm", "ab", "bcfe", "qml"], names=BC, help="All of them assume strictly exogenous regressors. LSDVC and the SEM version take one lag of the outcome.")
        c = st.columns(4)
        te = o.tog(c[0], "te", "Period effects")
        od = o.sel(c[1], "ord", "LSDVC: accuracy of the correction", {1: "O(1/T)", 2: "O(1/NT)", 3: "O(1/NT²)"}, index=2)
        rp = int(o.int(c[2], "reps", "Bootstrap replications", 100, 10, 2000, step=50, help="Standard errors of LSDVC, and the correction in the bootstrap estimator."))
        sd = int(o.int(c[3], "seed", "Random seed", 1, 0))
        c = st.columns(3)
        sc = o.sel(c[0], "sch", "Resampling in the bootstrap correction", dx.SCHEMES, index=1)
        vc = o.sel(c[1], "vce", "Standard errors of the moment and QML estimators", {"robust": "Robust, clustered by unit", "iid": "Conventional"})
        ho = o.tog(c[2], "homo", "Equal error variances in the SEM version")

    def go(cb):
        M, msg = {}, []
        Q = dx.Prep(x.df, y, xs, p, xl, te)
        for i, e in enumerate(es):
            sub = lambda v, i=i: cb((i + v) / len(es))
            f = {"bcmm": lambda: dx.biascorrected(Q, "cluster" if vc == "robust" else "iid"), "bcfe": lambda: dx.bcfe(Q, sc, max(rp, 100), min(rp, 100), sd, cb=sub), "qml": lambda: dx.qml(Q, True, vc), "sem": lambda: dx.mlsem(Q, ho)}.get(e, lambda: dx.lsdvc(x.df, y, xs, e, od, rp, sd, xl, te, sub))
            if p > 1 and e in ("ah", "ab", "bb"):
                r, m = None, "it takes one lag of the outcome."
            else:
                r, m = guard(f)
            if r is None:
                msg.append(f"{BC[e]}: {m}")
            else:
                M[BC[e]] = r
            cb((i + 1) / len(es))
        if not M:
            raise ModelError(" ".join(msg) or "Choose at least one estimator.")
        b = guard(bounds, x.df, y, xs, p, xl, te)[0]
        return dict(M=M, msg=msg, bd=b)
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    M = z["M"]
    R = report(o, r, "Bias-corrected dynamic panels")
    warnings(R, z["msg"])
    q0 = next(iter(M.values()))
    cards(R, q0)
    C = names_ok(M)
    if z["bd"]:
        C["Dummy variables (LSDV)"] = names_ok({"a": z["bd"][1]})["a"]
    models(R, C, f"Dynamic model of {V['y']}", "", [("Log likelihood", {k: f"{float(q.ll):.2f}" for k, q in M.items() if hasattr(q, "ll")})] if any(hasattr(q, "ll") for q in M.values()) else [])
    dotsm(R, C, "Corrected and uncorrected estimates")
    k = st.selectbox("Details of", list(M), key=o.k("det"), persist_state=P)
    q = M[k]
    i = [j for j, n in enumerate(q.names) if not n.startswith("Period ")]
    c = coefs(keep(q, i))
    c.insert(2, "LSDV", np.asarray(q.lsdv)[i])
    c.insert(3, "Estimated bias of LSDV", np.asarray(q.lsdv)[i] - q.b[i])
    R.table(c, k)
    if hasattr(q, "boot"):
        R.fig(pl.hists([q.boot[:, j] for j in i[:6]], [q.names[j] for j in i[:6]], "Bootstrap estimate"), "Bootstrap distribution")
    persistence(R, q)
    residcd_light(R, x, q)
    R.export()


def residcd_light(R, x, q):
    a = [dict(test=f"Portmanteau: {n}", stat=t[0], dist=f"χ²({t[1]})", p=t[2], h0="No autocorrelation in the errors", note="") for k, n in (("pm", "levels against changes"), ("diff", "changes against changes")) if hasattr(q, "psi") and (t := guard(lambda: dy.serial(q.e, xcube(q), full(q), k, None, 1))[0]) and t[1] > 0]
    if a:
        testtab(R, a, "Serial correlation of the errors", "All of these estimators assume errors without autocorrelation.")


def xcube(q):
    X = np.zeros(q.e.shape + (len(q.b),))
    X[q.prep.ok] = q.prep.W
    return X


def full(q):
    if len(q.psi) == len(q.e):
        return q.psi
    P_ = np.zeros((len(q.e), q.psi.shape[1]))
    P_[q.prep.ok.any(1)] = q.psi
    return P_


# ============================================================ no instruments
NI = {"ah": "Anderson-Hsiao (1982), lagged level", "ahd": "Anderson-Hsiao (1982), lagged difference", "fdls": "First-difference least squares (Han-Phillips 2010)", "fdgmm": "First-difference GMM (Han-Phillips 2010)", "xdiff": "X-differencing (Han, Phillips and Sul)", "miv": "Moment instruments (Mehic and Nordstrom)"}


def page_simple():
    x = panel()
    o = Opt("ni", x)
    header("Anderson-Hsiao and Han-Phillips", "call_split", "Estimators that work close to a unit root, where GMM instruments become weak, and the distribution of the autoregressive coefficient over the units.",
           ", ".join([D("Han and Phillips (2010)", "10.1017/S026646660909063X"), D("Han, Phillips and Sul (2014)", "10.1017/S0266466613000170"), D("Anderson and Hsiao (1982)", "10.1016/0304-4076(82)90095-1"), "Pesaran and Yang (2024)"]), "xtfdls, xtxdiff, xtmiv, heterogmm")
    with st.container(border=True, key="opt_ni"):
        y, xs, p, xl = dynpick(o, x)
        es = o.multi(st, "est", "Estimators", list(NI), ["ah", "ahd", "fdls", "xdiff"], names=NI)
        c = st.columns(4)
        te = o.tog(c[0], "te", "Period effects")
        tr = o.tog(c[1], "tr", "Unit trends (Han-Phillips)")
        mi = int(o.int(c[2], "mi", "Moment order (Mehic-Nordstrom)", 1, 1, 4))
        he = o.tog(c[3], "het", "Distribution of the coefficient over units", True, help="Pure autoregression with a coefficient of its own for each unit. Balanced panels.")

    def go(cb):
        M, msg = {}, []
        Q = dx.Prep(x.df, y, xs, p, xl, te)
        L = dx.lsdv(Q)

        def ah():
            """Anderson-Hsiao with clustered errors: one lagged level as the instrument."""
            B = [dict(var=y, lags=(p + 1, p + p), model="diff", kind="iv")] + [dict(var=v, lags=xl[v], model="diff", kind="iv", diff=True) for v in xs]
            return dy.model(x.df, y, xs, p, xl, B, te, True, steps="one", vce="robust", tinst="diff")
        F = {"ah": ah, "ahd": lambda: dx.ahdiff(Q), "fdls": lambda: dx.fdls(Q, False, tr), "fdgmm": lambda: dx.fdls(Q, True, tr), "xdiff": lambda: dx.xdiff(Q), "miv": lambda: dx.miv(dx.Prep(x.df, y, [], 1), mi)}
        for i, e in enumerate(es):
            r, m = guard(F[e])
            if r is None:
                msg.append(f"{NI[e]}: {m}")
            else:
                M[NI[e]] = r
            cb((i + 1) / len(es))
        if not M:
            raise ModelError(" ".join(msg) or "Choose at least one estimator.")
        M["Dummy variables (LSDV)"] = L
        return dict(M=M, msg=msg, het=guard(dx.hetar, x.df, y) if he else (None, None))
    r = run(o, go, "Estimate")
    if not r:
        return
    z, V = r["out"], r["val"]
    M = z["M"]
    R = report(o, r, "Dynamic panels by differencing")
    warnings(R, z["msg"])
    cards(R, next(iter(M.values())))
    C = names_ok(M)
    models(R, C, f"Dynamic model of {V['y']}")
    dotsm(R, C, "Estimates by estimator")
    for k, q in M.items():
        if getattr(q, "persist", None) and V["x"]:
            R.note(f"{k}: {q.persist}")
    rows = [dict(test=k, stat=float(q.unit[0]), dist="t, one-sided", p=float(q.unit[1]), h0="Unit root (coefficients sum to one)", note="") for k, q in M.items() if getattr(q, "unit", None)]
    if rows:
        testtab(R, rows, "Unit root in the dynamic model", yes="Stationary", no="Unit root not rejected")
    h, e = z["het"]
    if h:
        d = [[f"Mean of φ, order {s}" if s == 1 else f"Mean of φ to the power {s}", a[0], a[1], g[0], g[1]] for s, a, g in ((s, h["fdac"][s], h["gmm"][s]) for s in h["fdac"] if s in h["gmm"])]
        if "var_fdac" in h:
            d.append(["Variance of φ over the units", h["var_fdac"][0], h["var_fdac"][1], h["var_gmm"][0], h["var_gmm"][1]])
        R.table(pd.DataFrame(np.array(d, object), columns=["Quantity", "FDAC", "Std. error", "Heterogeneous GMM", "Std. error "]).astype({c: float for c in ("FDAC", "Std. error", "Heterogeneous GMM", "Std. error ")}), f"Autoregressive coefficient of {V['y']} that differs between units", f"{h['N']} units, {h['T']} periods, no regressors. A variance close to zero, or slightly negative by sampling error, supports one common coefficient.")
    elif e:
        st.info(e)
    R.export()


# =================================================== breaks and nonlinearity
def page_dtests():
    x = panel()
    o = Opt("dt", x)
    header("Breaks and nonlinearity in dynamic panels", "broken_image", "Did the dynamics or the unit effects shift at some date? Does the linear dynamic model miss something nonlinear?",
           ", ".join([D("De Wachter and Tzavalis (2012)", "10.1016/j.csda.2012.02.025"), D("Lee (2014)", "10.1016/j.jeconom.2013.08.013")]), "xtdyntest break, xtdyntest lee")
    with st.container(border=True, key="opt_dt"):
        y, xs, p, _ = dynpick(o, x, xl=False)
        c = st.columns(4)
        kd = o.sel(c[0], "kind", "Break in", {"both": "Slopes and unit effects", "effect": "Unit effects only"})
        ts_ = sorted(set(x.df._t))
        da = o.sel(c[1], "tau", "Date", {None: "Unknown, search"} | {int(t): x.tlab(t) for t in ts_[p + 2:-1]})
        ml = int(o.int(c[2], "ml", "Deepest lag used as instrument (0: all)", 3, 0, 60, help="Few lags keep the size of the test correct in small samples."))
        rp = int(o.int(c[3], "reps", "Draws for the unknown date", 999, 99, 20000, step=100, off=da is not None))
        c = st.columns(4)
        tm = o.num(c[0], "trim", "Dates left out at each end, share", .15, 0., .4, step=.05)
        ef = o.sel(c[1], "eff", "Residuals of the nonlinearity test after removing", {"two": "Unit and period means", "id": "Unit means", "time": "Period means"})
        la = int(o.int(c[2], "lag", "Lag window (0: automatic)", 0, 0, 40))
        xs2 = o.tog(c[3], "wx", "Regressors in the break test too", True, off=not xs)

    def go(cb):
        b, e = guard(dq.breaktest, x.df, y, p, xs if xs2 else (), kd, da, tm, rp, 1, ml or None)
        cb(.6)
        Q = dx.Prep(x.df, y, xs, p)
        L = dx.lsdv(Q)
        s, e2 = guard(dq.spectral, L.e, ef, la)
        return dict(b=b, s=s, msg=[m for m in (e and "Break test: " + e, e2 and "Nonlinearity test: " + e2) if m], L=L)
    r = run(o, go, "Run the tests")
    if not r:
        return
    z, V = r["out"], r["val"]
    R = report(o, r, "Tests of dynamic panel models")
    warnings(R, z["msg"])
    b, s = z["b"], z["s"]
    if b:
        k = V["tau"] is not None
        R.cards({"Units": b["units"], "Moments": b["moments"], "Hansen J without a break": f"{b['J'][0]:.2f} (p {pval(b['J'][2])})", "Date" if k else "Most likely date": x.tlab(b["date"]), "p-value": pval(b["p"])})
        testtab(R, [dict(test="De Wachter-Tzavalis" + (f" at {x.tlab(b['date'])}" if k else ", largest over all dates"), stat=float(b["stat"]), dist=f"χ²({int(b['df'])})" if k else "simulated", p=b["p"], h0="No structural break", note="" if k else f"most likely date {x.tlab(b['date'])}")], "Structural break", yes="Break", no="No break")
        if len(b["rows"]) > 1:
            d = pd.DataFrame([[x.tlab(a[0]), float(a[1]), int(a[2]), a[3]] for a in b["rows"]], columns=["Date", "Statistic", "df", "p-value at this date"])
            f = pl.lines(list(d["Date"]), [d["p-value at this date"]], ["p-value"], "p-value", "Date", markers=True, zero=True)
            f.add_hline(y=.05, line=dict(color="#555", dash="dash", width=1.3))
            f.update_xaxes(type="category")
            R.fig(f, "Test at every possible date", "Each point ignores that many dates are tried. The simulated p-value above allows for the search.")
            R.table(d, "Statistics by date")
    if s:
        testtab(R, [dict(test="Generalised spectral test, robust to heteroskedasticity", stat=s["robust"][0], dist="N(0,1), one-sided", p=s["robust"][1], h0="The linear dynamic model is correctly specified", note="preferred"), dict(test="Generalised spectral test, independent errors", stat=s["iid"][0], dist="N(0,1), one-sided", p=s["iid"][1], h0="The linear dynamic model is correctly specified", note="")],
                "Neglected nonlinearity", f"Lag window {s['lag']:.2f}. Residuals of the dummy-variable estimator. The test is built for long panels: with few periods the bias of that estimator can cause a rejection by itself.", yes="Misspecified", no="Linear model holds")
        R.table(coefs(z["L"]), "Linear dynamic model behind the test (LSDV)")
    R.export()
