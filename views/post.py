"""All residual tests of a static model on one page."""
import streamlit as st
from engine import static as sm, tests as ts
from ui.kit import Opt, header, panel, report, run
from .common import D, battery, groupcards, guard, models, pick, smp, testtab, warnings

KIND = {"effects": "Random effects", "hetero": "Heteroskedasticity", "serial": "Serial correlation", "dependence": "Dependence between units", "normal": "Normality", "form": "Functional form"}
MOD = {"fe": "Fixed effects", "two": "Two-way fixed effects", "re": "Random effects", "re2": "Two-way random effects", "pool": "Pooled OLS", "fd": "First differences"}


def page_diag():
    x = panel()
    o = Opt("diag", x)
    header("Residual diagnostics", "fact_check", "Every test of the errors of a static panel model, for several models at once, and what a rejection calls for.",
           ", ".join([D("Juhl and Sosa-Escudero (2014)", "10.1016/j.jeconom.2013.07.005"), D("Born and Breitung (2016)", "10.1080/07474938.2014.976524"), D("Pesaran (2015)", "10.1080/07474938.2014.956623"), D("Baltagi and Li (1995)", "10.1016/0304-4076(94)01646-H")]), "xttestpanel, xttest0, xttest1, xttest2, xttest3, xttest4, xtsktest, resetxt, xtserial, xtcsd, xtistest, xtqptest, xthrtest")
    with st.container(border=True, key="opt_diag"):
        y, xs = pick(o, x, nx=3, xlab="Regressors")
        c = st.columns([1.6, 2.4])
        ms = o.multi(c[0], "ms", "Models", list(MOD), ["fe", "re"], names=MOD)
        wh = o.multi(c[1], "wh", "Tests", list(KIND), list(KIND), names=KIND)
        c = st.columns(3)
        lg = int(o.int(c[0], "lags", "Lags in the serial-correlation tests", 2, 1, 10))
        rp = int(o.int(c[1], "reps", "Bootstrap for the functional form (0: none)", 0, 0, 5000, step=100))
        sd = int(o.int(c[2], "seed", "Random seed", 1, 0))
    if not ms or not wh:
        st.warning("Choose at least one model and one group of tests.")
        st.stop()

    def go(cb):
        S = smp(x, [y] + xs)
        Y, X = S.y(y), S.X(xs)
        F = {"fe": lambda: sm.within(S, Y, X, xs), "two": lambda: sm.within(S, Y, X, xs, effects="two"), "re": lambda: sm.random(S, Y, X, xs), "re2": lambda: sm.random2(S, Y, X, xs), "pool": lambda: sm.pooled(S, Y, X, xs), "fd": lambda: sm.fdiff(S, Y, X, xs)}
        M, msg = {}, []
        for m in ms:
            r, e = guard(F[m])
            if r is None:
                msg.append(f"{MOD[m]}: {e}")
            else:
                M[MOD[m]] = r
        return dict(S=S, y=Y, X=X, M=M, msg=msg)
    r = run(o, go, "Run the tests")
    if not r:
        return
    z, V = r["out"], r["val"]
    R = report(o, r, "Residual diagnostics")
    warnings(R, z["msg"])
    groupcards(R, z["S"])
    models(R, z["M"], f"Models behind the tests: {V['y']}")
    for t, m in zip(st.tabs([MOD[m] for m in V["ms"]], key=o.k("tabs")), V["ms"]):
        with t:
            R.note(f"Tests after: {MOD[m]}")
            battery(R, x, z["S"], z["y"], z["X"], V["x"], m, V["reps"], V["seed"], V["lags"], V["wh"])
    st.markdown("""
| Rejected | What to do |
|---|---|
| Constant variance | Robust or clustered standard errors, or GLS |
| No serial correlation | Clustered standard errors, AR(1) errors, or a dynamic model |
| Independent units | Driscoll-Kraay errors, PCSE, period effects or common factors |
| Normality | Little harm in large samples; check outliers and robust estimation |
| Linear form | Logs, squares, or models with different effects |""")
    R.export()
