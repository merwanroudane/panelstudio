"""Tables and options of the long-run models."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import depend as dp, unitroot as ur
from engine.base import ModelError
from ui import plots as pl
from ui.report import pval
from .common import dec, guard, pc


def _lags(o, c1, c2, names, p=1, q=1):
    a = int(o.int(c1, "p", "Lags of the dependent variable (p)", p, 1, 8, help="Counted in levels: p = 1 means that no lagged change of the dependent variable enters the error-correction form."))
    t = o.nums(c2, "q", "Lags of the regressors (q)", str(q), lo=-1, hi=13, help="One number for all regressors, or one for each: 1 0 2")
    t = [int(v) for v in t]
    if len(t) not in (1, len(names)):
        st.error(f"Type one number, or {len(names)} numbers, one for each regressor.")
        st.stop()
    return a, t[0] if len(t) == 1 else t


def mult_tab(R, M, asym, H, level, text="permanent one-unit increase"):
    """Cumulative dynamic multipliers; pairs of partial sums share a figure."""
    h = np.arange(H + 1)
    solo = [v for v in M if not v.endswith(("+", "−"))]
    if solo:
        R.fig(pl.panels(h, [M[v][0] for v in solo], solo, "Response", "Periods", [(M[v][1], M[v][2]) for v in solo]), "Cumulative dynamic multipliers", f"Response of the dependent variable to a {text}, with {level}% bands.")
    for v in asym:
        a, b = M[v + "+"], M[v + "−"]
        f = pl.lines(h, [a[0], b[0]], [f"{v} rises", f"{v} falls"], "Response", "Periods", [(a[1], a[2]), (b[1], b[2])], zero=True)
        f.add_scatter(x=h, y=a[0] + b[0], mode="lines", name="Asymmetry (sum of the two)", line=dict(color="#555", width=1.8, dash="dash"), hovertemplate="%{y:.4g}")
        R.fig(f, f"Asymmetric multipliers of {v}", f"Response to a one-unit rise and to a one-unit fall, with {level}% bands. The dashed line is zero when the effects are symmetric.")
    d = pd.DataFrame({"Period": np.repeat(h, len(M)), "Regressor": list(M) * (H + 1), "Multiplier": np.array([M[v][0] for v in M]).T.ravel(), "Lower": np.array([M[v][1] for v in M]).T.ravel(), "Upper": np.array([M[v][2] for v in M]).T.ravel()})
    R.table(d, "Numbers: cumulative dynamic multipliers", show=False)


def post_tab(o, R, x, U, ids, t, k=None, stable=True):
    """Tests on the residuals of a model: dependence between units, serial correlation, normality, unit root."""
    un = [x.unit(i) for i in ids]
    g = np.isfinite(U).sum(0) >= 8
    E = U[:, g]
    un = [u for u, a in zip(un, g) if a]
    if E.shape[1] < 2:
        st.info("The residual tests need at least two units with eight periods.")
        return
    c = dp.csd(E, 1)
    a = guard(dp.exponent_res, E)[0]
    R.table(pd.DataFrame([[a, b, p, dec(p)] for a, b, p in c["rows"]], columns=["Test", "Statistic", "p-value", "At 5%"]), "Residual cross-section dependence",
            f"H0: no dependence between units (CD: weak dependence). Mean correlation {c['mean']:.3f}, mean absolute correlation {c['abs']:.3f}."
            + (f" Exponent of dependence α: {a['a']:.3f} (s.e. {a['se']:.3f}); 0.5 or less is weak dependence (Bailey, Kapetanios and Pesaran 2019)." if a and np.isfinite(a["a"]) else ""))
    F = E[np.isfinite(E).all(1)]
    if len(F) >= 15:
        try:
            u = ur.cips(F - F.mean(0), "c", 1)
            i = ur.ips(F - F.mean(0), "c", 1)
            R.table(pd.DataFrame([["CIPS", u["cips"], ur.cipsp(u, "c")], ["IPS", i["stat"], pval(i["p"])]], columns=["Test", "Statistic", "p-value"]), "Unit root in the residuals", "H0: the residuals have a unit root. One lag. The critical values are those of observed series, so read them as a guide.")
        except (ModelError, np.linalg.LinAlgError, ValueError):
            pass
    d = dp.unitdiag(E, 2)
    R.table(pd.DataFrame({x.idv: un, "Durbin-Watson": d[:, 0]} | {n: [pc(a, b) for a, b in zip(d[:, j], d[:, j + 1])] for n, j in (("Ljung-Box (2)", 1), ("ARCH (1)", 3), ("Jarque-Bera", 5))}), "Residual diagnostics by unit",
            "p-values in parentheses. Share of units that reject at 5%: " + ", ".join(f"{n} {100 * np.nanmean(d[:, j] < .05):.0f}%" for n, j in (("serial correlation", 2), ("ARCH", 4), ("normality", 6))) + ".")
    if stable and len(t) == len(E):
        a, P, Q = dp.stability(E)
        R.table(pd.DataFrame({x.idv: un, "CUSUM": [pc(*v) for v in a[:, :2]], "CUSUM of squares": [pc(*v) for v in a[:, 2:]], "At 5%": ["–" if not np.isfinite(v[1]) else "Unstable" if min(v[1], v[3]) < .05 else "Stable" for v in a]}), "Stability of the parameters by unit",
                "H0: constant parameters and variance. Residual-based tests of Ploberger and Krämer (1992); p-values in parentheses.")
        f = pl.grid(1, 2, ["CUSUM", "CUSUM of squares"])
        tx, m = x.time(t), 1.12 * max(1.5, np.nanmax(np.abs(np.stack([P, Q]))))
        f.update_yaxes(range=[-m, m])
        for j, H in enumerate((P, Q)):
            for i, u in enumerate(un):
                bad = a[i, 2 * j + 1] < .05
                f.add_scatter(x=tx, y=H[:, i], mode="lines", line=dict(color="#C75B00" if bad else "#B9AE98", width=2 if bad else 1), connectgaps=True, showlegend=False, name=u, hovertemplate=u + ": %{y:.3f}<extra></extra>", row=1, col=j + 1)
            for b in (-1.358, 1.358):
                f.add_hline(y=b, line=dict(color="#3A2E1C", width=1.3, dash="dash"), row=1, col=j + 1)
        R.fig(pl.finish(f, 380, unified=False), "Stability over time", "One line for each unit, with the 5% bounds. Units that cross them are dark orange.")
    R.fig(pl.heat(c["R"], un, un, "Correlation", -1, 1, text=len(un) <= 14, height=max(380, 22 * len(un) + 120)), "Residual correlations between units")
    R.fig(pl.hists([F[np.isfinite(F)] if len(F) else E[np.isfinite(E)]], ["All residuals"], "Residual"), "Distribution of the residuals")
