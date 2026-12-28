"""Home, data and about pages."""
import json
import os
import numpy as np
import pandas as pd
import streamlit as st
from ui import data as dt, plots as pl
from ui.kit import P, header
from ui.report import DEV, GIT, MAIL, Report

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample_data")
DEMOS = {"demo_firms.csv": ("Firms: static and dynamic", "90 fictitious firms, 2009 to 2024."), "demo_growth.csv": ("Growth: panel ARDL", "15 fictitious countries, 1965 to 2024."), "demo_emissions.csv": ("Emissions: panel quantile", "60 fictitious countries, 1996 to 2025."),
         "demo_macro.csv": ("Macro: panel VAR", "12 fictitious countries, 100 quarters."), "demo_returns.csv": ("Returns: quantile GARCH", "Daily returns of 12 fictitious markets.")}


def page_home():
    from .registry import FAMILIES
    pg = st.session_state["pages"]
    n = sum(len(m) for *_, G in FAMILIES for _, m in G)
    st.html(f"""<div class='pv-hero'><div><h1>Panel Studio</h1><p>All families of panel data models in one place: static and dynamic, ARDL, quantile and VAR, each from the first pre-test to the last check of the residuals.</p>
    <div class='pv-by'>Developed by <b>{DEV}</b></div></div></div>""")
    c = st.columns([1, 1.2, .8])
    c[0].page_link(pg["data"], label="Start with your data", icon=":material/upload_file:")
    c[1].page_link(pg["which"], label="Which family fits my data?", icon=":material/alt_route:")
    c[2].page_link(pg["about"], label="Methods and references", icon=":material/menu_book:")
    st.html("""<div class='pv-steps'><div><b>1. Load</b><span>Excel (xlsx, xls), CSV, Stata, SPSS, R, Parquet. One data set serves every family.</span></div>
    <div><b>2. Choose</b><span>A family, then a model, its variables and all of its options. Sensible defaults are already set.</span></div>
    <div><b>3. Run</b><span>Tables, tests and interactive figures appear on the same page.</span></div>
    <div><b>4. Save</b><span>Word and Excel ready for an article, LaTeX, and figures at print size: PNG, TIFF, PDF, SVG.</span></div></div>""")
    st.markdown(f"#### {n} pages in {len(FAMILIES)} parts")
    for t, (_, _, _, d, G) in zip(st.tabs([f":material/{i}: {t}" for _, t, i, _, _ in FAMILIES], key="home_tabs"), FAMILIES):
        with t:
            st.caption(d)
            for g, ms in G:
                st.markdown(f"##### {g}")
                cs = st.columns(3)
                for i, (k, _, q, _, _, e) in enumerate(ms):
                    with cs[i % 3].container(border=True, key=f"card_{k}"):
                        st.page_link(pg[k], label=f"**{q}**")
                        st.caption(e)


@st.cache_data(show_spinner="Reading the file", max_entries=4)
def _read(name, raw, sheet, sep, dec):
    return dt.read(name, raw, sheet, sep, dec)


def _new(raw, name):
    s = st.session_state
    s["raw"], s["file"], s["ver"], s["derived"] = raw, name, s.get("ver", 0) + 1, []
    for k in [k for k in s if k.startswith("res_") or k in ("panel", "sample_sig")]:
        del s[k]


UNITS = ["id", "country", "unit", "firm", "code", "iso3", "state", "region", "panel", "bank", "company", "pays", "name"]
TIMES = ["year", "date", "time", "quarter", "month", "period", "t", "annee", "année", "temps"]


def _guess(cols, words, skip=None):
    for w in words:
        for i, c in enumerate(cols):
            if c != skip and (c.lower() == w or (len(w) > 3 and w in c.lower())):
                return i


@st.cache_data(show_spinner=False, max_entries=4)
def _structure(raw):
    """Positions of the unit and the time column: by name when the pair identifies the rows, otherwise by content."""
    cols, n = list(raw.columns), len(raw)
    ok = lambda i, j: i != j and not raw.iloc[:, [i, j]].dropna().duplicated().any()
    i = _guess(cols, UNITS)
    j = _guess(cols, TIMES, cols[i] if i is not None else None)
    if i is not None and j is not None and ok(i, j):
        return i, j
    T, U = [], []
    for k, c in enumerate(cols):
        v = raw[c].dropna()
        m = v.nunique()
        if not 1 < m < n:
            continue
        num = pd.api.types.is_numeric_dtype(v)
        whole = num and bool((v == v.round()).all())
        if pd.api.types.is_datetime64_any_dtype(v):
            T.append((5, k))
        elif not num:
            w = pd.Series(v.unique()[:300]).astype(str)
            T += [(4, k)] if w.str.match(r"^\s*(\d{4}\s*[-:/ ]?\s*[qQtTmM-]\s*\d{1,2}|[qQtT]\s*[1-4]\D+\d{4}|\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4})").mean() > .95 else []
            U.append((4 if not T or T[-1][1] != k else 0, k))
        elif whole:
            T.append((3 if v.between(1700, 2200).all() else 1, k))
            U.append((2, k))
    best = [(a + b + (k == i) * 3 + (l == j) * 3, -k, -l) for a, k in U for b, l in T if ok(k, l)]
    if best:
        _, k, l = max(best)
        return -k, -l
    i = i or 0
    return i, j if j is not None else next(k for k in range(len(cols)) if k != i)


def page_data():
    s = st.session_state
    header("Data", "upload_file", "Load a panel in long form: one row for each unit and period, with one column for the unit, one for the time, and one for each variable.")
    with st.container(border=True, key="opt_load"):
        c = st.columns([2.4, 1], vertical_alignment="center")
        up = c[0].file_uploader("Your file", dt.TYPES, key="up", help="Excel, CSV or text, Stata, SPSS, R, Parquet, JSON, OpenDocument.")
        de = c[1].selectbox("No data at hand? Take an example", list(DEMOS), format_func=lambda k: DEMOS[k][0], key="demo", persist_state=P)
        if c[1].button("Load the example", icon=":material/science:", width="stretch"):
            _new(_read(de, open(os.path.join(DIR, de), "rb").read(), 0, None, None), "Simulated example")
            s["seen"] = up.file_id if up else None
            st.toast("The simulated example is loaded.")
        c[1].caption(DEMOS[de][1] + " The numbers are simulated.")
        if up is not None:
            ext = up.name.rsplit(".", 1)[-1].lower()
            sheet, sep, dec = 0, None, None
            try:
                if ext in ("xlsx", "xls", "xlsm", "xlsb", "ods"):
                    sh = dt.sheets(up.getvalue())
                    sheet = st.selectbox("Sheet", sh, key="sheet") if len(sh) > 1 else sh[0]
                elif ext in ("csv", "txt", "tsv"):
                    a = st.columns(3)
                    sep = a[0].selectbox("Separator", [None, ",", ";", "\t", "|"], format_func=lambda v: {None: "Automatic", "\t": "Tab"}.get(v, v), key="sep")
                    dec = a[1].selectbox("Decimal mark", [None, ".", ","], format_func=lambda v: v or "Automatic", key="dec")
                tag = (up.file_id, sheet, sep, dec)
                if s.get("seen") not in (tag, up.file_id) or (s.get("seen") != tag and s.get("file") != "Simulated example"):
                    _new(_read(up.name, up.getvalue(), sheet, sep, dec), up.name)
                    s["seen"] = tag
            except dt.DataError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"The file could not be opened. {type(e).__name__}: {e}")
    raw = s.get("raw")
    if raw is None:
        return
    cols, ver = list(raw.columns), s["ver"]
    if len(cols) < 3:
        st.error("The file needs at least three columns: unit, time and one variable. If everything is in one column, change the separator.")
        st.dataframe(raw.head(20), width="stretch")
        return
    with st.container(border=True, key="opt_struct"):
        st.markdown(f"**{s['file']}**: {len(raw):,} rows, {len(cols)} columns")
        c = st.columns(2)
        gi, gt = _structure(raw)
        idv = c[0].selectbox("Unit (country, firm, region)", cols, gi, key=f"id{ver}", persist_state=P)
        tv = c[1].selectbox("Time", cols, gt, key=f"tv{ver}", persist_state=P)
        try:
            p = dt.Panel(raw, idv, tv)
        except dt.DataError as e:
            st.error(str(e))
            st.dataframe(raw.head(20), width="stretch", hide_index=True)
            s.pop("panel", None)
            return
        except Exception as e:
            st.error(f"These two columns do not describe a panel. {type(e).__name__}: {e}")
            s.pop("panel", None)
            return
        if not p.vars:
            st.error("There is no numeric variable besides the unit and the time.")
            return
        with st.expander("Create variables: logs, differences, growth rates, lags", icon=":material/function:"):
            c = st.columns([2.2, 2, .8, 1], vertical_alignment="bottom")
            base = p.vars + [d[3] for d in s["derived"]]
            w = c[0].multiselect("Variables", base, key=f"dv{ver}")
            op = c[1].selectbox("Transformation", list(dt.OPS), format_func=dt.OPS.get, key=f"do{ver}")
            l = c[2].number_input("l", 1, 24, 4 if op == "yoy" else 1, key=f"dl{ver}{op}", disabled=op not in ("lag", "yoy"))
            if c[3].button("Create", key="mk", width="stretch", disabled=not w):
                for a in w:
                    s["derived"].append([a, op, l, None])
            keep = []
            for d in s["derived"]:
                try:
                    d[3] = p.derive(d[0], d[1], d[2])
                    keep.append(d)
                except (dt.DataError, KeyError) as e:
                    st.error(str(e))
            s["derived"] = [d for i, d in enumerate(keep) if d not in keep[:i]]
            if s["derived"]:
                st.caption("Created: " + ", ".join(d[3] for d in s["derived"]))
                if st.button("Remove the created variables", key="rmv"):
                    s["derived"] = []
                    st.rerun()
        with st.expander("Choose units and periods", icon=":material/filter_alt:"):
            u = st.multiselect("Units (empty: all)", range(1, len(p.ids) + 1), format_func=p.unit, key=f"us{ver}{idv}", persist_state=P)
            a, b = p.sample
            if b > a:
                a, b = st.select_slider("Periods", list(range(a, b + 1)), (a, b), format_func=p.tlab, key=f"tr{ver}{tv}", persist_state=P)
        p.restrict(u or list(range(1, len(p.ids) + 1)), a, b)
        if p.df.empty:
            st.error("No observation is left. Widen the sample.")
            return
        nf, fl, bl = 0, False, False
        w = p.df.groupby("_id").size()
        if p.df[p.vars].isna().any().any() or w.nunique() > 1 or w.max() < p.df._t.max() - p.df._t.min() + 1 or st.session_state.get(f"fl{ver}") or st.session_state.get(f"bl{ver}"):
            c = st.columns(2)
            fl = c[0].toggle("Fill short gaps", key=f"fl{ver}", persist_state=P, help="Draws a straight line through gaps of up to three periods inside a unit. Say so in the article. Do not use it for dummy variables.")
            bl = c[1].toggle("Balance the panel", key=f"bl{ver}", persist_state=P, help="Keeps the longest run of periods in which every unit has every variable. Many tests need a balanced panel.")
            try:
                nf = p.complete(fl, bl)
            except dt.DataError as e:
                st.error(str(e))
                bl = False
    s["panel"] = p
    s["sample_sig"] = (ver, idv, tv, tuple(u), a, b, fl, bl)
    R = Report("data", "Data summary", {"File": s["file"], "Unit": idv, "Time": tv})
    if nf:
        R.note(f"{nf} missing values were filled by straight lines.")
    n = p.df.groupby("_id").size()
    T = p.df._t.max() - p.df._t.min() + 1
    gaps = int(((p.df.groupby("_id")._t.max() - p.df.groupby("_id")._t.min() + 1) - n).sum())
    miss = p.df[p.vars].isna().sum()
    R.cards({"Units": len(n), "Periods": int(T), "Observations": len(p.df), "First period": p.tlab(p.df._t.min()), "Last period": p.tlab(p.df._t.max()), "Panel": "balanced" if (n == T).all() else "unbalanced"})
    if gaps:
        R.note(f"{gaps} periods are missing inside the units. Models that need a balanced panel will say so. The options above can fill short gaps or balance the panel.", "warning")
    if len(n) == 1:
        R.note("There is only one unit. The panel models need two units or more.", "warning")
    t = st.tabs(["Descriptive statistics", "Series over time", "Correlations", "Data"], key=f"tabs{ver}")
    with t[0]:
        d = p.df[p.vars]
        B = p.df.groupby("_id")[p.vars].mean()
        W = d - B.reindex(p.df._id).to_numpy()
        R.table(pd.DataFrame({"Variable": p.vars, "Obs.": d.count().to_numpy(), "Missing": miss.to_numpy(), "Mean": d.mean().to_numpy(), "S.D.": d.std().to_numpy(), "S.D. between": B.std().to_numpy(), "S.D. within": W.std().to_numpy(), "Minimum": d.min().to_numpy(), "Median": d.median().to_numpy(),
                              "Maximum": d.max().to_numpy(), "Skewness": d.skew().to_numpy(), "Kurtosis": (d.kurt() + 3).to_numpy()}), "Descriptive statistics", "Between: standard deviation of the unit means. Within: deviations from the unit means.", 3)
    with t[1]:
        v = st.selectbox("Variable", p.vars, key=f"pv{ver}", persist_state=P)
        un = sorted(set(p.df._id))
        w = st.multiselect("Units in the figure (empty: all)", un, format_func=p.unit, key=f"pu{ver}{idv}", persist_state=P)
        R.fig(pl.series(p, v, [i for i in w if i in un] or un, p.time), f"{v} over time")
    with t[2]:
        if len(p.vars) > 1:
            R.fig(pl.heat(p.df[p.vars].corr().to_numpy(), p.vars, p.vars, "Correlation", -1, 1), "Pooled correlations")
    with t[3]:
        q = p.df.copy()
        q.insert(0, p.tv, [p.tlab(i) for i in q._t])
        q.insert(0, p.idv, [p.unit(i) for i in q._id])
        st.dataframe(q.drop(columns=["_id", "_t"]), hide_index=True, width="stretch", height=420)
    R.export()
    st.page_link(s["pages"]["which"], label="Next: which family fits these data?", icon=":material/arrow_forward:")


def page_about():
    from .registry import FAMILIES
    header("Methods and references", "menu_book", "How to choose inside each family, and what to cite.")
    st.html(f"""<div class='pv-dev'><div class='pv-ini'>MR</div><div><h3>{DEV}</h3><p>Developer of the app and of the Stata and R packages for panel data from which it started. Each page names the commands it corresponds to.</p>
    <p><a href='mailto:{MAIL}'>{MAIL}</a> · <a href='{GIT}' target='_blank'>github.com/merwanroudane</a></p></div></div>""")
    st.markdown("""
**Which family?**

| Your question or your data | Family |
|---|---|
| The effect of X on Y, few periods, many units | Static and dynamic |
| The past of the outcome matters, few periods | Static and dynamic: dynamic panel GMM, bias correction |
| Long run and short run, variables of order zero and one, 20 periods or more | Panel ARDL |
| Different effects at low and high values of the outcome | Panel quantile |
| Every variable reacts to the others; responses to a shock, forecasts | Panel VAR |

The page "Which family?" runs the tests that separate them on your data.
""")
    here = os.path.dirname(os.path.abspath(__file__))
    refs = json.load(open(os.path.join(here, "refs.json"), encoding="utf8"))
    F = [f for f in FAMILIES if f[0] in refs]
    for t, (k, n, i, *_) in zip(st.tabs([f":material/{f[2]}: {f[1]}" for f in F], key="about_tabs"), F):
        with t:
            st.markdown(open(os.path.join(here, "texts", k + ".md"), encoding="utf8").read())
            st.markdown("#### References")
            for g, L in refs[k]:
                st.markdown(f"**{g}**")
                st.markdown("\n".join(f"- {a}" + ("" if not d else f" [{d}](https://arxiv.org/abs/{d[6:]})" if d.startswith("arXiv:") else f" [{d}]({d})" if d.startswith("http") else f" [{d}](https://doi.org/{d})") for a, d in L))
