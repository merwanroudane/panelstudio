"""Tables and figures on the page, and their export to Excel, Word, LaTeX and image files."""
import html
import re
import numpy as np
import pandas as pd
import streamlit as st
from .export import DEV, GIT, MAIL, Export

APP = "Panel Studio"


def stars(p):
    return "" if not np.isfinite(p) else "***" if p < .01 else "**" if p < .05 else "*" if p < .1 else ""


def cell(v, d=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        a = abs(v)
        return f"{v:.3g}" if a and (a >= 1e6 or a < .5 * 10 ** -d) and d >= 3 else f"{v:.{d}f}"
    return str(v)


def pval(p):
    """A p-value for print: three decimals, and <0.001 below that."""
    p = float(p)
    return "–" if not np.isfinite(p) else "<0.001" if p < .001 else f"{p:.3f}"


_PC = re.compile(r"(^|\W)p($|\W)|p-value", re.I)


def printed(d, digits):
    """The rows of a table as text; columns of p-values follow pval."""
    Q = [str(c) in ("Quantile", "τ") for c in d.columns]
    P = [bool(_PC.search(str(c))) and not re.search("lag", str(c), re.I) for c in d.columns]
    Q = [q or str(c) in ("df", "Lags") for q, c in zip(Q, d.columns)]
    P100 = {i for i, c in enumerate(d.columns) if str(c).endswith(", %")}
    d = d.copy()
    for i in P100:
        d.isetitem(i, [f"{v:.1f}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else v for v in d.iloc[:, i]])
    one = lambda v, p, q: cell(v, digits) if not isinstance(v, (float, np.floating)) or not np.isfinite(v) else pval(v) if p else f"{v:g}" if q else cell(v, digits)
    return [[one(*a) for a in zip(r, P, Q)] for r in d.itertuples(index=False)]


def coef_table(b, se, eqs, regs, z=False):
    """Journal layout (equations in columns, standard errors below) and the numbers. b: equations x regressors."""
    from scipy.stats import norm
    b, se = np.asarray(b, float), np.asarray(se, float)
    with np.errstate(all="ignore"):
        t = np.where(se > 0, b / se, np.nan)
    p = 2 * norm.sf(np.abs(t))
    rows = []
    for j, r in enumerate(regs):
        rows.append([r] + [cell(b[i, j]) + stars(p[i, j]) for i in range(len(eqs))])
        rows.append([""] + [f"({cell(se[i, j])})" if np.isfinite(se[i, j]) else "" for i in range(len(eqs))])
    num = pd.DataFrame([dict(Equation=eqs[i], Regressor=regs[j], Coefficient=b[i, j], SE=se[i, j], z=t[i, j], p=p[i, j]) for i in range(len(eqs)) for j in range(len(regs))])
    return pd.DataFrame(rows, columns=["Regressor"] + list(eqs)), num


class Report(Export):
    APP = APP
    _text = staticmethod(printed)

    def __init__(self, key, title, meta):
        self.key, self.title, self.meta, self.items = key, title, meta, []
        self.top = st.container()                             # export() fills it at the end

    # -------------------------------------------------------------- on screen
    def table(self, d, title, note="", digits=4, numbers=None, show=True):
        """numbers: numeric version for Excel when d holds formatted text."""
        d = d.reset_index(drop=True)
        self.items.append(("table", title, d, note, digits, numbers))
        if not show:
            return
        st.markdown(f"**{title}**")
        if len(d) > 45 and "Null hypothesis" in d:
            st.html(f"<div class='pv-scroll'>{self._html(d, digits)}</div>")
        elif len(d) > 45:
            # sortable, with a format that suits the size of the numbers
            c = {}
            for k in d.columns:
                if pd.api.types.is_float_dtype(d[k]):
                    a = d[k].abs().replace([np.inf, 0], np.nan).dropna()
                    p = str(k).startswith("p ") or "p-value" in str(k) or str(k) == "p"
                    c[k] = st.column_config.NumberColumn(format=f"%.{max(digits, 3)}f" if p or a.empty or 10 ** -digits < a.median() < 1e6 else "%.4g")
            st.dataframe(d, hide_index=True, width="stretch", height=420, column_config=c)
        else:
            st.html(self._html(d, digits))
        if note:
            st.caption(note)
        self.save("table")

    @staticmethod
    def _html(d, digits):
        # long texts may take several lines, so that the last columns stay in view
        cls = lambda v, i: "" if len(v) < 25 else " class='pv-long0'" if i == 0 else " class='pv-long'"
        hw = lambda c: " class='pv-hw'" if len(c) > (16 if d.shape[1] > 6 else 22) and " " in c else ""
        # an estimate with its interval or standard error takes two lines in a wide table
        two = (lambda v: re.sub(r"^([-+\d.e*]+) ([\[(].+[\])])$", r"\1<br>\2", v)) if d.shape[1] > 6 else (lambda v: v)
        h = "".join(f"<th{hw(str(c))}>{html.escape(str(c))}</th>" for c in d.columns)
        b = "".join("<tr>" + "".join(f"<td{cls(v, i)}>{two(html.escape(v))}</td>" for i, v in enumerate(r)) + "</tr>" for r in printed(d, digits))
        tight = (" pv-tight" if d.shape[1] > 6 else "") + (" pv-dense" if d.shape[1] > 9 else "")
        return f"<div class='pv-tab{tight}'><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>"

    def fig(self, f, title, note="", data=None):
        """data: the numbers behind the figure; they go to Excel."""
        self.items.append(("fig", title, f, note))
        n = sum(i[0] == "fig" for i in self.items)
        st.markdown(f"**{title}**")
        name = re.sub(r"\W+", "_", title)[:50]
        st.plotly_chart(f, width="stretch", theme=None, key=f"{self.key}_fig{n}",
                        config=dict(displaylogo=False, modeBarButtonsToRemove=["select2d", "lasso2d"], toImageButtonOptions=dict(format="png", scale=4, filename=name)))
        if note:
            st.caption(note)
        self.save("fig")
        if data is not None:
            data = data.reset_index(drop=True)
            self.items.append(("table", "Numbers: " + title, data, "", 4, None))
            with st.expander("Numbers behind the figure"):
                st.dataframe(data, hide_index=True, width="stretch", height=min(320, 60 + 35 * len(data)))

    def note(self, text, kind="info"):
        self.items.append(("note", text))
        getattr(st, kind)(text)

    def cards(self, d):
        self.items.append(("table", "Summary", pd.DataFrame([(k, v if isinstance(v, str) else cell(v)) for k, v in d.items()], columns=["Item", "Value"]), "", 4, None))
        h = "".join(f"<div class='pv-card'><span>{html.escape(k)}</span><b>{html.escape(v if isinstance(v, str) else cell(v))}</b></div>" for k, v in d.items())
        st.html(f"<div class='pv-cards'>{h}</div>")

    # ------------------------------------------------- web page; the other files are in export.py
    def web(self):
        out, js = [], True
        for it in self._now:
            if it[0] == "table" and not it[1].startswith("Numbers:"):
                out.append(f"<h3>{html.escape(it[1])}</h3>{self._html(it[2].head(400), it[4])}<p class='n'>{html.escape(it[3])}</p>")
            elif it[0] == "fig":
                out.append(f"<h3>{html.escape(it[1])}</h3>" + it[2].to_html(full_html=False, include_plotlyjs=js, config=dict(displaylogo=False)) + f"<p class='n'>{html.escape(it[3])}</p>")
                js = False
            elif it[0] == "note":
                out.append(f"<p>{html.escape(it[1])}</p>")
        m = "".join(f"<li>{html.escape(k)}: {html.escape(str(v))}</li>" for k, v in self.meta.items())
        return (f"<!doctype html><meta charset=utf-8><title>{html.escape(self.title)}</title><style>body{{font:16px/1.5 Segoe UI,Arial,sans-serif;max-width:1100px;margin:30px auto;padding:0 16px;color:#3A2E1C;background:#FFFDF6}}"
                f"h1{{color:#A84A00}}h3{{margin:34px 0 8px}}.n{{color:#6f624c;font-size:14px}}{TABCSS}</style><h1>{html.escape(self.title)}</h1><p>{APP}, developed by <b>{DEV}</b> · {MAIL} · <a href='{GIT}'>{GIT}</a></p><ul>{m}</ul>"
                + "".join(out)).encode()


TABCSS = """.pv-tab.pv-dense table{font-size:.76rem}.pv-tab.pv-dense th,.pv-tab.pv-dense td{padding-left:4px!important;padding-right:4px!important}.pv-tab.pv-dense th.pv-hw{min-width:60px}.pv-scroll{max-height:460px;overflow:auto;border-bottom:1px solid #F0DCA6}.pv-scroll thead th{position:sticky;top:0}.pv-tab{overflow-x:auto;margin:2px 0 8px}.pv-tab table{border-collapse:collapse;width:100%;font-size:.93rem;font-variant-numeric:tabular-nums;border-top:2.5px solid #A84A00;border-bottom:2.5px solid #A84A00;background:#fff}
.pv-tab th{padding:8px 12px;text-align:center;font-weight:650;border-bottom:1.3px solid #A84A00;background:#FFF1CC;color:#5a3a08;white-space:nowrap}.pv-tab th.pv-hw{white-space:normal;line-height:1.25;min-width:96px}
.pv-tab td{padding:5px 12px;text-align:center;border:0;white-space:nowrap}.pv-tab td.pv-long,.pv-tab td.pv-long0{white-space:normal;line-height:1.3;min-width:130px}.pv-tab td.pv-long0{min-width:170px}.pv-tab tr:nth-child(even) td{background:#FFFBF0}.pv-tab tr:hover td{background:#FFF3D1}
.pv-tab th:first-child,.pv-tab td:first-child{text-align:left}.pv-tight table{font-size:.83rem}.pv-tight th,.pv-tight td{padding-left:6px;padding-right:6px}"""
