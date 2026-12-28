"""Saves the results of a page for use in an article: Word, Excel, LaTeX, web page and image files. The same file serves all the studios."""
import copy
import io
import re
import threading
import unicodedata
import zipfile
from datetime import date
import numpy as np
import pandas as pd
import streamlit as st

DEV = "Dr Merwan Roudane"
MAIL = "merwanroudane920@gmail.com"
GIT = "https://github.com/merwanroudane"
FONTS = ["Times New Roman", "Arial", "Georgia", "Calibri"]
STAR = "*** p<0.01, ** p<0.05, * p<0.10."
_LOCK, _READY = threading.Lock(), []
_PC = re.compile(r"(^|\W)p($|\W)|p-value", re.I)
SYM = {"◄": r"$\triangleleft$", "◂": r"$\triangleleft$", "₀": r"$_0$", "₁": r"$_1$", "₂": r"$_2$", "₋": r"$_-$", "ᵤ": r"$_u$", "÷": r"$\div$", "¹": r"$^1$", "⁺": r"$^+$", "⁻": r"$^-$", "ʲ": r"$^j$", "ᵟ": r"$^\delta$", "←": r"$\leftarrow$", "↗": r"$\nearrow$", "↘": r"$\searrow$", "↖": r"$\nwarrow$", "↙": r"$\swarrow$", "Π": r"$\Pi$", "∪": r"$\cup$", "†": r"$\dagger$", "✓": r"yes", "∛": r"$\sqrt[3]{\ }$", "\u0302": r"\^{}",
       "±": r"$\pm$", "·": r"$\cdot$", "’": "'", "‘": "`", "“": "``", "”": "''", "→": r"$\rightarrow$", "–": "--", "×": r"$\times$", "²": "$^2$", "³": "$^3$", "<": "$<$", ">": "$>$", "−": "$-$", "≥": r"$\geq$", "≤": r"$\leq$", "≠": r"$\neq$", "Δ": r"$\Delta$", "α": r"$\alpha$", "β": r"$\beta$", "γ": r"$\gamma$",
       "δ": r"$\delta$", "λ": r"$\lambda$", "τ": r"$\tau$", "θ": r"$\theta$", "ρ": r"$\rho$", "σ": r"$\sigma$", "φ": r"$\phi$", "χ": r"$\chi$", "μ": r"$\mu$", "ε": r"$\varepsilon$", "ω": r"$\omega$", "κ": r"$\kappa$", "η": r"$\eta$", "π": r"$\pi$", "ψ": r"$\psi$", "ξ": r"$\xi$", "ν": r"$\nu$", "ζ": r"$\zeta$", "Φ": r"$\Phi$", "Λ": r"$\Lambda$", "Ω": r"$\Omega$", "√": r"$\surd$", "∈": r"$\in$", "…": r"\ldots{}", "—": "---", "Σ": r"$\Sigma$", "∞": r"$\infty$", "′": "$'$", "¼": r"$\frac{1}{4}$", "½": r"$\frac{1}{2}$", "¾": r"$\frac{3}{4}$", "\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def cell(v, d=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if isinstance(v, (float, np.floating)):
        v = 0. if abs(v) < 1e-13 else v
        a = abs(v)
        return f"{v:.3g}" if a and (a >= 1e6 or a < .5 * 10 ** -d) and d >= 3 else f"{v:.{d}f}"
    return str(v)


def pval(p):
    p = float(p)
    return "–" if not np.isfinite(p) else "<0.001" if p < .001 else f"{p:.3f}"


def kinds(d):
    """What each column holds: p (p-values), g (short numbers), % (percentages) or an empty text."""
    out = []
    for c in map(str, d.columns):
        out.append("g" if c in ("Quantile", "τ", "df", "Lags") else "p" if _PC.search(c) and not re.search("lag", c, re.I) else "%" if c.endswith(", %") else "")
    return out


def printed(d, digits):
    """The rows of a table as text; p-values have three decimals."""
    def one(v, k):
        if not isinstance(v, (float, np.floating)) or not np.isfinite(v) or not k:
            return cell(v, digits)
        return pval(v) if k == "p" else f"{v:g}" if k == "g" else f"{v:.1f}"
    K = kinds(d)
    return [[one(v, k) for v, k in zip(r, K)] for r in d.itertuples(index=False)]


def _ascii(t, n=60):
    """A name with plain letters only, for the files of the zip archive and the labels of LaTeX."""
    t = "".join(re.sub(r"[^a-zA-Z0-9]", "", SYM[c]) or c if c in SYM else c for c in t)
    return re.sub(r"[^A-Za-z0-9]+", "_", unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()).strip("_")[:n].strip("_")


def _slug(t, n=60):
    return re.sub(r"[^\w]+", "_", t).strip("_")[:n].strip("_") or "result"


def _tex(s):
    s = "".join("\\" + c if c in "&%$#_{}" else SYM.get(c, c) for c in str(s))
    return s.replace("$$", "")


def _numbers(f):
    """The points drawn in a figure, one block of columns for each line, bar or surface."""
    out, seen = [], {}
    for j, t in enumerate(f.data):
        if t.type in ("heatmap", "surface", "contour") and t.z is not None:
            z = np.asarray(t.z, float)
            x = list(t.x) if t.x is not None and np.ndim(t.x) == 1 and len(t.x) == z.shape[1] else range(1, z.shape[1] + 1)
            y = list(t.y) if t.y is not None and np.ndim(t.y) == 1 and len(t.y) == z.shape[0] else range(1, z.shape[0] + 1)
            out.append((t.name or t.type.capitalize(), pd.DataFrame(z, columns=[str(a) for a in x]).assign(**{" ": list(map(str, y))}).set_index(" ").reset_index()))
            continue
        if t.type == "pie":
            out.append((t.name or "Shares", pd.DataFrame({"Part": list(t.labels), "Value": np.asarray(t["values"], float)})))
            continue
        if t.type == "splom":
            out.append((t.name or "Pairs", pd.DataFrame({str(a.label or f"Variable {i + 1}"): list(a["values"]) for i, a in enumerate(t.dimensions)})))
            continue
        c = {}
        for k in ("text", "x", "y", "z"):
            v = getattr(t, k, None)
            if v is not None and not isinstance(v, str) and np.ndim(v) == 1 and len(v):
                c[{"text": "label"}.get(k, k)] = list(v)
        for a in ("error_x", "error_y"):
            e = getattr(t, a, None)
            if e is not None and getattr(e, "array", None) is not None:
                c[a[-1] + ", above"] = list(e.array)
                c[a[-1] + ", below"] = list(e.arrayminus if e.arrayminus is not None else e.array)
        if len(set(c) & {"x", "y"}) == 0:
            continue
        n = max(map(len, c.values()))
        nm = str(t.name or f"Series {j + 1}")
        ax = {"xaxis": getattr(t, "xaxis", None)}["xaxis"]
        nm += f", panel {ax[1:]}" if ax and ax != "x" else ""
        seen[nm] = seen.get(nm, 0) + 1
        out.append((nm + (f" ({seen[nm]})" if seen[nm] > 1 else ""), pd.DataFrame({k: v for k, v in c.items() if len(v) == n})))
    return out


class Export:
    """Mixed into Report, which fills self.items: ("table", title, frame, note, digits, numbers), ("fig", title, figure, note), ("note", text)."""
    APP = ""
    _text = staticmethod(printed)

    # -------------------------------------------------------------- choices
    _cfg = {}

    def _read(self):
        """Keeps the options while the page is drawn: a download runs later, outside the page, and cannot read them."""
        self._cfg = {f"f{i}": st.session_state.get(f"{self.key}f{i}") for i in range(1, 10)}

    def _o(self, n, default):
        v = self._cfg.get(n)
        return default if v is None else v

    def _opts(self):
        return dict(cm=self._o("f2", 17.), dpi=self._o("f3", 300), font=self._o("f4", FONTS[0]), pt=self._o("f5", 10))

    def _kept(self):
        """The items to save: everything but what the reader leaves out."""
        out = set(self._o("f6", ()))
        return [i for i in self.items if i[0] == "note" or self._label(i) not in out]

    @staticmethod
    def _line(it):
        """The cards at the head of a page read better as one line of text than as a table."""
        return "; ".join(f"{a}: {b}" for a, b in zip(it[2].iloc[:, 0], it[2].iloc[:, 1])) + "." if it[0] == "table" and it[1] == "Summary" and list(it[2].columns) == ["Item", "Value"] else ""

    @staticmethod
    def _label(it):
        return ("Table: " if it[0] == "table" else "Figure: ") + it[1]

    @staticmethod
    def _note(it):
        """The note under a table, with the meaning of the stars when the table has some."""
        d, note = it[2], it[3] or ""
        star = any(d[c].map(lambda v: isinstance(v, str) and bool(re.search(r"[\d)\]]\*+|^\*+$", v))).any() for c in dict.fromkeys(d.columns) if isinstance(d[c], pd.Series) and d[c].dtype == object)
        return (note + " " + STAR).strip() if star and not re.search(r"\*+ ?p ?<|\*+ ?:? ?\d+%|%.{0,25}\*", note) else note

    def _name(self, ext, title=None):
        return _slug(title or self.title, 80) + "." + ext

    # --------------------------------------------------------------- figures
    def _image(self, f, fmt="png", cm=17., dpi=300, font="Times New Roman", pt=10):
        """One figure at print size. fmt: png, svg, pdf, tiff."""
        import kaleido
        with _LOCK:
            if not _READY:                      # one background browser for all images
                kaleido.start_sync_server(silence_warnings=True)
                _READY.append(1)
        px = cm / 2.54 * 96
        g = copy.deepcopy(f)
        h = max(260, f.layout.height * .78) * (px / 642)
        s = pt * 96 / 72
        g.update_layout(font=dict(family=font, size=s), paper_bgcolor="white", plot_bgcolor="white", legend_font_size=s, title=None)
        g.update_annotations(font_size=s)
        g.update_xaxes(tickfont_size=s * .92, title_font_size=s)
        g.update_yaxes(tickfont_size=s * .92, title_font_size=s)
        b = g.to_image("png" if fmt == "tiff" else fmt, width=px, height=h, scale=dpi / 96 if fmt in ("png", "tiff") else 1)
        if fmt in ("png", "tiff"):
            from PIL import Image
            o = io.BytesIO()
            Image.open(io.BytesIO(b)).convert("RGB").save(o, fmt.upper(), dpi=(dpi, dpi), **({"compression": "tiff_lzw"} if fmt == "tiff" else {}))
            b = o.getvalue()
        return b

    def images(self, fmt="png", items=None, **k):
        """Titles and files of the figures; the files are kept for the next button."""
        store = self.__dict__.setdefault("_img", {})
        out = []
        for it in self.items if items is None else items:
            if it[0] == "fig":
                a = (id(it[2]), fmt, *sorted(k.items()))
                if a not in store:
                    store[a] = self._image(it[2], fmt, **k)
                out.append((it[1], store[a]))
        return out

    def zipped(self, fmts, items=None, **k):
        items = self.items if items is None else items
        bio = io.BytesIO()
        F = [i for i in items if i[0] == "fig"]
        n0 = int(self._o("f8", 1))
        with zipfile.ZipFile(bio, "w", zipfile.ZIP_DEFLATED) as z:
            nm = [f"Figure_{n0 + i:02d}_{_ascii(it[1])}".rstrip("_") for i, it in enumerate(F)]
            z.writestr("Captions.txt", "\r\n\r\n".join(f"Figure {n0 + i}. {it[1]}\r\n{it[3]}".strip() for i, it in enumerate(F)).encode("utf-8-sig"))
            try:
                for f in fmts:
                    for a, (_, b) in zip(nm, self.images(f, F, **k)):
                        z.writestr(f"{f}/{a}.{f}", b)
            except Exception as e:              # no browser on the computer that runs the app
                for a, it in zip(nm, F):
                    z.writestr(f"html/{a}.html", it[2].to_html(include_plotlyjs="cdn"))
                z.writestr("Read me.txt", f"Image files need Google Chrome, Chromium or Microsoft Edge on the computer that runs the app. Open the html files and use the camera button of each figure instead.\r\n{type(e).__name__}: {str(e)[:200]}")
        return bio.getvalue()

    # ----------------------------------------------------------------- Excel
    def excel(self, items=None, figures=False):
        items = self.items if items is None else items
        bio = io.BytesIO()
        with pd.ExcelWriter(bio, engine="xlsxwriter", engine_kwargs=dict(options=dict(nan_inf_to_errors=False))) as w:
            wb = w.book
            fmt = {}

            def F(**k):
                a = tuple(sorted(k.items()))
                if a not in fmt:
                    fmt[a] = wb.add_format(dict(font_name="Times New Roman", font_size=11) | k)
                return fmt[a]
            ttl, sub = F(bold=True, font_size=12), F(italic=True, font_size=10, text_wrap=True, valign="top")
            lnk = F(font_color="#C75B00", underline=1)
            one = len(items) == 1
            if not one:
                idx = wb.add_worksheet("Contents")
                idx.hide_gridlines(2)
                idx.set_column(0, 0, 11)
                idx.fit_to_pages(1, 0)
                idx.set_column(1, 1, 100)
                idx.write(0, 0, self.title, F(bold=True, font_size=15, font_color="#A84A00"))
                idx.write(1, 0, f"{self.APP}, developed by {DEV} ({MAIL}, {GIT}). {date.today():%d %B %Y}", F(italic=True, font_color="#6f624c"))
                r = 3
                for k, v in self.meta.items():
                    idx.write(r, 1, f"{k}: {v}", F())
                    r += 1
                r += 1
                idx.write(r, 0, "Sheet", F(bold=True, top=2, bottom=1))
                idx.write(r, 1, "Content", F(bold=True, top=2, bottom=1))
            n, m, n0, m0 = 0, 0, int(self._o("f7", 1)), int(self._o("f8", 1))
            for it in items:
                if it[0] == "note":
                    continue
                if it[0] == "fig":
                    if not figures:
                        continue
                    s, title = f"Figure {m0 + m}", it[1]
                    m += 1
                    sh = wb.add_worksheet(s)
                    sh.hide_gridlines(2)
                    sh.write(0, 0, f"{s}. {title}", ttl)
                    try:
                        b = self.images("png", [it], **(self._opts() | dict(dpi=150)))[0][1]
                        sh.insert_image(2, 0, "f.png", dict(image_data=io.BytesIO(b), description=title))
                    except Exception:
                        sh.write(2, 0, "The picture needs Google Chrome or Microsoft Edge on the computer that runs the app.", sub)
                else:
                    _, title, d, _, dig, nums = it
                    extra = title.startswith("Numbers:") or bool(self._line(it))
                    s = "Summary" if self._line(it) else f"Numbers {n0 + n - 1}" if extra else f"Table {n0 + n}"
                    k = 1
                    while s in wb.sheetnames:
                        k += 1
                        s = s.split(" (")[0] + f" ({k})"
                    n += not extra
                    sh = wb.add_worksheet(s)
                    sh.hide_gridlines(2)
                    sh.write(0, 0, title if extra else f"{s}. {title}", ttl)
                    q, wd = 2, {}
                    for part in ([d, nums] if nums is not None else [d]):
                        K = kinds(part)
                        for c, col in enumerate(part.columns):
                            sh.write(q, c, str(col), F(bold=True, top=2, bottom=1, text_wrap=True, valign="vcenter", align="left" if c == 0 else "center"))
                            wd[c] = max(wd.get(c, 0), min(18, len(str(col))))
                        for i, row in enumerate(part.itertuples(index=False)):
                            for c, v in enumerate(row):
                                g = dict(align="left" if c == 0 else "center") | (dict(bottom=2) if i == len(part) - 1 else {})
                                if isinstance(v, (float, np.floating)):
                                    v = float(v)
                                    a = abs(v)
                                    if not np.isfinite(v):
                                        sh.write_string(q + 1 + i, c, "–", F(**g))
                                        continue
                                    p = '[<0.0005]"<0.001";0.000' if K[c] == "p" else "0.0" if K[c] == "%" else "General" if K[c] == "g" else "0.00E+00" if a and (a >= 1e7 or a < .5 * 10. ** -dig) else "0." + "0" * dig if dig else "0"
                                    sh.write_number(q + 1 + i, c, v, F(num_format=p, **g))
                                    wd[c] = max(wd[c], 10)
                                elif isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)):
                                    sh.write_number(q + 1 + i, c, int(v), F(**g))
                                else:
                                    v = "" if v is None else cell(v)
                                    sh.write_string(q + 1 + i, c, v, F(**g))
                                    wd[c] = max(wd[c], min(50 if c == 0 else 34, len(v)))
                        q += len(part) + 2
                        if part is d and self._note(it):
                            sh.merge_range(q - 1, 0, q - 1, max(5, d.shape[1] - 1), "Note: " + self._note(it), sub)
                            sh.set_row(q - 1, 14 * (1 + len(self._note(it)) // 95))
                            q += 1
                    for c, a in wd.items():
                        sh.set_column(c, c, a + 3)
                    sh.freeze_panes(3, 1)
                    sh.fit_to_pages(1, 0)
                    if d.shape[1] > 7:
                        sh.set_landscape()
                if not one:
                    r += 1
                    idx.write_url(r, 0, f"internal:'{s}'!A1", lnk, s)
                    idx.write(r, 1, title, F())
            if not wb.worksheets():
                wb.add_worksheet("Empty")
        return bio.getvalue()

    def _figdata(self, it):
        """Excel file with the numbers drawn in one figure."""
        T = [("table", n, d, "", 4, None) for n, d in _numbers(it[2])]
        bio = io.BytesIO()
        with pd.ExcelWriter(bio, engine="xlsxwriter", engine_kwargs=dict(options=dict(nan_inf_to_errors=False, remove_timezone=True))) as w:
            wb = w.book
            sh = wb.add_worksheet("Data")
            b, h, dt = wb.add_format(dict(bold=True)), wb.add_format(dict(bold=True, bottom=1, align="center")), wb.add_format(dict(num_format="yyyy-mm-dd"))
            sh.write(0, 0, it[1], b)
            c = 0
            for _, n, d, *_ in T:
                sh.write(2, c, n, b)
                for j, k in enumerate(d.columns):
                    sh.write(3, c + j, str(k), h)
                    for i, v in enumerate(d.iloc[:, j]):
                        if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)) or v is pd.NaT:
                            continue
                        if isinstance(v, (int, float, np.number)):
                            sh.write_number(4 + i, c + j, float(v))
                        elif isinstance(v, (np.datetime64, date, pd.Timestamp)):
                            sh.write_datetime(4 + i, c + j, pd.Timestamp(v).to_pydatetime(), dt)
                        else:
                            sh.write_string(4 + i, c + j, str(v))
                c += d.shape[1] + 1
            sh.set_column(0, max(c, 1), 13)
            sh.freeze_panes(4, 0)
        return bio.getvalue()

    # ----------------------------------------------------------------- LaTeX
    def latex(self, items=None):
        items = self.items if items is None else items
        out = [f"% {self.title}. {self.APP}, developed by {DEV}", "% Needs \\usepackage{booktabs,longtable,graphicx,amsmath}. Wide tables shrink to the width of the page.", ""]
        n0, m, fl = int(self._o("f8", 1)), 0, 0
        if self._o("f7", 1) != 1:
            out += [r"\setcounter{table}{%d}" % (int(self._o("f7", 1)) - 1), ""]
        for it in items:
            if self._line(it):
                out += [_tex(self._line(it)), ""]
                continue
            fl += it[0] != "note"
            if fl > 12:                         # LaTeX holds a limited number of waiting tables and figures
                out += [r"\clearpage", ""]
                fl = 1
            if it[0] == "table" and not it[1].startswith("Numbers:"):
                _, title, d, _, dig, _ = it
                note = self._note(it)
                body = [" & ".join(_tex(v) for v in r) + r" \\" for r in self._text(d, dig)]
                head = " & ".join(_tex(c) for c in d.columns) + r" \\"
                al = "l" + "c" * (d.shape[1] - 1)
                lab = r"\label{tab:%s}" % (_ascii(title, 40).lower().replace("_", "-") or "table")
                if len(d) > 40:
                    out += [r"\begin{longtable}{%s}" % al, r"\caption{%s}%s \\" % (_tex(title), lab), r"\toprule", head, r"\midrule", r"\endfirsthead", r"\toprule", head, r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"] + body + [r"\end{longtable}"]
                    out += ([r"{\footnotesize Note: %s\par}" % _tex(note)] if note else []) + [""]
                else:
                    rows = self._text(d, dig)
                    wide = sum(max([len(str(c))] + [len(r[j]) for r in rows]) + 2 for j, c in enumerate(d.columns)) > 88
                    out += [r"\begin{table}[htbp]\centering", r"\caption{%s}%s\smallskip" % (_tex(title), lab)] + ([r"\resizebox{\textwidth}{!}{%"] if wide else []) + [r"\begin{tabular}{%s}" % al, r"\toprule", head, r"\midrule"] + body + [r"\bottomrule", r"\end{tabular}" + ("}" if wide else "")]
                    out += ([r"\par\smallskip\begin{minipage}{\textwidth}\footnotesize Note: " + _tex(note) + r"\end{minipage}"] if note else []) + [r"\end{table}", ""]
            elif it[0] == "fig" and len(items) > 1:
                nm = f"Figure_{n0 + m:02d}_{_ascii(it[1])}".rstrip("_")
                m += 1
                out += [r"\begin{figure}[htbp]\centering", r"% The file is in the zip archive of the figures.", r"\includegraphics[width=\textwidth]{pdf/%s.pdf}" % nm, r"\caption{%s}\label{fig:%s}" % (_tex(it[1]), (_ascii(it[1], 40).lower().replace("_", "-") or "figure"))] + ([r"\par\footnotesize Note: " + _tex(it[3])] if it[3] else []) + [r"\end{figure}", ""]
        return "\n".join(out).encode()

    # ------------------------------------------------------------------ Word
    def word(self, items=None, title=True):
        """Tables with three rules and figures in the order of the page, with captions that Word can number and list."""
        from docx import Document
        from docx.enum.section import WD_ORIENT, WD_SECTION
        from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Cm, Pt, RGBColor
        items = self.items if items is None else items
        k = self._opts()
        D = Document()
        L = []
        for n in ("Normal", "Caption", "Heading 1", "Heading 1 Char"):
            s = next((a for a in D.styles if a.name == n), None)
            if s is not None:
                s.font.name, s.font.color.rgb = k["font"], RGBColor(0, 0, 0)
                L.append(s.element.get_or_add_rPr().get_or_add_rFonts())
        for f in L + list(D.styles.element.iter(qn("w:docDefaults")).__next__().iter(qn("w:rFonts"))):
            for a in ("ascii", "hAnsi", "eastAsia", "cs"):
                f.set(qn("w:" + a), k["font"])
            for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
                f.attrib.pop(qn("w:" + a), None)
        D.styles["Normal"].font.size, D.styles["Heading 1"].font.size = Pt(12), Pt(14)
        c = D.styles["Caption"]
        c.font.size, c.font.bold, c.font.italic = Pt(11), False, False
        x = D.sections[0]
        x.page_width, x.page_height = Cm(21), Cm(29.7)
        x.left_margin = x.right_margin = x.top_margin = x.bottom_margin = Cm(2)
        turned = False

        def turn(on):
            nonlocal turned
            if on != turned:
                x = D.add_section(WD_SECTION.NEW_PAGE)
                x.orientation = WD_ORIENT.LANDSCAPE if on else WD_ORIENT.PORTRAIT
                x.page_width, x.page_height = (Cm(29.7), Cm(21)) if on else (Cm(21), Cm(29.7))
                turned = on

        def field(p, code, shown):
            for t, v in (("begin", None), (None, code), ("separate", None), ("text", shown), ("end", None)):
                r = p.add_run()
                r.bold = True
                if t == "text":
                    r.text = v
                    continue
                e = OxmlElement("w:instrText" if t is None else "w:fldChar")
                if t is None:
                    e.set(qn("xml:space"), "preserve")
                    e.text = v
                else:
                    e.set(qn("w:fldCharType"), t)
                r._r.append(e)

        def caption(kind, n, n0, text, above):
            p = D.add_paragraph(style="Caption")
            p.paragraph_format.keep_with_next, p.paragraph_format.space_before, p.paragraph_format.space_after = above, Pt(12 if above else 4), Pt(4)
            p.add_run(kind + " ").bold = True
            field(p, f" SEQ {kind} \\* ARABIC" + (f" \\r {n0}" if n == n0 else "") + " ", str(n))
            p.add_run(". ").bold = True
            p.add_run(text)

        def small(text, after=10):
            p = D.add_paragraph()
            p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(3), Pt(after)
            p.alignment = AL.JUSTIFY
            a = p.add_run("Note: ")
            a.italic, a.font.size = True, Pt(9)
            p.add_run(text).font.size = Pt(9)

        def rule(cc, **sides):
            t = cc._tc.get_or_add_tcPr()
            b = OxmlElement("w:tcBorders")
            for s, z in sides.items():
                e = OxmlElement("w:" + s)
                for a, v in (("val", "single"), ("sz", str(z)), ("space", "0"), ("color", "000000")):
                    e.set(qn("w:" + a), v)
                b.append(e)
            t.append(b)
        if title:
            D.add_heading(self.title, 1)
            p = D.add_paragraph()
            p.add_run("; ".join(f"{a}: {v}" for a, v in self.meta.items()) + ".").font.size = Pt(10)
        n0, m0 = int(self._o("f7", 1)), int(self._o("f8", 1))
        n, m = n0, m0
        for it in items:
            if self._line(it):
                D.add_paragraph(self._line(it)).alignment = AL.JUSTIFY
            elif it[0] == "table" and not it[1].startswith("Numbers:"):
                _, head, d, _, dig, _ = it
                nc = d.shape[1]
                cut = d.head(80)
                T = [[str(a) for a in d.columns]] + self._text(cut, dig)
                need = [max([min(len(r[j]), 24 if j else 34) for r in T[1:]] + [max(map(len, T[0][j].split() or [""])), 4]) for j in range(nc)]
                wide = sum(need) + 2 * nc > 118
                turn(wide)
                room = 25.7 if wide else 17.
                size = next((z for z in (10, 9, 8, 7) if (sum(need) + 1.6 * nc) * z * .0185 <= room), 6.5)
                caption("Table", n, n0, head, True)
                n += 1
                t = D.add_table(len(T), nc)
                t.autofit = True
                w = t._tbl.tblPr.find(qn("w:tblW"))
                if w is None:
                    w = OxmlElement("w:tblW")
                    t._tbl.tblPr.append(w)
                w.set(qn("w:type"), "pct")
                w.set(qn("w:w"), "5000")
                e = OxmlElement("w:tblCellMar")
                for s in ("left", "right"):
                    q = OxmlElement("w:" + s)
                    q.set(qn("w:w"), "50")
                    q.set(qn("w:type"), "dxa")
                    e.append(q)
                t._tbl.tblPr.append(e)
                for j, a in enumerate(need):
                    t.columns[j].width = Cm(room * (a + 1.6) / (sum(need) + 1.6 * nc))
                for i, (row, r) in enumerate(zip(t.rows, T)):
                    q = row._tr.get_or_add_trPr()
                    q.append(OxmlElement("w:cantSplit"))
                    if i == 0:
                        q.append(OxmlElement("w:tblHeader"))
                    for j, (cc, v) in enumerate(zip(row.cells, r)):
                        cc.width = t.columns[j].width
                        p = cc.paragraphs[0]
                        p.paragraph_format.space_after = p.paragraph_format.space_before = Pt(1)
                        p.paragraph_format.keep_with_next = len(T) <= 30 and (i < len(T) - 1 or bool(self._note(it)))
                        p.alignment = AL.LEFT if j == 0 else AL.CENTER
                        a = p.add_run(v)
                        a.font.size, a.bold = Pt(size), i == 0
                        if i == 0:
                            rule(cc, top=12, bottom=6)
                        elif i == len(T) - 1:
                            rule(cc, bottom=12)
                x = " ".join(filter(None, [self._note(it), f"First 80 of {len(d)} rows; the Excel file has all of them." if len(d) > 80 else ""]))
                if x:
                    small(x)
                else:
                    D.add_paragraph().paragraph_format.space_after = Pt(2)
            elif it[0] == "fig":
                turn(False)
                try:
                    b = self.images("png", [it], **k)[0][1]
                except Exception:
                    b = None
                if b:
                    from PIL import Image
                    z = Image.open(io.BytesIO(b)).size
                    wd = min(17., k["cm"], 22. * z[0] / z[1])
                    D.add_picture(io.BytesIO(b), width=Cm(wd))
                    p = D.paragraphs[-1]
                    p.alignment, p.paragraph_format.keep_with_next, p.paragraph_format.space_before = AL.CENTER, True, Pt(10)
                else:
                    D.add_paragraph("[Insert the figure here. Image files need Google Chrome or Microsoft Edge on the computer that runs the app; the camera button of the figure works without them.]")
                caption("Figure", m, m0, it[1], False)
                m += 1
                if it[3]:
                    small(it[3])
            elif it[0] == "note":
                p = D.add_paragraph(it[1])
                p.alignment = AL.JUSTIFY
        C = D.settings.element.find(qn("w:compat"))
        if C is None:
            C = OxmlElement("w:compat")
            D.settings.element.append(C)
        for e in list(C):
            C.remove(e)
        e = OxmlElement("w:compatSetting")
        for a, v in (("name", "compatibilityMode"), ("uri", "http://schemas.microsoft.com/office/word"), ("val", "15")):
            e.set(qn("w:" + a), v)
        C.append(e)
        D.core_properties.title, D.core_properties.author, D.core_properties.comments = self.title, "", f"{self.APP}, developed by {DEV}"
        bio = io.BytesIO()
        D.save(bio)
        return bio.getvalue()

    # ------------------------------------------------------------ on the page
    def _dl(self, c, label, fn, name, key, icon=None, main=False, help=None):
        c.download_button(label, fn, name, key=self.key + key, width="stretch", type="primary" if main else "secondary", icon=icon, on_click="ignore", help=help)

    def save(self, kind):
        """The small button under the last table or figure."""
        it = next(i for i in reversed(self.items) if i[0] == kind and not (kind == "table" and i[1].startswith("Numbers:")))
        self._n = getattr(self, "_n", 0) + 1
        k, t = f"_s{self._n}", it[1]
        self._read()
        table = it[0] == "table"
        with st.popover("Save this table" if table else "Save this figure", type="tertiary", icon=":material/download:", key=f"{self.key}{k}_p"):
            if table:
                c = st.columns(3)
                self._dl(c[0], "Word", lambda: self.word([it], False), self._name("docx", t), k + "w", main=True)
                self._dl(c[1], "Excel", lambda: self.excel([it]), self._name("xlsx", t), k + "x")
                self._dl(c[2], "LaTeX", lambda: self.latex([it]), self._name("tex", t), k + "l")
            else:
                c = st.columns(3) + st.columns(3)
                self._dl(c[0], "PNG", lambda: self._image(it[2], "png", **self._opts()), self._name("png", t), k + "a", main=True)
                self._dl(c[1], "TIFF", lambda: self._image(it[2], "tiff", **self._opts()), self._name("tiff", t), k + "b")
                self._dl(c[2], "PDF", lambda: self._image(it[2], "pdf", **self._opts()), self._name("pdf", t), k + "c")
                self._dl(c[3], "SVG", lambda: self._image(it[2], "svg", **self._opts()), self._name("svg", t), k + "d")
                self._dl(c[4], "Word", lambda: self.word([it], False), self._name("docx", t), k + "e")
                self._dl(c[5], "Numbers", lambda: self._figdata(it), self._name("xlsx", t + " numbers"), k + "f", help="Excel file with the points of the figure, to draw it again in another program.")
                st.caption("Width, resolution, font and text size: Options, at the top of the results.")

    def _bar(self, k):
        nf = sum(i[0] == "fig" for i in self.items)
        c = st.columns(5)
        self._dl(c[0], "Word", lambda: self.word(self._now), self._name("docx"), k + "w", ":material/description:", True, "Tables and figures in the order of the page, numbered, with notes.")
        self._dl(c[1], "Excel", lambda: self.excel(self._now, self._xf), self._name("xlsx"), k + "x", ":material/table_view:", True, "One sheet for each table and each figure.")
        if nf:
            self._dl(c[2], "Figures", lambda: self.zipped(self._fm, self._now, **self._ops), self._name("zip", self.title + " figures"), k + "z", ":material/image:", True, "All figures as image files, with a list of captions.")
        self._dl(c[3], "LaTeX", lambda: self.latex(self._now), self._name("tex"), k + "l", ":material/function:")
        self._dl(c[4], "Web page", self.web, self._name("html"), k + "h", ":material/language:", help="Keeps the figures interactive.")

    def _panel(self, T, F):
        """The bar with its options. It runs as a fragment, so a new option does not compute the page again."""
        k = self.key
        with st.container(border=True, key=f"{k}_export"):
            c = st.columns([4, 1], vertical_alignment="center")
            c[0].markdown(f"**:material/download: Save the results for your article** · {len(T)} table{'s' * (len(T) != 1)}, {len(F)} figure{'s' * (len(F) != 1)}")
            with c[1].popover("Options", icon=":material/tune:", width="stretch"):
                st.multiselect("Leave out", list(dict.fromkeys(self._label(i) for i in T + F)), key=k + "f6", placeholder="Nothing: save everything", help="These tables and figures stay on the page but are not saved.")
                q = st.columns(2)
                q[0].number_input("First table number", 1, 99, 1, key=k + "f7")
                q[1].number_input("First figure number", 1, 99, 1, key=k + "f8")
                q[0].selectbox("Font", FONTS, key=k + "f4")
                q[1].number_input("Text size in figures, pt", 6, 16, 10, key=k + "f5")
                q[0].number_input("Width of the figures, cm", 6., 40., 17., .5, key=k + "f2", help="Most journals: about 8.5 cm for one column and 17 cm for two.")
                q[1].selectbox("Resolution, dpi", [300, 600, 150], key=k + "f3")
                st.multiselect("Image files in the zip archive", ["png", "tiff", "pdf", "svg"], ["png", "pdf"], format_func=str.upper, key=k + "f1")
                st.toggle("Figures in the Excel file", True, key=k + "f9")
            self._read()
            self._now, self._ops, self._fm, self._xf = self._kept(), self._opts(), self._o("f1", ["png", "pdf"]) or ["png"], self._o("f9", True)
            self._bar("_t")
            st.caption("A file with many figures takes a little time after the click. Every table and figure also has its own button under it.")

    def export(self):
        """The export panel, at the head of the results and again at the end of the page."""
        T, F = ([i for i in self.items if i[0] == a and not i[1].startswith("Numbers:") and not self._line(i)] for a in ("table", "fig"))
        if not T and not F:
            return
        with self.top:
            st.fragment(self._panel)(T, F)
        with st.container(border=True, key=f"{self.key}_export2"):
            st.markdown("**:material/download: Save the results for your article**")
            self._bar("_b")
