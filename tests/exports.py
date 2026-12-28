"""Builds every file of the export panel for the results of a page and checks what is inside. Usage: python tests/exports.py [real] key[:opt=val] ...
real: draws the image files too (slow); without it a small picture stands for each figure."""
import io, os, re, sys, time, traceback, zipfile
REAL = "real" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "real"]
sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pages as pg                       # noqa: E402  (also moves to the folder of the app)
from ui import export as ex              # noqa: E402
from openpyxl import load_workbook       # noqa: E402
from docx import Document                # noqa: E402

GOT = []
old = ex.Export.export


def keep(self):
    old(self)
    GOT.append(self)


ex.Export.export = keep
if not REAL:
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (60, 40), "white").save(b, "PNG")
    ex.Export._image = lambda self, f, fmt="png", **k: b.getvalue()


def check(spec):
    GOT.clear()
    pg.test(spec)
    if not GOT:
        print("NOFILE", spec, flush=True)
        return
    R, bad, t0 = GOT[-1], [], time.time()
    T = [i for i in R.items if i[0] == "table"]
    F = [i for i in R.items if i[0] == "fig"]
    P = [i for i in T if not i[1].startswith("Numbers:") and not R._line(i)]
    w = R.word()
    D = Document(io.BytesIO(w))
    caps = [p.text for p in D.paragraphs if p.style.name == "Caption"]
    if len(D.tables) != len(P) or len(caps) != len(P) + len(F) or len(D.inline_shapes) != len(F):
        bad.append(f"Word: {len(D.tables)}/{len(P)} tables, {len(D.inline_shapes)}/{len(F)} pictures, {len(caps)} captions")
    x = R.excel(figures=True)
    B = load_workbook(io.BytesIO(x))
    if len(B.sheetnames) != 1 + len(T) + len(F):
        bad.append(f"Excel: {len(B.sheetnames)} sheets for {len(T)} tables and {len(F)} figures")
    l = R.latex().decode()
    n = l.count(r"\begin{table}") + l.count(r"\begin{longtable}")
    if n != len(P) or l.count("{") != l.count("}"):
        bad.append(f"LaTeX: {n}/{len(P)} tables, braces {l.count('{')}/{l.count('}')}")
    odd = sorted(set(re.findall(r"[^\x00-\x7f]", l)))
    z = zipfile.ZipFile(io.BytesIO(R.zipped(["png"], **R._opts())))
    if len([a for a in z.namelist() if a.endswith(".png")]) != len(F):
        bad.append("zip: " + ", ".join(z.namelist())[:200])
    R.web()
    for i in F:
        if not ex._numbers(i[2]):
            bad.append("no numbers in " + i[1])
        R._figdata(i)
    for i in T:
        R.word([i], False), R.excel([i]), R.latex([i])
    print(("FAIL " if bad else "files") + f" {spec} {len(P)} tables, {len(F)} figures, Word {len(w) / 1e6:.1f} MB, Excel {len(x) / 1e6:.1f} MB, {time.time() - t0:.1f}s" + (" other characters " + "".join(odd) if odd else ""), *bad, sep="\n   " if bad else "", flush=True)


for a in ARGS:
    try:
        check(a)
    except Exception:
        print("FAIL", a, traceback.format_exc()[-1200:], flush=True)
