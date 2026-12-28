"""Runs pages with the simulated example of their family. Usage: python tests/pages.py key[:opt=val;opt=val] ...
The environment variable PANEL names another csv file with the same columns."""
import os, re, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(sys.path[0])
from streamlit.testing.v1 import AppTest


def script(key, opt):
    import streamlit as st, pandas as pd
    from ui import data as dt
    from views.registry import FAMILY, GROUPS
    M = {k: f for _, m in GROUPS for k, f, *_ in m}
    s = st.session_state
    if "panel" not in s:
        d = pd.read_csv(__import__("os").environ.get("PANEL") or "sample_data/demo_" + {"static": "firms", "ardl": "growth", "quantile": "emissions", "var": "macro", "before": "firms"}[FAMILY[key]] + ".csv")
        s["panel"] = dt.Panel(d, d.columns[0], d.columns[1])
        s["file"], s["sample_sig"], s["pages"] = "Simulated example", (1,), {}
    from streamlit.delta_generator import DeltaGenerator
    st.page_link = lambda *a, **k: None
    DeltaGenerator.page_link = lambda *a, **k: None
    if "pages" not in s or not s["pages"]:
        class _D(dict):
            def __missing__(self, k): return k
        s["pages"] = _D()
    M[key]()


sys.argv = [a for a in sys.argv]
from engine import unitroot as _ur
ALL = {"unitroottests": list(_ur.ALL)}


def test(spec):
    key, _, o = spec.partition(":")
    t0 = time.time()
    at = AppTest.from_function(script, args=(key, o), default_timeout=170)
    at.run()
    msg = [f"open: {e.message[:300]}\n{''.join(e.stack_trace[-4:])[-700:]}" for e in at.exception]
    W = lambda: {w.key: w for g in ("selectbox", "multiselect", "number_input", "toggle", "text_input", "checkbox", "button_group", "slider") for w in at.get(g) if getattr(w, "key", None)}
    if not msg:
        for a in filter(None, o.split(";")):
            k, v = a.split("=", 1)
            m = [w for n, w in W().items() if re.fullmatch(rf"[a-z0-9]+_{k}_0", n)]
            if not m:
                msg.append(f"no option {k}; have {[n for n in W()]}")
                break
            w = m[0]
            try:
                w.set_value(ALL[key + k] if v == "ALL" else eval(v) if v[:1] in ".[('\"-0123456789TF" else v)
                at.run()
            except Exception as e:
                msg.append(f"set {a}: {type(e).__name__} {e}")
            msg += [f"after {a}: {e.message[:300]}\n{''.join(e.stack_trace[-4:])[-700:]}" for e in at.exception]
    if not msg:
        b = [b for b in at.button if b.key and "run" in b.key] or list(at.button)
        if b:                                   # the pages that describe the data have no button
            b[0].click()
            at.run()
        msg += [f"run: {e.message[:400]}\n{''.join(e.stack_trace[-5:])[-900:]}" for e in at.exception]
    er = [e.value for e in at.error]
    wa = [w.value[:160] for w in at.warning]
    tabs = len(at.dataframe) + len(at.get("table"))
    print(("FAIL " if msg or er else "ok   ") + f"{spec} {time.time() - t0:.1f}s tables {tabs or len(at.get('arrow_data_frame')) or sum('<table' in str(getattr(h, 'proto', h)) for h in at.get('html'))} figures {len(at.get('plotly_chart'))}" + (f"\n   errors {er}" if er else "") + (f"\n   warnings {wa}" if wa else "") + "".join("\n   " + m for m in msg), flush=True)


for a in sys.argv[1:]:
    try:
        test(a)
    except Exception:
        print("FAIL", a, traceback.format_exc()[-900:], flush=True)
