"""Panel Studio: static, dynamic, ARDL, quantile and VAR models for panel data in the browser.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
Run with:  streamlit run app.py
"""
import base64
from pathlib import Path
import streamlit as st
from ui import plots
from ui.colors import SCALES, STYLES, resolve_colorscale
from ui.report import DEV, GIT, MAIL, TABCSS
from views import start
from views.registry import FAMILIES, FAMILY, GROUPS


@st.cache_resource(show_spinner=False)
def _threads():
    """One thread for linear algebra: the matrices are small, and several threads make the samplers slower."""
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(1)
    except ImportError:
        return None


st.set_page_config("Panel Studio | Dr Merwan Roudane", ":sun_with_face:", "wide")
_threads()
ART = base64.b64encode((Path(__file__).parent / "ui" / "paths.svg").read_bytes()).decode()
st.html("<style>" + TABCSS + """
.block-container{padding-top:3.2rem;max-width:1320px}
.pv-head{background:linear-gradient(100deg,#FFE08A 0%,#FFD06A 45%,#FFB85C 100%);border-radius:16px;padding:20px 26px;margin-bottom:6px;color:#4A2C00}
.pv-head h1{font-size:1.75rem;margin:0;padding:0;color:#4A2C00;line-height:1.25}.pv-head p{margin:.35rem 0 .3rem;max-width:80ch;line-height:1.5}.pv-ref{font-size:.86rem}.pv-ref a,.pv-hero a{color:#7A3300;text-decoration:underline}.pv-ref code{background:#fff6;color:#4A2C00;padding:1px 6px;border-radius:5px}
.pv-hero{position:relative;background:linear-gradient(100deg,#FFF9E6 0%,#FFF0BF 48%,#FFDFA0 78%,#FFCFA0 100%);border:1px solid #F6DFA4;border-radius:20px;padding:44px 38px;color:#3B2300;overflow:hidden}.pv-hero>div{max-width:min(46%,30rem)}
.pv-hero::after{content:"";position:absolute;top:0;right:0;bottom:0;width:51%;background:url("data:image/svg+xml;base64,""" + ART + """") right center/contain no-repeat}
@media(max-width:1100px){.pv-hero{padding:180px 28px 30px}.pv-hero>div{max-width:none}.pv-hero::after{width:100%;bottom:auto;height:170px}}
.pv-hero h1{font-size:2.6rem;margin:0;padding:0;color:#432600;line-height:1.15}.pv-hero p{font-size:1.12rem;max-width:58ch;margin:.7rem 0 1.1rem;line-height:1.55}.pv-by{font-size:1.02rem;color:#8F3600}
.pv-steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:6px 0 4px}.pv-steps div{background:#fff;border:1px solid #F0DCA6;border-radius:12px;padding:14px 16px}.pv-steps b{display:block;color:#A84A00;margin-bottom:4px}.pv-steps span{font-size:.93rem;line-height:1.45;display:block}
.pv-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin:4px 0 8px}.pv-card{background:#fff;border:1px solid #F0DCA6;border-radius:12px;padding:10px 14px}.pv-card span{display:block;font-size:.82rem;color:#6f624c}.pv-card b{font-size:1.12rem;color:#3A2E1C;overflow-wrap:anywhere}
.pv-dev{display:flex;gap:18px;align-items:center;background:#fff;border:1px solid #F0DCA6;border-radius:16px;padding:18px 22px}.pv-dev h3{margin:0;padding:0;font-size:1.25rem}.pv-dev p{margin:.25rem 0}.pv-ini{flex:none;width:62px;height:62px;border-radius:50%;background:linear-gradient(135deg,#FFD35C,#FF9D4A);display:grid;place-items:center;font-weight:700;font-size:1.3rem;color:#4A2C00}
.pv-side{background:#fff;border:1px solid #F0DCA6;border-radius:12px;padding:10px 14px;font-size:.88rem;line-height:1.5}.pv-side b{font-size:.98rem}.pv-side a{color:#A84A00}
.pv-scale{height:12px;border-radius:6px;margin:-4px 0 8px}
[data-testid="stPageLink"] p,[data-testid="stPageLink"] span{white-space:normal!important;overflow:visible!important;text-overflow:clip!important}
.pv-brand{white-space:pre;padding:12px 16px;border-radius:12px;background:linear-gradient(105deg,#FFD35C,#FFAE4D);color:#432600;font-weight:650;line-height:1.5}
[data-testid="stSidebar"] [data-testid="stPageLink"] a{padding:.22rem .5rem}[data-testid="stSidebar"] [data-testid="stPageLink"] p{font-size:.92rem;line-height:1.3}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.35rem}.pv-group{font-size:.8rem;font-weight:650;color:#8F3600;padding:.55rem .5rem .1rem}
[data-testid="stToggle"] p,[data-testid="stCheckbox"] p,[data-testid="stWidgetLabel"] p{white-space:normal!important;overflow:visible!important}
[class*="st-key-opt_"],[class*="st-key-card_"],[class*="_export"]{background:#fff}
</style>""")

A = lambda f, t, i, k, **o: st.Page(f, title=t, icon=f":material/{i}:", url_path=k, **o)
pages = {"home": A(start.page_home, "Home", "wb_sunny", "home", default=True), "data": A(start.page_data, "Data", "upload_file", "data"), "about": A(start.page_about, "Methods and references", "menu_book", "about")}
pages |= {k: A(f, t, i, u) for _, m in GROUPS for k, f, t, i, u, _ in m}
st.session_state["pages"] = pages
nav = st.navigation(list(pages.values()), position="hidden")


def menu():
    """The pages of one family at a time. The family follows the page that is open; choosing another one shows its pages."""
    ss = st.session_state
    here = next((k for k, p in pages.items() if p == nav), "home")
    if ss.get("at") != here:
        ss["at"] = here
        if here in FAMILY:
            ss["fam"] = FAMILY[here]
    st.html("<div class='pv-brand'>Panel Studio\nDr Merwan Roudane</div>")
    for k in ("home", "data", "about"):
        st.page_link(pages[k])
    N = {f: (t, i) for f, t, i, *_ in FAMILIES}
    ss.setdefault("fam", "before")
    f = st.selectbox("Family", list(N), format_func=lambda k: N[k][0], key="fam")
    for g, m in next(G for k, *_, G in FAMILIES if k == f):
        st.html(f"<div class='pv-group'>{g}</div>")
        for k, *_ in m:
            st.page_link(pages[k])


with st.sidebar:
    menu()
    with st.expander("Figure style", icon=":material/palette:"):
        plots.S["style"] = st.selectbox("Lines and bands", list(STYLES), key="fs1")
        plots.S["scale"] = st.selectbox("Colour map", list(SCALES), key="fs2", help="Used by the heat maps.")
        st.html("<div class='pv-scale' style='background:linear-gradient(90deg,%s)'></div>" % ",".join(c for _, c in resolve_colorscale(plots.S["scale"], 12)))
        plots.S["size"] = st.slider("Text size on screen", 10, 20, 13, key="fs3")
    use = st.empty()
    st.html(f"<div class='pv-side'>Developed by<br><b>{DEV}</b><br><a href='mailto:{MAIL}'>{MAIL}</a><br><a href='{GIT}' target='_blank'>github.com/merwanroudane</a></div>")
try:
    nav.run()
finally:                                                    # after the page, so that a file that was just loaded is named at once
    p = st.session_state.get("panel")
    use.caption(f"Data in use: {st.session_state['file']}, {p.df._id.nunique()} units" if p is not None else "No data loaded yet")
