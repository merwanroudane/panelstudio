"""Loads the example of each family (or uploads a file), runs pages, opens every tab, reports tables that are cut off and saves the exports.
Usage: python tests/tabs.py folder [FILE] key[+files] ...   (the app must run on port 8623)"""
import os, re, sys, time
from playwright.sync_api import sync_playwright
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from views.registry import FAMILIES, FAMILY, GROUPS
out, pages = sys.argv[1], sys.argv[2:]
src = pages.pop(0) if "." in pages[0] else "example"
NAME, TITLE, URL = {f[0]: f[1] for f in FAMILIES}, {e[0]: e[2] for _, g in GROUPS for e in g}, {e[0]: e[4] for _, g in GROUPS for e in g}
EXAMPLE = {"before": "Firms", "static": "Firms", "ardl": "Growth", "quantile": "Emissions", "var": "Macro"}
DIRECT = ("every-unit", "all-units", "within-between", "correlations", "heterogeneity")
pages.sort(key=lambda a: EXAMPLE[FAMILY[a.split("+")[0]]])
os.makedirs(out, exist_ok=True)
with sync_playwright() as pw:
    b = pw.chromium.launch(channel="msedge")
    g = b.new_context(viewport=dict(width=1360, height=1300), accept_downloads=True).new_page()
    err = []
    g.on("pageerror", lambda e: err.append(str(e)[:200]))

    def idle():
        g.wait_for_timeout(500)
        for _ in range(300):
            if not g.locator("[data-testid=stStatusWidget], [data-testid=stProgress], [data-testid=stSpinner]").count():
                break
            g.wait_for_timeout(200)
        g.wait_for_timeout(500)

    def bad(w):
        for e in g.locator("[data-testid=stException], [data-testid=stAlertContentError]").all():
            if e.is_visible():
                print("  PROBLEM", w, e.inner_text()[:300], flush=True)
    g.goto("http://localhost:8623/data")
    g.get_by_role("button", name="Load the example").wait_for(timeout=40000)
    if src == "example":
        pass
    else:
        g.locator("input[type=file]").set_input_files(src)
        g.locator(".pv-cards").first.wait_for(timeout=40000)

    def pick(label, value):
        """Chooses a value in a select box."""
        for k in range(4):              # a rerun of the page can close the list again
            idle()
            try:
                g.locator("[data-testid=stSelectbox]", has_text=label).locator("[data-baseweb=select], [role=combobox], input").first.click(timeout=8000)
                g.get_by_role("option", name=re.compile("^" + re.escape(value))).first.click(timeout=5000)
                break
            except Exception:
                if k == 3:
                    raise
                g.keyboard.press("Escape")
        idle()
    now = None
    for a in pages:
        p, f = a.split("+")[0], "+" in a
        t0 = time.time()
        side = g.locator("[data-testid=stSidebar]")
        if src == "example" and now != EXAMPLE[FAMILY[p]]:
            now = EXAMPLE[FAMILY[p]]
            side.get_by_text("Data", exact=True).click()
            g.wait_for_url("**/data")
            pick("Take an example", now)
            g.get_by_role("button", name="Load the example").click()
            idle()
            g.locator(".pv-cards").first.wait_for(timeout=40000)
            idle(); bad("data")
        pick("Family", NAME[FAMILY[p]])
        side.locator("a", has=g.get_by_text(TITLE[p], exact=True)).first.click()
        g.wait_for_url("**/" + URL[p])
        q = g.locator("[data-testid=stMain] button[kind=primary]").first
        if URL[p] not in DIRECT:        # these pages show their results at once
            q.wait_for(timeout=30000)
            idle()
            q.click()
        try:
            g.get_by_text("Save the results for your article").first.wait_for(timeout=50000)
        except Exception:
            print("  NO RESULT", p)
        idle(); bad(p)
        tabs = g.locator("[data-testid=stMain] [role=tab]")
        n = tabs.count()
        for i in range(max(n, 1)):      # a page without tabs is checked once
            if n:
                tabs.nth(i).click()
            g.wait_for_timeout(500)
            h = g.locator("[data-testid=stMain]").evaluate("e=>e.scrollHeight")
            g.set_viewport_size(dict(width=1360, height=min(max(h, 900), 9000 if URL[p] in DIRECT else 3600)))
            g.wait_for_timeout(500)
            bad(f"{p} tab {i}")
            for w in g.locator(".pv-tab").evaluate_all("L=>L.filter(e=>e.offsetParent&&e.scrollWidth>e.clientWidth+2).map(e=>(e.scrollWidth-e.clientWidth)+' px: '+[...e.querySelectorAll('th')].map(t=>t.innerText).join(' | ').slice(0,200))"):
                print(f"  CUT {p} tab {i}", w, flush=True)
            g.screenshot(path=f"{out}/{p}_{i}.png")
            g.set_viewport_size(dict(width=1360, height=1300))
        for w in ("Word", "Excel", "Figures", "LaTeX", "Web page") if f else ():
            t1 = time.time()
            try:
                with g.expect_download(timeout=90000) as d:
                    g.locator("[class*=st-key-][class*=_export] button", has_text=w).first.click()
                k = f"{out}/{p}_{d.value.suggested_filename}"
                d.value.save_as(k)
                print("  file", os.path.basename(k), os.path.getsize(k), f"{time.time() - t1:.0f}s", flush=True)
            except Exception as e:
                print("  DOWNLOAD", w, str(e)[:150], flush=True)
                bad(w)
        if f:                           # the buttons under the first table and the first figure in view
            for w, L in (("Save this table", ("Word", "Excel", "LaTeX")), ("Save this figure", ("PNG", "TIFF", "PDF", "SVG", "Word", "Numbers"))):
                try:
                    q = [e for e in g.get_by_text(w, exact=True).all() if e.is_visible()][0]
                    q.click()
                    g.wait_for_timeout(700)
                    if w[-1] == "e" and "figure" in w:
                        g.screenshot(path=f"{out}/{p}_popover.png")
                    for x in L:
                        with g.expect_download(timeout=60000) as d:
                            g.locator("[data-testid=stPopoverBody] button", has_text=x).first.click()
                        d.value.save_as(f"{out}/{p}_one_{d.value.suggested_filename}")
                    print("  one by one:", w, len(L), "files", flush=True)
                    g.keyboard.press("Escape")
                except Exception as e:
                    print("  DOWNLOAD", w, str(e)[:200], flush=True)
        print(f"{p}: {n} tabs, {time.time() - t0:.0f}s", flush=True)
    print("page errors", err[:3])
    b.close()
