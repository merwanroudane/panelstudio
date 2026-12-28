"""Pictures of the home page, the menu and a page. Usage: python tests/shots.py FOLDER   (the app must run on port 8623)"""
import os, sys
from playwright.sync_api import sync_playwright
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
with sync_playwright() as pw:
    b = pw.chromium.launch(channel="msedge"); g = b.new_page(viewport=dict(width=1360, height=1000)); err = []
    g.on("pageerror", lambda e: err.append(str(e)[:200]))
    g.goto("http://localhost:8623"); g.locator(".pv-hero").wait_for(timeout=60000); g.wait_for_timeout(2500); g.screenshot(path=out + "/home.png")
    g.locator("[data-testid=stSidebar] a", has_text="Data").first.click(); g.get_by_role("button", name="Load the example").click(); g.locator(".pv-cards").first.wait_for(timeout=40000); g.wait_for_timeout(2500); g.screenshot(path=out + "/data.png")
    g.locator("[data-testid=stSidebar] a", has_text="Which family?").click(); g.get_by_role("button", name="Test and advise").click(); g.get_by_text("Where to go").wait_for(timeout=90000); g.wait_for_timeout(2500)
    g.set_viewport_size(dict(width=1360, height=2300)); g.wait_for_timeout(1500); g.screenshot(path=out + "/which.png"); g.set_viewport_size(dict(width=1360, height=1000))
    g.locator("[data-testid=stMain] a", has_text="Open").nth(1).click(); g.wait_for_timeout(3500); g.screenshot(path=out + "/open.png")
    g.locator("[data-testid=stSidebar] a", has_text="Methods and references").click(); g.wait_for_timeout(3000); g.screenshot(path=out + "/about.png")
    print("page errors", err, g.url); b.close()
