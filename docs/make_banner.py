"""Draws the banner: the fan of quantile curves of the home page next to the name of the app.
Usage: python docs/make_banner.py (needs playwright and Microsoft Edge). Reads ui/paths.svg and writes docs/images/banner.png."""
import re
from pathlib import Path

HERE = Path(__file__).parent
W, H = 1600, 560
FAN = re.search(r"<svg[^>]*>(.*)</svg>", (HERE.parent / "ui" / "paths.svg").read_text(encoding="utf8"), re.S).group(1)
BACK = "linear-gradient(100deg,#FFF9E6 0%,#FFF0BF 48%,#FFDFA0 78%,#FFCFA0 100%)"
PAGE = f"""<!doctype html><meta charset=utf-8><style>
*{{margin:0;box-sizing:border-box}}body{{width:{W}px;height:{H}px;background:{BACK};font-family:'Segoe UI',sans-serif;color:#3B2300;position:relative;overflow:hidden}}
svg{{position:absolute;inset:0}}.t{{position:absolute;left:72px;top:104px;width:640px}}
h1{{font-size:84px;line-height:.98;letter-spacing:-2.6px;font-weight:700}}p{{font-size:30px;line-height:1.42;margin-top:26px;width:540px}}
.b{{margin-top:34px;font-size:27px;font-weight:600;color:#A33C00}}</style>
<svg viewBox="0 0 {W} {H}">{FAN}</svg>
<div class=t><h1>Panel<br>Studio</h1><p>Static, dynamic, ARDL, quantile and VAR models for panel data, in one place.</p><div class=b>Dr Merwan Roudane</div></div>"""

if __name__ == "__main__":
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge")
        g = b.new_page(viewport=dict(width=W, height=H), device_scale_factor=2)
        g.set_content(PAGE)
        g.screenshot(path=str(HERE / "images" / "banner.png"))
        b.close()
