"""Saves the viewer's annotated transcripts as PNG. Runs in plots/venv, which has the headless browser."""
import os
import sys
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.abspath(__file__))
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1500, "height": 1200}, device_scale_factor=2)
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto("file://" + os.path.join(ROOT, "viewer.html"))
    for m in pg.eval_on_selector_all("#model option", "o=>o.map(x=>x.value)"):
        pg.select_option("#model", m)
        out = os.path.join(ROOT, "figures", m)
        os.makedirs(out, exist_ok=True)
        pg.click("#vE")
        pg.screenshot(path=os.path.join(out, "15_viewer.png"), full_page=True)
        pg.click("#vA")
        labels = pg.eval_on_selector_all("#ex option", "o=>o.map(x=>x.textContent)")
        for i, name in enumerate(labels):
            if "caught" in name or "False alarm" in name:
                pg.select_option("#ex", str(i))
                pg.locator("#annotated").screenshot(path=os.path.join(out, f"14_lens_callouts_{i + 1}.png"))
        print("saved shots for", m)
    b.close()
    if errors:
        sys.exit("page errors: " + "; ".join(errors[:3]))
