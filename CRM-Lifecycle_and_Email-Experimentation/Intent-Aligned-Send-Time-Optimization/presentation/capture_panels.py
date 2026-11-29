"""Capture every dashboard tab as slide-sized panels, cut at the dashboard's own element boundaries (never through a chart or table).

    python presentation/capture_panels.py

Starts Streamlit, opens each tab (and each guest preset of the STO Scheduler Simulator) in headless Chromium, groups consecutive top-level
blocks into panels of at most ~880 px, and writes presentation/assets/panel_<tab>_<k>.png plus panels.json (the text of the first
block of every panel and its block headings, so the deck builder can caption each panel without guessing).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))

import capture_screenshots as C  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

OUT = HERE / "assets"
OUT.mkdir(exist_ok=True)
MAXH = 880
X0, W = 60, 1320

BLOCKS_JS = """() => {
  const panel = Array.from(document.querySelectorAll('[role=tabpanel]')).find(e => e.offsetParent !== null);
  const vb = panel.querySelector('[data-testid=stVerticalBlock]');
  const nl = String.fromCharCode(10);
  return Array.from(vb.children).map(c => {
    const r = c.getBoundingClientRect();
    return {y: r.top + window.scrollY, h: r.height, text: (c.innerText || '').trim().split(nl)[0].slice(0, 110)};
  }).filter(o => o.h > 4);
}"""

TABS = [("exec", "1 Executive Readout"), ("sim", "2 STO Scheduler Simulator"), ("temporal", "3 Temporal Explorer"), ("stats", "4 Statistics Deep-Dive"),
        ("bandit", "5 Bandits & Survival"), ("causal", "6 Causal ML & Fatigue Policy")]


def group(blocks: list[dict]) -> list[list[dict]]:
    panels, cur, h = [], [], 0.0
    for b in blocks:
        if cur and h + b["h"] > MAXH:
            panels.append(cur)
            cur, h = [], 0.0
        cur.append(b)
        h += b["h"]
    if cur:
        panels.append(cur)
    for i in range(len(panels) - 1):                       # never leave a heading / caption dangling at the bottom of a panel
        while len(panels[i]) > 1 and panels[i][-1]["h"] < 80:
            panels[i + 1].insert(0, panels[i].pop())
    return [p for p in panels if sum(b["h"] for b in p) > 40]


def capture_tab(pg, key: str, manifest: dict) -> None:
    blocks = pg.evaluate(BLOCKS_JS)
    for k, pnl in enumerate(group(blocks), 1):
        y0, y1 = pnl[0]["y"] - 8, pnl[-1]["y"] + pnl[-1]["h"] + 8
        name = f"panel_{key}_{k}"
        pg.screenshot(path=OUT / f"{name}.png", full_page=True, clip={"x": X0, "y": max(0, y0), "width": W, "height": y1 - y0})
        manifest[name] = {"height": round(y1 - y0), "blocks": [b["text"] for b in pnl]}


def main() -> None:
    port = C.free_port(8631)
    APP = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.port", str(port), "--server.headless", "true",
                             "--browser.gatherUsageStats", "false"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    manifest: dict = {}
    try:
        C.wait(APP)
        with sync_playwright() as pw:
            b = pw.chromium.launch()
            pg = b.new_page(viewport={"width": 1440, "height": 30000})          # tall: Streamlit scrolls an inner container otherwise
            pg.goto(APP)
            pg.wait_for_selector("text=Intent-Aligned Send Time Optimization", timeout=120000)
            C.settle(pg, 5)
            capture_tab(pg, "exec", manifest)
            for key, tab in TABS[1:]:
                C.open_tab(pg, tab)
                if key == "sim":
                    for i, label in enumerate(C.PRESETS, 1):
                        pg.get_by_role("button", name=label).click()
                        C.settle(pg, 2.5)
                        capture_tab(pg, f"sim{i}", manifest)
                else:
                    capture_tab(pg, key, manifest)
            b.close()
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except Exception:
            proc.kill()
    (OUT / "panels.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(len(manifest), "panels written")
    for n, m in manifest.items():
        print((f"{n:22s} {m['height']:5d}px  " + " | ".join(t[:34] for t in m["blocks"] if t)[:200]).encode("ascii", "replace").decode())


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"done in {time.time() - t0:.0f}s")
