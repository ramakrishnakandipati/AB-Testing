"""Capture Swagger UI (with a live /score-intent response) and every Streamlit tab with headless Chromium (1440x900).

    python scripts/capture_screenshots.py      (requires a finished benchmark; `playwright install chromium`)
"""
from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "screenshots"


def free_port(preferred: int) -> int:
    for p in (preferred, *range(preferred + 1, preferred + 40)):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    raise RuntimeError("no free port")


def wait(url: str, timeout: int = 300) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=2).status_code < 500:
                return
        except Exception:
            pass
        time.sleep(1.5)
    raise RuntimeError(f"timeout waiting for {url}")


def settle(pg, seconds: float = 4) -> None:
    """Wait for Streamlit to finish rerunning and for images (charts) to load."""
    time.sleep(1)
    try:
        pg.wait_for_function("() => !document.querySelector('[data-testid=stStatusWidget]')", timeout=60000)
    except Exception:
        pass
    pg.wait_for_function("() => Array.from(document.images).every(i => i.complete && i.naturalWidth > 0)", timeout=60000)
    time.sleep(seconds)


def swagger(pg, api: str) -> None:
    pg.goto(api + "/docs")
    pg.wait_for_selector(".opblock")
    block = pg.locator(".opblock", has_text="/score-intent").first
    block.locator(".opblock-summary").click()
    pg.get_by_role("button", name="Try it out").first.click()
    block.get_by_role("button", name="Execute").click()
    pg.wait_for_selector(".live-responses-table .response-col_status", timeout=30000)
    time.sleep(1.5)
    block.scroll_into_view_if_needed()
    pg.screenshot(path=OUT / "01_fastapi_swagger_docs.png", full_page=True)


def streamlit_tab(pg, name: str, path: str, height: int, after=None) -> None:
    pg.set_viewport_size({"width": 1440, "height": height})
    pg.get_by_role("tab", name=name).click()
    if after:
        after(pg)
    settle(pg)
    pg.screenshot(path=OUT / path, full_page=True)


FLOW_MARKS: dict[str, float] = {}


def streamlit_flow(pg) -> None:
    """Capture the tall End-to-End Flow tab, then crop it into overview / Flow A / Flow B images."""
    from PIL import Image
    pg.set_viewport_size({"width": 1440, "height": 20000})
    pg.get_by_role("tab", name="6. End-to-End Flow").click()
    pg.wait_for_selector("text=Scenario scorecard", timeout=120000)
    time.sleep(25)                                   # graphviz diagrams render client-side
    f = OUT / "07_streamlit_flow.png"
    pg.screenshot(path=f, full_page=True)
    ys = [pg.get_by_role("heading", name=k).first.bounding_box()["y"] for k in
          ("Overall experiment metrics", "Flow A", "Flow B")]
    im = Image.open(f).convert("RGB")
    cuts = [max(0, int(y) - 20) for y in ys] + [im.height]
    for n, a, b in zip(["07a_streamlit_flow_overview", "07b_streamlit_flow_a_journeys", "07c_streamlit_flow_b_pipeline"],
                       cuts[:-1], cuts[1:]):
        im.crop((0, a, im.width, b)).save(OUT / f"{n}.png")
    f.unlink()


def trim(f: Path) -> None:
    from PIL import Image, ImageChops
    im = Image.open(f).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    if bbox:
        im.crop((0, 0, im.width, min(im.height, bbox[3] + 40))).save(f)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    api_port, app_port = free_port(8000), free_port(8501)
    API, APP = f"http://127.0.0.1:{api_port}", f"http://127.0.0.1:{app_port}"
    procs = [subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(api_port), "--log-level",
                               "warning"], cwd=ROOT),
             subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.port",
                               str(app_port), "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT)]
    try:
        wait(API + "/health")
        wait(APP)
        with sync_playwright() as pw:
            b = pw.chromium.launch()
            pg = b.new_page(viewport={"width": 1440, "height": 900})
            swagger(pg, API)
            pg.goto(APP)
            pg.wait_for_selector("text=THN Predictive Intent Messaging", timeout=120000)
            settle(pg, 6)
            streamlit_tab(pg, "1. Dual-Brand Executive Readout", "02_streamlit_dual_brand_executive_readout.png", 1500)

            def preset(n: int):
                def f(p):
                    p.get_by_role("button", name=n).click()
                return f
            names = ["1. Abigail's - Price-Comparing Metasearch Visitor", "2. SENTIDO - Hesitating Family Vacationer",
                     "3. Abigail's - Returning Loyal Corporate Guest", "4. SENTIDO - Early-Stage Window Shopper"]
            streamlit_tab(pg, "2. Predictive Intent Simulator", "03_streamlit_predictive_intent_simulator.png", 1300,
                          after=preset(names[0]))
            for i, n in enumerate(names[1:], start=2):
                pg.get_by_role("button", name=n).click()
                settle(pg, 3)
                pg.screenshot(path=OUT / f"03{'bcd'[i - 2]}_simulator_preset_{i}.png", full_page=True)
            streamlit_tab(pg, "3. Calibration & ADR Non-Inferiority", "04_streamlit_propensity_calibration_adr.png", 1700)
            streamlit_tab(pg, "4. Causal ML, Matrix & Bandits", "05_streamlit_causal_qini_bandit_benchmarks.png", 2300)
            streamlit_tab(pg, "5. Statistics Deep-Dive", "06_streamlit_statistics_deep_dive.png", 1700)
            streamlit_flow(pg)
            b.close()
        for f in OUT.glob("0*_streamlit_*.png"):
            trim(f)
        for f in OUT.glob("03?_simulator_*.png"):
            trim(f)
        print("screenshots saved to", OUT)
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(10)
            except Exception:
                p.kill()


if __name__ == "__main__":
    main()
