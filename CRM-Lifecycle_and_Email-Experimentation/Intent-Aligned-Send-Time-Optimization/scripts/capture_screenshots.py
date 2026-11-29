"""Capture the live FastAPI Swagger UI (executed calls) and every Streamlit tab with headless Chromium.

    python scripts/capture_screenshots.py      (needs a finished benchmark; `playwright install chromium`)

Starts uvicorn and Streamlit on free ports, drives them with Playwright, writes PNGs to outputs/screenshots/ and shuts both down.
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

TABS = ["1 Executive Readout", "2 STO Scheduler Simulator", "3 Temporal Explorer", "4 Statistics Deep-Dive",
        "5 Bandits & Survival", "6 Causal ML & Fatigue Policy"]
PRESETS = {  # button label -> output file
    "Fly-in Leisure Planner, 70-day horizon (Leisure Stay Offer)": "03a_simulator_fly_in_leisure_planner.png",
    "Local Drive-Market Diner, 4-day horizon (F&B / Spa offer)": "03b_simulator_local_diner.png",
    "Spa & Wellness Enthusiast, evening opener (F&B / Spa offer)": "03c_simulator_spa_enthusiast.png",
    "High-Intent Cart Abandoner, $2,400 cart (Booking-Recovery Trigger)": "03d_simulator_cart_abandoner.png",
    "Over-mailed Local Guest, 14 emails / 30d (F&B / Spa offer)": "03e_simulator_overmailed_local.png",
}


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


def settle(pg, seconds: float = 3.0) -> None:
    """Wait for Streamlit to finish rerunning and for every chart image to load."""
    time.sleep(1)
    try:
        pg.wait_for_function("() => !document.querySelector('[data-testid=stStatusWidget]')", timeout=60000)
    except Exception:
        pass
    pg.wait_for_function("() => Array.from(document.images).every(i => i.complete && i.naturalWidth > 0)", timeout=90000)
    time.sleep(seconds)


def swagger(pg, api: str) -> None:
    pg.set_viewport_size({"width": 1440, "height": 1100})
    pg.goto(api + "/docs")
    pg.wait_for_selector(".opblock")
    time.sleep(1)
    pg.screenshot(path=OUT / "01_fastapi_swagger_overview.png", full_page=True)
    for path, out in (("/analyze-schedule", "01b_swagger_analyze_schedule.png"), ("/optimize-send-time", "01c_swagger_optimize_send_time.png"),
                      ("/predict-uplift", "01d_swagger_predict_uplift.png")):
        block = pg.locator(".opblock", has_text=path).first
        block.locator(".opblock-summary").click()
        block.get_by_role("button", name="Try it out").click()
        block.get_by_role("button", name="Execute").click()
        block.locator(".live-responses-table .response-col_status").first.wait_for(timeout=30000)
        time.sleep(1.2)
        block.scroll_into_view_if_needed()
        block.screenshot(path=OUT / out)
        block.locator(".opblock-summary").click()                       # collapse again


def open_tab(pg, name: str) -> None:
    pg.get_by_role("tab", name=name).click()
    settle(pg)


FLOW_TAB = "7 End-to-End Flow"
FLOW_SHOTS = ["08a_streamlit_flow_overview.png", "08b_streamlit_flow_a_leisure.png", "08c_streamlit_flow_a_fnb.png", "08d_streamlit_flow_a_trigger.png",
              "08e_streamlit_flow_b_leisure.png", "08f_streamlit_flow_b_fnb.png", "08g_streamlit_flow_b_trigger_scorecard.png"]


def streamlit_flow(pg) -> None:
    """Open the End-to-End Flow tab once and capture seven clipped regions: the overview, then Flow A (journeys) and Flow B (scenarios) per stream.
    The 12 flow containers are found by walking up from each Graphviz chart to the first ancestor with a solid border (Streamlit 1.67 has no
    stVerticalBlockBorderWrapper); regions are clips of the full page, so no single image exceeds Chromium's size limits."""
    pg.set_viewport_size({"width": 1440, "height": 30000})          # Streamlit scrolls an inner container: a tall viewport makes page coordinates simple
    pg.get_by_role("tab", name=FLOW_TAB).click()
    pg.wait_for_selector("text=Scenario scorecard", timeout=240000)
    pg.wait_for_function("() => document.querySelectorAll('[data-testid=stGraphVizChart] svg').length >= 12", timeout=240000)
    settle(pg, 8)                                    # Graphviz diagrams render client-side
    need = pg.evaluate("document.querySelector('[data-testid=stMain]').scrollHeight")
    if need > 29000:                                 # the tab is taller than the viewport: grow it so nothing scrolls
        pg.set_viewport_size({"width": 1440, "height": int(need) + 600})
        settle(pg, 5)
    top = lambda loc: loc.first.bounding_box()["y"]                                                # noqa: E731
    y_head = top(pg.get_by_role("heading", name="End-to-end flow"))
    y_a = top(pg.get_by_role("heading", name="Flow A"))
    y_b = top(pg.get_by_role("heading", name="Flow B"))
    y_end = top(pg.get_by_text("Pipeline run timings"))
    print("flow tab height:", need, flush=True)
    bb = pg.evaluate("""() => Array.from(document.querySelectorAll('[data-testid=stGraphVizChart]')).map(g => {
        for (let e = g.parentElement; e && e !== document.body; e = e.parentElement) {
            const cs = getComputedStyle(e);
            if (parseFloat(cs.borderTopWidth) > 0 && cs.borderTopStyle === 'solid') { const r = e.getBoundingClientRect(); return {y: r.top + window.scrollY, height: r.height}; }
        }
        return null; })""")
    assert len(bb) == 12 and all(bb), f"expected 12 bordered flow containers, found {bb}"
    j, s = bb[:6], bb[6:]
    end = lambda c: c["y"] + c["height"] + 12                                                        # noqa: E731
    regions = [(y_head - 20, y_a - 12), (y_a - 12, end(j[1])), (j[2]["y"] - 12, end(j[3])), (j[4]["y"] - 12, end(j[5])),
               (y_b - 12, end(s[1])), (s[2]["y"] - 12, end(s[3])), (s[4]["y"] - 12, y_end - 6)]
    for name, (y0, y1) in zip(FLOW_SHOTS, regions):
        pg.screenshot(path=OUT / name, full_page=True, clip={"x": 0, "y": max(0, y0), "width": 1440, "height": max(40, y1 - y0)})
        print("captured", name, int(y1 - y0), "px", flush=True)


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
    procs = [subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(api_port), "--log-level", "warning"], cwd=ROOT),
             subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.port", str(app_port),
                               "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT)]
    try:
        wait(API + "/health")
        wait(APP)
        with sync_playwright() as pw:
            b = pw.chromium.launch()
            pg = b.new_page(viewport={"width": 1440, "height": 900})
            swagger(pg, API)
            pg.set_viewport_size({"width": 1440, "height": 4200})
            pg.goto(APP)
            pg.wait_for_selector("text=Intent-Aligned Send Time Optimization", timeout=120000)
            settle(pg, 5)
            pg.screenshot(path=OUT / "02_streamlit_executive_readout.png", full_page=True)
            open_tab(pg, TABS[1])
            for label, fname in PRESETS.items():
                pg.get_by_role("button", name=label).click()
                settle(pg, 2.5)
                pg.screenshot(path=OUT / fname, full_page=True)
            for i, (tab, fname) in enumerate(zip(TABS[2:], ["04_streamlit_temporal_explorer.png", "05_streamlit_statistics_deep_dive.png",
                                                            "06_streamlit_bandits_survival.png", "07_streamlit_causal_ml_fatigue_policy.png"])):
                open_tab(pg, tab)
                pg.screenshot(path=OUT / fname, full_page=True)
            streamlit_flow(pg)
            b.close()
        for f in OUT.glob("0[2-9]*_*.png"):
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
