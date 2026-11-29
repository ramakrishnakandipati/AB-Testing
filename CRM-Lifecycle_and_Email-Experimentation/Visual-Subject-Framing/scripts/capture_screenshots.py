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
sys.path.insert(0, str(ROOT))
from src.presets import GUEST_PRESETS  # noqa: E402

OUT = ROOT / "outputs" / "screenshots"
TABS = ["1 Executive Readout", "2 Creative Mockup Simulator", "3 Factorial & Statistics", "4 Bayesian & Hotels",
        "5 Bandits & Click Velocity", "6 Causal ML & Policy", "7 End-to-End Flow"]
PRESET_FILES = ["03a_papandayan_executive", "03b_woodstock_solo_design", "03c_woodstock_couple", "03d_papandayan_family", "03e_papandayan_fatigued"]
ENDPOINTS = ["/analyze-factorial", "/select-creative", "/predict-uplift"]


def free_port(preferred: int) -> int:
    for p in range(preferred, preferred + 40):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    raise RuntimeError("no free port")


def wait(url: str, timeout: int = 180) -> None:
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
    time.sleep(1)
    try:
        pg.wait_for_function("() => !document.querySelector('[data-testid=stStatusWidget]')", timeout=60000)
    except Exception:
        pass
    pg.wait_for_function("() => Array.from(document.images).every(i => i.complete && i.naturalWidth > 0)", timeout=90000)
    time.sleep(seconds)


def swagger(pg, base: str) -> None:
    pg.goto(f"{base}/docs")
    pg.wait_for_selector(".opblock")
    pg.screenshot(path=str(OUT / "01_swagger_overview.png"), full_page=True)
    for i, ep in enumerate(ENDPOINTS, 2):
        blk = pg.locator(f".opblock:has(span.opblock-summary-path[data-path='{ep}'])")
        blk.locator(".opblock-summary").click()
        blk.get_by_role("button", name="Try it out").click()
        blk.get_by_role("button", name="Execute").click()
        blk.locator(".responses-table.live-responses-table").wait_for(timeout=60000)
        time.sleep(1.5)
        blk.screenshot(path=str(OUT / f"0{i}_swagger_{ep.strip('/').replace('-', '_')}.png"))
        blk.locator(".opblock-summary").click()


def dashboard(pg, base: str) -> None:
    pg.set_viewport_size({"width": 1500, "height": 30000})
    pg.goto(base)
    settle(pg, 6)
    for i, tab in enumerate(TABS, 1):
        pg.get_by_role("tab", name=tab).click()
        settle(pg)
        if i == 7:                                                  # flow tab: one PNG per bordered container
            time.sleep(8)
            settle(pg, 4)
            shots = [("17a_flow_overall_metrics", "flow_overall"), ("17b_flow_stage_metrics", "flow_stages")]
            shots += [(f"18{chr(97 + k)}_flowA_journey_{k + 1}", f"flow_a_{k}") for k in range(8)]
            shots += [(f"19{chr(97 + k)}_flowB_scenario_{k + 1}", f"flow_b_{k}") for k in range(8)]
            for fn, key in shots:
                el = pg.locator(f".st-key-{key}")
                el.scroll_into_view_if_needed()
                el.screenshot(path=str(OUT / f"{fn}.png"))
        elif i == 2:
            for nm, fn in zip(GUEST_PRESETS, PRESET_FILES):
                pg.get_by_role("button", name=nm).click()
                settle(pg, 2)
                pg.screenshot(path=str(OUT / f"{fn}.png"), clip=_main_clip(pg))
        else:
            pg.screenshot(path=str(OUT / f"{10 + i}_tab{i}.png"), clip=_main_clip(pg))


def _main_clip(pg) -> dict:
    box = pg.locator("[data-testid=stMain] [data-testid=stMainBlockContainer]").bounding_box()
    return {"x": 0, "y": 0, "width": 1500, "height": min(box["y"] + box["height"] + 30, 29990)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ap, sp = free_port(8000), free_port(8501)
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(ap)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    st = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.port", str(sp), "--server.headless", "true"],
                          cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait(f"http://127.0.0.1:{ap}/health")
        wait(f"http://127.0.0.1:{sp}/_stcore/health")
        with sync_playwright() as p:
            b = p.chromium.launch()
            pg = b.new_page(viewport={"width": 1400, "height": 1000})
            swagger(pg, f"http://127.0.0.1:{ap}")
            dashboard(pg, f"http://127.0.0.1:{sp}")
            b.close()
        print("screenshots:", *sorted(x.name for x in OUT.glob("*.png")), sep="\n  ")
    finally:
        for pr in (api, st):
            pr.terminate()


if __name__ == "__main__":
    main()
