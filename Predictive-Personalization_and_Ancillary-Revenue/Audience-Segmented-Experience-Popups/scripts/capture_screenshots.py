"""Capture Swagger UI, live API responses and every Streamlit tab with Playwright.

    python scripts/capture_screenshots.py      (requires a finished run_all.py; `playwright install chromium`)
"""
from __future__ import annotations

import html
import json
import subprocess
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.schemas import ABANDONER_EX, BROWSER_EX, GOLD_EX  # noqa: E402

OUT = ROOT / "outputs" / "screenshots"
API, APP = "http://127.0.0.1:8000", "http://127.0.0.1:8501"

ANALYZE = {"control": {"sessions": 55000, "bookings": 880, "modals_shown": 52800, "dismissed_immediately": 41395,
                       "immediate_bounces": 18810},
           "treatment": {"sessions": 55000, "bookings": 2756, "modals_shown": 29975, "dismissed_immediately": 7224,
                         "immediate_bounces": 8140}, "alpha": 0.05}
CALLS = [("api_health", "GET", "/health", None),
         ("api_trigger_browser", "POST", "/trigger-decision", BROWSER_EX),
         ("api_trigger_gold_member", "POST", "/trigger-decision", GOLD_EX),
         ("api_trigger_abandoner", "POST", "/trigger-decision", ABANDONER_EX),
         ("api_predict_uplift", "POST", "/predict-uplift", {"records": [BROWSER_EX, GOLD_EX, ABANDONER_EX]}),
         ("api_analyze_experiment", "POST", "/analyze-experiment", ANALYZE)]
# (tab label, file stem, viewport height)
TABS = [("Overview", "streamlit_overview", 1500), ("Funnel & Guardrails", "streamlit_funnel", 1500),
        ("Frequentist & Fieller", "streamlit_frequentist", 2200), ("CUPED & CUPAC", "streamlit_variance", 1400),
        ("Sequential", "streamlit_sequential", 1300), ("Bayesian", "streamlit_bayesian", 1700),
        ("Audience & Timing", "streamlit_audience", 1700), ("Bandits", "streamlit_bandits", 1500),
        ("Causal & Quadrants", "streamlit_causal", 2000), ("Popup Simulator", "streamlit_simulator", 1500),
        ("End-to-End Flow", "streamlit_flow", 20000)]


def wait(url: str, timeout: int = 240) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=2).status_code < 500:
                return
        except Exception:
            pass
        time.sleep(1.5)
    raise RuntimeError(f"timeout waiting for {url}")


def json_page(title: str, req: str, resp: object) -> str:
    box = "background:#1e293b;padding:12px;border-radius:8px;white-space:pre-wrap"
    return (f"<html><body style='font-family:Segoe UI,Arial;background:#0f172a;color:#e2e8f0;padding:24px;width:980px'>"
            f"<h2 style='color:#5eead4'>{html.escape(title)}</h2><h4>Request</h4><pre style='{box}'>{html.escape(req)}</pre>"
            f"<h4>Response</h4><pre style='{box}'>{html.escape(json.dumps(resp, indent=2)[:3800])}</pre></body></html>")


FLOW_MARKS: dict[str, float] = {}


def _split_flow() -> None:
    """Crop the tall End-to-End Flow capture into overview / Flow A / Flow B images."""
    from PIL import Image
    f = OUT / "streamlit_flow.png"
    im = Image.open(f).convert("RGB")
    ys = [int(FLOW_MARKS[k]) - 20 for k in ("Overall experiment metrics", "Flow A", "Flow B")] + [im.height]
    for n, a, b in zip(["streamlit_flow_overview", "streamlit_flow_a_journeys", "streamlit_flow_b_pipeline"], ys[:-1], ys[1:]):
        im.crop((0, max(0, a), im.width, b)).save(OUT / f"{n}.png")
    f.unlink()


def _trim_whitespace() -> None:
    from PIL import Image, ImageChops
    for f in OUT.glob("streamlit_*.png"):
        im = Image.open(f).convert("RGB")
        bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
        if bbox:
            im.crop((0, 0, im.width, min(im.height, bbox[3] + 40))).save(f)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    procs = [subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", "8000", "--log-level",
                               "warning"], cwd=ROOT),
             subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.port",
                               "8501", "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT)]
    try:
        wait(API + "/health")
        wait(APP)
        with sync_playwright() as pw:
            b = pw.chromium.launch()
            pg = b.new_page(viewport={"width": 1440, "height": 900})
            pg.goto(API + "/docs")
            pg.wait_for_selector(".opblock")
            pg.screenshot(path=OUT / "api_swagger_docs.png", full_page=True)
            for name, method, path, body in CALLS:
                r = requests.request(method, API + path, json=body, timeout=120).json()
                pg.set_content(json_page(f"{method} {path}", json.dumps(body, indent=2) if body else "(none)", r))
                pg.screenshot(path=OUT / f"{name}.png", full_page=True)
            pg.goto(APP)
            pg.wait_for_selector("text=Audience-Segmented Experience Popups", timeout=120000)
            time.sleep(6)
            for tab, fn, h in TABS:
                pg.set_viewport_size({"width": 1440, "height": h})
                pg.get_by_role("tab", name=tab).click()
                time.sleep(25 if fn == "streamlit_flow" else 6)
                pg.screenshot(path=OUT / f"{fn}.png", full_page=True)
                if fn == "streamlit_flow":
                    FLOW_MARKS.update({k: pg.get_by_role("heading", name=k).first.bounding_box()["y"]
                                       for k in ("Overall experiment metrics", "Flow A", "Flow B")})
            # simulator: other visitor presets
            pg.set_viewport_size({"width": 1440, "height": 1500})
            pg.get_by_role("tab", name="Popup Simulator").click()
            time.sleep(3)
            for label, fn in (("Gold member, mobile app (search)", "streamlit_simulator_member"),
                              ("Cart abandoner, desktop checkout", "streamlit_simulator_abandoner"),
                              ("Sure Thing: platinum member, high intent", "streamlit_simulator_surething")):
                pg.get_by_label("Visitor preset").click()
                time.sleep(1)
                pg.get_by_role("option", name=label).click()
                time.sleep(5)
                pg.screenshot(path=OUT / f"{fn}.png", full_page=True)
            b.close()
        _split_flow()
        _trim_whitespace()
        print("screenshots saved to", OUT)
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()
