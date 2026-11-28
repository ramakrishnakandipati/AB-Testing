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
OUT = ROOT / "outputs" / "screenshots"
API, APP = "http://127.0.0.1:8000", "http://127.0.0.1:8501"

RAIN = {"property_type": "Beach Resort", "guest_segment": "Family with Kids", "forecast_condition": "Rain_Thunderstorms",
        "length_of_stay_nights": 4, "base_room_cart_usd": 310.0, "lead_time_days": 3, "historical_ancillary_spend_usd": 85.0,
        "pre_checkout_browse_score": 0.7, "precipitation_prob": 0.9, "temp_high_f": 66.0, "uv_index": 2}
SUN = {**RAIN, "guest_segment": "Leisure Couple", "forecast_condition": "Sunny_Clear", "precipitation_prob": 0.05,
       "temp_high_f": 84.0, "uv_index": 9}
CALLS = [("api_health", "GET", "/health", None), ("api_recommend_rain", "POST", "/recommend-addons", RAIN),
         ("api_recommend_sun", "POST", "/recommend-addons", SUN), ("api_predict_uplift", "POST", "/predict-uplift", {"records": [RAIN, SUN]}),
         ("api_analyze_experiment", "POST", "/analyze-experiment", {})]
TABS = [("Overview", "streamlit_overview", 1500), ("Frequentist & CUPED", "streamlit_frequentist", 2600),
        ("Bayesian", "streamlit_bayesian", 1900), ("Sequential", "streamlit_sequential", 1000),
        ("Bandits & Ranker", "streamlit_bandits", 1700), ("Causal CATE", "streamlit_causal", 1700),
        ("Live Checkout Simulator", "streamlit_live", 1000), ("End-to-End Flow", "streamlit_flow", 16000)]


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
    names = ["streamlit_flow_overview", "streamlit_flow_a_journeys", "streamlit_flow_b_pipeline"]
    for n, a, b in zip(names, ys[:-1], ys[1:]):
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
    procs = [subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", "8000", "--log-level", "warning"], cwd=ROOT),
             subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.port", "8501",
                               "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT)]
    try:
        wait(API + "/health")
        wait(APP)
        with sync_playwright() as pw:
            b = pw.chromium.launch()
            pg = b.new_page(viewport={"width": 1440, "height": 900})
            pg.goto(API + "/docs"); pg.wait_for_selector(".opblock"); pg.screenshot(path=OUT / "api_swagger_docs.png", full_page=True)
            for name, method, path, body in CALLS:
                r = requests.request(method, API + path, json=body, timeout=120).json()
                pg.set_content(json_page(f"{method} {path}", json.dumps(body, indent=2) if body else "(none)", r))
                pg.screenshot(path=OUT / f"{name}.png", full_page=True)
            pg.goto(APP); pg.wait_for_selector("text=Weather-Triggered Checkout Add-Ons", timeout=90000); time.sleep(6)
            for tab, fn, h in TABS:
                pg.set_viewport_size({"width": 1440, "height": h})
                pg.get_by_role("tab", name=tab).click(); time.sleep(20 if fn == "streamlit_flow" else 6)
                pg.screenshot(path=OUT / f"{fn}.png", full_page=True)
                if fn == "streamlit_flow":
                    marks = {k: pg.get_by_role("heading", name=k).first.bounding_box()["y"]
                             for k in ("Overall experiment metrics", "Flow A", "Flow B")}
                    FLOW_MARKS.update(marks)
            # simulator: second scenario
            pg.set_viewport_size({"width": 1440, "height": 1000})
            pg.get_by_role("tab", name="Live Checkout Simulator").click(); time.sleep(3)
            pg.get_by_label("Scenario preset").click(); time.sleep(1)
            pg.get_by_role("option", name="Sunny beach getaway (couple)").click(); time.sleep(5)
            pg.screenshot(path=OUT / "streamlit_live_sunny.png", full_page=True)
            b.close()
        _split_flow()
        _trim_whitespace()
        print("screenshots saved to", OUT)
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()
