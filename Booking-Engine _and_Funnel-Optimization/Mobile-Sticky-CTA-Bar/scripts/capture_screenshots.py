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

CTX = {"partner_segment": "First-Time Host", "mobile_os": "Android", "viewport_height_px": 667,
       "page_length_px": 9400, "traffic_source": "Paid Search Partner Ads", "intent_score": 0.72,
       "pre_exp_engagement_score": 54.0, "historical_partner_leads": 2}
FUNNEL = {"control": {"sessions": 47500, "cta_clicks": 3230, "registrations": 1948, "completions": 689},
          "treatment": {"sessions": 47500, "cta_clicks": 4489, "registrations": 2575, "completions": 898}}
CALLS = [("api_health", "GET", "/health", None), ("api_analyze_funnel", "POST", "/analyze-funnel", FUNNEL),
         ("api_predict_uplift", "POST", "/predict-uplift", {"visitors": [CTX]}),
         ("api_bandit_policy", "POST", "/bandit-policy", {"context": CTX})]
TABS = [("Executive Overview", "streamlit_overview", 1700), ("End-to-End Flow", "streamlit_flow", 7500),
        ("Frequentist & Sequential", "streamlit_frequentist", 3000), ("Bayesian & Survival", "streamlit_bayes_survival", 3000),
        ("Causal ML & HTE", "streamlit_causal", 2400), ("Bandit Policy", "streamlit_bandit", 1500),
        ("Live Scenario Simulator", "streamlit_live", 1300)]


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
            f"<h2 style='color:#60a5fa'>{html.escape(title)}</h2><h4>Request</h4><pre style='{box}'>{html.escape(req)}</pre>"
            f"<h4>Response</h4><pre style='{box}'>{html.escape(json.dumps(resp, indent=2)[:3800])}</pre></body></html>")


def _trim_whitespace() -> None:
    """Crop blank space below the content of tall Streamlit screenshots."""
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
            pg.goto(APP); pg.wait_for_selector("text=Executive Overview", timeout=90000); time.sleep(5)
            for tab, fn, h in TABS:
                pg.set_viewport_size({"width": 1440, "height": h})   # Streamlit scrolls inside its own container
                pg.get_by_role("tab", name=tab).click(); time.sleep(12 if fn == "streamlit_flow" else 5)
                pg.screenshot(path=OUT / f"{fn}.png", full_page=True)
            b.close()
        _trim_whitespace()
        print("screenshots saved to", OUT)
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()
