"""Capture API docs/responses and Streamlit flows with Playwright into output/screenshots/.

    python scripts/capture_screenshots.py
Requires:  pip install playwright && playwright install chromium   (and a completed pipeline run)
"""
from __future__ import annotations

import html
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import requests
from playwright.sync_api import sync_playwright

from src.inference import SCENARIOS

OUT = ROOT / "output" / "screenshots"
API, APP = "http://127.0.0.1:8000", "http://127.0.0.1:8501"


def wait(url, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=2).status_code < 500:
                return
        except Exception:
            time.sleep(1.5)
    raise RuntimeError(f"timeout waiting for {url}")


def json_page(title, req, resp):
    return (f"<html><body style='font-family:Segoe UI,Arial;background:#0f172a;color:#e2e8f0;padding:24px;width:900px'>"
            f"<h2 style='color:#60a5fa'>{html.escape(title)}</h2><h4>Request</h4><pre style='background:#1e293b;padding:12px;border-radius:8px'>{html.escape(req)}</pre>"
            f"<h4>Response</h4><pre style='background:#1e293b;padding:12px;border-radius:8px'>{html.escape(json.dumps(resp, indent=2)[:3500])}</pre></body></html>")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    procs = [subprocess.Popen([sys.executable, "-m", "uvicorn", "src.api.main:app", "--port", "8000", "--log-level", "warning"], cwd=ROOT),
             subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.port", "8501",
                               "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT)]
    try:
        wait(API + "/health")
        wait(APP)
        with sync_playwright() as pw:
            b = pw.chromium.launch()
            pg = b.new_page(viewport={"width": 1440, "height": 900})
            pg.goto(API + "/docs"); pg.wait_for_selector(".opblock"); pg.screenshot(path=OUT / "api_docs.png", full_page=True)
            sc = SCENARIOS["Mobile family, peak season"]
            for name, method, path, body in (("api_health", "GET", "/health", None), ("api_recommend_layout", "POST", "/recommend-layout", sc),
                                             ("api_predict_uplift", "POST", "/predict-uplift", sc)):
                r = requests.request(method, API + path, json=body, timeout=60).json()
                pg.set_content(json_page(f"{method} {path}", json.dumps(body, indent=2) if body else "(none)", r))
                pg.screenshot(path=OUT / f"{name}.png", full_page=True)
            pg.goto(APP); pg.wait_for_selector("text=Executive Overview", timeout=60000); time.sleep(4)
            tabs = ["Executive Overview", "End-to-End Flow", "Frequentist", "Causal ML", "Live Inference"]
            files = ["streamlit_overview", "streamlit_flow", "streamlit_stats", "streamlit_causal", "streamlit_live"]
            heights = {"streamlit_overview": 1300, "streamlit_flow": 3700, "streamlit_stats": 4200, "streamlit_causal": 3300, "streamlit_live": 1500}
            for t, fn in zip(tabs, files):
                pg.set_viewport_size({"width": 1440, "height": heights[fn]})  # Streamlit scrolls inside its own container
                pg.get_by_role("tab", name=t).click(); time.sleep(6 if fn == "streamlit_flow" else 4)
                if fn == "streamlit_live":
                    pg.get_by_role("button", name="Mobile family, peak season").click(); time.sleep(4)
                pg.screenshot(path=OUT / f"{fn}.png", full_page=True)
            b.close()
        print("screenshots saved to", OUT)
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()
