"""Start the FastAPI and Streamlit servers, then capture Swagger workflows and every dashboard tab with Playwright."""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "outputs" / "screenshots"
TABS = ["Overview", "Experiment analyzer", "Frequentist & CUPED", "Sequential", "Multiple testing", "Bayesian",
        "Bandits", "Uplift / CATE", "Interactions & guardrails"]
E2E_STAGES = ["Flow overview", "0 Data", "1 Trust (SRM)", "2 Frequentist + CUPED", "3 Sequential", "4 Multiple testing", "5 Bayesian",
              "6 Interaction + guardrails", "7 Personalisation", "8 Overall scorecard"]
SWAGGER_CALLS = [("/predict-uplift", "api_predict_uplift.png"), ("/bandit-allocate", "api_bandit_allocate.png"),
                 ("/analyze-experiment", "api_analyze_experiment.png"), ("/srm-check", "api_srm_check.png")]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait(url: str, timeout: float = 90) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001 - server not up yet
            time.sleep(1)
    raise TimeoutError(f"server did not become ready: {url}")


def _slug(text: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in text).strip("_")


def main() -> list[str]:
    from playwright.sync_api import sync_playwright

    SHOTS.mkdir(parents=True, exist_ok=True)
    api_port, ui_port = _free_port(), _free_port()
    procs = [
        subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(api_port), "--log-level", "warning"], cwd=ROOT),
        subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.port", str(ui_port),
                          "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
    ]
    captured: list[str] = []
    try:
        _wait(f"http://127.0.0.1:{api_port}/health")
        _wait(f"http://127.0.0.1:{ui_port}/_stcore/health")
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            # ---------------- API (Swagger) ----------------
            page = browser.new_page(viewport={"width": 1400, "height": 1000})
            page.goto(f"http://127.0.0.1:{api_port}/docs")
            page.wait_for_selector(".opblock-summary-path")
            page.screenshot(path=str(SHOTS / "api_swagger_overview.png"), full_page=True)
            captured.append("api_swagger_overview.png")
            page.goto(f"http://127.0.0.1:{api_port}/health")
            page.wait_for_timeout(500)
            page.screenshot(path=str(SHOTS / "api_health.png"))
            captured.append("api_health.png")
            for path, fname in SWAGGER_CALLS:
                page.goto(f"http://127.0.0.1:{api_port}/docs")
                page.wait_for_selector(".opblock-summary-path")
                block = page.locator(".opblock", has=page.locator(f".opblock-summary-path[data-path='{path}']")).first
                block.locator(".opblock-summary").click()
                block.get_by_role("button", name="Try it out").click()
                block.get_by_role("button", name="Execute").click()
                block.locator(".live-responses-table").wait_for(timeout=60000)
                page.wait_for_timeout(600)
                block.screenshot(path=str(SHOTS / fname))
                captured.append(fname)
            page.close()
            # ---------------- Streamlit ----------------
            page = browser.new_page(viewport={"width": 1500, "height": 1900})
            page.goto(f"http://127.0.0.1:{ui_port}")
            page.get_by_role("heading", name="Booking.com Experimentation Platform").wait_for(timeout=60000)
            page.wait_for_timeout(2500)
            for name in TABS:
                page.get_by_role("tab", name=name).click()
                page.wait_for_timeout(2500)
                fname = f"ui_{_slug(name)}.png"
                page.screenshot(path=str(SHOTS / fname))
                captured.append(fname)
            # end-to-end flow: one screenshot per stage
            page.get_by_role("tab", name="End-to-end flow").click()
            page.wait_for_timeout(4000)
            for name in E2E_STAGES:
                page.get_by_text(name, exact=True).first.click()
                page.wait_for_timeout(2500)
                fname = f"ui_e2e_{_slug(name)}.png"
                page.screenshot(path=str(SHOTS / fname))
                captured.append(fname)
            # scenario workflow: SRM incident in the analyzer tab
            page.get_by_role("tab", name="Experiment analyzer").click()
            page.wait_for_timeout(1500)
            page.get_by_role("combobox").first.click()
            page.get_by_role("option", name="SRM incident (broken assignment)").click()
            page.wait_for_timeout(3000)
            page.screenshot(path=str(SHOTS / "ui_scenario_srm_incident.png"))
            captured.append("ui_scenario_srm_incident.png")
            browser.close()
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
    (SHOTS / "manifest.json").write_text(json.dumps(captured, indent=1), encoding="utf-8")
    print(f"captured {len(captured)} screenshots -> {SHOTS}")
    return captured


if __name__ == "__main__":
    main()
