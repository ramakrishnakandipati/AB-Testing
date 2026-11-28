import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.inference import SCENARIOS
from src.utils.logger import ROOT

pytestmark = pytest.mark.skipif(not (ROOT / "output/models/manifest.json").exists(), reason="run the pipeline first")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and "gpu" in r and r["models_loaded"]


def test_summary(client):
    r = client.get("/experiment-summary").json()
    assert 0 < r["control_cvr"] < r["treatment_cvr"] < 0.01
    assert "z_test" in r["frequentist"] and "beta_binomial" in r["bayesian"]


def test_predict_and_recommend(client):
    s = SCENARIOS["Mobile family, peak season"]
    u = client.post("/predict-uplift", json=s).json()
    assert "consensus_cate_mean" in u and len(u["cate_by_model"]) >= 5
    r = client.post("/recommend-layout", json=s).json()
    assert r["recommended_layout"] in ("vertical_step_by_step", "horizontal_bar")
    assert 0 < r["p_conversion_horizontal"] < 1 and r["latency_ms"] > 0


def test_validation_error(client):
    assert client.post("/recommend-layout", json={"device_type": "fax"}).status_code == 422
    assert client.post("/recommend-layout", json={"lead_time_days": -3}).status_code == 422
