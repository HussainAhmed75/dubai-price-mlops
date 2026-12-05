import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(champion):
    from api.main import app
    return TestClient(app)


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["model_version"]


def test_predict_returns_price_inside_interval(client):
    area = client.get("/areas").json()[0]["area"]
    r = client.post("/predict", json={"area": area, "property_type": "Unit", "reg_type": "Ready",
                                      "area_sqm": 80, "rooms": 1, "has_parking": True})
    assert r.status_code == 200
    p = r.json()
    lo, hi = p["interval_80"]
    assert lo < p["price_aed"] < hi
    assert p["evidence"]["area_sales_past_365d"] > 0


def test_bigger_home_costs_more(client):
    area = client.get("/areas").json()[0]["area"]
    body = {"area": area, "property_type": "Unit", "reg_type": "Ready", "rooms": 2, "has_parking": True}
    small = client.post("/predict", json={**body, "area_sqm": 70}).json()["price_aed"]
    big = client.post("/predict", json={**body, "area_sqm": 140}).json()["price_aed"]
    assert big > small


def test_validation_errors(client):
    assert client.post("/predict", json={"area": "x", "property_type": "Flat", "reg_type": "Ready",
                                         "area_sqm": 5}).status_code == 422
    r = client.post("/predict", json={"area": "Nowhere Town", "property_type": "Unit",
                                      "reg_type": "Ready", "area_sqm": 80})
    assert r.status_code == 422 and "unknown area" in r.json()["detail"]


def test_batch_and_metrics(client):
    area = client.get("/areas").json()[0]["area"]
    one = {"area": area, "property_type": "Unit", "reg_type": "Ready", "area_sqm": 80}
    assert len(client.post("/predict/batch", json=[one] * 3).json()) == 3
    assert "dubai_api_predictions_total" in client.get("/metrics").text
