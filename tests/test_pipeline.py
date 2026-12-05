import pandas as pd
import pytest

from dubai_mlops import registry
from dubai_mlops.monitor import monitor
from dubai_mlops.promote import evaluate_on, promote
from dubai_mlops.train import train


def test_first_model_is_champion_and_beats_rule(champion):
    assert registry.champion() == champion["version"]
    h = champion["holdout"]
    assert h["model"]["mdape_pct"] < h["building_rule"]["mdape_pct"]


def test_model_never_saw_sales_after_cutoff(champion):
    assert pd.Timestamp(champion["trained_on"]["to"]) < pd.Timestamp(champion["cutoff"])


def test_champion_cannot_be_judged_on_its_own_training_data(features, champion):
    with pytest.raises(ValueError):
        evaluate_on(champion["version"], features, "2023-01-01", "2023-02-01")


def test_challenger_gate_records_a_decision(features, champion):
    ch = train(features, "2023-06-01", log_mlflow=False)
    decision = promote(ch["version"], features)
    assert decision["promoted"] in (True, False)
    assert registry.read()["history"][-1]["event"] in ("promoted", "rejected")
    if not decision["promoted"]:
        assert registry.champion() == champion["version"]


def test_monitor_report_fields(features, champion):
    rep = monitor(features, "2023-04", champion["version"])
    for k in ("mdape_pct", "building_rule_mdape_pct", "psi", "retrain", "interval_coverage_pct"):
        assert k in rep
    assert rep["n_sales"] > 0


def test_gate_rejects_only_clearly_worse():
    import numpy as np

    from dubai_mlops.promote import gate
    rng = np.random.default_rng(0)
    base = rng.uniform(0, 0.2, 5000)
    assert gate(base * 1.5, base)["promoted"] is False          # clearly worse
    assert gate(base * 0.7, base)["promoted"] is True           # clearly better
    noisy = gate(base + rng.normal(0, 0.002, 5000), base)       # same model + noise
    assert noisy["promoted"] is True and noisy["ci95"][0] <= 0


def test_refresh_features_moves_api_history(features, champion):
    from fastapi.testclient import TestClient

    from api.main import app
    from dubai_mlops.serving import refresh_features
    c = TestClient(app)
    from dubai_mlops import registry
    from dubai_mlops.train import load_bundle
    cutoff = load_bundle(registry.champion())[1]["cutoff"]
    before = c.get("/health").json()["history_as_of"]
    as_of = refresh_features(features, "2023-06-15")
    after = c.get("/health").json()["history_as_of"]
    assert before == cutoff and after == as_of


def test_stale_rows_equal_training_rows_on_the_snapshot_day(features):
    import numpy as np

    from dubai_mlops.features import CATEGORICAL, FEATURES
    from dubai_mlops.snapshot import Lookup, build_snapshot, rows_as_served
    day = features[features["date"] == "2023-03-01"]
    X = rows_as_served(day, Lookup(build_snapshot(features, "2023-03-01")))
    for col in FEATURES:
        a, b = X[col].to_numpy(), day[col].to_numpy()
        if col in CATEGORICAL:
            assert (a.astype(str) == b.astype(str)).all(), col
        else:
            assert np.allclose(a.astype(float), b.astype(float), equal_nan=True), col


def test_scheduler_tick_is_idempotent(features, champion):
    from dubai_mlops.jobs import tick
    first = tick()      # data ends mid-2023: trains a challenger and refreshes history
    second = tick()     # nothing new happened since: must do nothing
    assert "refreshed history" in first and second == []


def test_inputs_report_reads_the_prediction_log(champion):
    from fastapi.testclient import TestClient

    from api.main import app
    from dubai_mlops.jobs import inputs_report
    c = TestClient(app)
    area = c.get("/areas").json()[0]["area"]
    c.post("/predict", json={"area": area, "property_type": "Unit", "reg_type": "Ready", "area_sqm": 90})
    rep = inputs_report()
    assert rep["single_predictions"] >= 1 and area in rep["top_areas"]
