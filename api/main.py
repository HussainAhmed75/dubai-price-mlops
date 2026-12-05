"""Price API for Dubai homes.

Serves the current champion model. When the registry names a new champion,
the next request loads it (no restart). Every prediction is appended to a
JSON-lines log so live inputs can be monitored later.

Run:  uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import threading
import time
from datetime import date
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from dubai_mlops import config, registry
from dubai_mlops.snapshot import Lookup, feature_row, load_snapshot, to_frame
from dubai_mlops.train import load_bundle

app = FastAPI(title="Dubai home price API", version="1.0.0",
              description="LightGBM trained on official DLD sales. Prices in AED.")

PROCEDURES = Literal["Sell", "Delayed", "Development", "LeaseToOwn", "PaymentPlan", "Other"]


class PredictRequest(BaseModel):
    area: str = Field(..., description="DLD area name (e.g. 'Al Barsha South Fourth') or numeric area id")
    property_type: Literal["Unit", "Villa"]
    reg_type: Literal["Off-Plan", "Ready"]
    area_sqm: float = Field(..., gt=15, lt=3000, description="Size in square metres")
    rooms: int | None = Field(None, ge=0, le=5, description="Bedrooms; 0 = studio, 5 = 5 or more")
    has_parking: bool | None = None
    procedure: PROCEDURES = "Sell"
    project_name: str | None = Field(None, description="Optional: project name as written by DLD")
    building_name: str | None = Field(None, description="Optional: building name as written by DLD")

    model_config = {"json_schema_extra": {"examples": [{
        "area": "Al Barsha South Fourth", "property_type": "Unit", "reg_type": "Ready",
        "area_sqm": 75, "rooms": 1, "has_parking": True, "procedure": "Sell"}]}}


class PredictResponse(BaseModel):
    price_aed: float
    price_per_sqm_aed: float
    interval_80: tuple[float, float]
    model_version: str
    history_as_of: str
    evidence: dict
    warnings: list[str]


class _Served:
    """Everything one prediction needs, swapped as ONE object so a request
    never mixes an old model with new history tables (or the reverse)."""

    def __init__(self, version: str):
        self.version = version
        self.booster, self.meta = load_bundle(version)
        folder, self.history_as_of = registry.serving_snapshot_dir(version)
        self.lookup = Lookup(load_snapshot(folder))
        self.key = (version, str(folder))


class _State:
    lock = threading.Lock()
    served: _Served | None = None
    registry_mtime: float = -1.0
    counters = {"requests_total": 0, "predictions_total": 0, "errors_total": 0}
    latency_sum = 0.0


S = _State()


def _current() -> _Served:
    """Return the served bundle, reloading it if the registry changed."""
    mtime = config.REGISTRY_FILE.stat().st_mtime if config.REGISTRY_FILE.exists() else -1.0
    served = S.served
    if served is not None and mtime == S.registry_mtime:
        return served
    with S.lock:
        champ = registry.champion()
        if champ is None:
            raise HTTPException(503, "no champion model yet: run the training pipeline first")
        folder, _ = registry.serving_snapshot_dir(champ)
        if S.served is None or S.served.key != (champ, str(folder)):
            S.served = _Served(champ)          # single atomic assignment
        S.registry_mtime = mtime
        return S.served


def _predict(reqs: list[PredictRequest]) -> tuple[list[PredictResponse], str]:
    sv = _current()
    lk, meta = sv.lookup, sv.meta
    rows, notes = [], []
    for r in reqs:
        aid = lk.area_id(r.area)
        if aid is None:
            raise HTTPException(422, f"unknown area '{r.area}'. GET /areas lists valid names")
        row = feature_row(lk, area_id=aid, property_type=r.property_type, reg_type=r.reg_type,
                          area_sqm=r.area_sqm, rooms=r.rooms, has_parking=r.has_parking,
                          procedure=r.procedure, project_name=r.project_name,
                          building_name=r.building_name, sale_date=lk.as_of)
        w = []
        if row["seg_n_365"] < 20:
            w.append(f"only {int(row['seg_n_365'])} sales of this type in this area in the past year: low confidence")
        if r.building_name and row["bldg_n_all"] == 0:
            w.append("building not found in the sales history: estimated as a new building")
        if r.project_name and row["proj_n_all"] == 0:
            w.append("project not found in the sales history: estimated as a new project")
        rows.append(row)
        notes.append((w, row))
    pred = sv.booster.predict(to_frame(rows, meta))
    hw = meta["interval"]["half_width_log"]
    out = []
    for r, p, (w, row) in zip(reqs, pred, notes, strict=True):
        psm = float(np.exp(p))
        out.append(PredictResponse(
            price_aed=round(psm * r.area_sqm, -3),
            price_per_sqm_aed=round(psm, 0),
            interval_80=(round(float(np.exp(p - hw)) * r.area_sqm, -3), round(float(np.exp(p + hw)) * r.area_sqm, -3)),
            model_version=sv.version, history_as_of=str(lk.as_of.date()),
            evidence={"area_sales_past_365d": int(row["area_n_365"]),
                      "same_type_sales_past_365d": int(row["seg_n_365"]),
                      "project_sales_ever": int(row["proj_n_all"]),
                      "building_sales_ever": int(row["bldg_n_all"])},
            warnings=w))
    return out, sv.version


def _log(kind: str, payload, result, ms: float, version: str):
    try:
        config.ensure_dirs()
        with open(config.PREDICTION_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), "kind": kind, "ms": round(ms, 2),
                                "model_version": version, "request": payload, "response": result}) + "\n")
    except OSError:
        pass


@app.get("/health")
def health():
    try:
        sv = _current()
        return {"status": "ok", "model_version": sv.version, "history_as_of": sv.history_as_of}
    except HTTPException as e:
        return {"status": "no-model", "detail": e.detail}


@app.get("/model")
def model_info():
    sv = _current()
    m = sv.meta
    return {"version": m["version"], "cutoff": m["cutoff"], "history_as_of": sv.history_as_of,
            "trained_on": m["trained_on"],
            "holdout": m["holdout"], "interval": m["interval"], "mlflow_run_id": m.get("mlflow_run_id"),
            "today": str(date.today())}


@app.get("/areas")
def areas(limit: int = 300):
    a = _current().lookup.tables["areas"].head(limit)
    return [{"area": n, "area_id": int(i), "sales_past_3y": int(k)}
            for i, n, k in a[["area_id", "area_name_en", "n_sales_3y"]].itertuples(index=False)]


@app.get("/areas/{area}/projects")
def projects(area: str, limit: int = 100):
    lk = _current().lookup
    aid = lk.area_id(area)
    if aid is None:
        raise HTTPException(404, f"unknown area '{area}'")
    p = lk.tables["projects"]
    p = p[p["area_id"] == aid].head(limit)
    return [{"project": n, "sales_past_3y": int(k)}
            for n, k in p[["project_name", "n_sales_3y"]].itertuples(index=False)]


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t = time.perf_counter()
    S.counters["requests_total"] += 1
    try:
        res, version = _predict([req])
        res = res[0]
    except HTTPException:
        S.counters["errors_total"] += 1
        raise
    ms = (time.perf_counter() - t) * 1000
    S.counters["predictions_total"] += 1
    S.latency_sum += ms
    _log("single", req.model_dump(), res.model_dump(), ms, version)
    return res


@app.post("/predict/batch", response_model=list[PredictResponse])
def predict_batch(reqs: list[PredictRequest]):
    if not 1 <= len(reqs) <= 1000:
        raise HTTPException(422, "send between 1 and 1000 homes")
    t = time.perf_counter()
    S.counters["requests_total"] += 1
    try:
        res, version = _predict(reqs)
    except HTTPException:
        S.counters["errors_total"] += 1
        raise
    ms = (time.perf_counter() - t) * 1000
    S.counters["predictions_total"] += len(res)
    S.latency_sum += ms
    _log("batch", {"n": len(reqs)}, {"n": len(res)}, ms, version)
    return res


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    """Prometheus text format."""
    lines = []
    for k, v in S.counters.items():
        lines += [f"# TYPE dubai_api_{k} counter", f"dubai_api_{k} {v}"]
    lines += ["# TYPE dubai_api_latency_ms_sum counter", f"dubai_api_latency_ms_sum {S.latency_sum:.3f}"]
    v = S.served.version if S.served else "none"
    lines += [f'dubai_api_model_info{{version="{v}"}} 1']
    return "\n".join(lines) + "\n"
