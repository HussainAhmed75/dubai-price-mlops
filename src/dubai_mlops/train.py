"""Step 2: train a candidate model for a cutoff date and package it.

For cutoff C (the first day the model must not know about):
  1. evaluation fit  : train on [model_start, C - holdout)  -> score the holdout window
                       (gives the promotion score, the monitoring reference error
                        and the split-conformal interval)
  2. deployable fit  : same settings, train on [model_start, C)
  3. bundle          : model + meta + serving snapshot (as of C) + drift reference
  4. MLflow          : params, metrics, the bundle, and a registered model version
Nothing here looks at sales on or after C.
"""
from __future__ import annotations

import hashlib
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, registry
from .features import CATEGORICAL, FEATURES
from .metrics import DRIFT_SOURCE, baseline_building, price_metrics, split_conformal_half_width
from .snapshot import build_snapshot, save_snapshot


def lgbm_params() -> dict:
    m = config.params()["model"]
    return dict(objective="regression", learning_rate=m["learning_rate"], n_estimators=m["n_estimators"],
                num_leaves=m["num_leaves"], min_child_samples=m["min_child_samples"],
                colsample_bytree=m["colsample_bytree"], subsample=m["subsample"], subsample_freq=1,
                reg_lambda=m["reg_lambda"], min_split_gain=m["min_split_gain"],
                random_state=m["seed"], n_jobs=m["n_threads"], deterministic=True,
                force_row_wise=True, verbose=-1)


def fit(rows: pd.DataFrame) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**lgbm_params()).fit(rows[FEATURES], rows["log_psm"])


def window(d: pd.DataFrame, start, end) -> pd.DataFrame:
    return d[(d["date"] >= pd.Timestamp(start)) & (d["date"] < pd.Timestamp(end))]


def _data_fingerprint(rows: pd.DataFrame) -> str:
    h = hashlib.sha256(pd.util.hash_pandas_object(rows[["transaction_id", "log_psm"]], index=False).values)
    return h.hexdigest()[:16]


def train(d: pd.DataFrame, cutoff: str, log_mlflow: bool = True) -> dict:
    p = config.params()
    cutoff = pd.Timestamp(cutoff)
    hold = pd.Timedelta(days=p["promotion"]["holdout_days"])
    start = p["data"]["model_start"]
    t0 = time.time()

    train_eval = window(d, start, cutoff - hold)
    holdout = window(d, cutoff - hold, cutoff)
    train_all = window(d, start, cutoff)
    if len(holdout) < 500:
        raise ValueError(f"only {len(holdout)} sales in the holdout window before {cutoff.date()}")

    m_eval = fit(train_eval)
    pred = m_eval.predict(holdout[FEATURES])
    ev = price_metrics(holdout["log_psm"], pred)
    rule = price_metrics(holdout["log_psm"], baseline_building(holdout))
    half_width = split_conformal_half_width(holdout["log_psm"] - pred, p["interval"]["nominal_coverage"])

    model = fit(train_all)

    version = registry.next_version()
    out = registry.bundle_dir(version)
    out.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(out / "model.txt"))
    save_snapshot(build_snapshot(d, cutoff), out / "snapshot")
    ref_days = p["monitoring"]["reference_days"]
    ref = window(d, cutoff - pd.Timedelta(days=ref_days), cutoff)
    ref[DRIFT_SOURCE].sample(min(len(ref), 50_000), random_state=0) \
        .to_parquet(out / "drift_reference.parquet", index=False)
    pd.DataFrame({"transaction_id": holdout["transaction_id"].to_numpy(), "pred": pred}) \
        .to_parquet(out / "holdout_predictions.parquet", index=False)

    meta = {
        "version": version,
        "model_name": p["model"]["name"],
        "cutoff": str(cutoff.date()),
        "trained_on": {"from": str(train_all["date"].min().date()),
                       "to": str(train_all["date"].max().date()), "rows": int(len(train_all)),
                       "data_fingerprint": _data_fingerprint(train_all)},
        "holdout": {"from": str(holdout["date"].min().date()), "to": str(holdout["date"].max().date()),
                    "model": ev, "building_rule": rule},
        "interval": {"nominal_coverage": p["interval"]["nominal_coverage"], "half_width_log": half_width},
        "features": FEATURES,
        "categorical": CATEGORICAL,
        "categories": {c: [str(x) for x in d[c].cat.categories] for c in CATEGORICAL},
        "params": lgbm_params(),
        "train_seconds": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    registry.record(version, "trained", {"cutoff": meta["cutoff"],
                                         "holdout_mdape_pct": round(ev["mdape_pct"], 3)})
    if log_mlflow:
        _log_mlflow(meta, out, model)
    print(f"{version}: cutoff {meta['cutoff']}  holdout MdAPE {ev['mdape_pct']:.3f}% "
          f"(building rule {rule['mdape_pct']:.3f}%)  {meta['train_seconds']}s")
    return meta


def _log_mlflow(meta: dict, out, model) -> None:
    try:
        import mlflow
        mlflow.set_tracking_uri(config.MLFLOW_URI)
        mlflow.set_experiment("dubai-price")
        with mlflow.start_run(run_name=f"{meta['version']}-cutoff-{meta['cutoff']}") as run:
            mlflow.log_params({k: v for k, v in meta["params"].items() if k not in ("verbose",)})
            mlflow.log_params({"cutoff": meta["cutoff"], "train_rows": meta["trained_on"]["rows"],
                               "data_fingerprint": meta["trained_on"]["data_fingerprint"]})
            mlflow.log_metrics({f"holdout_{k}": v for k, v in meta["holdout"]["model"].items() if k != "n"})
            mlflow.log_metric("holdout_building_rule_mdape_pct", meta["holdout"]["building_rule"]["mdape_pct"])
            mlflow.log_metric("interval_half_width_log", meta["interval"]["half_width_log"])
            mlflow.set_tags({"bundle_version": meta["version"]})
            mlflow.log_artifacts(str(out), artifact_path="bundle")
            mlflow.lightgbm.log_model(model.booster_, name="model",
                                      registered_model_name=meta["model_name"])
            meta["mlflow_run_id"] = run.info.run_id
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
    except Exception as e:  # tracking must never break training
        print(f"[mlflow] skipped: {e}")


def load_bundle(version: str) -> tuple[lgb.Booster, dict]:
    folder = registry.bundle_dir(version)
    meta = json.loads((folder / "meta.json").read_text())
    return lgb.Booster(model_file=str(folder / "model.txt")), meta


def predict_rows(booster: lgb.Booster, meta: dict, rows: pd.DataFrame) -> np.ndarray:
    X = rows[meta["features"]].copy()
    for c in meta["categorical"]:
        X[c] = pd.Categorical(X[c].astype(object), categories=meta["categories"][c])
    return booster.predict(X)
