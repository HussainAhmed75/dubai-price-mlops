"""Step 4: monitoring.

Sale prices are known the day a sale is registered, so every new month gives
real labels. For a month of new sales we measure, for the serving model:
  * accuracy  : median % error, share within ±10 %, interval coverage,
                and the building rule on the same sales for context
  * drift     : PSI of key features against the last year of training rows
and decide whether to retrain: the month's median error is more than
`mdape_trigger_pct_points` above the error the model had on its own holdout.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config, registry
from .metrics import baseline_building, drift_frame, price_metrics, psi
from .train import load_bundle, predict_rows, window


def month_bounds(month: str):
    s = pd.Timestamp(f"{month}-01")
    return s, s + pd.offsets.MonthBegin(1)


def month_report(booster, meta: dict, rows: pd.DataFrame, reference: pd.DataFrame) -> dict:
    mon = config.params()["monitoring"]
    pred = predict_rows(booster, meta, rows)
    acc = price_metrics(rows["log_psm"], pred)
    hw = meta["interval"]["half_width_log"]
    coverage = float(np.mean(np.abs(rows["log_psm"].to_numpy() - pred) <= hw) * 100)
    rule = price_metrics(rows["log_psm"], baseline_building(rows))["mdape_pct"]
    ref, cur = drift_frame(reference), drift_frame(rows)
    drift = {f: round(psi(ref[f], cur[f]), 4) for f in mon["psi_features"]}
    ref_err = meta["holdout"]["model"]["mdape_pct"]
    err_gap = acc["mdape_pct"] - ref_err
    retrain = err_gap > mon["mdape_trigger_pct_points"]
    reasons = []
    if retrain:
        reasons.append(f"median error {acc['mdape_pct']:.2f}% is {err_gap:.2f} pts above the "
                       f"{ref_err:.2f}% measured at training")
    alerts = [f for f, v in drift.items() if v >= mon["psi_alert"]]
    warns = [f for f, v in drift.items() if mon["psi_warn"] <= v < mon["psi_alert"]]
    return {
        "model_version": meta["version"], "model_cutoff": meta["cutoff"],
        "n_sales": acc["n"], "mdape_pct": round(acc["mdape_pct"], 3),
        "within_10pct": round(acc["within_10pct"], 2),
        "interval_coverage_pct": round(coverage, 2),
        "building_rule_mdape_pct": round(rule, 3),
        "reference_mdape_pct": round(ref_err, 3),
        "psi": drift, "psi_alerts": alerts, "psi_warnings": warns,
        "retrain": bool(retrain), "reasons": reasons,
    }


def monitor(d: pd.DataFrame, month: str, version: str | None = None) -> dict:
    version = version or registry.champion()
    if version is None:
        raise RuntimeError("no champion model: run `train` and `promote` first")
    booster, meta = load_bundle(version)
    s, e = month_bounds(month)
    if s < pd.Timestamp(meta["cutoff"]):
        raise ValueError(f"{version} was trained on sales up to {meta['cutoff']}; month {month} is not new to it")
    rows = window(d, s, e)
    if rows.empty:
        raise ValueError(f"no sales in {month}")
    ref = pd.read_parquet(registry.bundle_dir(version) / "drift_reference.parquet")
    rep = {"month": month, "days_with_sales": int(rows["date"].dt.date.nunique()),
           **month_report(booster, meta, rows, ref)}
    config.ensure_dirs()
    (config.REPORTS_DIR / f"monitor_{month}_{version}.json").write_text(json.dumps(rep, indent=1))
    flag = "RETRAIN" if rep["retrain"] else "ok"
    print(f"{month} {version}: MdAPE {rep['mdape_pct']}% (ref {rep['reference_mdape_pct']}%), "
          f"rule {rep['building_rule_mdape_pct']}%, PSI alerts {rep['psi_alerts']} -> {flag}")
    return rep


def latest_full_month(d: pd.DataFrame) -> str:
    last = d["date"].max()
    end_of_month = (last + pd.offsets.MonthEnd(0)).normalize()
    if last.normalize() == end_of_month:
        return last.strftime("%Y-%m")
    return (last.replace(day=1) - pd.Timedelta(days=1)).strftime("%Y-%m")
