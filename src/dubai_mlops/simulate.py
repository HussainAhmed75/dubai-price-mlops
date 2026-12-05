"""Replay 2025-26 month by month, as if each month of sales arrived live.

Policies (same model settings everywhere):
  frozen_no_refresh   train once at the start; the API's history tables are never refreshed
  frozen              train once; history tables refreshed daily (no retraining)
  triggered           like `frozen`, but after each month the monitor may ask for a retrain;
                      the challenger goes live unless the bootstrap gate says it is clearly worse
  monthly_no_refresh  retrain on the 1st of each month; history frozen until the next retrain
  monthly             retrain on the 1st of each month; history refreshed daily
"Refreshed daily" = point-in-time features (what the pipeline's own features give);
"no refresh" = features rebuilt from the snapshot frozen at the model's cutoff, exactly
what the API would compute without the daily `refresh-features` job.

A model with cutoff C is deterministic, so one fit per cutoff is cached on disk and shared
by every policy; the replay stops and resumes.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config
from .features import FEATURES
from .metrics import DRIFT_SOURCE, ape, price_metrics, split_conformal_half_width
from .monitor import month_bounds, month_report
from .promote import gate
from .snapshot import Lookup, build_snapshot, rows_as_served
from .train import fit, predict_rows, window

SIM = config.ARTIFACTS / "simulation"
POLICIES = ["frozen_no_refresh", "frozen", "triggered", "monthly_no_refresh", "monthly"]


def _folder(cutoff) -> Path:
    return SIM / "models" / str(pd.Timestamp(cutoff).date())


def _cached_model(d: pd.DataFrame, cutoff) -> tuple[lgb.Booster, dict]:
    cutoff = pd.Timestamp(cutoff)
    folder = _folder(cutoff)
    if (folder / "meta.json").exists():
        return lgb.Booster(model_file=str(folder / "model.txt")), json.loads((folder / "meta.json").read_text())
    p = config.params()
    hold = pd.Timedelta(days=p["promotion"]["holdout_days"])
    holdout = window(d, cutoff - hold, cutoff)
    m_eval = fit(window(d, p["data"]["model_start"], cutoff - hold))
    pred = m_eval.predict(holdout[FEATURES])
    model = fit(window(d, p["data"]["model_start"], cutoff))
    cats = [c for c in FEATURES if str(d[c].dtype) == "category"]
    meta = {"version": f"sim-{cutoff.date()}", "cutoff": str(cutoff.date()),
            "holdout": {"from": str(holdout["date"].min().date()), "to": str(holdout["date"].max().date()),
                        "model": price_metrics(holdout["log_psm"], pred)},
            "interval": {"half_width_log": split_conformal_half_width(
                holdout["log_psm"] - pred, p["interval"]["nominal_coverage"])},
            "features": FEATURES, "categorical": cats,
            "categories": {c: [str(x) for x in d[c].cat.categories] for c in cats}}
    folder.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(folder / "model.txt"))
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    ref = window(d, cutoff - pd.Timedelta(days=p["monitoring"]["reference_days"]), cutoff)
    ref[DRIFT_SOURCE].sample(min(len(ref), 50_000), random_state=0) \
        .to_parquet(folder / "drift_reference.parquet", index=False)
    pd.DataFrame({"transaction_id": holdout["transaction_id"].to_numpy(), "pred": pred}) \
        .to_parquet(folder / "holdout_predictions.parquet", index=False)
    return model.booster_, meta


def _holdout_preds(d, cutoff) -> pd.DataFrame:
    """Evaluation-fit predictions on the 30 days before `cutoff` (re-fit if an older cache lacks them)."""
    f = _folder(cutoff) / "holdout_predictions.parquet"
    if not f.exists():
        p = config.params()
        cutoff = pd.Timestamp(cutoff)
        hold = pd.Timedelta(days=p["promotion"]["holdout_days"])
        holdout = window(d, cutoff - hold, cutoff)
        pred = fit(window(d, p["data"]["model_start"], cutoff - hold)).predict(holdout[FEATURES])
        pd.DataFrame({"transaction_id": holdout["transaction_id"].to_numpy(), "pred": pred}).to_parquet(f, index=False)
    return pd.read_parquet(f)


_LK: dict[str, Lookup] = {}


def _stale_rows(d, rows, as_of) -> pd.DataFrame:
    key = str(pd.Timestamp(as_of).date())
    if key not in _LK:
        _LK.clear()
        _LK[key] = Lookup(build_snapshot(d, as_of))
    X = rows_as_served(rows, _LK[key])
    for c in [c for c in FEATURES if str(d[c].dtype) == "category"]:
        X[c] = X[c].astype(object)
    return X


def _ref(cutoff):
    return pd.read_parquet(_folder(cutoff) / "drift_reference.parquet")


def simulate(d: pd.DataFrame, first_month: str, last_month: str, budget_s: float = 1e9) -> dict:
    SIM.mkdir(parents=True, exist_ok=True)
    state_file = SIM / "state.json"
    start = str(month_bounds(first_month)[0].date())
    if state_file.exists():
        st = json.loads(state_file.read_text())
    else:
        st = {"first_month": first_month, "last_month": last_month, "start_cutoff": start,
              "triggered_champion": start, "months": [], "decisions": []}
    t0 = time.time()
    months = pd.period_range(first_month, last_month, freq="M").strftime("%Y-%m").tolist()
    done = {m["month"] for m in st["months"]}
    pred_dir = SIM / "predictions"
    pred_dir.mkdir(exist_ok=True)
    for month in months:
        if month in done:
            continue
        if time.time() - t0 > budget_s:
            print("time budget reached; run again to resume")
            break
        s, e = month_bounds(month)
        rows = window(d, s, e)
        cut = {"frozen_no_refresh": start, "frozen": start, "triggered": st["triggered_champion"],
               "monthly_no_refresh": str(s.date()), "monthly": str(s.date())}
        preds = {}
        for pol in POLICIES:
            b, m = _cached_model(d, cut[pol])
            X = _stale_rows(d, rows, m["cutoff"]) if pol.endswith("no_refresh") else rows
            preds[pol] = predict_rows(b, m, X)
        rec = {"month": month, "n_sales": int(len(rows)), "model_cutoff": dict(cut)}
        for pol in POLICIES:
            rec[pol] = price_metrics(rows["log_psm"], preds[pol])["mdape_pct"]
        b, m = _cached_model(d, cut["triggered"])
        rep = month_report(b, m, rows, _ref(cut["triggered"]))
        rec.update({"building_rule": rep["building_rule_mdape_pct"], "psi": rep["psi"],
                    "psi_alerts": rep["psi_alerts"], "interval_coverage_pct": rep["interval_coverage_pct"],
                    "monitor_says_retrain": rep["retrain"]})
        if rep["retrain"] and month != months[-1]:
            cb, cm = _cached_model(d, e)
            hp = _holdout_preds(d, e)
            hold = window(d, cm["holdout"]["from"], pd.Timestamp(cm["holdout"]["to"]) + pd.Timedelta(days=1)) \
                .merge(hp, on="transaction_id")
            g = gate(ape(hold["log_psm"], hold["pred"]), ape(hold["log_psm"], predict_rows(b, m, hold)))
            st["decisions"].append({"after_month": month, "challenger_cutoff": cm["cutoff"],
                                    "champion_cutoff": m["cutoff"], **g})
            if g["promoted"]:
                st["triggered_champion"] = cm["cutoff"]
        pd.DataFrame({"transaction_id": rows["transaction_id"].to_numpy(), "month": month,
                      "log_psm": rows["log_psm"].to_numpy(),
                      "area_sqm": rows["area_sqm"].to_numpy(), **preds}) \
            .to_parquet(pred_dir / f"{month}.parquet", index=False)
        st["months"].append(rec)
        state_file.write_text(json.dumps(st, indent=1))
        print(f"{month}: " + "  ".join(f"{p} {rec[p]:.2f}" for p in POLICIES)
              + f"  rule {rec['building_rule']:.2f}  retrain? {rec['monitor_says_retrain']}", flush=True)
    if len(st["months"]) == len(months):
        st["summary"] = summarize(st)
        state_file.write_text(json.dumps(st, indent=1))
    return st


def summarize(st: dict, n_boot: int = 500) -> dict:
    """Pooled over every replayed sale, plus a month-block bootstrap for the
    differences between policies (months are resampled, not single sales,
    because errors within a month move together)."""
    P = pd.concat([pd.read_parquet(SIM / "predictions" / f"{m['month']}.parquet") for m in st["months"]],
                  ignore_index=True)
    out = {p: {k: round(v, 3) if isinstance(v, float) else v
               for k, v in price_metrics(P["log_psm"], P[p]).items()} for p in POLICIES}
    A = {p: ape(P["log_psm"], P[p]) for p in POLICIES}
    month_idx = [np.where(P["month"].to_numpy() == m["month"])[0] for m in st["months"]]
    rng = np.random.default_rng(0)
    diffs = {k: [] for k in ("monthly_minus_frozen", "frozen_minus_frozen_no_refresh",
                             "monthly_minus_monthly_no_refresh", "triggered_minus_frozen")}
    for _ in range(n_boot):
        idx = np.concatenate([month_idx[i] for i in rng.integers(0, len(month_idx), len(month_idx))])
        med = {p: np.median(A[p][idx]) * 100 for p in POLICIES}
        diffs["monthly_minus_frozen"].append(med["monthly"] - med["frozen"])
        diffs["frozen_minus_frozen_no_refresh"].append(med["frozen"] - med["frozen_no_refresh"])
        diffs["monthly_minus_monthly_no_refresh"].append(med["monthly"] - med["monthly_no_refresh"])
        diffs["triggered_minus_frozen"].append(med["triggered"] - med["frozen"])
    out["differences_pct_points"] = {
        k: {"point": round(float(np.median(A[k.split("_minus_")[0]]) - np.median(A[k.split("_minus_")[1]])) * 100, 3),
            "ci95": [round(float(np.quantile(v, 0.025)), 3), round(float(np.quantile(v, 0.975)), 3)]}
        for k, v in diffs.items()}
    out["n_models_trained"] = {"frozen_no_refresh": 1, "frozen": 1,
                               "triggered": 1 + sum(1 for x in st["decisions"] if x["promoted"]),
                               "monthly_no_refresh": len(st["months"]), "monthly": len(st["months"])}
    out["retrain_requests"] = sum(1 for m in st["months"] if m["monitor_says_retrain"])
    out["challengers_rejected"] = sum(1 for x in st["decisions"] if not x["promoted"])
    out["months_with_psi_alert"] = sum(1 for m in st["months"] if m["psi_alerts"])
    out["months_frozen_worse_than_rule"] = sum(1 for m in st["months"] if m["frozen"] > m["building_rule"])
    out["months_monthly_better_than_rule"] = sum(1 for m in st["months"] if m["monthly"] < m["building_rule"])
    # what a typical error means in money: median absolute error on the sale price, in AED
    price = np.exp(P["log_psm"]) * P["area_sqm"]
    out["median_price_aed"] = round(float(np.median(price)), 0)
    out["median_abs_error_aed"] = {p: round(float(np.median(np.abs(np.exp(P[p]) * P["area_sqm"] - price))), 0)
                                   for p in POLICIES}
    return out
