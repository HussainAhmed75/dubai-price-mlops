"""Step 3: champion / challenger.

Both models are scored on the challenger's 30-day holdout: sales that neither
trained on (the champion's cutoff is earlier). The challenger is promoted
unless it is CLEARLY worse: the 95% paired-bootstrap interval of
(challenger - champion) median % error lies entirely above a margin for
training randomness (a different seed alone moves the error, see
results/seed_check.json). Differences inside the noise favour the fresher model. The first model is promoted
automatically.

Note: the challenger's holdout score comes from its evaluation fit (trained
without the holdout); the model that goes live is the same recipe refit on
all sales up to the cutoff. That is the standard trade: an honest estimate,
then use every sale for the deployed model.
"""
from __future__ import annotations

import pandas as pd

from . import config, registry
from .metrics import ape, paired_bootstrap_mdape_diff, price_metrics
from .train import load_bundle, predict_rows, window


def evaluate_on(version: str, d: pd.DataFrame, start, end) -> dict:
    booster, meta = load_bundle(version)
    if pd.Timestamp(meta["cutoff"]) > pd.Timestamp(start):
        raise ValueError(f"{version} trained on sales after {start}: not a fair comparison")
    rows = window(d, start, end)
    return price_metrics(rows["log_psm"], predict_rows(booster, meta, rows))


def gate(ape_challenger, ape_champion) -> dict:
    p = config.params()["promotion"]
    b = paired_bootstrap_mdape_diff(ape_challenger, ape_champion, p["bootstrap_samples"], p["confidence"])
    margin = p.get("training_noise_margin_pct_points", 0.0)
    clearly_worse = b["ci_low"] > margin
    if clearly_worse:
        reason = "challenger clearly worse (whole interval above the training-noise margin)"
    elif b["ci_high"] < -margin:
        reason = "challenger clearly better"
    else:
        reason = "difference within noise: fresher model goes live"
    return {"promoted": not clearly_worse, "reason": reason,
            "diff_pct_points": round(b["diff_pct_points"], 3),
            "ci95": [round(b["ci_low"], 3), round(b["ci_high"], 3)]}


def promote(challenger: str, d: pd.DataFrame) -> dict:
    _, cmeta = load_bundle(challenger)
    champ = registry.champion()
    ch = cmeta["holdout"]["model"]["mdape_pct"]
    if champ is None:
        decision = {"promoted": True, "reason": "first model", "challenger_mdape_pct": round(ch, 3)}
    else:
        hp = pd.read_parquet(registry.bundle_dir(challenger) / "holdout_predictions.parquet")
        start = cmeta["holdout"]["from"]
        end = pd.Timestamp(cmeta["holdout"]["to"]) + pd.Timedelta(days=1)
        rows = window(d, start, end).merge(hp, on="transaction_id", how="inner")
        booster, meta = load_bundle(champ)
        if pd.Timestamp(meta["cutoff"]) > pd.Timestamp(start):
            raise ValueError(f"{champ} trained on sales after {start}: not a fair comparison")
        champ_pred = predict_rows(booster, meta, rows)
        g = gate(ape(rows["log_psm"], rows["pred"]), ape(rows["log_psm"], champ_pred))
        decision = {"champion": champ, "challenger_mdape_pct": round(ch, 3),
                    "champion_mdape_pct": round(price_metrics(rows["log_psm"], champ_pred)["mdape_pct"], 3),
                    "n_sales": int(len(rows)), **g}
    registry.record(challenger, "promoted" if decision["promoted"] else "rejected", decision)
    if decision["promoted"]:
        _mlflow_alias(cmeta)
    print(f"{challenger}: {'PROMOTED' if decision['promoted'] else 'rejected'} — {decision['reason']}")
    return decision


def _mlflow_alias(meta: dict) -> None:
    try:
        import mlflow
        from mlflow import MlflowClient
        mlflow.set_tracking_uri(config.MLFLOW_URI)
        c = MlflowClient()
        vs = [v for v in c.search_model_versions(f"name='{meta['model_name']}'")
              if v.run_id == meta.get("mlflow_run_id")]
        if vs:
            c.set_registered_model_alias(meta["model_name"], "champion", vs[0].version)
            print(f"[mlflow] alias 'champion' -> version {vs[0].version}")
        else:
            print("[mlflow] no registered version found for this run; alias not set")
    except Exception as e:
        print(f"[mlflow] alias skipped: {e}")
