"""Jobs that run on their own: the restart-safe scheduler and the live-input report."""
from __future__ import annotations

import json
import time
from collections import Counter

import numpy as np
import pandas as pd

from . import config, registry


def _fresh_features() -> pd.DataFrame:
    """Re-prepare when a newer raw file has been dropped into data/raw."""
    from .data import load_features, prepare
    raw, proc = config.data_path("raw_file"), config.data_path("processed_file")
    if not proc.exists() or raw.stat().st_mtime > proc.stat().st_mtime:
        prepare(force=True)
    return load_features()


def tick() -> list[str]:
    """One scheduler pass. Every decision is read from registry.json, so a
    restarted container simply carries on where it stopped."""
    from .monitor import latest_full_month, monitor
    from .promote import promote
    from .serving import refresh_features
    from .train import train

    did = []
    d = _fresh_features()
    next_day = d["date"].max() + pd.Timedelta(days=1)
    reg = registry.read()
    trained = [h for h in reg["history"] if h["event"] == "trained"]
    last_cutoff = pd.Timestamp(trained[-1]["cutoff"]) if trained else None
    every = config.params()["schedule"]["retrain_every_days"]

    if last_cutoff is None or (next_day - last_cutoff).days >= every:
        champ = registry.champion()
        if champ:
            month = latest_full_month(d)
            if not (config.REPORTS_DIR / f"monitor_{month}_{champ}.json").exists():
                try:
                    monitor(d, month)
                    did.append(f"monitored {month}")
                except ValueError as e:
                    print(f"monitor skipped: {e}")
        meta = train(d, str(next_day.date()))
        promote(meta["version"], d)
        did.append(f"trained {meta['version']}")
        reg = registry.read()

    served = (reg.get("serving_snapshot") or {}).get("as_of")
    if served != str(next_day.date()):
        refresh_features(d, str(next_day.date()))
        did.append("refreshed history")
    return did


def schedule() -> None:
    every = config.params()["schedule"]["check_every_seconds"]
    while True:
        try:
            did = tick()
            print(f"[{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}] scheduler: {', '.join(did) or 'nothing to do'}",
                  flush=True)
        except Exception as e:  # keep the loop alive; the next tick retries
            print(f"scheduler error: {e}", flush=True)
        time.sleep(every)


def inputs_report() -> dict:
    """What the API has been asked: volume, mix, warnings, latency, model versions."""
    f = config.PREDICTION_LOG
    if not f.exists():
        return {"requests": 0}
    rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    single = [r for r in rows if r["kind"] == "single"]
    ms = np.array([r["ms"] for r in rows])
    rep = {
        "requests": len(rows),
        "single_predictions": len(single),
        "batch_requests": len(rows) - len(single),
        "model_versions": dict(Counter(r["model_version"] for r in rows)),
        "top_areas": dict(Counter(r["request"]["area"] for r in single).most_common(10)),
        "property_types": dict(Counter(r["request"]["property_type"] for r in single)),
        "share_with_warnings_pct": round(100 * np.mean([bool(r["response"]["warnings"]) for r in single]), 1)
        if single else 0.0,
        "latency_ms_p50": round(float(np.percentile(ms, 50)), 2),
        "latency_ms_p95": round(float(np.percentile(ms, 95)), 2),
    }
    config.ensure_dirs()
    (config.REPORTS_DIR / "inputs.json").write_text(json.dumps(rep, indent=1))
    return rep
