"""Command line for the whole pipeline.

  python -m dubai_mlops.cli prepare            # raw file -> features
  python -m dubai_mlops.cli train [--cutoff D] # candidate model (default: day after last sale)
  python -m dubai_mlops.cli promote [--version vN]
  python -m dubai_mlops.cli monitor [--month YYYY-MM]
  python -m dubai_mlops.cli refresh-features   # daily: fresh history tables for the API, no retraining
  python -m dubai_mlops.cli retrain            # monitor, train challenger, gate, promote
  python -m dubai_mlops.cli schedule           # restart-safe loop: daily refresh + 30-day retrain
  python -m dubai_mlops.cli inputs             # report on what the API has been asked
  python -m dubai_mlops.cli simulate           # replay 2025-26 month by month (resumable)
  python -m dubai_mlops.cli status
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd


def _features():
    from . import config
    from .data import load_features, prepare
    if not config.data_path("processed_file").exists():
        prepare()
    return load_features()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dubai_mlops")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--force", action="store_true")
    p = sub.add_parser("train"); p.add_argument("--cutoff"); p.add_argument("--no-mlflow", action="store_true")
    p = sub.add_parser("promote"); p.add_argument("--version")
    p = sub.add_parser("monitor"); p.add_argument("--month"); p.add_argument("--version")
    sub.add_parser("retrain")
    p = sub.add_parser("refresh-features"); p.add_argument("--as-of")
    sub.add_parser("schedule")
    sub.add_parser("inputs")
    p = sub.add_parser("simulate")
    p.add_argument("--first", default="2025-01")
    p.add_argument("--last", default="2026-10")
    p.add_argument("--budget-seconds", type=float, default=1e9)
    sub.add_parser("status")
    a = ap.parse_args(argv)

    from . import registry
    if a.cmd == "prepare":
        from .data import prepare
        prepare(force=a.force)
    elif a.cmd == "train":
        from .train import train
        d = _features()
        cutoff = a.cutoff or str((d["date"].max() + pd.Timedelta(days=1)).date())
        train(d, cutoff, log_mlflow=not a.no_mlflow)
    elif a.cmd == "promote":
        from .promote import promote
        version = a.version or registry.read()["history"][-1]["version"]
        promote(version, _features())
    elif a.cmd == "monitor":
        from .monitor import latest_full_month, monitor
        d = _features()
        rep = monitor(d, a.month or latest_full_month(d), a.version)
        return 3 if rep["retrain"] else 0   # non-zero exit lets a scheduler react
    elif a.cmd == "retrain":
        from .monitor import latest_full_month, monitor
        from .promote import promote
        from .train import train
        d = _features()
        champ = registry.champion()
        if champ:
            month = latest_full_month(d)
            try:
                monitor(d, month)
            except ValueError as e:
                print(f"monitor skipped: {e}")
        meta = train(d, str((d["date"].max() + pd.Timedelta(days=1)).date()))
        promote(meta["version"], d)
        from .serving import refresh_features
        refresh_features(d)
    elif a.cmd == "refresh-features":
        from .serving import refresh_features
        refresh_features(_features(), a.as_of)
    elif a.cmd == "schedule":
        from .jobs import schedule
        schedule()
    elif a.cmd == "inputs":
        from .jobs import inputs_report
        print(json.dumps(inputs_report(), indent=1))
    elif a.cmd == "simulate":
        from .simulate import simulate
        st = simulate(_features(), a.first, a.last, a.budget_seconds)
        if "summary" in st:
            print(json.dumps(st["summary"], indent=1))
    elif a.cmd == "status":
        print(json.dumps(registry.read(), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
