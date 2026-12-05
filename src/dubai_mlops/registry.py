"""A tiny file-based model registry that the API reads.

MLflow keeps the full history of runs and registered versions; this JSON file
holds the one fact the serving side needs: which version is the champion.
It is written atomically, so the API never reads half a file.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from . import config


def read() -> dict:
    if config.REGISTRY_FILE.exists():
        return json.loads(config.REGISTRY_FILE.read_text())
    return {"champion": None, "history": []}


def _write(reg: dict) -> None:
    config.ensure_dirs()
    tmp = config.REGISTRY_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, indent=1))
    os.replace(tmp, config.REGISTRY_FILE)


def next_version() -> str:
    existing = [int(p.name[1:]) for p in config.MODELS_DIR.glob("v*") if p.name[1:].isdigit()]
    return f"v{max(existing, default=0) + 1}"


def champion() -> str | None:
    return read()["champion"]


def record(version: str, event: str, detail: dict) -> None:
    reg = read()
    if event == "promoted":
        reg["champion"] = version
    reg["history"].append({"version": version, "event": event,
                           "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           **detail})
    _write(reg)


def bundle_dir(version: str):
    return config.MODELS_DIR / version


def set_serving_snapshot(as_of: str, folder) -> None:
    """Fresh history tables for the API (no retraining): written by `refresh-features`."""
    reg = read()
    reg["serving_snapshot"] = {"as_of": as_of, "path": str(folder),
                               "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    _write(reg)


def serving_snapshot_dir(version: str):
    """Newest history tables valid for `version`: the refreshed ones if they are
    newer than the model's own cutoff, else the snapshot inside the bundle."""
    import json
    from pathlib import Path
    reg = read()
    meta = json.loads((bundle_dir(version) / "meta.json").read_text())
    s = reg.get("serving_snapshot")
    if s and s["as_of"] >= meta["cutoff"] and Path(s["path"]).exists():
        return Path(s["path"]), s["as_of"]
    return bundle_dir(version) / "snapshot", meta["cutoff"]
