"""Paths and settings. Every path can be moved with an environment variable,
so the same code runs on a laptop, in Docker and in CI."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("DUBAI_HOME", Path(__file__).resolve().parents[2]))
CONFIG_FILE = Path(os.environ.get("DUBAI_CONFIG", ROOT / "configs" / "params.yaml"))
ARTIFACTS = Path(os.environ.get("DUBAI_ARTIFACTS", ROOT / "artifacts"))
MODELS_DIR = ARTIFACTS / "models"
REGISTRY_FILE = ARTIFACTS / "registry.json"
REPORTS_DIR = ARTIFACTS / "reports"
PREDICTION_LOG = ARTIFACTS / "prediction_log.jsonl"
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ARTIFACTS / 'mlflow.db').as_posix()}")


@lru_cache
def params() -> dict:
    with open(CONFIG_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_path(key: str) -> Path:
    """`raw_file` / `processed_file`; DUBAI_RAW_FILE / DUBAI_PROCESSED_FILE override the YAML."""
    p = Path(os.environ.get(f"DUBAI_{key.upper()}", params()["data"][key]))
    return p if p.is_absolute() else ROOT / p


def ensure_dirs() -> None:
    for d in (ARTIFACTS, MODELS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
