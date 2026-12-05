"""Step 1 of the pipeline: raw DLD file -> cleaned rows with leakage-safe features."""
from __future__ import annotations

import json
import time

import pandas as pd

from . import config
from .features import build_features, clean, load_raw

KEEP = ["transaction_id", "date", "area_id", "area_name_en", "project_name", "building_name",
        "property_type_label", "reg_type_label", "rooms_key", "proj_key", "bldg_key",
        "area_sqm", "price_aed", "log_psm"]


def prepare(force: bool = False) -> pd.DataFrame:
    """Clean the raw file and build features once; later steps read the cached parquet."""
    out = config.data_path("processed_file")
    if out.exists() and not force:
        return pd.read_parquet(out)
    t = time.time()
    src = config.data_path("raw_file")
    if not src.exists():
        raise SystemExit(f"data file not found: {src}\n"
                         "Download dld_sales_transactions.parquet from Kaggle into data/raw/ (see README).")
    raw = load_raw(src)
    cleaned, log = clean(raw)
    feats = build_features(cleaned)
    from .features import FEATURES
    cols = list(dict.fromkeys(KEEP + FEATURES))
    feats = feats[cols].reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out, index=False)
    (out.parent / "cleaning_log.json").write_text(json.dumps(log, indent=1))
    print(f"prepared {len(feats):,} rows in {time.time() - t:.0f}s -> {out}")
    return feats


def load_features() -> pd.DataFrame:
    d = pd.read_parquet(config.data_path("processed_file"))
    d["date"] = pd.to_datetime(d["date"])
    return d
