"""Every test runs on a small real sample (8 areas, 2021 to mid-2023) in a
throw-away folder, so tests never touch real artifacts and CI needs no download."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="dubai_test_"))
os.environ["DUBAI_ARTIFACTS"] = str(TMP / "artifacts")
os.environ["DUBAI_RAW_FILE"] = str(ROOT / "tests" / "fixtures" / "dld_sample.parquet")
os.environ["DUBAI_PROCESSED_FILE"] = str(TMP / "features.parquet")
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(TMP / 'mlflow.db').as_posix()}"
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import pytest  # noqa: E402

CUTOFF = "2023-04-01"


@pytest.fixture(scope="session")
def features():
    from dubai_mlops.data import load_features, prepare
    prepare(force=True)
    return load_features()


@pytest.fixture(scope="session")
def champion(features):
    """Train + promote one model on the sample (no MLflow server needed)."""
    from dubai_mlops.promote import promote
    from dubai_mlops.train import train
    meta = train(features, CUTOFF, log_mlflow=False)
    promote(meta["version"], features)
    return meta
