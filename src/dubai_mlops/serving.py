"""Daily feature refresh.

The model's weights change only when a challenger is promoted, but the
history it reads (area, project, building and market averages) must follow
the market every day. `refresh_features` rebuilds those tables from all
sales up to the last day in the file, so the API serves exactly what the
monitor, the gate and the replay measure (point-in-time features).
"""
from __future__ import annotations

import pandas as pd

from . import config, registry
from .snapshot import build_snapshot, save_snapshot


def refresh_features(d: pd.DataFrame, as_of: str | None = None) -> str:
    as_of = str(pd.Timestamp(as_of).date()) if as_of else str((d["date"].max() + pd.Timedelta(days=1)).date())
    folder = config.ARTIFACTS / "serving" / as_of
    save_snapshot(build_snapshot(d, as_of), folder)
    registry.set_serving_snapshot(as_of, folder)
    # keep the three newest refreshes
    old = sorted(p for p in (config.ARTIFACTS / "serving").iterdir() if p.is_dir())[:-3]
    for p in old:
        for f in p.glob("*"):
            f.unlink()
        p.rmdir()
    print(f"serving history refreshed as of {as_of}")
    return as_of
