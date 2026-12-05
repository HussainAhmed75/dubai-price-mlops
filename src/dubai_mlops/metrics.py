"""Error metrics, the hand-made baseline and the drift statistic."""
from __future__ import annotations

import numpy as np
import pandas as pd


def price_metrics(y_log_true, y_log_pred) -> dict:
    """Errors on the sale price. Area is known, so % error on price equals
    % error on price per square metre."""
    lt = np.asarray(y_log_true, dtype=float)
    lp = np.asarray(y_log_pred, dtype=float)
    yt, yp = np.exp(lt), np.exp(lp)
    ape = np.abs(yp - yt) / yt
    ss_res = np.sum((lt - lp) ** 2)
    ss_tot = np.sum((lt - lt.mean()) ** 2)
    return {
        "mdape_pct": float(np.median(ape) * 100),
        "within_10pct": float(np.mean(ape <= 0.10) * 100),
        "within_20pct": float(np.mean(ape <= 0.20) * 100),
        "r2_log_psm": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "n": int(len(lt)),
    }


def baseline_building(d: pd.DataFrame) -> np.ndarray:
    """The hand-made rule the model has to beat: past sales in the same building
    (3+), else same project in the past year (3+), else same area+type+off-plan/ready,
    else the area, else the market."""
    comps = (d["seg_mean_365"].fillna(d["area_mean_365"])
             .fillna(d["mkt_reg_mean_30"]).fillna(d["mkt_mean_30"]))
    return (d["bldg_mean_all"].where(d["bldg_n_all"] >= 3)
            .fillna(d["proj_mean_365"].where(d["proj_n_365"] >= 3))
            .fillna(comps).to_numpy())


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index on quantile bins of the reference.
    Missing values get their own bin. ~0 = same distribution; >0.25 = big shift."""
    ref = pd.Series(reference, dtype=float)
    cur = pd.Series(current, dtype=float)
    edges = np.unique(np.nanquantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    def shares(s):
        counts = pd.cut(s.dropna(), edges, include_lowest=True).value_counts(sort=False).to_numpy()
        counts = np.append(counts, s.isna().sum())
        return counts / max(len(s), 1)

    p, q = shares(ref), shares(cur)
    eps = 1e-4
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def split_conformal_half_width(residuals, coverage: float = 0.8) -> float:
    r = np.abs(np.asarray(residuals, dtype=float))
    n = len(r)
    q = min(np.ceil((n + 1) * coverage) / n, 1.0)
    return float(np.quantile(r, q))


DRIFT_SOURCE = ["log_area_sqm", "rooms", "proj_age_days", "area_mean_365", "mkt_mean_30",
                "seg_mean_365", "mkt_reg_mean_30"]


def drift_frame(d: pd.DataFrame) -> pd.DataFrame:
    """Columns the drift check looks at. Price history enters only as a ratio to
    the market (difference of logs), so a market-wide rise is not 'drift'."""
    return pd.DataFrame({
        "log_area_sqm": d["log_area_sqm"].to_numpy(),
        "rooms": d["rooms"].to_numpy(),
        "proj_age_days": d["proj_age_days"].to_numpy(),
        "area_vs_market": (d["area_mean_365"] - d["mkt_mean_30"]).to_numpy(),
        "segment_vs_market": (d["seg_mean_365"] - d["mkt_reg_mean_30"]).to_numpy(),
    })


def ape(y_log_true, y_log_pred) -> np.ndarray:
    yt = np.exp(np.asarray(y_log_true, float))
    return np.abs(np.exp(np.asarray(y_log_pred, float)) - yt) / yt


def paired_bootstrap_mdape_diff(ape_a, ape_b, n: int = 1000, confidence: float = 0.95, seed: int = 0) -> dict:
    """Median % error of A minus B (points), with a bootstrap interval that resamples
    the same sales for both models."""
    ape_a, ape_b = np.asarray(ape_a), np.asarray(ape_b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ape_a), size=(n, len(ape_a)))
    diffs = (np.median(ape_a[idx], axis=1) - np.median(ape_b[idx], axis=1)) * 100
    lo, hi = np.quantile(diffs, [(1 - confidence) / 2, 1 - (1 - confidence) / 2])
    return {"diff_pct_points": float((np.median(ape_a) - np.median(ape_b)) * 100),
            "ci_low": float(lo), "ci_high": float(hi)}
