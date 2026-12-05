"""History features may only use sales from days strictly before the sale."""
import numpy as np
import pandas as pd

from dubai_mlops import config
from dubai_mlops.features import FEATURES, NUMERIC, build_features, clean, load_raw


def _brute(c, row, keys, days):
    m = np.ones(len(c), bool)
    for k in keys:
        m &= (c[k] == row[k]).to_numpy()
    m &= (c["date"] < row["date"]).to_numpy()
    if days is not None:
        m &= (c["date"] >= row["date"] - pd.Timedelta(days=days)).to_numpy()
    v = c.loc[m, "log_psm"]
    return (v.mean() if len(v) else np.nan), len(v)


def test_rolling_features_equal_bruteforce_past_only():
    c, _ = clean(load_raw(config.data_path("raw_file")))
    f = build_features(c)
    c = c.assign(proj_key=f["proj_key"], bldg_key=f["bldg_key"], all_key=0)
    rng = np.random.RandomState(0)
    idx = rng.choice(np.where(c["date"] >= "2022-06-01")[0], size=120, replace=False)
    checks = [("area_mean_365", "area_n_365", ["area_id"], 365),
              ("seg_mean_365", "seg_n_365", ["area_id", "property_type_label", "reg_type_label"], 365),
              ("proj_mean_all", "proj_n_all", ["proj_key"], None),
              ("bldg_mean_all", "bldg_n_all", ["bldg_key"], None),
              ("mkt_mean_30", None, ["all_key"], 30)]
    for i in idx:
        row = c.iloc[i]
        for feat, nfeat, keys, days in checks:
            if feat[:4] in ("proj", "bldg") and row[keys[0]] == "__none__":
                continue
            exp_mean, exp_n = _brute(c, row, keys, days)
            got = f.iloc[i][feat]
            if exp_n == 0:
                assert np.isnan(got), (feat, i)
            else:
                assert np.isclose(got, exp_mean), (feat, i, got, exp_mean)
                if nfeat:
                    assert f.iloc[i][nfeat] == exp_n


def test_changing_the_future_changes_nothing_in_the_past():
    c, _ = clean(load_raw(config.data_path("raw_file")))
    cut = pd.Timestamp("2022-09-01")
    base = build_features(c)
    c2 = c.copy()
    c2.loc[c2["date"] >= cut, "log_psm"] += 5.0   # wildly change every future price
    moved = build_features(c2)
    past = (c["date"] < cut).to_numpy()
    for col in NUMERIC:
        a, b = base.loc[past, col].to_numpy(float), moved.loc[past, col].to_numpy(float)
        assert np.allclose(a, b, equal_nan=True), col


def test_target_is_not_a_feature():
    assert "log_psm" not in FEATURES and "price_aed" not in FEATURES and "psm" not in FEATURES
