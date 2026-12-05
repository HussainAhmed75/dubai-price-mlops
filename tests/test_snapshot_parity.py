"""Training/serving skew: the API's feature row must equal the training row."""
import numpy as np
import pandas as pd
import pytest

from dubai_mlops.features import CATEGORICAL, FEATURES
from dubai_mlops.snapshot import Lookup, build_snapshot, feature_row


@pytest.mark.parametrize("day", ["2022-03-15", "2023-02-07"])
def test_serving_row_equals_training_row(features, day):
    d = features
    rows = d[d["date"] == day]
    assert len(rows) > 20
    lk = Lookup(build_snapshot(d, day))
    got = pd.DataFrame([feature_row(
        lk, area_id=r.area_id, property_type=r.property_type_label, reg_type=r.reg_type_label,
        area_sqm=r.area_sqm, rooms=None if r.rooms_key == -1 else r.rooms_key,
        has_parking=None if np.isnan(r.has_parking) else r.has_parking, procedure=r.procedure_group,
        project_name=r.project_name if isinstance(r.project_name, str) else None,
        building_name=r.building_name if isinstance(r.building_name, str) else None,
        sale_date=r.date) for r in rows.itertuples()])
    for c in FEATURES:
        a, b = got[c].to_numpy(), rows[c].to_numpy()
        if c in CATEGORICAL:
            assert (a.astype(str) == b.astype(str)).all(), c
        else:
            a, b = a.astype(float), b.astype(float)
            assert (np.isclose(a, b) | (np.isnan(a) & np.isnan(b))).all(), c
