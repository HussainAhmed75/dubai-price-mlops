"""Serving feature store.

At training time we freeze, for one "as of" date, every history statistic the
model needs (area, segment, rooms, project, building and market averages over
the past N days). The API looks a request up in these tables, so a prediction
uses exactly the same feature definitions as training — this is the
training/serving-skew check that tests/test_snapshot_parity.py enforces.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .features import CATEGORICAL, FEATURES

WINDOWS = {"area_365": 365, "area_90": 90, "seg_365": 365, "rooms_365": 365,
           "proj_365": 365, "mkt_30": 30, "mkt_reg_30": 30}


def _stats(rows: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    g = rows.groupby(keys, observed=True)["log_psm"].agg(["mean", "count"]).reset_index()
    return g.rename(columns={"count": "n"})


def build_snapshot(d: pd.DataFrame, as_of) -> dict[str, pd.DataFrame]:
    """History tables as of `as_of`: only sales strictly before that day."""
    as_of = pd.Timestamp(as_of)
    past = d[d["date"] < as_of]

    def win(days):
        return past[past["date"] >= as_of - pd.Timedelta(days=days)]

    t = {
        "area_365": _stats(win(365), ["area_id"]),
        "area_90": _stats(win(90), ["area_id"]),
        "seg_365": _stats(win(365), ["area_id", "property_type_label", "reg_type_label"]),
        "rooms_365": _stats(win(365), ["area_id", "rooms_key"]),
        "proj_365": _stats(win(365), ["proj_key"]),
        "proj_all": _stats(past, ["proj_key"]),
        "bldg_all": _stats(past, ["bldg_key"]),
        "mkt_30": _stats(win(30).assign(all_key=0), ["all_key"]),
        "mkt_reg_30": _stats(win(30), ["reg_type_label"]),
    }
    first = past[past["proj_key"] != "__none__"].groupby("proj_key")["date"].min()
    t["proj_first"] = first.rename("first_date").reset_index()
    # lookup helpers for the API / UI (names as written in the DLD file)
    recent = past[past["date"] >= as_of - pd.Timedelta(days=3 * 365)]
    t["areas"] = (recent.groupby(["area_id", "area_name_en"]).size().rename("n_sales_3y")
                  .reset_index().sort_values("n_sales_3y", ascending=False)
                  .drop_duplicates("area_name_en"))
    p = recent[recent["proj_key"] != "__none__"]
    t["projects"] = (p.groupby(["proj_key", "area_id"]).agg(project_name=("project_name", "last"),
                                                            n_sales_3y=("log_psm", "size"))
                     .reset_index().sort_values("n_sales_3y", ascending=False)
                     .drop_duplicates("proj_key"))
    b = recent[recent["bldg_key"] != "__none__"]
    t["buildings"] = (b.groupby(["bldg_key", "proj_key"]).agg(building_name=("building_name", "last"),
                                                              n_sales_3y=("log_psm", "size"))
                      .reset_index().sort_values("n_sales_3y", ascending=False)
                      .drop_duplicates("bldg_key"))
    t["_meta"] = pd.DataFrame([{"as_of": str(as_of.date()),
                                "last_sale_in_history": str(past["date"].max().date())}])
    return t


def save_snapshot(tables: dict[str, pd.DataFrame], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(folder / f"{name}.parquet", index=False)


def load_snapshot(folder: Path) -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_parquet(p) for p in sorted(Path(folder).glob("*.parquet"))}


def _norm(s: str | None) -> str:
    return "__none__" if s is None or str(s).strip() == "" else str(s).strip().lower()


@dataclass
class Lookup:
    """Fast dictionary lookups over one snapshot."""
    tables: dict[str, pd.DataFrame]

    def __post_init__(self):
        t = self.tables
        self.as_of = pd.Timestamp(t["_meta"]["as_of"].iloc[0])
        self.d = {}
        for name in ["area_365", "area_90", "seg_365", "rooms_365", "proj_365", "proj_all",
                     "bldg_all", "mkt_reg_30"]:
            df = t[name]
            keys = [c for c in df.columns if c not in ("mean", "n")]
            self.d[name] = {tuple(r[:-2]): (r[-2], r[-1])
                            for r in df[keys + ["mean", "n"]].itertuples(index=False, name=None)}
        m = t["mkt_30"]
        self.mkt = (float(m["mean"].iloc[0]), float(m["n"].iloc[0])) if len(m) else (np.nan, 0.0)
        self.first = dict(zip(t["proj_first"]["proj_key"], pd.to_datetime(t["proj_first"]["first_date"]), strict=True))
        self.area_by_name = {str(n).lower(): int(a) for a, n in
                             zip(t["areas"]["area_id"], t["areas"]["area_name_en"], strict=True)}

    def get(self, name, *key):
        return self.d[name].get(tuple(key), (np.nan, 0.0))

    def area_id(self, area: str | int | float) -> int | None:
        if isinstance(area, (int, float)) or str(area).isdigit():
            return int(float(area))
        return self.area_by_name.get(str(area).strip().lower())


def feature_row(lk: Lookup, *, area_id: int, property_type: str, reg_type: str,
                area_sqm: float, rooms: int | None, has_parking: bool | None,
                procedure: str = "Sell", project_name: str | None = None,
                building_name: str | None = None, sale_date=None) -> dict:
    """One model input row, built with the same definitions as features.build_features."""
    date = pd.Timestamp(sale_date) if sale_date is not None else lk.as_of
    aid = float("nan") if area_id is None or pd.isna(area_id) else float(area_id)
    rooms_key = -1 if rooms is None else int(rooms)
    pk, bk = _norm(project_name), _norm(building_name)
    a365, an365 = lk.get("area_365", aid)
    a90, _ = lk.get("area_90", aid)
    s365, sn365 = lk.get("seg_365", aid, property_type, reg_type)
    r365, _ = lk.get("rooms_365", aid, rooms_key)
    p365, pn365 = lk.get("proj_365", pk) if pk != "__none__" else (np.nan, 0.0)
    pall, pnall = lk.get("proj_all", pk) if pk != "__none__" else (np.nan, 0.0)
    ball, bnall = lk.get("bldg_all", bk) if bk != "__none__" else (np.nan, 0.0)
    mr30, _ = lk.get("mkt_reg_30", reg_type)
    if np.isnan(aid):  # 32 of ~1M training rows have no area: training keeps these counts unknown
        an365 = sn365 = np.nan
    # training counts the project's first sale day itself (age 0), so a named
    # project with no earlier sales is a brand-new project: age 0, not unknown
    first = (lk.first.get(pk, date) if pk != "__none__" else None)
    return {
        "log_area_sqm": float(np.log(area_sqm)),
        "rooms": np.nan if rooms is None else float(rooms),
        "has_parking": np.nan if has_parking is None else float(bool(has_parking)),
        "month": float(date.month),
        "area_mean_365": a365, "area_n_365": float(an365), "area_mean_90": a90,
        "seg_mean_365": s365, "seg_n_365": float(sn365),
        "rooms_mean_365": r365,
        "proj_mean_365": p365, "proj_n_365": float(pn365),
        "proj_mean_all": pall, "proj_n_all": float(pnall),
        "bldg_mean_all": ball, "bldg_n_all": float(bnall),
        "mkt_mean_30": lk.mkt[0], "mkt_reg_mean_30": mr30,
        "proj_age_days": float((date - first).days) if first is not None else np.nan,
        "reg_type": reg_type, "prop_type": property_type, "procedure_group": procedure,
        "area_id_cat": None if np.isnan(aid) else str(int(aid)),
    }


def rows_as_served(rows: pd.DataFrame, lk: Lookup) -> pd.DataFrame:
    """The features the API would have built for these sales if its history
    tables were frozen at `lk.as_of` (used to measure what stale history costs)."""
    out = [feature_row(
        lk, area_id=r.area_id, property_type=r.property_type_label, reg_type=r.reg_type_label,
        area_sqm=r.area_sqm, rooms=None if r.rooms_key == -1 else r.rooms_key,
        has_parking=None if np.isnan(r.has_parking) else r.has_parking, procedure=r.procedure_group,
        project_name=r.project_name if isinstance(r.project_name, str) else None,
        building_name=r.building_name if isinstance(r.building_name, str) else None,
        sale_date=r.date) for r in rows.itertuples()]
    X = pd.DataFrame(out, index=rows.index)
    X["log_psm"] = rows["log_psm"].to_numpy()
    for c in ("transaction_id", "date"):
        X[c] = rows[c].to_numpy()
    return X


def to_frame(rows: list[dict], meta: dict) -> pd.DataFrame:
    X = pd.DataFrame(rows)[FEATURES]
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c], categories=meta["categories"][c])
    return X


def snapshot_summary(folder: Path) -> dict:
    t = load_snapshot(folder)
    return json.loads(t["_meta"].to_json(orient="records"))[0]
