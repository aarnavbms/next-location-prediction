"""
Preprocessing pipeline, one city at a time (pandas; the same logic in PySpark is spark/spark_pipeline.py).

  1. load the raw TSMC2014 file, parse UTC time, convert to local time with timezoneOffset
  2. merge repeated check-ins at the same venue within 10 minutes
  3. iteratively drop venues with < 10 check-ins and users with < 10 check-ins (standard next-POI filter)
  4. index venues / categories / users; name venues (category · neighbourhood, or a matched landmark)
  5. sessionize: a new trajectory starts after a 24-hour gap
  6. instances: each consecutive pair inside a trajectory -> (context ..., next venue)
  7. chronological split: train | validation (last 15% of the training span) | test (last 20% of time)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from config import (RAW_FILES, RAW_COLUMNS, RAW_ENCODING, DATA_PROC, CITIES, MIN_USER_CHECKINS, MIN_VENUE_CHECKINS,
                    DEDUP_MINUTES, SESSION_GAP_HOURS, TEST_FRACTION, VAL_FRACTION)
from landmarks import name_venues

PRIVATE_CATEGORIES = {"Home (private)", "Residential Building (Apartment / Condo)"}


def city_dir(city):
    d = DATA_PROC / city
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_raw(city):
    df = pd.read_csv(RAW_FILES[city], sep="\t", header=None, names=RAW_COLUMNS, encoding=RAW_ENCODING[city],
                     dtype=None if city in ("NYC", "TKY") else {"userId": str, "venueId": str, "venueCategoryId": str})
    df["venueCategory"] = df["venueCategory"].str.replace(r"\s+", " ", regex=True).str.strip()
    df["utc"] = pd.to_datetime(df["utcTimestamp"], format="%a %b %d %H:%M:%S +0000 %Y")
    df["local"] = df["utc"] + pd.to_timedelta(df["timezoneOffset"], unit="m")
    df["t"] = ((df["utc"] - pd.Timestamp("1970-01-01")).dt.total_seconds()).astype(np.int64)
    return df.drop(columns=["utcTimestamp"])


def dedup(df):
    df = df.sort_values(["userId", "t"], kind="mergesort").reset_index(drop=True)
    dup = (df["userId"].eq(df["userId"].shift()) & df["venueId"].eq(df["venueId"].shift())
           & (df["t"] - df["t"].shift()).lt(DEDUP_MINUTES * 60))
    return df[~dup].reset_index(drop=True)


def filter_sparse(df):
    for _ in range(10):
        n0 = len(df)
        vc = df["venueId"].value_counts()
        df = df[df["venueId"].isin(vc[vc >= MIN_VENUE_CHECKINS].index)]
        uc = df["userId"].value_counts()
        df = df[df["userId"].isin(uc[uc >= MIN_USER_CHECKINS].index)]
        if len(df) == n0:
            break
    return df.reset_index(drop=True)


def index_entities(df, city):
    # a venue's category can vary in the raw data: take the most frequent one
    cat = df.groupby("venueId")["venueCategory"].agg(lambda s: s.value_counts().index[0])
    venues = (df.groupby("venueId").agg(lat=("latitude", "median"), lon=("longitude", "median"),
                                        n=("userId", "size"), n_users=("userId", "nunique"))
              .join(cat).reset_index())
    venues = venues.sort_values("n", ascending=False).reset_index(drop=True)
    venues["v"] = np.arange(len(venues))
    venues["private"] = venues["venueCategory"].isin(PRIVATE_CATEGORIES)
    venues = name_venues(venues, city)
    cats = (venues.groupby("venueCategory")["n"].sum().sort_values(ascending=False).reset_index()
            .rename(columns={"n": "checkins"}))
    cats["c"] = np.arange(len(cats))
    venues = venues.merge(cats[["venueCategory", "c"]], on="venueCategory").sort_values("v").reset_index(drop=True)
    users = (df.groupby("userId").agg(n=("venueId", "size"), first=("t", "min"), last=("t", "max"))
             .reset_index().sort_values("userId").reset_index(drop=True))
    users["u"] = np.arange(len(users))
    df = df.drop(columns=["venueCategory"]).merge(venues[["venueId", "v", "c", "venueCategory"]], on="venueId") \
           .merge(users[["userId", "u"]], on="userId")
    return df, venues, users, cats


def sessionize(df):
    df = df.sort_values(["u", "t"], kind="mergesort").reset_index(drop=True)
    gap_h = (df["t"] - df.groupby("u")["t"].shift()) / 3600.0
    df["gap_h"] = gap_h.fillna(-1.0).astype(np.float32)
    df["session"] = ((gap_h.isna() | (gap_h > SESSION_GAP_HOURS)).cumsum() - 1).astype(np.int64)
    df["hour"] = df["local"].dt.hour.astype(np.int16)
    df["dow"] = df["local"].dt.dayofweek.astype(np.int16)
    df["weekend"] = (df["dow"] >= 5).astype(np.int8)
    df["pos"] = df.groupby("u").cumcount().astype(np.int32)
    return df


def build_instances(df):
    g = df.groupby("u")
    inst = pd.DataFrame({
        "u": df["u"], "prev_v": g["v"].shift(), "prev_c": g["c"].shift(), "prev2_v": g["v"].shift(2),
        "prev_t": g["t"].shift(), "prev_sess": g["session"].shift(), "prev2_sess": g["session"].shift(2),
        "target_v": df["v"], "target_c": df["c"], "hour": df["hour"], "dow": df["dow"], "weekend": df["weekend"],
        "gap_h": df["gap_h"], "t": df["t"], "session": df["session"], "pos": df["pos"],
    })
    inst = inst[inst["prev_v"].notna() & (inst["prev_sess"] == inst["session"])].copy()
    inst.loc[inst["prev2_sess"] != inst["session"], "prev2_v"] = np.nan
    for c in ("prev_v", "prev_c", "prev_t"):
        inst[c] = inst[c].astype(np.int64)
    inst["prev2_v"] = inst["prev2_v"].fillna(-1).astype(np.int64)
    # position of the target inside its trajectory (1 = second check-in of the day, ...)
    inst["step"] = (inst["pos"] - df.groupby("session")["pos"].transform("min").loc[inst.index]).astype(np.int32)
    return inst.drop(columns=["prev_sess", "prev2_sess"]).reset_index(drop=True)


def time_split(df, inst):
    t_test = np.quantile(df["t"], 1 - TEST_FRACTION)
    t_val = np.quantile(df.loc[df["t"] < t_test, "t"], 1 - VAL_FRACTION)
    lab = lambda t: np.where(t >= t_test, "test", np.where(t >= t_val, "val", "train"))
    df["split"] = lab(df["t"])
    inst["split"] = lab(inst["t"])
    return df, inst, t_val, t_test


def run_city(city):
    t0 = time.time()
    log = {"city": city}
    df = load_raw(city)
    log.update(raw_checkins=len(df), raw_users=int(df.userId.nunique()), raw_venues=int(df.venueId.nunique()),
               raw_categories=int(df.venueCategory.nunique()))
    df = dedup(df); log["after_dedup"] = len(df)
    df = filter_sparse(df); log["after_filter"] = len(df)
    df, venues, users, cats = index_entities(df, city)
    df = sessionize(df)
    inst = build_instances(df)
    df, inst, t_val, t_test = time_split(df, inst)
    seen_users = set(df.loc[df.split == "train", "u"])
    seen_venues = set(df.loc[df.split == "train", "v"])
    inst["cold_user"] = ~inst["u"].isin(seen_users)
    inst["new_venue"] = ~inst["target_v"].isin(seen_venues)
    # did the user visit the target venue before this moment? (the "revisit" share)
    first_visit = df.groupby(["u", "v"])["t"].min().rename("first_t").reset_index()
    inst = inst.merge(first_visit.rename(columns={"v": "target_v"}), on=["u", "target_v"], how="left")
    inst["revisit"] = inst["first_t"] < inst["t"]
    inst = inst.drop(columns=["first_t"])
    log.update(checkins=len(df), users=len(users), venues=len(venues), categories=len(cats),
               sessions=int(df.session.nunique()), instances=len(inst),
               **{f"inst_{k}": int(v) for k, v in inst["split"].value_counts().items()},
               val_start=str(pd.to_datetime(t_val, unit="s").date()),
               test_start=str(pd.to_datetime(t_test, unit="s").date()),
               test_cold_user_share=round(float(inst.loc[inst.split == "test", "cold_user"].mean()), 4),
               test_revisit_share=round(float(inst.loc[inst.split == "test", "revisit"].mean()), 4),
               test_unseen_venue_share=round(float(inst.loc[inst.split == "test", "new_venue"].mean()), 4),
               landmarks_matched=int((venues.landmark != "").sum()),
               seconds=round(time.time() - t0, 1))
    d = city_dir(city)
    df.to_pickle(d / "checkins.pkl")
    inst.to_pickle(d / "instances.pkl")
    venues.to_csv(d / "venues.csv", index=False)
    users.to_csv(d / "users.csv", index=False)
    cats.to_csv(d / "categories.csv", index=False)
    with open(d / "preprocess_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print(json.dumps(log, indent=1))
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", choices=CITIES, nargs="*", default=list(CITIES))
    for c in ap.parse_args().city:
        run_city(c)
