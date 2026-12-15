"""
Apache Spark (PySpark) pipeline for next-location prediction: a Parquet data lake, the full cleaning pipeline,
Spark SQL analytics, and models trained and evaluated in Spark, including Spark MLlib (ALS, FP-Growth).

Stages (each writes to the lake or to outputs/spark/):
  ingest     raw tab-separated files -> bronze Parquet, partitioned by city (typed, timestamps parsed)
  clean      bronze -> silver check-ins and gold next-stop instances: dedup, iterative >=10 filter, trips,
             time-based split. Every count is checked against the pandas pipeline (src/preprocess.py).
  analytics  Spark SQL queries over the silver and gold tables
  models     popularity, popularity by time, first-order Markov chain, and MLlib ALS (implicit feedback),
             fitted on train+val and evaluated on the test period with the same ranking rule as src/metrics.py
  rules      MLlib FP-Growth association rules over the venue categories visited in each trip

Usage (runs on a laptop, Colab, Databricks or a YARN cluster; tested with Spark 3.5.1, local[2]):
  pip install pyspark==3.5.1
  python spark/spark_pipeline.py                       # all stages, all cities with raw data
  python spark/spark_pipeline.py --stages clean models --cities NYC --master local[4]
"""
import argparse
import json
import os
import time
from pathlib import Path

from pyspark.sql import SparkSession, Window, DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LAKE = ROOT / "data" / "lake"
OUT = ROOT / "outputs" / "spark"
PROC = ROOT / "data" / "processed"

# same settings as src/config.py
MIN_USER, MIN_VENUE, DEDUP_MIN, SESSION_GAP_H = 10, 10, 10, 24
TEST_FRACTION, VAL_FRACTION = 0.20, 0.15
ENCODING = {"NYC": "ISO-8859-1", "TKY": "ISO-8859-1", "BLR": "UTF-8"}
CITY_NAME = {"NYC": "New York", "TKY": "Tokyo", "BLR": "Bangalore"}

SCHEMA = T.StructType([
    T.StructField("userId", T.StringType()), T.StructField("venueId", T.StringType()),
    T.StructField("venueCategoryId", T.StringType()), T.StructField("venueCategory", T.StringType()),
    T.StructField("latitude", T.DoubleType()), T.StructField("longitude", T.DoubleType()),
    T.StructField("timezoneOffset", T.IntegerType()), T.StructField("utcTimestamp", T.StringType()),
])

TIMES = {}


def timed(name):
    def deco(fn):
        def run(*a, **k):
            t0 = time.time()
            r = fn(*a, **k)
            TIMES[name] = round(TIMES.get(name, 0) + time.time() - t0, 1)
            print(f"  [{name}] {time.time() - t0:.1f}s", flush=True)
            return r
        return run
    return deco


def save_json(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w") as f:
        json.dump(obj, f, indent=1, default=str)


def folder_mb(p):
    return round(sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) / 2**20, 1)


# ============================================================================ ingest: raw -> bronze
@timed("ingest")
def ingest(spark, cities):
    parts = []
    for c in cities:
        df = (spark.read.csv(str(RAW / f"dataset_TSMC2014_{c}.txt"), sep="\t", schema=SCHEMA, encoding=ENCODING[c])
              .withColumn("rid", F.monotonically_increasing_id())     # file order: the tie-break pandas uses
              .withColumn("city", F.lit(c)))
        parts.append(df)
    df = parts[0]
    for p in parts[1:]:
        df = df.unionByName(p)
    # Spark 3 cannot parse the day-name field ("Tue Apr 03 ..."), so drop it and parse the rest
    df = (df.withColumn("venueCategory", F.trim(F.regexp_replace("venueCategory", r"\s+", " ")))
            .withColumn("t", F.unix_timestamp(F.substring("utcTimestamp", 5, 100), "MMM dd HH:mm:ss Z yyyy"))
            .withColumn("lt", F.col("t") + F.col("timezoneOffset") * 60)                 # local time, in seconds
            .withColumn("hour", ((F.col("lt") / 3600).cast("long") % 24).cast("int"))
            .withColumn("dow", ((F.floor(F.col("lt") / 86400) + 3) % 7).cast("int"))   # Monday = 0, like pandas
            .withColumn("weekend", (F.col("dow") >= 5).cast("int"))
            .drop("utcTimestamp", "lt"))
    bad = df.filter(F.col("t").isNull()).count()
    assert bad == 0, f"{bad} timestamps failed to parse"
    df.write.mode("overwrite").partitionBy("city").parquet(str(LAKE / "bronze" / "checkins"))
    raw_mb = round(sum((RAW / f"dataset_TSMC2014_{c}.txt").stat().st_size for c in cities) / 2**20, 1)
    info = {"raw_text_mb": raw_mb, "bronze_parquet_mb": folder_mb(LAKE / "bronze" / "checkins"),
            "rows": {c: n for c, n in df.groupBy("city").count().collect()}}
    print("  bronze:", info)
    return info


# ============================================================================ clean: bronze -> silver/gold
def dedup(df):
    w = Window.partitionBy("userId").orderBy("t", "rid")
    dup = ((F.lag("venueId").over(w) == F.col("venueId")) & ((F.col("t") - F.lag("t").over(w)) < DEDUP_MIN * 60))
    return df.withColumn("dup", F.coalesce(dup, F.lit(False))).filter(~F.col("dup")).drop("dup")


def filter_sparse(df, rounds=10):
    """Drop venues, then users, with under 10 check-ins; repeat until nothing changes (as src/preprocess.py)."""
    n0 = df.count()
    for i in range(rounds):
        vc = df.groupBy("venueId").count().filter(F.col("count") >= MIN_VENUE).select("venueId")
        df = df.join(vc, "venueId", "left_semi")
        uc = df.groupBy("userId").count().filter(F.col("count") >= MIN_USER).select("userId")
        df = df.join(uc, "userId", "left_semi").localCheckpoint()
        n = df.count()
        print(f"    filter round {i + 1}: {n:,} check-ins", flush=True)
        if n == n0:
            break
        n0 = n
    return df


def sessionize(df):
    w = Window.partitionBy("userId").orderBy("t", "rid")
    gap = (F.col("t") - F.lag("t").over(w)) / 3600.0
    df = df.withColumn("gap_h", gap)
    new = F.when(F.col("gap_h").isNull() | (F.col("gap_h") > SESSION_GAP_H), 1).otherwise(0)
    return (df.withColumn("new_trip", new)
              .withColumn("trip", F.sum("new_trip").over(w.rowsBetween(Window.unboundedPreceding, 0)))
              .drop("new_trip"))


def instances(df):
    """Each pair of consecutive check-ins in the same trip is one next-stop example."""
    w = Window.partitionBy("userId").orderBy("t", "rid")
    return (df.withColumn("prev_v", F.lag("venueId").over(w))
              .withColumn("prev_trip", F.lag("trip").over(w))
              .withColumn("prev_t", F.lag("t").over(w))
              .filter(F.col("prev_v").isNotNull() & (F.col("prev_trip") == F.col("trip")))
              .select("city", "userId", "prev_v", "prev_t", F.col("venueId").alias("target_v"),
                      F.col("venueCategory").alias("target_cat"), "t", "hour", "dow", "weekend", "trip"))


def label(col, t_val, t_test):
    return F.when(col >= t_test, "test").when(col >= t_val, "val").otherwise("train")


@timed("clean")
def clean(spark, cities):
    bronze = spark.read.parquet(str(LAKE / "bronze" / "checkins"))
    report, silver_parts, gold_parts = {}, [], []
    for c in cities:
        print(f"  {c}:", flush=True)
        raw = bronze.filter(F.col("city") == c)
        n_raw = raw.count()
        d = dedup(raw).localCheckpoint()
        n_dedup = d.count()
        d = filter_sparse(d)
        d = sessionize(d).localCheckpoint()
        inst = instances(d)
        # exact quantiles with linear interpolation, the same as numpy.quantile
        t_test = d.agg(F.expr(f"percentile(t, {1 - TEST_FRACTION})")).first()[0]
        t_val = d.filter(F.col("t") < t_test).agg(F.expr(f"percentile(t, {1 - VAL_FRACTION})")).first()[0]
        d = d.withColumn("split", label(F.col("t"), t_val, t_test))
        first = d.groupBy("userId", "venueId").agg(F.min("t").alias("first_t"))
        inst = (inst.withColumn("split", label(F.col("t"), t_val, t_test))
                    .join(first.withColumnRenamed("venueId", "target_v"), ["userId", "target_v"], "left")
                    .withColumn("revisit", F.col("first_t") < F.col("t")).drop("first_t")).localCheckpoint()
        splits = {r["split"]: r["count"] for r in inst.groupBy("split").count().collect()}
        test = inst.filter(F.col("split") == "test")
        report[c] = {
            "raw_checkins": n_raw, "after_dedup": n_dedup, "checkins": d.count(),
            "users": d.select("userId").distinct().count(), "venues": d.select("venueId").distinct().count(),
            "instances": inst.count(), "inst_train": splits.get("train", 0), "inst_val": splits.get("val", 0),
            "inst_test": splits.get("test", 0),
            "val_start": time.strftime("%Y-%m-%d", time.gmtime(t_val)),
            "test_start": time.strftime("%Y-%m-%d", time.gmtime(t_test)),
            "test_revisit_share": round(test.agg(F.avg(F.col("revisit").cast("double"))).first()[0], 4),
        }
        print("   ", report[c], flush=True)
        silver_parts.append(d)
        gold_parts.append(inst)
    silver, gold = silver_parts[0], gold_parts[0]
    for p in silver_parts[1:]:
        silver = silver.unionByName(p)
    for p in gold_parts[1:]:
        gold = gold.unionByName(p)
    silver.write.mode("overwrite").partitionBy("city").parquet(str(LAKE / "silver" / "checkins"))
    gold.write.mode("overwrite").partitionBy("city", "split").parquet(str(LAKE / "gold" / "instances"))
    return report


def verify(report):
    """Compare every Spark count with the pandas pipeline's log (data/processed/<city>/preprocess_log.json)."""
    keys = ["raw_checkins", "after_dedup", "checkins", "users", "venues", "instances", "inst_train", "inst_val",
            "inst_test", "val_start", "test_start", "test_revisit_share"]
    out = {}
    for c, r in report.items():
        f = PROC / c / "preprocess_log.json"
        if not f.exists():
            out[c] = {"checked": False}
            continue
        ref = json.load(open(f))
        rows = {k: {"spark": r[k], "pandas": ref[k], "match": r[k] == ref[k]} for k in keys}
        out[c] = {"checked": True, "all_match": all(v["match"] for v in rows.values()), "fields": rows}
        print(f"  {c}: {'ALL MATCH' if out[c]['all_match'] else 'DIFFERENCES'}",
              {k: v for k, v in rows.items() if not v["match"]} or "", flush=True)
    return out


# ============================================================================ analytics: Spark SQL
@timed("analytics")
def analytics(spark):
    spark.read.parquet(str(LAKE / "silver" / "checkins")).createOrReplaceTempView("checkins")
    spark.read.parquet(str(LAKE / "gold" / "instances")).createOrReplaceTempView("instances")
    q = {
        "busiest_hours": """
            SELECT city, CASE WHEN weekend = 1 THEN 'weekend' ELSE 'weekday' END AS day, hour, n
            FROM (SELECT city, weekend, hour, COUNT(*) AS n,
                         ROW_NUMBER() OVER (PARTITION BY city, weekend ORDER BY COUNT(*) DESC) AS r
                  FROM checkins GROUP BY city, weekend, hour)
            WHERE r <= 2 ORDER BY city, day, n DESC""",
        "top_categories": """
            SELECT city, venueCategory, n, ROUND(100 * n / total, 1) AS pct
            FROM (SELECT city, venueCategory, COUNT(*) AS n,
                         SUM(COUNT(*)) OVER (PARTITION BY city) AS total,
                         ROW_NUMBER() OVER (PARTITION BY city ORDER BY COUNT(*) DESC) AS r
                  FROM checkins GROUP BY city, venueCategory)
            WHERE r <= 5 ORDER BY city, n DESC""",
        "trips": """
            SELECT city, COUNT(*) AS trips, ROUND(AVG(stops), 2) AS avg_stops,
                   ROUND(100 * AVG(CASE WHEN stops >= 3 THEN 1 ELSE 0 END), 1) AS pct_3_plus_stops
            FROM (SELECT city, userId, trip, COUNT(*) AS stops FROM checkins GROUP BY city, userId, trip)
            GROUP BY city ORDER BY city""",
        "revisit_share": """
            SELECT city, split, COUNT(*) AS examples, ROUND(100 * AVG(CAST(revisit AS INT)), 1) AS pct_revisits
            FROM instances GROUP BY city, split ORDER BY city, split""",
        "top_category_moves": """
            WITH cat AS (SELECT city, venueId, FIRST(venueCategory) AS c FROM checkins GROUP BY city, venueId),
            moves AS (SELECT i.city, p.c AS from_cat, i.target_cat AS to_cat, COUNT(*) AS n
                      FROM instances i JOIN cat p ON p.city = i.city AND p.venueId = i.prev_v
                      WHERE p.c <> i.target_cat GROUP BY i.city, p.c, i.target_cat)
            SELECT city, from_cat, to_cat, n FROM
              (SELECT *, ROW_NUMBER() OVER (PARTITION BY city ORDER BY n DESC) AS r FROM moves)
            WHERE r <= 5 ORDER BY city, n DESC""",
    }
    res = {}
    for name, sql in q.items():
        rows = [r.asDict() for r in spark.sql(sql).collect()]
        res[name] = {"sql": " ".join(sql.split()), "rows": rows}
        print(f"  {name}: {rows[:3]} ...", flush=True)
    return res


# ============================================================================ models: ranking evaluation
def metrics(ranks: DataFrame):
    """Acc@1/5/10/20 and MRR@20 from a column 'rank' (one row per test example)."""
    aggs = [F.avg((F.col("rank") <= k).cast("double")).alias(f"Acc@{k}") for k in (1, 5, 10, 20)]
    aggs.append(F.avg(F.when(F.col("rank") <= 20, 1.0 / F.col("rank")).otherwise(0.0)).alias("MRR"))
    aggs.append(F.count("*").alias("n"))
    r = ranks.agg(*aggs).first().asDict()
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}


def ranks_from_table(test, table, key_cols):
    """test: (iid, *key_cols, target_v); table: (*key_cols, venueId, s), a score for EVERY venue.
    Ranks each score table once (window functions), then looks each test example up in it:
    rank = 1 + (# venues scoring higher) + (# tied - 1) / 2, the rule in src/metrics.py."""
    sc = table.join(test.select(*key_cols).distinct(), key_cols, "left_semi")
    ranked = (sc.withColumn("hi", F.rank().over(Window.partitionBy(*key_cols).orderBy(F.desc("s"))) - 1)
                .withColumn("eq", F.count("*").over(Window.partitionBy(*key_cols, "s")))
                .select(*key_cols, F.col("venueId").alias("target_v"), "hi", "eq"))
    return (test.join(ranked, key_cols + ["target_v"])
                .select("iid", (F.col("hi") + 1 + (F.col("eq") - 1) / 2.0).alias("rank")))


@timed("models")
def models(spark, cities, als_grid):
    silver = spark.read.parquet(str(LAKE / "silver" / "checkins"))
    gold = spark.read.parquet(str(LAKE / "gold" / "instances"))
    from pyspark.ml.recommendation import ALS

    all_res = {}
    for c in cities:
        print(f"  {c}:", flush=True)
        ck, inst = silver.filter(F.col("city") == c), gold.filter(F.col("city") == c)
        venues = ck.select("venueId").distinct().localCheckpoint()
        res = {}

        def stage(fit_splits, eval_split):
            fit_ck = ck.filter(F.col("split").isin(*fit_splits))
            fit_inst = inst.filter(F.col("split").isin(*fit_splits))
            ev = (inst.filter(F.col("split") == eval_split)
                      .withColumn("iid", F.monotonically_increasing_id())
                      .withColumn("key", (F.floor(F.col("hour") / 3) * 2 + F.col("weekend")).cast("int"))
                      .localCheckpoint())
            n = venues.join(fit_ck.groupBy("venueId").count(), "venueId", "left").fillna(0, ["count"])
            S = n.agg(F.sum(F.col("count") + 0.1)).first()[0]
            pop = n.select("venueId", ((F.col("count") + 0.1) / S).alias("pop")).localCheckpoint()
            return fit_ck, fit_inst, ev, pop

        fit_ck, fit_inst, ev, pop = stage(("train", "val"), "test")

        # 1. most popular: one score per venue for everyone
        mp = ranks_from_table(ev.withColumn("one", F.lit(1)), pop.withColumn("one", F.lit(1))
                              .withColumnRenamed("pop", "s"), ["one"])
        res["Most popular"] = metrics(mp)

        # 2. popular at this time: counts per (3-hour bin x weekend) + 20 x popularity
        ph = fit_ck.withColumn("key", (F.floor(F.col("hour") / 3) * 2 + F.col("weekend")).cast("int"))
        keys = spark.range(16).select(F.col("id").cast("int").alias("key"))
        tab = (keys.crossJoin(pop)
                   .join(ph.groupBy("key", "venueId").count(), ["key", "venueId"], "left").fillna(0, ["count"])
                   .withColumn("s", F.col("count") + 20.0 * F.col("pop")).select("key", "venueId", "s"))
        res["Popular at this time"] = metrics(ranks_from_table(ev, tab, ["key"]))

        # 3. first-order Markov chain over the crowd: P(v | previous venue), smoothed with 1e-3 x popularity
        T_ = fit_inst.groupBy("prev_v", F.col("target_v").alias("venueId")).count()
        tot = T_.groupBy("prev_v").agg(F.sum("count").alias("tot"))
        prevs = ev.select("prev_v").distinct()
        tab = (prevs.crossJoin(pop)
                    .join(T_, ["prev_v", "venueId"], "left").fillna(0, ["count"])
                    .join(tot, "prev_v", "left")
                    .withColumn("s", F.when(F.col("tot") > 0, F.col("count") / F.col("tot") + 1e-3 * F.col("pop"))
                                      .otherwise((1 + 1e-3) * F.col("pop")))
                    .select("prev_v", "venueId", "s"))
        res["Markov-1 (global)"] = metrics(ranks_from_table(ev, tab, ["prev_v"]))

        # 4. MLlib ALS on implicit feedback (how often each user checked in at each venue)
        uid = ck.select("userId").distinct().withColumn("u", F.dense_rank().over(Window.orderBy("userId")) - 1)
        vid = venues.withColumn("i", F.dense_rank().over(Window.orderBy("venueId")) - 1)
        uid, vid = uid.localCheckpoint(), vid.localCheckpoint()

        def als_eval(fit_ck, ev, pop, rank, alpha, reg):
            ratings = (fit_ck.groupBy("userId", "venueId").count()
                       .join(uid, "userId").join(vid, "venueId")
                       .select("u", "i", F.col("count").cast("float").alias("r")))
            m = ALS(rank=rank, maxIter=12, regParam=reg, alpha=alpha, implicitPrefs=True, userCol="u",
                    itemCol="i", ratingCol="r", seed=7, coldStartStrategy="nan").fit(ratings)
            U = m.userFactors.withColumnRenamed("id", "u").withColumnRenamed("features", "fu")
            Vf = m.itemFactors.withColumnRenamed("id", "i").withColumnRenamed("features", "fi")
            users = ev.select("userId").distinct().join(uid, "userId").join(U, "u")
            dot = F.aggregate(F.zip_with("fu", "fi", lambda a, b: a * b), F.lit(0.0), lambda acc, x: acc + x)
            tab = (users.crossJoin(vid.join(Vf, "i", "left"))
                        .withColumn("s", F.coalesce(dot, F.lit(-1e9)))       # venue unseen in fit: last
                        .select("userId", "venueId", "s"))
            warm = ranks_from_table(ev.join(users.select("userId"), "userId", "left_semi"), tab, ["userId"])
            cold = ev.join(users.select("userId"), "userId", "left_anti")   # unseen users: popularity
            cold_r = ranks_from_table(cold.withColumn("one", F.lit(1)),
                                      pop.withColumn("one", F.lit(1)).withColumnRenamed("pop", "s"), ["one"])
            return metrics(warm.unionByName(cold_r))

        # tune on validation (fit on train), then refit on train+val and test once, as for every other model
        v_ck, _, v_ev, v_pop = stage(("train",), "val")
        tuning = []
        for rank, alpha, reg in als_grid:
            m = als_eval(v_ck, v_ev, v_pop, rank, alpha, reg)
            tuning.append({"rank": rank, "alpha": alpha, "reg": reg, "val_MRR": m["MRR"], "val_Acc@1": m["Acc@1"]})
            print(f"    ALS val rank={rank} alpha={alpha} reg={reg}: MRR {m['MRR']:.4f}", flush=True)
        best = max(tuning, key=lambda x: x["val_MRR"])
        res["ALS (Spark MLlib)"] = als_eval(fit_ck, ev, pop, best["rank"], best["alpha"], best["reg"])
        res["ALS (Spark MLlib)"]["chosen"] = {k: best[k] for k in ("rank", "alpha", "reg")}
        res["_als_tuning"] = tuning
        for k, v in res.items():
            if not k.startswith("_"):
                print(f"    {k}: Acc@1 {v['Acc@1']:.4f}  Acc@10 {v['Acc@10']:.4f}  MRR {v['MRR']:.4f}", flush=True)
        all_res[c] = res
    return all_res


def compare_models(res):
    """Spark metrics next to the pandas pipeline's (outputs/results/<city>/test_metrics_venue.csv)."""
    import csv
    out = {}
    for c, r in res.items():
        f = ROOT / "outputs" / "results" / c / "test_metrics_venue.csv"
        ref = {row["model"]: row for row in csv.DictReader(open(f))} if f.exists() else {}
        out[c] = {m: {"spark": {k: v[k] for k in ("Acc@1", "Acc@10", "MRR")},
                      "pandas": ({k: round(float(ref[m][k]), 6) for k in ("Acc@1", "Acc@10", "MRR")} if m in ref else None)}
                  for m, v in r.items() if not m.startswith("_")}
    return out


# ============================================================================ rules: FP-Growth
@timed("rules")
def rules(spark, cities):
    from pyspark.ml.fpm import FPGrowth
    silver = spark.read.parquet(str(LAKE / "silver" / "checkins"))
    out = {}
    for c in cities:
        trips = (silver.filter(F.col("city") == c).groupBy("userId", "trip")
                 .agg(F.collect_set("venueCategory").alias("items")).filter(F.size("items") >= 2))
        n = trips.count()
        support = max(0.01, 30 / n)          # a pattern must appear in at least 30 trips
        model = FPGrowth(itemsCol="items", minSupport=support, minConfidence=0.2).fit(trips)
        ar = (model.associationRules.filter(F.size("antecedent") <= 2)
              .orderBy(F.desc("lift")).limit(8).collect())
        top_sets = model.freqItemsets.filter(F.size("items") >= 2).orderBy(F.desc("freq")).limit(5).collect()
        out[c] = {"trips": n, "min_support": round(support, 4),
                  "rules": [{"if": r["antecedent"], "then": r["consequent"], "confidence": round(r["confidence"], 3),
                             "lift": round(r["lift"], 2), "support": round(r["support"], 4)} for r in ar],
                  "frequent_pairs": [{"items": r["items"], "trips": r["freq"]} for r in top_sets]}
        print(f"  {c}: {n:,} trips;", [(x['if'], x['then'], x['lift']) for x in out[c]['rules'][:3]], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="*", default=["ingest", "clean", "analytics", "models", "rules"])
    ap.add_argument("--cities", nargs="*", default=[c for c in ("NYC", "TKY", "BLR")
                                                     if (RAW / f"dataset_TSMC2014_{c}.txt").exists()])
    ap.add_argument("--master", default="local[*]")
    ap.add_argument("--shuffle-partitions", type=int, default=16)
    ap.add_argument("--bench", action="store_true", help="only record stage timings under 'scaling'")
    a = ap.parse_args()
    spark = (SparkSession.builder.master(a.master).appName("NextStop-BDA")
             .config("spark.sql.shuffle.partitions", a.shuffle_partitions)
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "4g"))
             .config("spark.ui.enabled", "false").config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    spark.sparkContext.setCheckpointDir(str(LAKE / "_checkpoints"))
    summary = {"spark_version": spark.version, "master": a.master,
               "cores": spark.sparkContext.defaultParallelism, "cities": a.cities}
    t0 = time.time()
    if "ingest" in a.stages:
        print("ingest", flush=True)
        summary["lake"] = ingest(spark, a.cities)
    if "clean" in a.stages:
        print("clean", flush=True)
        rep = clean(spark, a.cities)
        summary["clean"] = rep
        summary["verification"] = verify(rep)
        summary["lake"] = {**summary.get("lake", {}),
                           "silver_parquet_mb": folder_mb(LAKE / "silver" / "checkins"),
                           "gold_parquet_mb": folder_mb(LAKE / "gold" / "instances")}
    if "analytics" in a.stages:
        print("analytics", flush=True)
        save_json("sql_analytics.json", analytics(spark))
    if "models" in a.stages:
        print("models", flush=True)
        grid = [(r, al, 0.1) for r in (32, 64, 128) for al in (3.0, 10.0)]
        res = models(spark, a.cities, grid)
        save_json("model_metrics.json", res)
        summary["model_comparison"] = compare_models(res)
    if "rules" in a.stages:
        print("rules", flush=True)
        save_json("fpgrowth_rules.json", rules(spark, a.cities))
    prev = json.load(open(OUT / "summary.json")) if (OUT / "summary.json").exists() else {}
    secs = {**prev.get("seconds", {}), **TIMES}            # keep timings of stages run earlier
    secs.pop("total", None)
    summary["seconds"] = {**secs, "total": round(sum(secs.values()), 1)}
    if a.bench:
        summary["scaling"] = {**prev.get("scaling", {}), a.master: {k: TIMES[k] for k in TIMES}}
        summary = {k: v for k, v in summary.items() if k == "scaling"}   # a benchmark run changes nothing else
    save_json("summary.json", {**prev, **summary})
    print(json.dumps(summary["seconds"]), flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
