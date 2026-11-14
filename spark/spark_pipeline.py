"""
PySpark version of the preprocessing + crowd-statistics pipeline (mirrors src/preprocess.py and the
sufficient statistics in src/models/stats.py), plus an in-Spark evaluation of the Markov chain and of the
crowd level of the Bayesian model.

Runs on a laptop (local[*]), Google Colab, Databricks or a YARN cluster and scales to the Foursquare
Global-scale dataset (33M check-ins, same 8 columns). Not executed in the build environment of this repo
(no Spark there); the pandas pipeline in src/ is the reference implementation the reported results use.

Usage
  pip install pyspark==3.5.*
  spark-submit spark/spark_pipeline.py --input "data/raw/dataset_TSMC2014_*.txt" --output data/spark_out --partitions 64
"""
import argparse
import time

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

MIN_USER, MIN_VENUE, DEDUP_MIN, SESSION_GAP_H = 10, 10, 10, 24
TEST_FRACTION, VAL_FRACTION = 0.20, 0.15

SCHEMA = T.StructType([
    T.StructField("userId", T.StringType()), T.StructField("venueId", T.StringType()),
    T.StructField("venueCategoryId", T.StringType()), T.StructField("venueCategory", T.StringType()),
    T.StructField("latitude", T.DoubleType()), T.StructField("longitude", T.DoubleType()),
    T.StructField("timezoneOffset", T.IntegerType()), T.StructField("utcTimestamp", T.StringType()),
])


def load(spark, path):
    df = (spark.read.csv(path, sep="\t", schema=SCHEMA, encoding="ISO-8859-1")
          .withColumn("file", F.input_file_name())
          .withColumn("city", F.when(F.col("file").contains("TKY"), "TKY")
                               .when(F.col("file").contains("NYC"), "NYC").otherwise("GLOBAL"))
          .withColumn("userId", F.concat_ws("_", "city", "userId"))
          .withColumn("utc", F.to_timestamp("utcTimestamp", "EEE MMM dd HH:mm:ss Z yyyy"))
          .withColumn("t", F.col("utc").cast("long"))
          .withColumn("local", (F.col("t") + F.col("timezoneOffset") * 60).cast("timestamp"))
          .withColumn("hour", F.hour("local"))
          .withColumn("dow", (F.dayofweek("local") + 5) % 7)       # Monday=0 like pandas
          .drop("file"))
    return df


def dedup(df):
    w = Window.partitionBy("userId").orderBy("t")
    return (df.withColumn("pv", F.lag("venueId").over(w)).withColumn("pt", F.lag("t").over(w))
              .filter(~((F.col("pv") == F.col("venueId")) & ((F.col("t") - F.col("pt")) < DEDUP_MIN * 60)))
              .drop("pv", "pt"))


def filter_sparse(df, rounds=6):
    for _ in range(rounds):
        vc = df.groupBy("venueId").count().filter(F.col("count") >= MIN_VENUE).select("venueId")
        df = df.join(F.broadcast(vc), "venueId")
        uc = df.groupBy("userId").count().filter(F.col("count") >= MIN_USER).select("userId")
        df = df.join(uc, "userId")
    return df


def sessionize(df):
    w = Window.partitionBy("userId").orderBy("t")
    df = df.withColumn("gap_h", (F.col("t") - F.lag("t").over(w)) / 3600.0)
    df = df.withColumn("new_sess", F.when(F.col("gap_h").isNull() | (F.col("gap_h") > SESSION_GAP_H), 1).otherwise(0))
    df = df.withColumn("sess_local", F.sum("new_sess").over(w.rowsBetween(Window.unboundedPreceding, 0)))
    df = df.withColumn("session", F.concat_ws("#", "userId", "sess_local"))
    return df


def instances(df):
    w = Window.partitionBy("userId").orderBy("t")
    inst = (df.withColumn("prev_v", F.lag("venueId").over(w))
              .withColumn("prev2_v", F.lag("venueId", 2).over(w))
              .withColumn("prev_sess", F.lag("session").over(w))
              .withColumn("prev2_sess", F.lag("session", 2).over(w))
              .filter(F.col("prev_v").isNotNull() & (F.col("prev_sess") == F.col("session")))
              .withColumn("prev2_v", F.when(F.col("prev2_sess") == F.col("session"), F.col("prev2_v")))
              .select("userId", "city", "prev_v", "prev2_v", F.col("venueId").alias("target_v"),
                      F.col("venueCategory").alias("target_c"), "hour", "dow", "gap_h", "t"))
    return inst


def time_split(df, inst):
    """Chronological split computed per city (as in src/preprocess.py)."""
    label_df = label_inst = None
    for (city,) in df.select("city").distinct().collect():
        dc = df.filter(F.col("city") == city)
        t_test = dc.approxQuantile("t", [1 - TEST_FRACTION], 0.001)[0]
        t_val = dc.filter(F.col("t") < t_test).approxQuantile("t", [1 - VAL_FRACTION], 0.001)[0]
        lab = lambda c: F.when(c >= t_test, "test").when(c >= t_val, "val").otherwise("train")
        label_df = (label_df if label_df is not None else F).when(F.col("city") == city, lab(F.col("t")))
        label_inst = (label_inst if label_inst is not None else F).when(F.col("city") == city, lab(F.col("t")))
    return df.withColumn("split", label_df), inst.withColumn("split", label_inst)


def markov_counts(inst_train):
    """MapReduce-style transition counting: global and per-user (the Bayesian model's sufficient statistics)."""
    glob = inst_train.groupBy("prev_v", "target_v").count().withColumnRenamed("count", "n")
    user = inst_train.groupBy("userId", "prev_v", "target_v").count().withColumnRenamed("count", "n_u")
    second = (inst_train.filter(F.col("prev2_v").isNotNull())
              .groupBy("prev2_v", "prev_v", "target_v").count().withColumnRenamed("count", "n2"))
    pop_hour = (inst_train.withColumn("hbin", (F.col("hour") / 3).cast("int"))  # per city x 3-hour bin
                .groupBy("city", "hbin", "target_v").count().withColumnRenamed("count", "n_h"))
    return glob, user, second, pop_hour


def bayesian_markov_eval(inst_test, glob, pop_hour, beta=5.0, k=10, n_pop=20):
    """Evaluate the Dirichlet-smoothed Markov model  P(v|prev,hour) = (n(prev,v) + beta*P(v|city,hour)) / (N(prev)+beta)
    fully inside Spark. Candidates = venues ever seen after prev  ∪  top-n_pop venues for (city, hour-bin).
    Returns Acc@1/5/10 and MRR@k."""
    tot = glob.groupBy("prev_v").agg(F.sum("n").alias("N"))
    ph_tot = pop_hour.groupBy("city", "hbin").agg(F.sum("n_h").alias("N_h"))
    base = (pop_hour.join(ph_tot, ["city", "hbin"])
            .select("city", "hbin", F.col("target_v").alias("cand"), (F.col("n_h") / F.col("N_h")).alias("p_base")))
    t = (inst_test.withColumn("hbin", (F.col("hour") / 3).cast("int"))
         .withColumn("iid", F.monotonically_increasing_id())
         .select("iid", "city", "hbin", "prev_v", F.col("target_v").alias("truth")))
    from_trans = t.join(glob.withColumnRenamed("target_v", "cand"), "prev_v").select("iid", "cand")
    wp = Window.partitionBy("city", "hbin").orderBy(F.desc("p_base"))
    top_pop = base.withColumn("r", F.row_number().over(wp)).filter(F.col("r") <= n_pop).select("city", "hbin", "cand")
    from_pop = t.join(top_pop, ["city", "hbin"]).select("iid", "cand")
    cands = from_trans.union(from_pop).distinct()
    scored = (cands.join(t, "iid")
              .join(glob.withColumnRenamed("target_v", "cand"), ["prev_v", "cand"], "left")
              .join(tot, "prev_v", "left")
              .join(base, ["city", "hbin", "cand"], "left")
              .fillna({"n": 0, "N": 0, "p_base": 0.0})
              .withColumn("score", (F.col("n") + beta * F.col("p_base")) / (F.col("N") + beta)))
    wr = Window.partitionBy("iid").orderBy(F.desc("score"))
    ranked = scored.withColumn("rank", F.row_number().over(wr)).filter(F.col("rank") <= k)
    hits = (ranked.filter(F.col("cand") == F.col("truth")).select("iid", "rank"))
    res = (t.select("iid").join(hits, "iid", "left")
           .agg(*[F.avg(F.when(F.col("rank") <= kk, 1.0).otherwise(0.0)).alias(f"acc@{kk}") for kk in (1, 5, 10)],
                F.avg(F.when(F.col("rank").isNotNull(), 1.0 / F.col("rank")).otherwise(0.0)).alias(f"mrr@{k}")))
    return res.first().asDict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/raw/dataset_TSMC2014_*.txt")
    ap.add_argument("--output", default="data/spark_out")
    ap.add_argument("--partitions", type=int, default=16)
    a = ap.parse_args()
    spark = (SparkSession.builder.appName("BDA-NextLocation")
             .config("spark.sql.shuffle.partitions", a.partitions)
             .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    t0 = time.time()
    df = load(spark, a.input).repartition(a.partitions, "userId")
    n_raw = df.count()
    df = filter_sparse(dedup(df)).cache()
    df = sessionize(df)
    inst = instances(df)
    df, inst = time_split(df, inst)
    inst = inst.cache()
    glob, user, second, pop_hour = markov_counts(inst.filter(F.col("split") == "train"))

    # ---- EDA aggregates (feed the plots) -------------------------------------------------
    df.groupBy("city", "hour").count().orderBy("city", "hour").write.mode("overwrite").csv(f"{a.output}/eda_hour", header=True)
    df.groupBy("city", "dow").count().write.mode("overwrite").csv(f"{a.output}/eda_dow", header=True)
    df.groupBy("venueCategory").count().orderBy(F.desc("count")).limit(30).write.mode("overwrite").csv(f"{a.output}/eda_cats", header=True)
    df.groupBy("userId").count().groupBy("count").count().write.mode("overwrite").csv(f"{a.output}/eda_user_activity", header=True)

    # ---- persist model statistics + instances (Parquet) ----------------------------------
    inst.write.mode("overwrite").partitionBy("split").parquet(f"{a.output}/instances")
    glob.write.mode("overwrite").parquet(f"{a.output}/markov_global")
    user.write.mode("overwrite").parquet(f"{a.output}/markov_user")
    second.write.mode("overwrite").parquet(f"{a.output}/markov_2nd")
    pop_hour.write.mode("overwrite").parquet(f"{a.output}/pop_hour")

    # ---- quick in-Spark evaluation of the 1st-order global Markov model (Acc@1) -----------
    w = Window.partitionBy("prev_v").orderBy(F.desc("n"))
    top1 = glob.withColumn("r", F.row_number().over(w)).filter("r = 1").select("prev_v", F.col("target_v").alias("pred"))
    test = inst.filter(F.col("split") == "test").join(top1, "prev_v", "left")
    acc1 = test.select(F.avg((F.col("pred") == F.col("target_v")).cast("double"))).first()[0]
    print(f"raw={n_raw:,}  instances={inst.count():,}  Markov-1 Acc@1={acc1:.4f}  "
          f"partitions={a.partitions}  time={time.time() - t0:.1f}s")
    # ---- Dirichlet-smoothed (Bayesian) Markov, evaluated end-to-end in Spark --------------
    metrics = bayesian_markov_eval(inst.filter(F.col("split") == "test"), glob, pop_hour)
    print("Bayesian Markov (Spark):", {k: round(v, 4) for k, v in metrics.items()})
    spark.stop()


if __name__ == "__main__":
    main()
