# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Features (leakage-free)
# MAGIC
# MAGIC Builds `gold_sales_features`: one row per day × store × item, for the full history **and** the
# MAGIC next `HORIZON` days (rows with `is_future = true` and no `units_sold`).
# MAGIC
# MAGIC Interview talking points:
# MAGIC * **Forecast horizon drives the lags.** We predict up to 7 days ahead, so at prediction time the
# MAGIC   newest known value is 7 days old. Every lag and rolling window therefore ends at least 7 days
# MAGIC   back (`lag_7`, `rowsBetween(-13, -7)` …). A `lag_1` feature would look great in a backtest and
# MAGIC   be unavailable in production: classic leakage.
# MAGIC * **One code path for training and inference.** Future rows go through exactly the same
# MAGIC   transformations as history, so there is no training-serving skew.
# MAGIC * **Complete grid** (calendar × stores × items) before windowing, otherwise "7 rows back" is not
# MAGIC   "7 days back" when a day is missing.
# MAGIC * Promotions and holidays are **known in advance**, so they are legitimate future features.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "sales_forecast")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
fq = f"{catalog}.{schema}"

HORIZON = 7   # days ahead; changing it means changing the lag set below (all lags must be >= HORIZON)

# COMMAND ----------

from pyspark.sql import Window
from pyspark.sql import functions as F

sales = spark.table(f"{fq}.silver_daily_sales").select("sale_date", "store_id", "item_id", "units_sold")
first_day, last_day = sales.agg(F.min("sale_date"), F.max("sale_date")).first()

grid = (
    spark.table(f"{fq}.dim_calendar")
    .where(F.col("date").between(F.lit(first_day), F.date_add(F.lit(last_day), HORIZON)))
    .select(F.col("date").alias("sale_date"), F.col("is_holiday").cast("int").alias("is_holiday"))
    .crossJoin(spark.table(f"{fq}.dim_store").select("store_id"))
    .crossJoin(spark.table(f"{fq}.dim_item").select("item_id", "category_id"))
)

df = grid.join(sales, ["sale_date", "store_id", "item_id"], "left")

# Holiday tomorrow (people stock up) – computed on the calendar, not per series
cal = spark.table(f"{fq}.dim_calendar")
next_day_holiday = cal.select(
    F.date_sub("date", 1).alias("sale_date"), F.col("is_holiday").cast("int").alias("is_day_before_holiday")
)

promo = spark.table(f"{fq}.dim_promotion")
on_promo = (
    df.select("sale_date", "item_id").distinct().alias("d")
    .join(promo.alias("p"), (F.col("d.item_id") == F.col("p.item_id"))
          & F.col("d.sale_date").between(F.col("p.start_date"), F.col("p.end_date")))
    .groupBy("d.sale_date", "d.item_id").agg(F.max("p.discount_pct").alias("discount_pct"))
)

y = F.col("units_sold").cast("double")
w = Window.partitionBy("store_id", "item_id").orderBy("sale_date")
H = HORIZON

features = (
    df.join(next_day_holiday, "sale_date", "left")
    .join(on_promo, ["sale_date", "item_id"], "left")
    .withColumn("is_day_before_holiday", F.coalesce("is_day_before_holiday", F.lit(0)))
    .withColumn("discount_pct", F.coalesce("discount_pct", F.lit(0.0)).cast("double"))
    .withColumn("on_promo", (F.col("discount_pct") > 0).cast("int"))
    .withColumn("dow", F.dayofweek("sale_date"))                 # 1 = Sunday … 7 = Saturday
    .withColumn("month", F.month("sale_date"))
    .withColumn("weekofyear", F.weekofyear("sale_date"))
    .withColumn("day_of_year", F.dayofyear("sale_date"))
    # Lags: all >= HORIZON
    .withColumn("lag_7", F.lag(y, 7).over(w))
    .withColumn("lag_14", F.lag(y, 14).over(w))
    .withColumn("lag_28", F.lag(y, 28).over(w))
    .withColumn("lag_364", F.lag(y, 364).over(w))                # same weekday last year
    # Rolling windows that end HORIZON days back
    .withColumn("roll_mean_7", F.avg(y).over(w.rowsBetween(-(H + 6), -H)))
    .withColumn("roll_mean_28", F.avg(y).over(w.rowsBetween(-(H + 27), -H)))
    .withColumn("roll_std_28", F.stddev(y).over(w.rowsBetween(-(H + 27), -H)))
    # Same weekday, average of the last 4 weeks that are visible at prediction time
    .withColumn("same_dow_mean_4w",
                (F.coalesce(F.lag(y, 7).over(w), F.lit(0)) + F.coalesce(F.lag(y, 14).over(w), F.lit(0))
                 + F.coalesce(F.lag(y, 21).over(w), F.lit(0)) + F.coalesce(F.lag(y, 28).over(w), F.lit(0))) / 4)
    .withColumn("is_future", F.col("sale_date") > F.lit(last_day))
    .withColumn("feature_cutoff_date", F.lit(last_day))
)

(features.write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable(f"{fq}.gold_sales_features"))

print(f"Features for {first_day} .. {last_day} + {HORIZON} future days")

# COMMAND ----------

display(spark.sql(f"""
  SELECT is_future, count(*) AS rows, min(sale_date) AS from_date, max(sale_date) AS to_date,
         round(avg(units_sold), 1) AS avg_units
  FROM {fq}.gold_sales_features GROUP BY is_future
"""))
