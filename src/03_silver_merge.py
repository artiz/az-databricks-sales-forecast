# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Silver: dedupe + idempotent MERGE
# MAGIC
# MAGIC Reads **only new bronze rows** (Delta table as a streaming source) and upserts them into
# MAGIC `silver_daily_sales`, one row per `(sale_date, store_id, item_id)`.
# MAGIC
# MAGIC Interview talking points (this is exactly the "duplicates after a re-run" question):
# MAGIC 1. **Dedupe the source first.** Without it, a duplicate key inside one batch either fails the
# MAGIC    MERGE ("multiple source rows matched") or inserts the key twice.
# MAGIC 2. **`WHEN MATCHED AND s.recorded_at > t.recorded_at`**: a replayed or late, older record can
# MAGIC    never overwrite newer data, so re-running is harmless.
# MAGIC 3. Invalid rows go to a quarantine table instead of disappearing.
# MAGIC 4. `max_concurrent_runs: 1` on the job prevents `ConcurrentAppendException` from parallel MERGEs.
# MAGIC 5. Liquid clustering on `(sale_date, store_id)` keeps date-range queries fast without partitions.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "sales_forecast")
dbutils.widgets.text("volume_root", "")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
fq = f"{catalog}.{schema}"
root = dbutils.widgets.get("volume_root") or f"/Volumes/{catalog}/{schema}/raw"

# COMMAND ----------

spark.sql(f"""
  CREATE TABLE IF NOT EXISTS {fq}.silver_daily_sales (
    sale_date    DATE      NOT NULL,
    store_id     INT       NOT NULL,
    item_id      INT       NOT NULL,
    units_sold   INT,
    recorded_at  TIMESTAMP,
    _updated_at  TIMESTAMP
  )
  CLUSTER BY (sale_date, store_id)
  COMMENT 'One row per day, store and item. Latest POS record wins.'
""")

spark.sql(f"""
  CREATE TABLE IF NOT EXISTS {fq}.silver_sales_quarantine (
    sale_date DATE, store_id INT, item_id INT, units_sold INT, recorded_at TIMESTAMP,
    _source_file STRING, _rescued_data STRING, _reason STRING, _quarantined_at TIMESTAMP
  )
""")

# COMMAND ----------

from pyspark.sql import Window
from pyspark.sql import functions as F

KEY = ["sale_date", "store_id", "item_id"]


def upsert_batch(batch_df, batch_id):
    session = batch_df.sparkSession

    is_valid = (
        F.col("sale_date").isNotNull() & F.col("store_id").isNotNull() & F.col("item_id").isNotNull()
        & F.col("units_sold").isNotNull() & (F.col("units_sold") >= 0) & F.col("_rescued_data").isNull()
    )
    (batch_df.where(~is_valid)
     .select("sale_date", "store_id", "item_id", "units_sold", "recorded_at", "_source_file", "_rescued_data")
     .withColumn("_reason", F.lit("missing key, negative/missing units or unparsable values"))
     .withColumn("_quarantined_at", F.current_timestamp())
     .write.mode("append").saveAsTable(f"{fq}.silver_sales_quarantine"))

    latest = (
        batch_df.where(is_valid)
        .withColumn("_rn", F.row_number().over(Window.partitionBy(*KEY).orderBy(F.col("recorded_at").desc())))
        .where("_rn = 1")
        .select(*KEY, "units_sold", "recorded_at")
    )
    latest.createOrReplaceTempView("sales_updates")

    session.sql(f"""
      MERGE INTO {fq}.silver_daily_sales AS t
      USING sales_updates AS s
        ON t.sale_date = s.sale_date AND t.store_id = s.store_id AND t.item_id = s.item_id
      WHEN MATCHED AND s.recorded_at > t.recorded_at THEN UPDATE SET
        units_sold = s.units_sold, recorded_at = s.recorded_at, _updated_at = current_timestamp()
      WHEN NOT MATCHED THEN INSERT (sale_date, store_id, item_id, units_sold, recorded_at, _updated_at)
        VALUES (s.sale_date, s.store_id, s.item_id, s.units_sold, s.recorded_at, current_timestamp())
    """)


query = (
    spark.readStream.table(f"{fq}.bronze_sales")
    .writeStream
    .foreachBatch(upsert_batch)
    .option("checkpointLocation", f"{root}/_checkpoints/silver")
    .trigger(availableNow=True)
    .start()
)
query.awaitTermination()

# COMMAND ----------

display(spark.sql(f"""
  SELECT count(*) AS rows, min(sale_date) AS first_day, max(sale_date) AS last_day,
         count_if(recorded_at >= sale_date + INTERVAL 1 DAY) AS rows_fixed_by_late_corrections
  FROM {fq}.silver_daily_sales
"""))
