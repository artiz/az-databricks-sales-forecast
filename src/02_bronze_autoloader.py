# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Bronze: Auto Loader
# MAGIC
# MAGIC Incrementally picks up **new** CSV files from the landing volume and appends them as-is
# MAGIC to `bronze_sales`, plus lineage columns (source file, ingestion time).
# MAGIC
# MAGIC Interview talking points:
# MAGIC * The **checkpoint** remembers which files were processed, so a re-run reads only new files
# MAGIC   (exactly-once together with the transactional Delta sink).
# MAGIC * `trigger(availableNow=True)`: process everything available, then stop. Streaming semantics,
# MAGIC   batch cost. Serverless supports only this kind of trigger.
# MAGIC * Bronze stays raw (duplicates included) so we can always replay. Cleaning happens in silver.
# MAGIC * Explicit schema = data contract; `_rescued_data` catches values that do not fit instead of
# MAGIC   silently dropping them.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "sales_forecast")
dbutils.widgets.text("volume_root", "")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
fq = f"{catalog}.{schema}"
root = dbutils.widgets.get("volume_root") or f"/Volumes/{catalog}/{schema}/raw"

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import types as T

sales_schema = T.StructType([
    T.StructField("sale_date", T.DateType()),
    T.StructField("store_id", T.IntegerType()),
    T.StructField("item_id", T.IntegerType()),
    T.StructField("units_sold", T.IntegerType()),
    T.StructField("recorded_at", T.TimestampType()),
])

raw = (
    spark.readStream.format("cloudFiles")
    .option("cloudFiles.format", "csv")
    .option("cloudFiles.schemaLocation", f"{root}/_checkpoints/bronze_schema")
    .option("header", "true")
    .option("rescuedDataColumn", "_rescued_data")
    .schema(sales_schema)
    .load(f"{root}/sales")
    .withColumn("_source_file", F.col("_metadata.file_path"))
    .withColumn("_ingested_at", F.current_timestamp())
)

query = (
    raw.writeStream
    .option("checkpointLocation", f"{root}/_checkpoints/bronze")
    .trigger(availableNow=True)
    .toTable(f"{fq}.bronze_sales")
)
query.awaitTermination()

# COMMAND ----------

display(spark.sql(f"""
  SELECT _source_file, count(*) AS rows, max(_ingested_at) AS ingested_at
  FROM {fq}.bronze_sales GROUP BY _source_file ORDER BY ingested_at DESC, _source_file DESC LIMIT 5
"""))
