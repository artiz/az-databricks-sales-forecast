# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Batch forecast
# MAGIC
# MAGIC Loads `sales_model@champion`, scores the future rows from `gold_sales_features` and writes
# MAGIC `gold_sales_forecast`. Also (re)creates the view `v_forecast_vs_actual` for the dashboard.
# MAGIC
# MAGIC Interview talking points:
# MAGIC * The **input columns come from the model signature**, not from a hard-coded list, so training
# MAGIC   and inference cannot silently drift apart.
# MAGIC * **`replaceWhere` on `forecast_origin_date`** makes the write idempotent: re-running the job for
# MAGIC   the same day replaces that day's forecast instead of appending a second copy. Older forecasts are
# MAGIC   kept, so we can measure accuracy afterwards.
# MAGIC * 1,400 rows fit in pandas. At scale you would use `mlflow.pyfunc.spark_udf` or `ai_query`.

# COMMAND ----------

# MAGIC %pip install -q mlflow scikit-learn

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "sales_forecast")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
fq = f"{catalog}.{schema}"
model_name = f"{fq}.sales_model"

# COMMAND ----------

import mlflow
import numpy as np
from mlflow.tracking import MlflowClient
from pyspark.sql import functions as F

mlflow.set_registry_uri("databricks-uc")
champion = MlflowClient().get_model_version_by_alias(model_name, "champion")
model = mlflow.pyfunc.load_model(f"models:/{model_name}@champion")
input_cols = model.metadata.get_input_schema().input_names()

future = spark.table(f"{fq}.gold_sales_features").where("is_future")
origin = future.select(F.max("feature_cutoff_date")).first()[0]
pdf = future.select("sale_date", *input_cols).toPandas()

pdf["forecast_units"] = np.clip(model.predict(pdf[input_cols]), 0, None).round(1)
pdf["forecast_origin_date"] = origin
pdf["model_version"] = int(champion.version)

out = (spark.createDataFrame(pdf[["forecast_origin_date", "sale_date", "store_id", "item_id",
                                  "forecast_units", "model_version"]])
       .withColumn("sale_date", F.col("sale_date").cast("date"))
       .withColumn("forecast_origin_date", F.col("forecast_origin_date").cast("date"))
       .withColumn("store_id", F.col("store_id").cast("int"))
       .withColumn("item_id", F.col("item_id").cast("int"))
       .withColumn("model_version", F.col("model_version").cast("int"))
       .withColumn("created_at", F.current_timestamp()))

spark.sql(f"""
  CREATE TABLE IF NOT EXISTS {fq}.gold_sales_forecast (
    forecast_origin_date DATE, sale_date DATE, store_id INT, item_id INT,
    forecast_units DOUBLE, model_version INT, created_at TIMESTAMP
  ) COMMENT 'Daily forecasts; one batch per forecast_origin_date (= last day with actuals)'
""")

(out.write.mode("overwrite")
 .option("replaceWhere", f"forecast_origin_date = DATE'{origin}'")
 .saveAsTable(f"{fq}.gold_sales_forecast"))

print(f"Forecast from {origin}: {out.count()} rows with model v{champion.version}")

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW {fq}.v_forecast_vs_actual
COMMENT 'Latest forecast per day/store/item joined with actual sales, for dashboards and Genie'
AS
WITH latest AS (
  SELECT *, row_number() OVER (PARTITION BY sale_date, store_id, item_id
                               ORDER BY forecast_origin_date DESC) AS rn
  FROM {fq}.gold_sales_forecast
)
SELECT f.sale_date, s.store_name, s.district, i.item_name, i.category,
       f.forecast_units, a.units_sold AS actual_units,
       f.forecast_origin_date, f.model_version
FROM latest f
JOIN {fq}.dim_store s ON s.store_id = f.store_id
JOIN {fq}.dim_item  i ON i.item_id  = f.item_id
LEFT JOIN {fq}.silver_daily_sales a
  ON a.sale_date = f.sale_date AND a.store_id = f.store_id AND a.item_id = f.item_id
WHERE f.rn = 1
""")

display(spark.sql(f"""
  SELECT sale_date, round(sum(forecast_units)) AS forecast_units_all_stores
  FROM {fq}.v_forecast_vs_actual WHERE actual_units IS NULL
  GROUP BY sale_date ORDER BY sale_date
"""))
