# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Setup
# MAGIC Creates the schema and the volume that receives raw CSV files.
# MAGIC Idempotent: safe to run on every pipeline run.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "sales_forecast")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema} COMMENT 'Bakery sales forecast demo'")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.raw COMMENT 'Landing zone for raw POS exports + stream checkpoints'")
print(f"Ready: {catalog}.{schema} and /Volumes/{catalog}/{schema}/raw")
