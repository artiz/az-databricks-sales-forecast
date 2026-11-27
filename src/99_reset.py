# Databricks notebook source
# MAGIC %md
# MAGIC # 99 · Reset (start from scratch)
# MAGIC Drops the whole schema: tables, the registered model, the volume with all CSV files and
# MAGIC checkpoints. Run it manually; it is not part of any job.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "sales_forecast")
dbutils.widgets.dropdown("confirm", "no", ["no", "yes"])

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

if dbutils.widgets.get("confirm") != "yes":
    dbutils.notebook.exit("Set the 'confirm' widget to 'yes' to drop everything.")

# COMMAND ----------

import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_registry_uri("databricks-uc")
try:
    MlflowClient().delete_registered_model(f"{catalog}.{schema}.sales_model")
except Exception as e:
    print(f"Model not deleted: {e}")

spark.sql(f"DROP SCHEMA IF EXISTS {catalog}.{schema} CASCADE")
print(f"Dropped {catalog}.{schema}")
