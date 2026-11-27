# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Train, backtest, register
# MAGIC
# MAGIC One **global** gradient-boosting model for all 200 store × item series
# MAGIC (`HistGradientBoostingRegressor`, Poisson loss because the target is a count).
# MAGIC
# MAGIC Interview talking points:
# MAGIC * **Beat a dumb baseline first:** seasonal naive = "same weekday last week" (`lag_7`).
# MAGIC * **Rolling-origin backtest**, never a random split: train on everything up to a cutoff, test
# MAGIC   on the next 7 days, repeat for 4 cutoffs.
# MAGIC * **WAPE** = Σ|error| / Σ actual. Unlike MAPE it does not explode on days with 0 sales.
# MAGIC * Everything is tracked in **MLflow**; the model goes to the **Unity Catalog registry** and gets
# MAGIC   the `@champion` alias only if it beats the baseline and the current champion.
# MAGIC   Inference loads `@champion`, so promotion and rollback are alias switches, not code changes.
# MAGIC * Global model vs. "many models" (one Prophet per series via `applyInPandas`): global learns
# MAGIC   across series and handles new items better; many-models is easier to explain per series.

# COMMAND ----------

# MAGIC %pip install -q mlflow scikit-learn

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "sales_forecast")
dbutils.widgets.text("backtest_folds", "4")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
folds = int(dbutils.widgets.get("backtest_folds"))
fq = f"{catalog}.{schema}"
model_name = f"{fq}.sales_model"
HORIZON = 7

# COMMAND ----------

import datetime as dt

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import HistGradientBoostingRegressor

CATEGORICAL = ["store_id", "item_id", "category_id", "dow"]
NUMERIC = ["month", "weekofyear", "day_of_year", "is_holiday", "is_day_before_holiday", "on_promo",
           "discount_pct", "lag_7", "lag_14", "lag_28", "lag_364", "roll_mean_7", "roll_mean_28",
           "roll_std_28", "same_dow_mean_4w"]
FEATURES = CATEGORICAL + NUMERIC

pdf = (spark.table(f"{fq}.gold_sales_features")
       .where("NOT is_future AND units_sold IS NOT NULL AND lag_28 IS NOT NULL")
       .select("sale_date", "units_sold", *FEATURES)
       .toPandas())
pdf["sale_date"] = pd.to_datetime(pdf["sale_date"]).dt.date
last_day = pdf["sale_date"].max()
print(f"{len(pdf):,} training rows, {pdf['sale_date'].min()} .. {last_day}")


def make_model():
    return HistGradientBoostingRegressor(
        loss="poisson", learning_rate=0.08, max_iter=400, max_leaf_nodes=63,
        min_samples_leaf=40, l2_regularization=1.0, categorical_features=CATEGORICAL,
        early_stopping=False, random_state=42,
    )


def wape(y_true, y_pred):
    return float(np.abs(y_true - y_pred).sum() / max(y_true.sum(), 1e-9))

# COMMAND ----------

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(f"/Users/{user}/sales_forecast")

with mlflow.start_run(run_name=f"hgb_poisson_{last_day}") as run:
    mlflow.log_params({"model": "HistGradientBoostingRegressor", "loss": "poisson", "horizon_days": HORIZON,
                       "backtest_folds": folds, "train_until": str(last_day), "n_features": len(FEATURES)})

    rows = []
    for k in range(folds, 0, -1):
        cutoff = last_day - dt.timedelta(days=HORIZON * k)
        train = pdf[pdf.sale_date <= cutoff]
        test = pdf[(pdf.sale_date > cutoff) & (pdf.sale_date <= cutoff + dt.timedelta(days=HORIZON))]
        m = make_model().fit(train[FEATURES], train["units_sold"])
        pred = np.clip(m.predict(test[FEATURES]), 0, None)
        fold = {"cutoff": str(cutoff),
                "wape_model": wape(test["units_sold"], pred),
                "wape_baseline": wape(test["units_sold"], test["lag_7"].fillna(0)),
                "bias_model": float((pred.sum() - test["units_sold"].sum()) / test["units_sold"].sum())}
        rows.append(fold)
        mlflow.log_metrics({k_: v for k_, v in fold.items() if k_ != "cutoff"}, step=folds - k)
        print(fold)

    bt = pd.DataFrame(rows)
    backtest_wape = float(bt["wape_model"].mean())
    baseline_wape = float(bt["wape_baseline"].mean())
    mlflow.log_metrics({"backtest_wape": backtest_wape, "baseline_wape": baseline_wape,
                        "improvement_vs_baseline": 1 - backtest_wape / baseline_wape})
    mlflow.log_table(bt, "backtest_folds.json")

    # Final model on all data
    model = make_model().fit(pdf[FEATURES], pdf["units_sold"])
    sample = pdf[FEATURES].head(50)
    info = mlflow.sklearn.log_model(
        model, name="model",          # MLflow 3 API (MLflow 2 called this artifact_path)
        serialization_format="cloudpickle",   # recent MLflow defaults to skops, which rejects HistGradientBoosting trees
        signature=infer_signature(sample, model.predict(sample)),
        input_example=sample.head(5),
        registered_model_name=model_name,
    )

print(f"Backtest WAPE {backtest_wape:.3f} vs baseline {baseline_wape:.3f} "
      f"({1 - backtest_wape / baseline_wape:+.1%}), registered version {info.registered_model_version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Champion / challenger
# MAGIC Promote only if the new version beats the baseline and is not worse than the current champion
# MAGIC (2 % tolerance, because the backtest windows of the two runs differ).

# COMMAND ----------

client = MlflowClient()
new_version = str(info.registered_model_version)

try:
    champ = client.get_model_version_by_alias(model_name, "champion")
    champ_wape = client.get_run(champ.run_id).data.metrics.get("backtest_wape")
except Exception:
    champ, champ_wape = None, None

beats_baseline = backtest_wape < baseline_wape
if champ is None:
    # First run: something has to serve. Flag it loudly if it is not even better than the baseline.
    client.set_registered_model_alias(model_name, "champion", new_version)
    print(f"v{new_version} is the first @champion" + ("" if beats_baseline else " (WARNING: worse than baseline)"))
elif beats_baseline and (champ_wape is None or backtest_wape <= champ_wape * 1.02):
    client.set_registered_model_alias(model_name, "champion", new_version)
    print(f"v{new_version} is the new @champion (previous: v{champ.version}, WAPE {champ_wape})")
else:
    client.set_registered_model_alias(model_name, "challenger", new_version)
    print(f"v{new_version} stays @challenger; @champion remains v{champ.version} (WAPE {champ_wape})")
