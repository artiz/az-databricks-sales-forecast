# Bakery sales forecast on Databricks

End-to-end demo for Databricks Free Edition: a Viennese bakery chain (10 stores × 20 products,
daily since 2022) gets a 7-day sales forecast per store and product.

```
 POS export (CSV)          Unity Catalog: workspace.sales_forecast
 ───────────────           ─────────────────────────────────────────────────────────────
 01_generate_data ──► /Volumes/.../raw/sales/*.csv
                              │  Auto Loader (02)
                              ▼
                        bronze_sales            raw, with duplicates, + source file / ingest time
                              │  stream + foreachBatch MERGE (03)
                              ▼
                        silver_daily_sales      1 row per day×store×item, latest record wins
                              │  window features, horizon-safe (04)
                              ▼
                        gold_sales_features     history + next 7 days (is_future)
                              │  backtest + MLflow + UC registry (05)
                              ▼
                        sales_model@champion
                              │  batch scoring (06)
                              ▼
                        gold_sales_forecast ──► v_forecast_vs_actual ──► AI/BI dashboard, Genie
```

## Run it

**Option A, CLI (recommended):**
```bash
databricks auth login --host https://<your-workspace>.cloud.databricks.com
databricks bundle deploy
databricks bundle run sales_forecast_pipeline      # first run: ~5-8 min
databricks bundle run sales_simulate_next_day      # one more day of data + corrections, re-forecast
```

**Option B, no CLI:** push this folder to GitHub, then in the workspace
*Workspace → Create → Git folder*, open the folder and deploy the bundle from the UI
(*Deployments* panel), or just open the notebooks in `src/` and run them in order 00 → 06.

Start over at any time with `src/99_reset.py` (set `confirm = yes`).

## What to look at afterwards

* **Catalog Explorer → workspace.sales_forecast**: tables, lineage graph, the model with its aliases.
* **Experiments → sales_forecast**: backtest metrics per fold, model vs baseline.
* **Jobs**: the task graph, run history.
* Run `sales_simulate_next_day` a few times, then check how forecasts compare to actuals.

## Dashboard (AI/BI) – suggested datasets

```sql
-- Forecast vs actual, all stores
SELECT sale_date, sum(forecast_units) AS forecast, sum(actual_units) AS actual
FROM workspace.sales_forecast.v_forecast_vs_actual GROUP BY sale_date ORDER BY sale_date;

-- Accuracy by category (only days that already have actuals)
SELECT category,
       round(sum(abs(forecast_units - actual_units)) / sum(actual_units), 3) AS wape
FROM workspace.sales_forecast.v_forecast_vs_actual
WHERE actual_units IS NOT NULL GROUP BY category ORDER BY wape;

-- What to bake tomorrow, per store
SELECT store_name, item_name, round(forecast_units) AS units
FROM workspace.sales_forecast.v_forecast_vs_actual
WHERE sale_date = (SELECT min(sale_date) FROM workspace.sales_forecast.v_forecast_vs_actual
                   WHERE actual_units IS NULL)
ORDER BY store_name, units DESC;
```

**Genie space:** add `v_forecast_vs_actual`, `dim_store`, `dim_item`, `dim_promotion`, then ask
"Which store sells the most Krapfen next week?" or "How accurate was the forecast for Brot last week?".

## Interview talking points, by notebook

| Notebook | What it demonstrates |
|---|---|
| 02 | Auto Loader, checkpoint = exactly-once, `availableNow`, explicit schema + rescued data |
| 03 | Dedupe before MERGE, `WHEN MATCHED AND s.recorded_at > t.recorded_at`, quarantine, liquid clustering, no parallel runs |
| 04 | Horizon-safe lags (no leakage), complete date grid, same code for history and future rows |
| 05 | Seasonal-naive baseline, rolling-origin backtest, WAPE, MLflow, UC registry, champion/challenger |
| 06 | Inputs from the model signature, idempotent `replaceWhere`, forecast history for accuracy tracking |
| bundle | Jobs as code, dev target, GitHub Actions deploy |

## Next steps

* **Many-models variant**: one Prophet per store × item via `groupBy().applyInPandas()`.
* **`ai_forecast()`**: a SQL one-liner baseline to compare against.
* **Lakehouse Monitoring** on `v_forecast_vs_actual`: alert when WAPE degrades.
* **Lakeflow declarative pipeline** for 02-03 instead of hand-written streams.
* Model Serving endpoint for on-demand forecasts.

## Tested how

The whole pipeline (init, re-runs, two simulated days) was run on local PySpark 4.0 + MLflow 3.
Delta-only statements (`MERGE`, `replaceWhere`, `CLUSTER BY`) were emulated there, and Auto Loader was
mapped to the plain file source, so the first run on Databricks itself is the real test of those parts.
Local backtest result: **WAPE ≈ 0.115 vs 0.236 for the seasonal-naive baseline**.
