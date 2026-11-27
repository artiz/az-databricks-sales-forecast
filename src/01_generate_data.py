# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Generate data (simulated POS system)
# MAGIC
# MAGIC A Viennese bakery chain: **10 stores × 20 products**, daily sales since 2022.
# MAGIC The sales signal has trend, weekday pattern, Austrian holidays, item-specific seasonality
# MAGIC (Krapfen in Fasching, Vanillekipferl before Christmas, iced coffee in summer) and promotions.
# MAGIC
# MAGIC * **Master data** (stores, items, calendar, promotion plan) goes straight to Delta tables.
# MAGIC * **Sales** are written as CSV files into the landing volume, like a real POS export, and
# MAGIC   are picked up by Auto Loader in `02`. The export is deliberately "dirty":
# MAGIC   duplicate rows, and in `next_day` mode late corrections of earlier days.
# MAGIC
# MAGIC Modes:
# MAGIC * `init` – full history up to yesterday. No-op if data was already generated.
# MAGIC * `next_day` – one more business day plus a few corrections.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "sales_forecast")
dbutils.widgets.dropdown("mode", "init", ["init", "next_day"])
dbutils.widgets.text("start_date", "2022-01-01")
dbutils.widgets.text("volume_root", "")   # leave empty; only overridden in local tests

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
mode = dbutils.widgets.get("mode")
start_date = dbutils.widgets.get("start_date")
fq = f"{catalog}.{schema}"
root = dbutils.widgets.get("volume_root") or f"/Volumes/{catalog}/{schema}/raw"
landing = f"{root}/sales"
state_file = f"{root}/_generator_state.json"

# COMMAND ----------

import datetime as dt
import json
import os

import numpy as np
import pandas as pd
from dateutil.easter import easter

CAL_END = dt.date(2030, 12, 31)

STORES = [  # store_id, name, district, size factor, open on Sunday
    (1, "Mariahilfer Straße", "1060", 1.45, True),
    (2, "Stephansplatz", "1010", 1.60, True),
    (3, "Praterstern", "1020", 1.20, True),
    (4, "Favoriten Reumannplatz", "1100", 1.05, False),
    (5, "Floridsdorf Am Spitz", "1210", 0.85, False),
    (6, "Hietzing", "1130", 0.75, True),
    (7, "Ottakring Brunnenmarkt", "1160", 0.95, False),
    (8, "Donaustadt Kagran", "1220", 0.90, False),
    (9, "Westbahnhof", "1150", 1.30, True),
    (10, "Neubau Siebensterngasse", "1070", 0.80, True),
]

ITEMS = [  # item_id, name, category_id, category, base units/day, season profile
    (1, "Kaisersemmel", 1, "Gebäck", 160, "flat"),
    (2, "Kornspitz", 1, "Gebäck", 120, "flat"),
    (3, "Salzstangerl", 1, "Gebäck", 70, "flat"),
    (4, "Mohnflesserl", 1, "Gebäck", 40, "flat"),
    (5, "Bauernbrot 1kg", 2, "Brot", 35, "winter"),
    (6, "Roggenbrot", 2, "Brot", 25, "winter"),
    (7, "Dinkel-Vollkornbrot", 2, "Brot", 20, "flat"),
    (8, "Buttercroissant", 3, "Plunder", 90, "flat"),
    (9, "Topfengolatsche", 3, "Plunder", 55, "flat"),
    (10, "Nussschnecke", 3, "Plunder", 40, "winter"),
    (11, "Apfelstrudel", 4, "Mehlspeise", 30, "autumn"),
    (12, "Sachertorte Stück", 4, "Mehlspeise", 25, "flat"),
    (13, "Marillenkuchen", 4, "Mehlspeise", 18, "summer"),
    (14, "Krapfen", 4, "Mehlspeise", 45, "fasching"),
    (15, "Vanillekipferl 250g", 4, "Mehlspeise", 4, "christmas"),
    (16, "Schinken-Käse-Weckerl", 5, "Snack", 65, "flat"),
    (17, "Leberkässemmel", 5, "Snack", 80, "flat"),
    (18, "Melange", 6, "Getränk", 110, "winter"),
    (19, "Eiskaffee", 6, "Getränk", 12, "summer"),
    (20, "Hollerblütensaft", 6, "Getränk", 15, "summer"),
]

DOW_FACTOR = {0: 0.95, 1: 0.92, 2: 0.94, 3: 0.97, 4: 1.12, 5: 1.30, 6: 0.70}  # Mon..Sun


def austrian_holidays(year: int) -> dict:
    e = easter(year)
    d = dt.date
    return {
        d(year, 1, 1): "Neujahr", d(year, 1, 6): "Heilige Drei Könige",
        e + dt.timedelta(days=1): "Ostermontag", d(year, 5, 1): "Staatsfeiertag",
        e + dt.timedelta(days=39): "Christi Himmelfahrt", e + dt.timedelta(days=50): "Pfingstmontag",
        e + dt.timedelta(days=60): "Fronleichnam", d(year, 8, 15): "Mariä Himmelfahrt",
        d(year, 10, 26): "Nationalfeiertag", d(year, 11, 1): "Allerheiligen",
        d(year, 12, 8): "Mariä Empfängnis", d(year, 12, 25): "Christtag", d(year, 12, 26): "Stefanitag",
    }


def season_factor(profile: str, day: dt.date) -> float:
    doy = day.timetuple().tm_yday
    if profile == "flat":
        return 1.0
    if profile == "winter":
        return 1.0 + 0.25 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    if profile == "summer":
        return max(0.15, 1.0 + 0.9 * np.cos(2 * np.pi * (doy - 200) / 365.25))
    if profile == "autumn":
        return 1.0 + 0.35 * np.cos(2 * np.pi * (doy - 290) / 365.25)
    if profile == "fasching":  # Krapfen: peak from New Year until Ash Wednesday
        ash_wednesday = easter(day.year) - dt.timedelta(days=46)
        return 3.5 if dt.date(day.year, 1, 1) <= day <= ash_wednesday else 0.6
    if profile == "christmas":  # Vanillekipferl: practically only Advent
        return 12.0 if (day.month == 12 and day.day <= 24) or (day.month == 11 and day.day >= 20) else 0.25
    raise ValueError(profile)


def build_calendar(start: dt.date, end: dt.date) -> pd.DataFrame:
    hol = {}
    for y in range(start.year, end.year + 1):
        hol.update(austrian_holidays(y))
    dates = pd.date_range(start, end, freq="D").date
    return pd.DataFrame({
        "date": dates,
        "is_holiday": [d in hol for d in dates],
        "holiday_name": [hol.get(d) for d in dates],
    })


def build_promotions(start: dt.date, end: dt.date) -> pd.DataFrame:
    """Promotion plan: each item gets a 7-day promo roughly every 6-12 weeks.
    Known in advance, so it is a legitimate feature for future dates."""
    rng = np.random.default_rng(42)
    rows = []
    for item_id, *_ in ITEMS:
        d = start + dt.timedelta(days=int(rng.integers(0, 60)))
        while d <= end:
            rows.append((item_id, d, d + dt.timedelta(days=6), float(rng.choice([10, 15, 20, 25, 30]))))
            d += dt.timedelta(days=int(rng.integers(42, 85)))
    return pd.DataFrame(rows, columns=["item_id", "start_date", "end_date", "discount_pct"])


def generate_days(days, promos: pd.DataFrame, holidays: set) -> pd.DataFrame:
    """Deterministic per day: the same day always produces the same numbers."""
    origin = dt.date(2022, 1, 1)
    frames = []
    for day in days:
        rng = np.random.default_rng(day.toordinal())
        trend = 1.0 + 0.05 * (day - origin).days / 365.25          # +5 % per year
        active = promos[(promos.start_date <= day) & (promos.end_date >= day)]
        discount = dict(zip(active.item_id, active.discount_pct))
        rows = []
        for store_id, _, _, size, sunday_open in STORES:
            closed = (day.weekday() == 6 and not sunday_open) or (day in holidays and store_id not in (2, 9))
            for item_id, _, _, _, base, profile in ITEMS:
                if closed:
                    units = 0
                else:
                    lam = (base * size * DOW_FACTOR[day.weekday()] * season_factor(profile, day) * trend
                           * (1 + 0.02 * discount.get(item_id, 0.0))         # 20 % off -> +40 % units
                           * (1.25 if day in holidays else 1.0))             # open stations on holidays
                    units = int(rng.poisson(lam * rng.lognormal(0, 0.08)))
                minute = int(rng.integers(0, 120))
                rows.append((day, store_id, item_id, units,
                             dt.datetime.combine(day, dt.time(20, 0)) + dt.timedelta(minutes=minute)))
        frames.append(pd.DataFrame(rows, columns=["sale_date", "store_id", "item_id", "units_sold", "recorded_at"]))
    return pd.concat(frames, ignore_index=True)


def write_csv(df: pd.DataFrame, name: str) -> str:
    os.makedirs(landing, exist_ok=True)
    path = f"{landing}/{name}"
    df.to_csv(path, index=False, date_format="%Y-%m-%d %H:%M:%S")
    return path


def load_state():
    if os.path.exists(state_file):
        with open(state_file) as f:
            return json.load(f)
    return None


def save_state(last_date: dt.date):
    with open(state_file, "w") as f:
        json.dump({"last_generated_date": last_date.isoformat()}, f)

# COMMAND ----------

start = dt.date.fromisoformat(start_date)
calendar = build_calendar(start, CAL_END)
holidays = set(calendar.loc[calendar.is_holiday, "date"])
promos = build_promotions(start, CAL_END)
state = load_state()

if mode == "init":
    if state is not None:
        dbutils.notebook.exit(f"Already initialised up to {state['last_generated_date']}, nothing to do.")

    # Master data -> Delta (overwrite = idempotent)
    stores_pdf = pd.DataFrame(STORES, columns=["store_id", "store_name", "district", "size_factor", "open_sunday"])
    items_pdf = pd.DataFrame(ITEMS, columns=["item_id", "item_name", "category_id", "category", "base_units", "season_profile"])
    for name, pdf in [("dim_store", stores_pdf), ("dim_item", items_pdf),
                      ("dim_calendar", calendar), ("dim_promotion", promos)]:
        (spark.createDataFrame(pdf).write.mode("overwrite").option("overwriteSchema", "true")
         .saveAsTable(f"{fq}.{name}"))

    # Sales history -> one CSV per month in the landing volume
    end = dt.date.today() - dt.timedelta(days=1)
    days = list(pd.date_range(start, end, freq="D").date)
    sales = generate_days(days, promos, holidays)
    dupes = sales.sample(frac=0.003, random_state=1)          # POS exports the same rows twice
    sales = pd.concat([sales, dupes]).sort_values(["sale_date", "store_id", "item_id"])
    sales["month"] = pd.to_datetime(sales["sale_date"]).dt.strftime("%Y-%m")
    for month, chunk in sales.groupby("month"):
        write_csv(chunk.drop(columns="month"), f"sales_{month}.csv")
    save_state(end)
    print(f"History {start} .. {end}: {len(sales):,} rows ({len(dupes):,} duplicates) in {sales['month'].nunique()} files")

else:  # next_day
    if state is None:
        raise RuntimeError("Run with mode=init first.")
    last = dt.date.fromisoformat(state["last_generated_date"])
    day = last + dt.timedelta(days=1)
    new = generate_days([day], promos, holidays)

    # Late corrections: the POS re-sends 5 rows from the previous 3 days with fixed counts
    rng = np.random.default_rng(day.toordinal() + 7)
    prev_days = [last - dt.timedelta(days=i) for i in range(3)]
    corrections = generate_days(prev_days, promos, holidays).sample(5, random_state=int(rng.integers(1_000_000)))
    corrections["units_sold"] = (corrections["units_sold"] * rng.uniform(0.7, 1.3, 5)).round().astype(int)
    corrections["recorded_at"] = dt.datetime.combine(day, dt.time(23, 30))

    path = write_csv(pd.concat([new, corrections]), f"sales_{day.isoformat()}.csv")
    save_state(day)
    print(f"Wrote {path}: {len(new)} rows for {day} + {len(corrections)} corrections for {prev_days[-1]}..{last}")
