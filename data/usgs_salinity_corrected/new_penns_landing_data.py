import os
import pandas as pd
import numpy as np
import gsw

# =========================
# CONFIG
# =========================

TEMP_DIR = "penns_landing_temperature"
COND_DIR = "penns_landing_conductance_2021_2025"

OUTPUT_DIR = "penns_landing_final"
os.makedirs(OUTPUT_DIR, exist_ok=True)

LAT = 39.9464
LON = -75.1397
ALPHA = 0.019

# =========================
# HELPERS
# =========================

def find_csv_files(folder):
    return [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(".csv")
    ]


def load_usgs_csv(path, value_name):

    df = pd.read_csv(path)

    # FIX: your column is "time"
    if "time" in df.columns:
        dt_col = "time"
    else:
        dt_col = next((c for c in df.columns if "date" in c.lower()), None)

    if dt_col is None:
        raise ValueError(f"No time column in {path}")

    if "value" not in df.columns:
        raise ValueError(f"No value column in {path}")

    df = df[[dt_col, "value"]].copy()

    df.rename(columns={
        dt_col: "datetime",
        "value": value_name
    }, inplace=True)

    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
    df[value_name] = pd.to_numeric(df[value_name], errors="coerce")

    df = df.dropna()

    return df


def load_folder(folder, value_name):

    files = find_csv_files(folder)

    if not files:
        raise ValueError(f"No CSV files found in {folder}")

    parts = []
    for f in files:
        try:
            parts.append(load_usgs_csv(f, value_name))
        except Exception as e:
            print(f"Skipping {f}: {e}")

    if not parts:
        raise ValueError(f"No valid data in {folder}")

    return pd.concat(parts, ignore_index=True)


# =========================
# 1. LOAD DATA
# =========================

print("Loading temperature files...")
df_temp = load_folder(TEMP_DIR, "temp")

print("Loading conductance files...")
df_cond = load_folder(COND_DIR, "spec_cond")

# =========================
# 2. SORT
# =========================

df_temp = df_temp.sort_values("datetime").drop_duplicates("datetime")
df_cond = df_cond.sort_values("datetime").drop_duplicates("datetime")

# =========================
# 3. ALIGN TIME SERIES (CRITICAL FIX)
# =========================

df = pd.merge_asof(
    df_cond,
    df_temp,
    on="datetime",
    direction="nearest",
    tolerance=pd.Timedelta("30min")
)

# remove unmatched rows
df = df.dropna(subset=["spec_cond", "temp"])

# =========================
# 4. SALINITY CALCULATION
# =========================

df["cond_uScm"] = df["spec_cond"] * (1 + ALPHA * (df["temp"] - 25.0))
df["cond_mScm"] = df["cond_uScm"] / 1000.0

df["salinity_practical"] = gsw.SP_from_C(
    df["cond_mScm"].values,
    df["temp"].values,
    0
)

df["salinity"] = gsw.SA_from_SP(
    df["salinity_practical"].values,
    0,
    LON,
    LAT
)

# =========================
# 5. DAILY AGGREGATION
# =========================

df_daily = (
    df.set_index("datetime")
      .resample("D")
      .mean()
      .reset_index()
)

df_daily["datetime"] = df_daily["datetime"].dt.tz_localize(None)

# =========================
# 6. SAVE
# =========================

out_raw = os.path.join(OUTPUT_DIR, "penns_landing_15min_full.csv")
out_daily = os.path.join(OUTPUT_DIR, "penns_landing_daily_salinity.csv")

df.to_csv(out_raw, index=False)
df_daily.to_csv(out_daily, index=False)

print("\nSaved outputs:")
print(out_raw)
print(out_daily)

print("\nData coverage:")
print(df_daily[["datetime", "salinity"]].dropna().head())