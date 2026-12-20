#!/usr/bin/env python3
"""
NOAA CO-OPS Water Level + Tide Prediction Pipeline (FIXED MULTI-SCALE VERSION)
-------------------------------------------------------------------------------
Levels:
  6-min  -> raw NOAA
  hourly -> model-ready aggregation
  daily  -> derived ONLY from hourly

Outputs:
  *_6min_timeseries.csv
  *_hourly.csv
  *_daily_from_hourly.csv
"""

import pandas as pd
import requests
from datetime import timedelta
from io import StringIO
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt
import os


# ===============================================================
# 1. NOAA downloader (UNCHANGED)
# ===============================================================

def download_noaa_water_levels(
    station_id,
    start_date,
    end_date,
    product="water_level",
    datum="MSL",
    interval="6",
    units="metric",
    timezone="GMT",
):

    base_url = "https://tidesandcurrents.noaa.gov/api/datagetter"

    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    all_chunks = []
    current = start

    while current <= end:

        next_date = current + pd.DateOffset(months=1) - timedelta(days=1)

        if next_date > end:
            next_date = end

        params = {
            "product": product,
            "begin_date": current.strftime("%Y%m%d"),
            "end_date": next_date.strftime("%Y%m%d"),
            "station": station_id,
            "datum": datum,
            "interval": interval,
            "units": units,
            "time_zone": timezone,
            "format": "csv",
        }

        print(f"Downloading {product}: {current} → {next_date}")

        r = requests.get(base_url, params=params, timeout=60)
        r.raise_for_status()

        text = r.text.strip()

        if text.startswith("Error"):
            current = next_date + timedelta(days=1)
            continue

        df = pd.read_csv(StringIO(text))
        df["datetime"] = pd.to_datetime(df["Date Time"], utc=True)

        if product == "water_level":
            col = [c for c in df.columns if "Water Level" in c][0]
            df = df.rename(columns={col: "water_level"})
            df = df[["datetime", "water_level"]]

        else:
            col = [c for c in df.columns if "Prediction" in c][0]
            df = df.rename(columns={col: "predicted_level"})
            df = df[["datetime", "predicted_level"]]

        df.iloc[:, 1] = pd.to_numeric(df.iloc[:, 1], errors="coerce")

        all_chunks.append(df)
        current = next_date + timedelta(days=1)

    return pd.concat(all_chunks, ignore_index=True)


# ===============================================================
# 2. Filtering (unchanged)
# ===============================================================

def butterworth_lowpass(series, dt_hours=0.1, cutoff_hours=32, order=4):
    fs = 1 / dt_hours
    nyquist = 0.5 * fs
    cutoff = 1 / cutoff_hours
    b, a = butter(order, cutoff / nyquist, btype="low")
    return filtfilt(b, a, series)



def build_pipeline(wl_obs, wl_pred, out_prefix):

    # ===========================================================
    # MERGE RAW 6-MIN DATA (NO INTERPOLATION YET)
    # ===========================================================
    df_raw = pd.merge(wl_obs, wl_pred, on="datetime", how="inner")
    df_raw = df_raw.sort_values("datetime").set_index("datetime")

    # ===========================================================
    # PLOT RAW DATA (BEFORE ANY FREQ / INTERPOLATION)
    # ===========================================================
    os.makedirs("diagnostic_plots", exist_ok=True)

    plt.figure(figsize=(15, 5))
    plt.plot(df_raw.index, df_raw["water_level"], label="Observed", alpha=0.7)
    plt.plot(df_raw.index, df_raw["predicted_level"], label="Predicted", alpha=0.7)
    plt.title("RAW 6-MIN WATER LEVEL (BEFORE INTERPOLATION)")
    plt.xlabel("Time")
    plt.ylabel("Water Level (m)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("diagnostic_plots/raw_waterlevel_vs_pred.png", dpi=300)
    plt.close()

    # ===========================================================
    # GAP CHECK PLOT (IMPORTANT FOR DEBUGGING NOAA DATA)
    # ===========================================================
    df_gap = df_raw.copy()
    df_gap["gap_flag"] = df_gap.index.to_series().diff().dt.total_seconds() / 60.0

    plt.figure(figsize=(15, 3))
    plt.plot(df_gap.index, df_gap["water_level"], linewidth=0.5)
    plt.title("RAW WATER LEVEL (GAP VISUALIZATION)")
    plt.xlabel("Time")
    plt.ylabel("Water Level (m)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("diagnostic_plots/gap_check_waterlevel.png", dpi=300)
    plt.close()

    # ===========================================================
    # CONTINUE ORIGINAL PIPELINE (UNCHANGED LOGIC)
    # ===========================================================
    df = df_raw.copy()

    df = df.asfreq("6min")

    df["water_level"] = df["water_level"].interpolate(limit=10)
    df["predicted_level"] = df["predicted_level"].interpolate(limit=10)

    df["residual"] = df["water_level"] - df["predicted_level"]

    df["wl_filtered"] = butterworth_lowpass(
        df["water_level"] - df["water_level"].mean()
    )

    # ===========================================================
    # SAVE 6-MIN
    # ===========================================================
    sixmin = df.reset_index()
    sixmin.to_csv(f"{out_prefix}_6min_timeseries.csv", index=False)
    print("Saved 6-min")

    # ===========================================================
    # HOURLY AGGREGATION
    # ===========================================================
    hourly = df.resample("1h").mean(numeric_only=True).reset_index()

    # ===========================================================
    # SAVE HOURLY
    # ===========================================================
    hourly.to_csv(f"{out_prefix}_hourly.csv", index=False)
    print("Saved hourly")

    # ===========================================================
    # DAILY FROM HOURLY
    # ===========================================================
    daily = hourly.set_index("datetime").resample("1D").mean(numeric_only=True)

    hourly_indexed = hourly.set_index("datetime")

    daily["wl_range"] = hourly_indexed["water_level"].resample("1D").agg(
        lambda x: x.max() - x.min()
    )

    daily["wl_max"] = hourly_indexed["water_level"].resample("1D").max()

    daily["wl_obs_pred"] = hourly_indexed["residual"].resample("1D").sum()

    daily = daily.reset_index()

    daily.to_csv(f"{out_prefix}_daily_from_hourly.csv", index=False)
    print("Saved daily")

    return sixmin, hourly, daily


# ===============================================================
# 4. MAIN
# ===============================================================

if __name__ == "__main__":

    STATION_ID = "8557380"
    START_DATE = "2000-01-01"
    END_DATE = "2025-12-31"
    OUT_PREFIX = "../data/Lewes_8557380"

    print("\nDownloading observed...")
    wl_obs = download_noaa_water_levels(STATION_ID, START_DATE, END_DATE, "water_level")

    print("\nDownloading predicted...")
    wl_pred = download_noaa_water_levels(STATION_ID, START_DATE, END_DATE, "predictions")

    print("\nBuilding pipeline...")
    sixmin, hourly, daily = build_pipeline(wl_obs, wl_pred, OUT_PREFIX)

    print("\nDONE")