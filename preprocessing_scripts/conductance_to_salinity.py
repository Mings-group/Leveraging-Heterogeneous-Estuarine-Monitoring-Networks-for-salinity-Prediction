import requests
import pandas as pd
import os
import matplotlib.pyplot as plt
import gsw
import numpy as np

# =========================
# CONFIG
# =========================

START_DATE = "2007-01-01"
END_DATE   = "2025-12-31"

OUTPUT_DIR = "../data/usgs_salinity_corrected"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SUMMARY_DIR = os.path.join(OUTPUT_DIR, "data_summaries")
os.makedirs(SUMMARY_DIR, exist_ok=True)

# Format: "Site_ID": {"name": "label", "lat": latitude, "lon": longitude}
stations = {
    "01477050":  {"name": "chester",           "lat": 39.8455,  "lon": -75.3508},
    "01482800":  {"name": "reedy_island",      "lat": 39.5008,  "lon": -75.5686},
    "01484085":  {"name": "murder_kill_river", "lat": 39.0583,  "lon": -75.3976},
    "01474500":  {"name": "schuylkill_river",  "lat": 39.9678,  "lon": -75.1889},
    "01467200":  {"name": "penns_landing",     "lat": 39.9464,  "lon": -75.1397},
    "014670261": {"name": "pennypack",         "lat": 40.0386,  "lon": -74.9936},
    "01474703": {"name": "fort_mifflin",      "lat": 39.8793,  "lon": -75.2026},
}

BASE_URL = "https://waterservices.usgs.gov/nwis/iv/"

# =========================
# SUMMARY STORAGE
# =========================

summary_rows = []

# =========================
# FUNCTION
# =========================

def download_and_convert(site_id, name, lat, lon):

    
    url = (
        f"{BASE_URL}?format=json"
        f"&sites={site_id}"
        f"&parameterCd=00095,00010"
        f"&startDT={START_DATE}"
        f"&endDT={END_DATE}"
    )

    print(f"\nDownloading {name} ({site_id})...")

    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()

    except Exception as e:
        print(f"❌ Failed to download {name}: {e}")
        return

    ts_list = data["value"].get("timeSeries", [])
    dfs = []

    for ts in ts_list:

        var_name = ts["variable"]["variableName"].lower()

        col = (
            "spec_cond"
            if "conductance" in var_name
            else "temp"
            if "temperature" in var_name
            else None
        )

        if not col:
            continue

        vals = ts["values"][0]["value"]

        rows = [
            {
                "datetime": v["dateTime"],
                col: float(v["value"])
            }
            for v in vals
            if v["value"] != "-999999"
        ]

        df_temp = pd.DataFrame(rows)

        if not df_temp.empty:

            df_temp["datetime"] = pd.to_datetime(
                df_temp["datetime"],
                utc=True
            )

            dfs.append(df_temp)

    if len(dfs) < 1:
        print(f"⚠️ No data found for {name}")
        return

    # =========================
    # MERGE VARIABLES
    # =========================

    df = dfs[0]

    for d in dfs[1:]:
        df = df.merge(d, on="datetime", how="outer")

    df = df.sort_values("datetime")

    # =========================
    # FILTER VALID CONDUCTANCE
    # =========================

    df = df.dropna(subset=["spec_cond"])

    # =========================
    # CONVERT TO SALINITY
    # =========================

    ALPHA = 0.019  # USGS/standard natural water coefficient

    if name == "murder_kill_river":
        print("⚠️ Murderkill River has no temperature data.")
        print("   Assuming temperature = 25°C.")
        
        # Specific conductance is already corrected to 25°C.
        # With assumed T = 25°C, the reverse correction becomes:
        #
        # cond_uScm = spec_cond * (1 + ALPHA * (25 - 25))
        #            = spec_cond
        #
        df["temp"] = 25.0

        df["cond_uScm"] = df["spec_cond"]

    else:
    
        # ---------------------------------------------------------
        # STEP 1: SC25 (µS/cm) → in situ conductivity (µS/cm)
        # ---------------------------------------------------------
        df["cond_uScm"] = df["spec_cond"] * (
            1 + ALPHA * (df["temp"] - 25.0)
        )

    # ---------------------------------------------------------
    # STEP 2: µS/cm → mS/cm (required by gsw)
    # ---------------------------------------------------------
    df["cond_mScm"] = df["cond_uScm"] / 1000.0

    # ---------------------------------------------------------
    # STEP 3: Practical Salinity (TEOS-10)
    # ---------------------------------------------------------
    df["salinity_practical"] = gsw.SP_from_C(
        df["cond_mScm"].values,
        df["temp"].values,
        0
    )

    # ---------------------------------------------------------
    # STEP 4: Absolute Salinity
    # ---------------------------------------------------------
    df["salinity"] = gsw.SA_from_SP(
        df["salinity_practical"].values,
        0,
        lon,
        lat
    )

    # =========================
    # DAILY AGGREGATION
    # =========================

    df_daily = (
        df.set_index("datetime")
        .resample("D")
        .mean()
        .reset_index()
    )

    df_daily["datetime"] = (
        df_daily["datetime"]
        .dt.tz_localize(None)
    )

    # =========================
    # DAILY DATA AVAILABILITY ANALYSIS
    # =========================

    # Only keep days with actual salinity values
    valid_daily = df_daily.dropna(subset=["salinity"]).copy()

    full_days = pd.date_range(
        start=valid_daily["datetime"].min(),
        end=valid_daily["datetime"].max(),
        freq="D"
    )

    observed_days = pd.Series(
        pd.to_datetime(valid_daily["datetime"].unique())
    )

    missing_days = full_days.difference(observed_days)

    total_expected = len(full_days)
    total_observed = len(observed_days)
    total_missing = len(missing_days)

    completeness_pct = (
        total_observed / total_expected * 100
        if total_expected > 0 else np.nan
    )

    # =========================
    # DAILY GAP ANALYSIS
    # =========================

    gap_lengths_days = []

    if len(missing_days) > 0:

        missing_df = pd.DataFrame({
            "datetime": missing_days
        })

        missing_df["diff"] = (
            missing_df["datetime"]
            .diff()
            .dt.days
        )

        gap_id = (
            missing_df["diff"] != 1
        ).cumsum()

        gap_groups = missing_df.groupby(gap_id)

        for _, g in gap_groups:

            duration_days = len(g)

            gap_lengths_days.append(duration_days)

    longest_gap_days = (
        max(gap_lengths_days)
        if len(gap_lengths_days) > 0
        else 0
    )

    # =========================
    # SAVE DATA
    # =========================

    raw_path = os.path.join(
        OUTPUT_DIR,
        f"{name}_15min.csv"
    )

    daily_path = os.path.join(
        OUTPUT_DIR,
        f"{name}_daily.csv"
    )

    df.to_csv(raw_path, index=False)
    df_daily.to_csv(daily_path, index=False)

    # =========================
    # SAVE SUMMARY
    # =========================

    summary_rows.append({
        "site_id": site_id,
        "station_name": name,

        "start_date": valid_daily["datetime"].min(),
        "end_date": valid_daily["datetime"].max(),

        "years_of_data": (
            (
                valid_daily["datetime"].max()
                - valid_daily["datetime"].min()
            ).days / 365.25
        ),

        "expected_daily_records": total_expected,
        "observed_daily_records": total_observed,
        "missing_daily_records": total_missing,

        "completeness_percent": completeness_pct,

        "longest_gap_days": longest_gap_days,

        "daily_records": len(valid_daily)
    })

    # =========================
    # PLOT
    # =========================

    plt.figure(figsize=(12, 4))

    plt.scatter(
        df_daily["datetime"],
        df_daily["salinity"],
        s=8,
        alpha=0.6,
        label="Absolute Salinity (g/kg)"
    )

    plt.title(
        f"Salinity: {name.replace('_', ' ').title()} (TEOS-10)"
    )

    plt.ylabel("g/kg")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"{name}_salinity.png"
        ),
        dpi=300
    )

    plt.close()

    print(f"✅ Finished {name}")

# =========================
# RUN
# =========================

for sid, info in stations.items():

    download_and_convert(
        sid,
        info["name"],
        info["lat"],
        info["lon"]
    )

# =========================
# SAVE MASTER SUMMARY
# =========================

summary_df = pd.DataFrame(summary_rows)

summary_df = summary_df.sort_values(
    "completeness_percent",
    ascending=False
)

summary_csv = os.path.join(
    SUMMARY_DIR,
    "station_data_summary.csv"
)

summary_df.to_csv(summary_csv, index=False)

print("\n==============================")
print("DATA SUMMARY")
print("==============================")

print(summary_df[[
    "station_name",
    "years_of_data",
    "completeness_percent",
    "longest_gap_days"
]])

print(f"\nSummary saved to: {summary_csv}")

print("\nProcessing Complete.")