import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np

# =========================
# FILES
# =========================

OLD_FILE = "../penns_landing_daily.csv"
NEW_FILE = "penns_landing_daily_salinity.csv"

OUTPUT_FILE = "penns_landing_daily_UPDATED.csv"
PLOT_FILE = "penns_landing_daily_salinity.png"

SUMMARY_FILE = "penns_landing_data_summary.csv"

# =========================
# LOAD
# =========================

df_old = pd.read_csv(OLD_FILE)
df_new = pd.read_csv(NEW_FILE)

# =========================
# PARSE DATETIME
# =========================

df_old["datetime"] = pd.to_datetime(
    df_old["datetime"],
    utc=True,
    errors="coerce"
)

df_new["datetime"] = pd.to_datetime(
    df_new["datetime"],
    utc=True,
    errors="coerce"
)

# =========================
# ALIGN COLUMNS
# =========================

common_cols = sorted(
    set(df_old.columns).intersection(df_new.columns)
)

df_old = df_old[common_cols]
df_new = df_new[common_cols]

# =========================
# MERGE
# =========================

df = pd.concat(
    [df_old, df_new],
    ignore_index=True
)

df = df.sort_values("datetime")

# keep newest duplicate if overlap exists
df = df.drop_duplicates(
    subset=["datetime"],
    keep="last"
)

# convert timezone-aware → naive
df["datetime"] = (
    df["datetime"]
    .dt.tz_convert(None)
)

# =========================
# SAVE UPDATED FILE
# =========================

df.to_csv(OUTPUT_FILE, index=False)

print(f"\nSaved updated file:")
print(OUTPUT_FILE)

print(f"\nTotal rows: {len(df)}")

# =========================
# DAILY DATA AVAILABILITY ANALYSIS
# =========================

valid_daily = df.dropna(
    subset=["salinity"]
).copy()

full_days = pd.date_range(
    start=valid_daily["datetime"].min(),
    end=valid_daily["datetime"].max(),
    freq="D"
)

observed_days = pd.Series(
    pd.to_datetime(
        valid_daily["datetime"].unique()
    )
)

missing_days = full_days.difference(
    observed_days
)

total_expected = len(full_days)
total_observed = len(observed_days)
total_missing = len(missing_days)

completeness_pct = (
    total_observed / total_expected * 100
    if total_expected > 0
    else np.nan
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

        gap_lengths_days.append(
            duration_days
        )

longest_gap_days = (
    max(gap_lengths_days)
    if len(gap_lengths_days) > 0
    else 0
)

# =========================
# SUMMARY TABLE
# =========================

summary_df = pd.DataFrame([{
    "station_name": "penns_landing",

    "start_date":
        valid_daily["datetime"].min(),

    "end_date":
        valid_daily["datetime"].max(),

    "years_of_data":
        (
            (
                valid_daily["datetime"].max()
                - valid_daily["datetime"].min()
            ).days / 365.25
        ),

    "expected_daily_records":
        total_expected,

    "observed_daily_records":
        total_observed,

    "missing_daily_records":
        total_missing,

    "completeness_percent":
        completeness_pct,

    "longest_gap_days":
        longest_gap_days,

    "daily_records":
        len(valid_daily)
}])

summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)

# =========================
# PRINT SUMMARY
# =========================

print("\n==============================")
print("DATA SUMMARY")
print("==============================")

print(summary_df[[
    "station_name",
    "years_of_data",
    "completeness_percent",
    "longest_gap_days"
]])

print(f"\nSummary saved to:")
print(SUMMARY_FILE)

# =========================
# PLOT
# =========================

plt.figure(figsize=(12, 4))

plt.scatter(
    df["datetime"],
    df["salinity"],
    s=8,
    alpha=0.6,
    label="Absolute Salinity (g/kg)"
)

plt.title(
    "Penns Landing Salinity (TEOS-10)"
)

plt.ylabel("g/kg")

plt.grid(True, alpha=0.3)

plt.legend()

plt.tight_layout()

plt.savefig(
    PLOT_FILE,
    dpi=300
)

plt.close()

print(f"\nSaved plot:")
print(PLOT_FILE)

print("\nProcessing Complete.")