
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("../data/nerrs_data")

# Separate output directory: original results remain untouched
OUTPUT_DIR = Path("../data/nerrs_processed_vector_wind_hourly")

DIAGNOSTIC_DIR = OUTPUT_DIR / "wind_diagnostics"

START_YEAR = 2001
END_YEAR = 2024

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DIAGNOSTIC_DIR.mkdir(parents=True, exist_ok=True)

years = range(START_YEAR, END_YEAR + 1)


# ============================================================
# STORAGE
# ============================================================

dfs = []


# ============================================================
# HELPER FUNCTION: METEOROLOGICAL WIND DIRECTION
# ============================================================

def calculate_wind_direction(u, v):

    """
    Calculate meteorological wind direction FROM
    averaged U and V wind components.

    Direction is returned in degrees from 0 to 360.
    """

    direction = (
        np.degrees(
            np.arctan2(-u, -v)
        ) + 360
    ) % 360

    return direction


# ============================================================
# 1. LOAD AND PROCESS ORIGINAL 15-MINUTE FILES
# ============================================================

for year in years:

    fname = f"delsjmet{year}.csv"
    path = DATA_DIR / fname

    if not path.exists():

        print(f"Missing: {fname}")
        continue

    print(f"Processing {fname}...")

    df = pd.read_csv(path)

    # Clean column names
    df.columns = df.columns.str.strip()

    # Parse datetime
    df["datetime"] = pd.to_datetime(
        df["DatetimeStamp"],
        format="%m/%d/%Y %H:%M",
        errors="coerce"
    )

    # Select and rename columns
    df = df[
        ["datetime", "ATemp", "BP", "WSpd", "Wdir"]
    ].copy()

    df = df.rename(columns={
        "ATemp": "temperature",
        "BP": "air_pressure",
        "WSpd": "wind_speed",
        "Wdir": "wind_direction"
    })

    # Convert numeric columns
    numeric_cols = [
        "temperature",
        "air_pressure",
        "wind_speed",
        "wind_direction"
    ]

    for col in numeric_cols:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Remove invalid timestamps
    df = df.dropna(
        subset=["datetime"]
    )

    # --------------------------------------------------------
    # WIND QUALITY CONTROL
    # --------------------------------------------------------

    # Negative wind speed is invalid
    df.loc[
        df["wind_speed"] < 0,
        "wind_speed"
    ] = np.nan

    # Direction must be between 0 and 360 degrees
    df.loc[
        ~df["wind_direction"].between(0, 360),
        "wind_direction"
    ] = np.nan

    dfs.append(df)


# ============================================================
# 2. COMBINE ALL YEARS
# ============================================================

if not dfs:

    raise RuntimeError(
        "No valid NERRS yearly files were found."
    )

full_df = pd.concat(
    dfs,
    ignore_index=True
)

full_df = full_df.sort_values(
    "datetime"
).reset_index(drop=True)

duplicate_count = full_df["datetime"].duplicated().sum()

print("\nOriginal 15-minute data summary")
print("--------------------------------")
print(f"Total records: {len(full_df)}")
print(f"Duplicate timestamps: {duplicate_count}")

if duplicate_count > 0:

    print(
        "WARNING: Duplicate timestamps detected. "
        "They have been retained for inspection."
    )


# ============================================================
# 3. CALCULATE U AND V AT ORIGINAL 15-MINUTE RESOLUTION
# ============================================================

print("\nCalculating 15-minute wind vector components...")

# Only paired valid wind speed and direction observations
# can produce valid U and V components.

theta_rad = np.deg2rad(
    full_df["wind_direction"]
)

full_df["wind_u"] = (
    -full_df["wind_speed"] * np.sin(theta_rad)
)

full_df["wind_v"] = (
    -full_df["wind_speed"] * np.cos(theta_rad)
)


# ============================================================
# 4. SAVE ORIGINAL 15-MINUTE DATASET
# ============================================================

full_df.to_csv(
    OUTPUT_DIR / "nerrs_2001_2024_15min_vector_wind.csv",
    index=False
)


# ============================================================
# 5. AGGREGATE 15-MINUTE DATA TO HOURLY RESOLUTION
# ============================================================

print("\nAggregating 15-minute observations to hourly means...")

indexed_15min = full_df.set_index("datetime")

hourly = (
    indexed_15min
    .resample("h")
    .agg({

        # Meteorological variables
        "temperature": "mean",
        "air_pressure": "mean",
        "wind_speed": "mean",

        # Wind vector components
        "wind_u": "mean",
        "wind_v": "mean"

    })
)

# ------------------------------------------------------------
# COUNT VALID OBSERVATIONS CONTRIBUTING TO EACH HOUR
# ------------------------------------------------------------

hourly_counts = (
    indexed_15min
    .resample("h")
    .agg({

        "temperature": "count",
        "air_pressure": "count",
        "wind_speed": "count",
        "wind_u": "count",
        "wind_v": "count"

    })
    .rename(columns={

        "temperature": "temperature_15min_observations",
        "air_pressure": "pressure_15min_observations",
        "wind_speed": "wind_speed_15min_observations",
        "wind_u": "wind_u_15min_observations",
        "wind_v": "wind_v_15min_observations"

    })
)

hourly = hourly.join(hourly_counts)


# ============================================================
# 6. CALCULATE HOURLY RESULTANT WIND SPEED AND DIRECTION
# ============================================================

# Hourly resultant wind speed is calculated from the
# hourly mean U and V components.

hourly["wind_vector_speed"] = np.sqrt(
    hourly["wind_u"]**2
    + hourly["wind_v"]**2
)

# Hourly vector-mean meteorological wind direction

hourly["wind_direction"] = calculate_wind_direction(
    hourly["wind_u"],
    hourly["wind_v"]
)

# Undefined direction when the resultant vector is zero

hourly.loc[
    hourly["wind_vector_speed"] <= 1e-6,
    "wind_direction"
] = np.nan

# Rename hourly component columns for clarity

hourly = hourly.rename(columns={

    "wind_u": "wind_u_mean",
    "wind_v": "wind_v_mean"

})

hourly = hourly.reset_index()


# ============================================================
# 7. SAVE HOURLY DATASET
# ============================================================

hourly.to_csv(
    OUTPUT_DIR / "nerrs_2001_2024_hourly_vector_wind.csv",
    index=False
)

print("\nHourly aggregation summary")
print("--------------------------")

print(f"15-minute records: {len(full_df)}")
print(f"Hourly records: {len(hourly)}")

print(
    "Hourly bins with valid wind speed:",
    hourly["wind_speed"].count()
)

print(
    "Hourly bins with valid wind direction:",
    hourly["wind_direction"].count()
)

print(
    "Hourly bins with valid U and V:",
    hourly["wind_u_mean"].count()
)


# ============================================================
# 8. CALCULATE DAILY MEANS FROM HOURLY DATA
# ============================================================

print("\nCalculating daily averages from hourly data...")

hourly_indexed = hourly.set_index("datetime")

# Daily arithmetic means of hourly meteorological variables

daily = (
    hourly_indexed
    .resample("D")
    .agg({

        "temperature": "mean",
        "air_pressure": "mean",
        "wind_speed": "mean"

    })
)

# Daily arithmetic means of hourly U and V components

daily_vectors = (
    hourly_indexed[
        ["wind_u_mean", "wind_v_mean"]
    ]
    .resample("D")
    .mean()
)

# Number of valid hourly observations contributing
# to the daily vector calculations

daily_vectors["wind_observations"] = (
    hourly_indexed["wind_u_mean"]
    .resample("D")
    .count()
)

# Number of hourly wind-speed observations

daily["wind_speed_observations"] = (
    hourly_indexed["wind_speed"]
    .resample("D")
    .count()
)


# ============================================================
# 9. DAILY RESULTANT WIND SPEED
# ============================================================

daily_vectors["wind_vector_speed"] = np.sqrt(
    daily_vectors["wind_u_mean"]**2
    + daily_vectors["wind_v_mean"]**2
)


# ============================================================
# 10. DAILY VECTOR-MEAN WIND DIRECTION
# ============================================================

daily_vectors["wind_direction"] = calculate_wind_direction(
    daily_vectors["wind_u_mean"],
    daily_vectors["wind_v_mean"]
)

# Undefined direction when resultant vector is zero

daily_vectors.loc[
    daily_vectors["wind_vector_speed"] <= 1e-6,
    "wind_direction"
] = np.nan


# ============================================================
# 11. COMBINE DAILY VARIABLES
# ============================================================

daily = daily.join(daily_vectors)

daily = daily.reset_index()

daily = daily[

    [
        "datetime",
        "temperature",
        "air_pressure",
        "wind_speed",
        "wind_speed_observations",
        "wind_direction",
        "wind_vector_speed",
        "wind_u_mean",
        "wind_v_mean",
        "wind_observations"
    ]

]


# ============================================================
# 12. SAVE FULL DAILY DATASET
# ============================================================

daily.to_csv(
    OUTPUT_DIR / "nerrs_2001_2024_daily_vector_wind.csv",
    index=False
)


# ============================================================
# 13. CREATE 2021-2024 SUBSET
# ============================================================

subset = daily[

    (daily["datetime"] >= "2021-01-01")
    &
    (daily["datetime"] < "2025-01-01")

].copy()

subset.to_csv(
    OUTPUT_DIR / "nerrs_2021_2024_daily_vector_wind.csv",
    index=False
)


# ============================================================
# 14. SELECT REPRESENTATIVE DAYS FROM EACH SEASON
# ============================================================

print("\nSelecting seasonal diagnostic days...")

# Meteorological seasons

seasons = {

    "Winter": [12, 1, 2],
    "Spring": [3, 4, 5],
    "Summer": [6, 7, 8],
    "Fall": [9, 10, 11]

}

# Count valid hourly vector observations for each day

daily_pair_counts = (

    hourly_indexed["wind_u_mean"]
    .resample("D")
    .count()

)

diagnostic_dates = {}

for season, months in seasons.items():

    candidates = daily_pair_counts[

        (daily_pair_counts.index.month.isin(months))
        &
        (daily_pair_counts > 0)

    ]

    if candidates.empty:

        print(f"No valid observations available for {season}.")
        continue

    # Select the day with the most valid hourly vector observations.
    # If tied, select the earliest date.

    selected_date = candidates.sort_values(
        ascending=False,
        kind="stable"
    ).index[0]

    diagnostic_dates[season] = selected_date

    print(
        f"{season}: {selected_date.date()} "
        f"({int(candidates.loc[selected_date])} hourly observations)"
    )


# ============================================================
# 15. GENERATE SEASONAL WIND DIAGNOSTIC PLOTS
# ============================================================

diagnostic_results = []

for season, selected_date in diagnostic_dates.items():

    print(f"\nCreating {season} diagnostics...")

    # --------------------------------------------------------
    # EXTRACT HOURLY DATA
    # --------------------------------------------------------

    day_data = hourly[

        hourly["datetime"].dt.normalize() == selected_date

    ].copy()

    # Keep hours with valid paired vector components

    day_wind = day_data.dropna(

        subset=[
            "wind_u_mean",
            "wind_v_mean",
            "wind_direction",
            "wind_vector_speed"
        ]

    ).copy()

    if day_data.empty:

        continue

    # --------------------------------------------------------
    # DAILY MEAN STATISTICS FROM HOURLY DATA
    # --------------------------------------------------------

    mean_wind_speed = day_data["wind_speed"].mean()

    u_mean = day_wind["wind_u_mean"].mean()

    v_mean = day_wind["wind_v_mean"].mean()

    vector_speed = np.sqrt(
        u_mean**2 + v_mean**2
    )

    vector_direction = calculate_wind_direction(
        u_mean,
        v_mean
    )

    if vector_speed <= 1e-6:

        vector_direction = np.nan

    # --------------------------------------------------------
    # ADD STATISTICS TO SUMMARY
    # --------------------------------------------------------

    diagnostic_results.append({

        "season": season,

        "date": selected_date.date(),

        "valid_hourly_wind_speed_observations":
            day_data["wind_speed"].count(),

        "valid_hourly_vector_observations":
            len(day_wind),

        "daily_mean_wind_speed":
            mean_wind_speed,

        "daily_mean_u":
            u_mean,

        "daily_mean_v":
            v_mean,

        "vector_mean_wind_direction":
            vector_direction,

        "wind_vector_speed":
            vector_speed

    })

    # --------------------------------------------------------
    # CREATE FIVE-PANEL FIGURE
    # --------------------------------------------------------

    fig = plt.figure(figsize=(15, 17))

    fig.suptitle(

        f"{season} Wind Diagnostics: {selected_date.date()}",

        fontsize=18,
        fontweight="bold"

    )

    # --------------------------------------------------------
    # PANEL 1: HOURLY WIND SPEED
    # --------------------------------------------------------

    ax1 = fig.add_subplot(5, 1, 1)

    ax1.plot(

        day_data["datetime"],
        day_data["wind_speed"],

        marker="o",
        markersize=5,
        linewidth=1.8,

        label="Hourly mean wind speed"

    )

    ax1.axhline(

        mean_wind_speed,

        linestyle="--",
        linewidth=2,

        label=f"Daily mean = {mean_wind_speed:.2f}"

    )

    ax1.set_ylabel("Wind Speed")

    ax1.set_title("Hourly Mean Wind Speed")

    ax1.grid(True, alpha=0.3)

    ax1.legend()


    # --------------------------------------------------------
    # PANEL 2: HOURLY WIND DIRECTION
    # --------------------------------------------------------

    ax2 = fig.add_subplot(5, 1, 2)

    ax2.scatter(

        day_wind["datetime"],
        day_wind["wind_direction"],

        s=45,

        label="Hourly vector-mean direction"

    )

    if np.isfinite(vector_direction):

        ax2.axhline(

            vector_direction,

            linestyle="--",
            linewidth=2,

            label=f"Daily vector mean = {vector_direction:.1f}°"

        )

    ax2.set_ylim(0, 360)

    ax2.set_yticks(
        np.arange(0, 361, 45)
    )

    ax2.set_ylabel("Direction (degrees)")

    ax2.set_title("Hourly Vector-Mean Wind Direction")

    ax2.grid(True, alpha=0.3)

    ax2.legend()


    # --------------------------------------------------------
    # PANEL 3: HOURLY U COMPONENT
    # --------------------------------------------------------

    ax3 = fig.add_subplot(5, 1, 3)

    ax3.plot(

        day_wind["datetime"],
        day_wind["wind_u_mean"],

        marker="o",
        markersize=5,
        linewidth=1.8,

        label="Hourly mean U component"

    )

    ax3.axhline(

        u_mean,

        linestyle="--",
        linewidth=2,

        label=f"Daily mean U = {u_mean:.3f}"

    )

    ax3.axhline(

        0,

        color="black",
        linewidth=1,
        alpha=0.6

    )

    ax3.set_ylabel("U (wind speed units)")

    ax3.set_title("Hourly Mean Zonal Wind Component (U)")

    ax3.grid(True, alpha=0.3)

    ax3.legend()


    # --------------------------------------------------------
    # PANEL 4: HOURLY V COMPONENT
    # --------------------------------------------------------

    ax4 = fig.add_subplot(5, 1, 4)

    ax4.plot(

        day_wind["datetime"],
        day_wind["wind_v_mean"],

        marker="o",
        markersize=5,
        linewidth=1.8,

        label="Hourly mean V component"

    )

    ax4.axhline(

        v_mean,

        linestyle="--",
        linewidth=2,

        label=f"Daily mean V = {v_mean:.3f}"

    )

    ax4.axhline(

        0,

        color="black",
        linewidth=1,
        alpha=0.6

    )

    ax4.set_ylabel("V (wind speed units)")

    ax4.set_title("Hourly Mean Meridional Wind Component (V)")

    ax4.grid(True, alpha=0.3)

    ax4.legend()


    # --------------------------------------------------------
    # PANEL 5: POLAR WIND VECTOR PLOT
    # --------------------------------------------------------

    ax5 = fig.add_subplot(

        5, 1, 5,

        projection="polar"

    )

    ax5.set_theta_zero_location("N")

    ax5.set_theta_direction(-1)

    # Hourly vector-mean directions

    hourly_theta = np.deg2rad(
        day_wind["wind_direction"]
    )

    # Hourly resultant speeds calculated from hourly U and V

    hourly_vector_speed = day_wind["wind_vector_speed"]

    ax5.scatter(

        hourly_theta,
        hourly_vector_speed,

        s=65,
        alpha=0.75,

        label="Hourly resultant wind vectors"

    )

    # Daily resultant vector

    if np.isfinite(vector_direction):

        ax5.scatter(

            np.deg2rad(vector_direction),
            vector_speed,

            marker="*",
            s=250,

            label=(
                f"Daily resultant: "
                f"{vector_speed:.2f}"
            ),

            zorder=5

        )

    ax5.set_title(

        "Hourly Wind Vectors and Daily Resultant",

        pad=20

    )

    ax5.set_ylabel("Resultant Wind Speed")

    ax5.legend(

        loc="upper right",
        bbox_to_anchor=(1.25, 1.15)

    )


    # --------------------------------------------------------
    # FORMAT TIME AXES
    # --------------------------------------------------------

    for ax in [ax1, ax2, ax3, ax4]:

        ax.xaxis.set_major_formatter(

            mdates.DateFormatter("%H:%M")

        )

        ax.set_xlabel("Time")


    plt.tight_layout(

        rect=[0, 0, 1, 0.97]

    )


    # --------------------------------------------------------
    # SAVE FIGURE
    # --------------------------------------------------------

    output_name = (

        f"{season.lower()}_wind_diagnostic_"

        f"{selected_date.strftime('%Y%m%d')}.png"

    )

    plt.savefig(

        DIAGNOSTIC_DIR / output_name,

        dpi=300,
        bbox_inches="tight"

    )

    plt.show()

    plt.close(fig)


# ============================================================
# 16. SAVE DIAGNOSTIC SUMMARY
# ============================================================

diagnostic_summary = pd.DataFrame(
    diagnostic_results
)

diagnostic_summary.to_csv(

    DIAGNOSTIC_DIR / "wind_diagnostics_summary.csv",

    index=False

)


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n============================================")

print("NERRS VECTOR WIND PROCESSING COMPLETE")

print("============================================")

print(f"Original 15-minute records: {len(full_df)}")

print(f"Hourly records: {len(hourly)}")

print(f"Daily records: {len(daily)}")

print(f"2021-2024 daily records: {len(subset)}")

print("\nSeasonal diagnostic summary:")

if not diagnostic_summary.empty:

    print(

        diagnostic_summary[

            [

                "season",
                "date",

                "valid_hourly_wind_speed_observations",

                "valid_hourly_vector_observations",

                "daily_mean_wind_speed",

                "daily_mean_u",

                "daily_mean_v",

                "vector_mean_wind_direction",

                "wind_vector_speed"

            ]

        ].to_string(index=False)

    )

print("\nOutput directory:")

print(OUTPUT_DIR)

print("\nDiagnostic directory:")

print(DIAGNOSTIC_DIR)

print("\nDone.")
