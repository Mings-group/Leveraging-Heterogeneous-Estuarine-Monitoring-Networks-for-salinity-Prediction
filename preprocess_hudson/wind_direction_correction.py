
import numpy as np
import pandas as pd
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "poughkeepsie_weather/poughkeepsie_hourly_weather.csv"
)

OUTPUT_DIR = Path("poughkeepsie_weather")

OUTPUT_FILE = OUTPUT_DIR / "poughkeepsie_daily_weather.csv"

# A very small resultant vector has no meaningful direction.
CALM_THRESHOLD = 1e-6


# ============================================================
# FUNCTION: CALCULATE METEOROLOGICAL WIND DIRECTION
# ============================================================

def calculate_wind_direction(u, v):
    """
    Calculate meteorological wind direction FROM averaged
    U and V components.

    Direction is measured clockwise from north.
    """

    direction = (
        np.degrees(np.arctan2(-u, -v)) + 360
    ) % 360

    return direction


# ============================================================
# 1. LOAD EXISTING HOURLY WEATHER DATA
# ============================================================

print("Loading existing hourly weather data...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Could not find input file: {INPUT_FILE}"
    )

hourly = pd.read_csv(INPUT_FILE)

# Check required columns.
required_columns = [
    "DATE",
    "air_temp_C",
    "air_pressure",
    "wind_speed",
    "wind_direction_deg",
]

missing_columns = [
    column
    for column in required_columns
    if column not in hourly.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Parse timestamps.
hourly["DATE"] = pd.to_datetime(
    hourly["DATE"],
    errors="coerce"
)

# Remove rows with invalid timestamps.
invalid_dates = hourly["DATE"].isna().sum()

if invalid_dates > 0:
    print(
        f"Removing {invalid_dates} rows with invalid timestamps."
    )

    hourly = hourly.dropna(subset=["DATE"])

# Sort chronologically.
hourly = hourly.sort_values("DATE").reset_index(drop=True)

# Convert meteorological variables to numeric.
numeric_columns = [
    "air_temp_C",
    "air_pressure",
    "wind_speed",
    "wind_direction_deg",
]

for column in numeric_columns:
    hourly[column] = pd.to_numeric(
        hourly[column],
        errors="coerce"
    )

# Remove physically invalid wind speeds.
hourly.loc[
    hourly["wind_speed"] < 0,
    "wind_speed"
] = np.nan

# Remove invalid wind directions.
hourly.loc[
    (hourly["wind_direction_deg"] < 0)
    | (hourly["wind_direction_deg"] > 360),
    "wind_direction_deg"
] = np.nan

print(f"Hourly observations loaded: {len(hourly):,}")


# ============================================================
# 2. CALCULATE HOURLY U AND V COMPONENTS
# ============================================================

print("\nCalculating hourly wind components...")

# Initialize components as missing.
hourly["wind_u"] = np.nan
hourly["wind_v"] = np.nan

# A valid vector requires:
# - A valid wind speed
# - A valid wind direction, unless wind speed is zero.
#
# Calm observations have U = 0 and V = 0 even if direction
# is missing, because a zero-speed wind has no direction.

calm_mask = hourly["wind_speed"].eq(0)

valid_wind_mask = (
    hourly["wind_speed"].notna()
    & hourly["wind_direction_deg"].notna()
    & (hourly["wind_speed"] > 0)
)

# Assign zero components to calm observations.
hourly.loc[calm_mask, "wind_u"] = 0.0
hourly.loc[calm_mask, "wind_v"] = 0.0

# Convert direction from degrees to radians.
direction_radians = np.deg2rad(
    hourly.loc[valid_wind_mask, "wind_direction_deg"]
)

# Calculate U and V using meteorological convention.
#
# U = -W * sin(direction)
# V = -W * cos(direction)

hourly.loc[valid_wind_mask, "wind_u"] = (
    -hourly.loc[valid_wind_mask, "wind_speed"]
    * np.sin(direction_radians)
)

hourly.loc[valid_wind_mask, "wind_v"] = (
    -hourly.loc[valid_wind_mask, "wind_speed"]
    * np.cos(direction_radians)
)

# Calculate the magnitude of each hourly wind vector.
hourly["wind_vector_speed"] = np.sqrt(
    hourly["wind_u"] ** 2
    + hourly["wind_v"] ** 2
)

# Check that hourly vector magnitude reproduces the original
# hourly wind speed wherever both components are available.
comparison_mask = (
    hourly["wind_speed"].notna()
    & hourly["wind_vector_speed"].notna()
)

if comparison_mask.any():
    difference = (
        hourly.loc[comparison_mask, "wind_speed"]
        - hourly.loc[comparison_mask, "wind_vector_speed"]
    ).abs()

    print(
        "Maximum absolute difference between hourly "
        "wind speed and hourly vector magnitude: "
        f"{difference.max():.12f} m/s"
    )

print(
    "Hourly observations with valid wind vectors: "
    f"{hourly['wind_u'].notna().sum():,}"
)


# ============================================================
# 3. PREPARE HOURLY DATA FOR DAILY RESAMPLING
# ============================================================

print("\nPreparing daily calculations...")

hourly = hourly.set_index("DATE")

# Only use paired U and V observations.
# This ensures that both components are averaged over
# exactly the same hourly observations.

valid_vector_mask = (
    hourly[["wind_u", "wind_v"]].notna().all(axis=1)
)

paired_vectors = hourly[
    ["wind_u", "wind_v"]
].where(valid_vector_mask)


# ============================================================
# 4. CALCULATE DAILY MEAN METEOROLOGICAL VARIABLES
# ============================================================

print("Calculating daily averages...")

# Arithmetic daily means of the scalar variables.
daily_scalar = hourly[
    [
        "air_temp_C",
        "air_pressure",
        "wind_speed",
    ]
].resample("D").mean()

# Number of valid hourly scalar wind speed observations.
daily_scalar["wind_speed_observations"] = (
    hourly["wind_speed"]
    .resample("D")
    .count()
)

# Daily mean U and V components.
daily_vectors = paired_vectors.resample("D").mean()

daily_vectors = daily_vectors.rename(
    columns={
        "wind_u": "wind_u_mean",
        "wind_v": "wind_v_mean",
    }
)

# Count the number of hourly observations contributing
# to both daily vector components.
daily_vectors["wind_vector_observations"] = (
    valid_vector_mask
    .resample("D")
    .sum()
)


# ============================================================
# 5. CALCULATE DAILY RESULTANT WIND SPEED
# ============================================================

print("Calculating daily resultant wind speed...")

daily_vectors["wind_vector_speed"] = np.sqrt(
    daily_vectors["wind_u_mean"] ** 2
    + daily_vectors["wind_v_mean"] ** 2
)


# ============================================================
# 6. CALCULATE DAILY VECTOR-MEAN WIND DIRECTION
# ============================================================

print("Calculating daily vector-mean wind direction...")

daily_vectors["wind_direction_deg"] = calculate_wind_direction(
    daily_vectors["wind_u_mean"],
    daily_vectors["wind_v_mean"],
)

# A direction is not meaningful when the resultant vector
# is effectively zero.
daily_vectors.loc[
    daily_vectors["wind_vector_speed"] <= CALM_THRESHOLD,
    "wind_direction_deg"
] = np.nan


# ============================================================
# 7. COMBINE DAILY DATASETS
# ============================================================

daily = daily_scalar.join(daily_vectors)

# Convert the date index into a regular column.
daily = daily.reset_index()

daily = daily.rename(
    columns={"DATE": "date"}
)

# Select and order output columns.
output_columns = [
    "date",
    "air_temp_C",
    "air_pressure",
    "wind_speed",
    "wind_speed_observations",
    "wind_direction_deg",
    "wind_vector_speed",
    "wind_u_mean",
    "wind_v_mean",
    "wind_vector_observations",
]

daily = daily[output_columns]


# ============================================================
# 8. SAVE DAILY DATA
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

daily.to_csv(
    OUTPUT_FILE,
    index=False,
    float_format="%.8f"
)

print("\nDaily weather data successfully saved.")

print(f"Output file: {OUTPUT_FILE}")
print(f"Daily observations: {len(daily):,}")


# ============================================================
# 9. DISPLAY SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("DAILY WIND SUMMARY")
print("=" * 60)

print("\nFirst five daily observations:")

print(
    daily.head().to_string(index=False)
)

print("\nDaily wind speed summary:")

print(
    daily["wind_speed"].describe()
)

print("\nDaily resultant wind speed summary:")

print(
    daily["wind_vector_speed"].describe()
)

print("\nDaily vector-mean wind direction summary:")

print(
    daily["wind_direction_deg"].describe()
)

print("\nDaily observation counts:")

print(
    daily[
        [
            "wind_speed_observations",
            "wind_vector_observations",
        ]
    ].describe()
)

print("\nProcessing complete.")
