"""
NOAA CO-OPS The Battery Water Level + Tide Prediction Downloader
-----------------------------------------------------------------

Station:
    NOAA CO-OPS 8518750
    The Battery, New York, NY

Outputs:
    1. 6-minute observed + predicted water level time series
    2. Daily water-level features

Daily features:
    datetime
    wl_range
    wl_max
    wl_obs_pred
    wl_filtered

Units:
    meters

Time basis:
    UTC / GMT

Datum:
    MSL

Notes:
- NOAA data are downloaded in monthly chunks.
- Observed water level = NOAA 6-minute water_level product.
- Predicted water level = NOAA 6-minute predictions product.
- wl_obs_pred = daily mean observed minus predicted water level.
- wl_filtered = daily mean of a >32-hour low-pass filtered
  water-level signal.
"""

import os
import pandas as pd
import requests

from datetime import timedelta
from io import StringIO

from scipy.signal import butter, filtfilt


# ===============================================================
# 1. Download NOAA 6-minute data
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
    chunk="month"
):

    base_url = (
        "https://tidesandcurrents.noaa.gov/api/datagetter"
    )

    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    all_chunks = []

    current = start

    while current <= end:

        # -------------------------------------------------------
        # Determine monthly download period
        # -------------------------------------------------------

        next_date = (
            current
            + pd.DateOffset(months=1)
            - timedelta(days=1)
        )

        if next_date > end:
            next_date = end

        params = {
            "product": product,
            "application": "hudson_river_salinity_ml",

            "begin_date":
                current.strftime("%Y%m%d"),

            "end_date":
                next_date.strftime("%Y%m%d"),

            "station":
                station_id,

            "datum":
                datum,

            "interval":
                interval,

            "units":
                units,

            "time_zone":
                timezone,

            "format":
                "csv",
        }

        print(
            f"Downloading {product}: "
            f"{current.strftime('%Y-%m-%d')} "
            f"to "
            f"{next_date.strftime('%Y-%m-%d')}"
        )

        # -------------------------------------------------------
        # Request NOAA data
        # -------------------------------------------------------

        r = requests.get(
            base_url,
            params=params,
            timeout=60
        )

        r.raise_for_status()

        text = r.text.strip()

        # -------------------------------------------------------
        # Check for no data
        # -------------------------------------------------------

        if (
            text.startswith("Error")
            or "No data was found" in text
        ):

            print(
                f"  No data returned for "
                f"{current.strftime('%Y-%m-%d')}"
            )

            current = (
                next_date
                + timedelta(days=1)
            )

            continue

        # -------------------------------------------------------
        # Read CSV
        # -------------------------------------------------------

        df = pd.read_csv(
            StringIO(text)
        )

        if df.empty:

            print(
                "  Empty response."
            )

            current = (
                next_date
                + timedelta(days=1)
            )

            continue

        # -------------------------------------------------------
        # Convert datetime
        # -------------------------------------------------------

        df["datetime"] = pd.to_datetime(
            df["Date Time"],
            utc=True,
            errors="coerce"
        )

        # -------------------------------------------------------
        # Rename NOAA value column
        # -------------------------------------------------------

        if product == "water_level":

            value_columns = [
                c
                for c in df.columns
                if "Water Level" in c
            ]

            if len(value_columns) == 0:

                raise ValueError(
                    "Could not find NOAA "
                    "Water Level column.\n"
                    f"Columns returned: "
                    f"{df.columns.tolist()}"
                )

            col = value_columns[0]

            df = df.rename(
                columns={
                    col: "water_level"
                }
            )

            value_col = "water_level"

        elif product == "predictions":

            value_columns = [
                c
                for c in df.columns
                if "Prediction" in c
            ]

            if len(value_columns) == 0:

                raise ValueError(
                    "Could not find NOAA "
                    "Prediction column.\n"
                    f"Columns returned: "
                    f"{df.columns.tolist()}"
                )

            col = value_columns[0]

            df = df.rename(
                columns={
                    col:
                    "predicted_level"
                }
            )

            value_col = "predicted_level"

        else:

            raise ValueError(
                f"Unsupported product: "
                f"{product}"
            )

        # -------------------------------------------------------
        # Keep required columns
        # -------------------------------------------------------

        df = df[
            [
                "datetime",
                value_col
            ]
        ]

        # -------------------------------------------------------
        # Convert values to numeric
        # -------------------------------------------------------

        df[value_col] = pd.to_numeric(
            df[value_col],
            errors="coerce"
        )

        # -------------------------------------------------------
        # Remove invalid timestamps
        # -------------------------------------------------------

        df = df.dropna(
            subset=["datetime"]
        )

        all_chunks.append(
            df
        )

        # -------------------------------------------------------
        # Move to next month
        # -------------------------------------------------------

        current = (
            next_date
            + timedelta(days=1)
        )

    # ===========================================================
    # Combine all monthly chunks
    # ===========================================================

    if len(all_chunks) == 0:

        raise ValueError(
            f"No NOAA data downloaded "
            f"for product={product}"
        )

    df = pd.concat(
        all_chunks,
        ignore_index=True
    )

    # -----------------------------------------------------------
    # Remove duplicate timestamps
    # -----------------------------------------------------------

    df = (
        df
        .sort_values("datetime")
        .drop_duplicates(
            subset=["datetime"]
        )
        .reset_index(drop=True)
    )

    return df


# ===============================================================
# 2. Butterworth low-pass filter
#    Retains periods longer than approximately 32 hours
# ===============================================================

def butterworth_lowpass(
    series,
    dt_hours=0.1,
    cutoff_hours=32,
    order=4
):

    fs = 1 / dt_hours

    nyquist = 0.5 * fs

    cutoff = 1 / cutoff_hours

    normal_cutoff = (
        cutoff
        / nyquist
    )

    b, a = butter(
        order,
        normal_cutoff,
        btype="low"
    )

    return filtfilt(
        b,
        a,
        series
    )


# ===============================================================
# 3. Generate daily water-level features
# ===============================================================

def make_daily_features(
    wl_obs,
    wl_pred,
    out_prefix=None
):

    # -----------------------------------------------------------
    # Merge observed and predicted data
    #
    # Use OUTER so that a missing observation in one dataset
    # does not remove a valid observation from the other dataset.
    # -----------------------------------------------------------

    df = pd.merge(
        wl_obs,
        wl_pred,
        on="datetime",
        how="outer"
    )

    df = (
        df
        .sort_values("datetime")
        .set_index("datetime")
    )

    # -----------------------------------------------------------
    # Force continuous 6-minute spacing
    # -----------------------------------------------------------

    df = df.asfreq(
        "6min"
    )

    # -----------------------------------------------------------
    # Interpolate small gaps
    # -----------------------------------------------------------

    df["water_level"] = (
        df["water_level"]
        .interpolate(
            limit=10
        )
    )

    df["predicted_level"] = (
        df["predicted_level"]
        .interpolate(
            limit=10
        )
    )

    # -----------------------------------------------------------
    # Calculate observed-predicted residual
    # -----------------------------------------------------------

    df["residual"] = (
        df["water_level"]
        -
        df["predicted_level"]
    )

    # -----------------------------------------------------------
    # Residual diagnostics
    # -----------------------------------------------------------

    print(
        "\nResidual diagnostics:"
    )

    print(
        df["residual"].describe()
    )

    print(
        "\nResidual mean:",
        df["residual"].mean()
    )

    print(
        "Residual std :",
        df["residual"].std()
    )

    # -----------------------------------------------------------
    # Low-pass filter observed water level
    # -----------------------------------------------------------

    # Only filter if enough valid data exist
    # and interpolate remaining small gaps.

    wl_mean = (
        df["water_level"]
        .mean()
    )

    wl_demeaned = (
        df["water_level"]
        - wl_mean
    )

    # Forward/backward fill remaining gaps
    # to prevent filtfilt from receiving NaNs.

    wl_for_filter = (
        wl_demeaned
        .interpolate(
            limit_direction="both"
        )
    )

    df["wl_filtered_6min"] = (
        butterworth_lowpass(
            wl_for_filter.values
        )
    )

    # -----------------------------------------------------------
    # Save 6-minute time series
    # -----------------------------------------------------------

    if out_prefix is not None:

        sixmin = (
            df
            .reset_index()
            [
                [
                    "datetime",
                    "water_level",
                    "predicted_level",
                    "residual",
                    "wl_filtered_6min",
                ]
            ]
        )

        sixmin["datetime"] = (
            sixmin["datetime"]
            .dt.tz_localize(None)
        )

        sixmin.to_csv(
            f"{out_prefix}_6min_timeseries.csv",
            index=False
        )

        print(
            f"\nSaved 6-minute data:"
            f"\n{out_prefix}_6min_timeseries.csv"
        )

    # ===========================================================
    # Daily feature generation
    # ===========================================================

    daily = (
        df
        .resample("D")
        .apply(
            lambda g: pd.Series(
                {

                    # ------------------------------------------------
                    # Daily tidal range
                    # ------------------------------------------------

                    "wl_range":
                        g["water_level"].max()
                        -
                        g["water_level"].min(),

                    # ------------------------------------------------
                    # Maximum elevation anomaly
                    # ------------------------------------------------

                    "wl_max":
                        g["water_level"].max()
                        -
                        g["water_level"].mean(),

                    # ------------------------------------------------
                    # Daily mean observed-predicted residual
                    # ------------------------------------------------

                    "wl_obs_pred":
                        g["residual"].mean(),

                    # ------------------------------------------------
                    # Daily mean subtidal signal
                    # ------------------------------------------------

                    "wl_filtered":
                        g[
                            "wl_filtered_6min"
                        ].mean(),
                }
            )
        )
        .reset_index()
    )

    # -----------------------------------------------------------
    # Remove timezone
    # -----------------------------------------------------------

    daily["datetime"] = (
        daily["datetime"]
        .dt.tz_localize(None)
    )

    # -----------------------------------------------------------
    # Diagnostics
    # -----------------------------------------------------------

    print(
        "\nDaily feature summary:"
    )

    print(
        daily.describe()
    )

    print(
        "\nDaily wl_obs_pred diagnostics:"
    )

    print(
        daily["wl_obs_pred"]
        .describe()
    )

    return daily


# ===============================================================
# 4. Main
# ===============================================================

if __name__ == "__main__":

    # -----------------------------------------------------------
    # NOAA CO-OPS The Battery
    # -----------------------------------------------------------

    STATION_ID = "8518750"

    # -----------------------------------------------------------
    # Date range
    # -----------------------------------------------------------

    START_DATE = "1992-01-01"

    END_DATE = "2025-12-31"

    # -----------------------------------------------------------
    # Output prefix
    # -----------------------------------------------------------

    OUT_PREFIX = (
        "Battery_8518750"
    )

    # ===========================================================
    # Download observed water levels
    # ===========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "DOWNLOADING NOAA BATTERY "
        "OBSERVED WATER LEVEL"
    )

    print(
        "=" * 70
    )

    wl_obs = (
        download_noaa_water_levels(
            station_id=STATION_ID,
            start_date=START_DATE,
            end_date=END_DATE,
            product="water_level",
            datum="MSL",
            interval="6",
            units="metric",
            timezone="GMT",
        )
    )

    print(
        "\nObserved data downloaded:"
    )

    print(
        wl_obs.head()
    )

    print(
        f"\nObserved records: "
        f"{len(wl_obs):,}"
    )

    # ===========================================================
    # Download NOAA tide predictions
    # ===========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "DOWNLOADING NOAA BATTERY "
        "TIDE PREDICTIONS"
    )

    print(
        "=" * 70
    )

    wl_pred = (
        download_noaa_water_levels(
            station_id=STATION_ID,
            start_date=START_DATE,
            end_date=END_DATE,
            product="predictions",
            datum="MSL",
            interval="6",
            units="metric",
            timezone="GMT",
        )
    )

    print(
        "\nPrediction data downloaded:"
    )

    print(
        wl_pred.head()
    )

    print(
        f"\nPrediction records: "
        f"{len(wl_pred):,}"
    )

    # ===========================================================
    # Generate daily features
    # ===========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "GENERATING DAILY WATER-LEVEL FEATURES"
    )

    print(
        "=" * 70
    )

    daily_features = (
        make_daily_features(
            wl_obs,
            wl_pred,
            out_prefix=OUT_PREFIX
        )
    )

    # ===========================================================
    # Save daily features
    # ===========================================================

    daily_outfile = (
        f"{OUT_PREFIX}_daily_features.csv"
    )

    daily_features.to_csv(
        daily_outfile,
        index=False
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "DOWNLOAD AND PROCESSING COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        f"\nSaved daily features:"
        f"\n{daily_outfile}"
    )

    print(
        f"\nSaved 6-minute time series:"
        f"\n{OUT_PREFIX}_6min_timeseries.csv"
    )

    print(
        "\nFinal daily columns:"
    )

    print(
        daily_features.columns.tolist()
    )

    print(
        "\nDone."
    )

