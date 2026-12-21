import requests
import pandas as pd
import os
import matplotlib.pyplot as plt
import gsw
import numpy as np

# ============================================================
# CONFIG
# ============================================================

START_DATE = "1991-01-01"
END_DATE   = "2025-12-31"

OUTPUT_DIR = "hudson_usgs_salinity"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

SUMMARY_DIR = os.path.join(
    OUTPUT_DIR,
    "data_summaries"
)

os.makedirs(
    SUMMARY_DIR,
    exist_ok=True
)

BASE_URL = (
    "https://waterservices.usgs.gov/nwis/dv/"
)

# Temperature correction coefficient
ALPHA = 0.019


# ============================================================
# HUDSON RIVER STATIONS
# ============================================================

stations = {

    "01359165": {
        "name": "hudson_port_albany",
        "description": "Hudson River at Port of Albany NY",
        "lat": 42.619528,
        "lon": -73.758917
    },

    "0135980207": {
        "name": "hudson_schodack_landing",
        "description": "Hudson River Near Schodack Landing NY",
        "lat": 42.499611,
        "lon": -73.776806
    },

    "01374019": {
        "name": "hudson_south_dock_west_point",
        "description": "Hudson River at South Dock at West Point NY",
        "lat": 41.386111,
        "lon": -73.955556
    },

    "01376307": {
        "name": "hudson_water_grant_yonkers",
        "description": "Hudson River at Water Grant Street at Yonkers NY",
        "lat": 40.936250,
        "lon": -73.904306
    },

    "01376520": {
        "name": "hudson_pier_25",
        "description": "Hudson River at Pier 25 at New York NY",
        "lat": 40.721528,
        "lon": -74.015611
    },

    "01376515": {
        "name": "hudson_pier_84",
        "description": "Hudson River at Pier 84 at New York NY",
        "lat": 40.764639,
        "lon": -74.003194
    },


    "01372058": {
            "name": "hudson_below_poughkeepsie",
            "description": "HUDSON RIVER BELOW POUGHKEEPSIE NY",
            "lat": 41.65247222222222,
            "lon": -73.95341666666667
        },


    "01376304": {
                "name": "hudson_river_south_of_hastings",
                "description": "HUDSON RIVER South of HASTINGS",
                "lat": 40.9878756125798,
                "lon": -73.887079697019
            },

}


# ============================================================
# SUMMARY STORAGE
# ============================================================

summary_rows = []

# ============================================================
# GAP ANALYSIS FUNCTION
# ============================================================

def analyze_gaps(
    daily,
    station_dir,
    name
):
    """
    Analyze completeness and gaps in the daily salinity record.

    A gap is defined as one or more consecutive calendar days
    with no valid salinity value.

    Completeness is calculated over the period from the first
    valid salinity day through the last valid salinity day.
    """

    # --------------------------------------------------------
    # Create dataframe containing only valid salinity days
    # --------------------------------------------------------

    valid_salinity = daily.dropna(
        subset=["salinity"]
    ).copy()

    if len(valid_salinity) == 0:

        print(
            "\nNo valid salinity data available "
            "for gap analysis."
        )

        return {
            "expected_daily_records": 0,
            "observed_daily_records": 0,
            "missing_daily_records": 0,
            "completeness_percent": np.nan,
            "number_of_gaps": 0,
            "longest_gap_days": 0,
            "mean_gap_days": np.nan
        }


    valid_salinity["datetime"] = pd.to_datetime(
        valid_salinity["datetime"]
    )


    # --------------------------------------------------------
    # Determine beginning and end of actual salinity record
    # --------------------------------------------------------

    start_date = valid_salinity["datetime"].min()
    end_date = valid_salinity["datetime"].max()


    # --------------------------------------------------------
    # Create complete calendar-day range
    # --------------------------------------------------------

    complete_dates = pd.date_range(
        start=start_date,
        end=end_date,
        freq="D"
    )


    # --------------------------------------------------------
    # Determine observed dates
    # --------------------------------------------------------

    observed_dates = pd.DatetimeIndex(
        valid_salinity["datetime"]
    ).normalize().unique()


    # --------------------------------------------------------
    # Determine missing dates
    # --------------------------------------------------------

    missing_dates = complete_dates.difference(
        observed_dates
    )


    # --------------------------------------------------------
    # Completeness statistics
    # --------------------------------------------------------

    total_expected = len(complete_dates)

    total_observed = len(observed_dates)

    total_missing = len(missing_dates)

    completeness_percent = (
        total_observed
        /
        total_expected
        *
        100
        if total_expected > 0
        else np.nan
    )


    # --------------------------------------------------------
    # Identify consecutive gaps
    # --------------------------------------------------------

    gap_lengths_days = []

    if len(missing_dates) > 0:

        missing_df = pd.DataFrame({
            "datetime": missing_dates
        })

        missing_df["diff"] = (
            missing_df["datetime"]
            .diff()
            .dt.days
        )

        gap_id = (
            missing_df["diff"]
            .fillna(1)
            .ne(1)
            .cumsum()
        )

        gap_groups = missing_df.groupby(
            gap_id
        )

        for _, group in gap_groups:

            gap_lengths_days.append(
                len(group)
            )


    # --------------------------------------------------------
    # Gap statistics
    # --------------------------------------------------------

    number_of_gaps = len(
        gap_lengths_days
    )

    longest_gap_days = (
        max(gap_lengths_days)
        if number_of_gaps > 0
        else 0
    )

    mean_gap_days = (
        np.mean(gap_lengths_days)
        if number_of_gaps > 0
        else np.nan
    )


    # --------------------------------------------------------
    # Create detailed gap table
    # --------------------------------------------------------

    if len(missing_dates) > 0:

        missing_df = pd.DataFrame({
            "datetime": missing_dates
        })

        missing_df["diff"] = (
            missing_df["datetime"]
            .diff()
            .dt.days
        )

        gap_id = (
            missing_df["diff"]
            .fillna(1)
            .ne(1)
            .cumsum()
        )

        gaps = (
            missing_df
            .groupby(gap_id)
            .agg(
                gap_start=("datetime", "min"),
                gap_end=("datetime", "max"),
                gap_days=("datetime", "size")
            )
            .reset_index(drop=True)
        )

    else:

        gaps = pd.DataFrame(
            columns=[
                "gap_start",
                "gap_end",
                "gap_days"
            ]
        )


    # --------------------------------------------------------
    # Save gap table
    # --------------------------------------------------------

    gap_file = os.path.join(
        station_dir,
        f"{name}_salinity_gaps.csv"
    )

    gaps.to_csv(
        gap_file,
        index=False
    )


    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print(
        "\n" + "-" * 60
    )

    print(
        "SALINITY DATA COMPLETENESS"
    )

    print(
        "-" * 60
    )

    print(
        f"Record: "
        f"{start_date.date()} → "
        f"{end_date.date()}"
    )

    print(
        f"Expected calendar days: "
        f"{total_expected}"
    )

    print(
        f"Observed salinity days: "
        f"{total_observed}"
    )

    print(
        f"Missing days: "
        f"{total_missing}"
    )

    print(
        f"Completeness: "
        f"{completeness_percent:.2f}%"
    )

    print(
        f"Number of gaps: "
        f"{number_of_gaps}"
    )

    print(
        f"Longest gap: "
        f"{longest_gap_days} days"
    )

    print(
        f"Mean gap length: "
        f"{mean_gap_days:.2f} days"
        if number_of_gaps > 0
        else "Mean gap length: N/A"
    )

    print(
        f"Gap table saved to:\n"
        f"{gap_file}"
    )


    # --------------------------------------------------------
    # Print individual gaps
    # --------------------------------------------------------

    if len(gaps) > 0:

        print(
            "\nIndividual gaps:"
        )

        print(
            gaps.to_string(
                index=False
            )
        )

    else:

        print(
            "\nNo gaps found."
        )


    # --------------------------------------------------------
    # Return statistics to main function
    # --------------------------------------------------------

    return {

        "expected_daily_records":
        total_expected,

        "observed_daily_records":
        total_observed,

        "missing_daily_records":
        total_missing,

        "completeness_percent":
        completeness_percent,

        "number_of_gaps":
        number_of_gaps,

        "longest_gap_days":
        longest_gap_days,

        "mean_gap_days":
        mean_gap_days
    }



# ============================================================
# FUNCTION
# ============================================================

def download_and_convert(
    site_id,
    name,
    description,
    lat,
    lon
):

    print("\n" + "=" * 70)
    print(f"Downloading: {description}")
    print(f"USGS Site:   {site_id}")
    print(f"Latitude:    {lat}")
    print(f"Longitude:   {lon}")
    print("=" * 70)

    # --------------------------------------------------------
    # USGS REQUEST
    # --------------------------------------------------------

    params = {

        "format": "json",

        "sites": site_id,

        "parameterCd": "00095,00010",

        "startDT": START_DATE,

        "endDT": END_DATE,

        "statCd": "00003"
    }

    try:

        response = requests.get(
            BASE_URL,
            params=params,
            timeout=120
        )

    except requests.RequestException as e:

        print(
            f"Request failed for {site_id}: {e}"
        )

        return


    if response.status_code != 200:

        print(
            f"USGS request failed: "
            f"{response.status_code}"
        )

        print(response.text[:1000])

        return


    print("\nUSGS URL:")
    print(response.url)


    data = response.json()


    ts_list = (
        data["value"]
        ["timeSeries"]
    )


    print(
        f"\nVariables returned: {len(ts_list)}"
    )


    # --------------------------------------------------------
    # PRINT INFORMATION ABOUT VARIABLES
    # --------------------------------------------------------

    for ts in ts_list:

        print("\n-----------------------------")

        print(
            "Variable:",
            ts["variable"]["variableName"]
        )

        print(
            "Variable code:",
            ts["variable"]
            ["variableCode"][0]
            ["value"]
        )

        print(
            "Site:",
            ts["sourceInfo"]["siteName"]
        )

        values = ts["values"]

        print(
            "Number of value blocks:",
            len(values)
        )

        for i, block in enumerate(values):

            vals = block["value"]

            if len(vals) == 0:
                continue

            print(
                f"Block {i}: "
                f"{len(vals)} records"
            )

            print(
                "First:",
                vals[0]["dateTime"]
            )

            print(
                "Last:",
                vals[-1]["dateTime"]
            )


    # ========================================================
    # EXTRACT VARIABLES
    # ========================================================

    dfs = []


    for ts in ts_list:

        variable = (
            ts["variable"]
            ["variableCode"][0]
            ["value"]
        )


        if variable == "00095":

            col = "spec_cond"


        elif variable == "00010":

            col = "temp"


        else:

            continue


        rows = []


        for block in ts["values"]:

            for v in block["value"]:

                value = v["value"]

                # Remove USGS missing-value flags

                if value in [
                    "-999999",
                    "-999999.0"
                ]:

                    continue


                try:

                    numeric_value = float(value)

                except (ValueError, TypeError):

                    continue


                rows.append({

                    "datetime":
                    v["dateTime"],

                    col:
                    numeric_value

                })


        temp_df = pd.DataFrame(rows)


        if len(temp_df) > 0:

            temp_df["datetime"] = pd.to_datetime(
                temp_df["datetime"],
                utc=True
            )

            dfs.append(temp_df)


    # --------------------------------------------------------
    # CHECK DATA
    # --------------------------------------------------------

    if len(dfs) == 0:

        print(
            "\nNo usable data returned."
        )

        return


    # ========================================================
    # MERGE CONDUCTANCE + TEMPERATURE
    # ========================================================

    df = dfs[0]


    for d in dfs[1:]:

        df = df.merge(
            d,
            on="datetime",
            how="outer"
        )


    df = df.sort_values(
        "datetime"
    )


    # ========================================================
    # PIER 84 SPECIAL CASE
    # ========================================================
    # Pier 84 (01376515) has daily-value temperature data
    # beginning in 2021, but instantaneous temperature data
    # are available beginning in 2019.
    #
    # Keep the existing DV specific conductance data,
    # but replace the DV temperature with daily-averaged
    # IV temperature data.

    if site_id == "01376515":

        print("\nPier 84 special case:")
        print("Downloading IV temperature data...")

        IV_URL = (
            "https://waterservices.usgs.gov/nwis/iv/"
        )

        iv_params = {

            "format": "json",

            "sites": site_id,

            "parameterCd": "00010",

            "startDT": START_DATE,

            "endDT": END_DATE

        }

        try:

            iv_response = requests.get(
                IV_URL,
                params=iv_params,
                timeout=120
            )

        except requests.RequestException as e:

            print(
                f"Pier 84 IV temperature request failed: {e}"
            )

            iv_response = None


        if (
            iv_response is not None
            and
            iv_response.status_code == 200
        ):

            iv_data = iv_response.json()

            iv_ts_list = (
                iv_data["value"]
                ["timeSeries"]
            )

            iv_temp_rows = []


            for ts in iv_ts_list:

                variable = (
                    ts["variable"]
                    ["variableCode"][0]
                    ["value"]
                )

                if variable != "00010":

                    continue


                for block in ts["values"]:

                    for v in block["value"]:

                        value = v["value"]

                        # Remove USGS missing-value flags

                        if value in [
                            "-999999",
                            "-999999.0"
                        ]:

                            continue


                        try:

                            numeric_value = float(value)

                        except (
                            ValueError,
                            TypeError
                        ):

                            continue


                        iv_temp_rows.append({

                            "datetime":
                            v["dateTime"],

                            "temp":
                            numeric_value

                        })


            if len(iv_temp_rows) > 0:

                iv_temp_df = pd.DataFrame(
                    iv_temp_rows
                )


                iv_temp_df["datetime"] = pd.to_datetime(
                    iv_temp_df["datetime"],
                    utc=True
                )


                # ------------------------------------------------
                # Convert IV observations to daily mean
                # ------------------------------------------------

                iv_temp_daily = (

                    iv_temp_df

                    .set_index("datetime")

                    .resample("D")

                    .mean()

                    .reset_index()

                )




                print(
                    "\nPier 84 IV temperature availability:"
                )

                print(
                    f"Start: "
                    f"{iv_temp_daily['datetime'].min()}"
                )

                print(
                    f"End: "
                    f"{iv_temp_daily['datetime'].max()}"
                )


                # ------------------------------------------------
                # Remove DV temperature
                # ------------------------------------------------

                if "temp" in df.columns:

                    df = df.drop(
                        columns=["temp"]
                    )


                # ------------------------------------------------
                # Add IV temperature
                # ------------------------------------------------

                df = df.merge(

                    iv_temp_daily,

                    on="datetime",

                    how="outer"

                )


                df = df.sort_values(
                    "datetime"
                )


                print(
                    "\nPier 84 temperature replaced "
                    "with IV data."
                )


            else:

                print(
                    "\nNo usable IV temperature data "
                    "found for Pier 84."
                )


        else:

            if iv_response is not None:

                print(
                    "\nPier 84 IV temperature request "
                    f"failed: {iv_response.status_code}"
                )


    # ========================================================
    # RAW DATA SUMMARY
    # ========================================================

    print("\nRaw data availability:")

    if "spec_cond" in df.columns:

        cond_start = (
            df.loc[
                df["spec_cond"].notna(),
                "datetime"
            ].min()
        )

        cond_end = (
            df.loc[
                df["spec_cond"].notna(),
                "datetime"
            ].max()
        )

        print(
            f"Specific conductance: "
            f"{cond_start} → {cond_end}"
        )

    else:

        cond_start = pd.NaT
        cond_end = pd.NaT

        print(
            "Specific conductance: NOT FOUND"
        )


    if "temp" in df.columns:

        temp_start = (
            df.loc[
                df["temp"].notna(),
                "datetime"
            ].min()
        )

        temp_end = (
            df.loc[
                df["temp"].notna(),
                "datetime"
            ].max()
        )

        print(
            f"Temperature: "
            f"{temp_start} → {temp_end}"
        )

    else:

        temp_start = pd.NaT
        temp_end = pd.NaT

        print(
            "Temperature: NOT FOUND"
        )


    # ========================================================
    # CONVERT SPECIFIC CONDUCTANCE TO SALINITY
    # ========================================================

    if (
        "spec_cond" not in df.columns
        or
        "temp" not in df.columns
    ):

        print(
            "\nCannot calculate salinity."
            " Both specific conductance and"
            " temperature are required."
        )

        return


    # Need both variables

    salinity_df = df.dropna(
        subset=[
            "spec_cond",
            "temp"
        ]
    ).copy()


    if len(salinity_df) == 0:

        print(
            "\nNo overlapping conductance/"
            "temperature observations."
        )

        return


    # ========================================================
    # STEP 1
    # REVERSE 25°C CORRECTION
    # ========================================================

    salinity_df["conductivity_uScm"] = (

        salinity_df["spec_cond"]

        *

        (
            1
            +
            ALPHA *
            (
                salinity_df["temp"]
                -
                25.0
            )
        )

    )


    # ========================================================
    # STEP 2
    # µS/cm → mS/cm
    # ========================================================

    salinity_df["conductivity_mScm"] = (

        salinity_df["conductivity_uScm"]

        /

        1000.0

    )


    # ========================================================
    # STEP 3
    # PRACTICAL SALINITY
    # ========================================================

    salinity_df["salinity_practical"] = (
        gsw.SP_from_C(
            salinity_df[
                "conductivity_mScm"
            ].values,

            salinity_df[
                "temp"
            ].values,

            0
        )
    )


    # ========================================================
    # STEP 4
    # ABSOLUTE SALINITY
    # ========================================================

    salinity_df["salinity"] = (
        gsw.SA_from_SP(

            salinity_df[
                "salinity_practical"
            ].values,

            0,

            lon,

            lat

        )
    )


    # ========================================================
    # DAILY DATA
    # ========================================================

    daily = (

        salinity_df

        .set_index(
            "datetime"
        )

        .resample("D")

        .mean()

        .reset_index()

    )


    daily["datetime"] = (

        daily["datetime"]

        .dt.tz_localize(None)

    )


    # ========================================================
    # OUTPUT DIRECTORY
    # ========================================================

    station_dir = os.path.join(
        OUTPUT_DIR,
        name
    )

    os.makedirs(
        station_dir,
        exist_ok=True
    )

    # ========================================================
    # GAP ANALYSIS
    # ========================================================

    gap_stats = analyze_gaps(
    daily,
    station_dir,
    name
)


    # ========================================================
    # SAVE RAW DATA
    # ========================================================

    raw_file = os.path.join(
        station_dir,
        f"{name}_raw.csv"
    )


    salinity_file = os.path.join(
        station_dir,
        f"{name}_daily_salinity.csv"
    )


    df.to_csv(
        raw_file,
        index=False
    )


    daily.to_csv(
        salinity_file,
        index=False
    )


    # ========================================================
    # SALINITY SUMMARY
    # ========================================================

    valid_salinity = daily.dropna(
        subset=[
            "salinity"
        ]
    )


    if len(valid_salinity) > 0:

        sal_start = (
            valid_salinity[
                "datetime"
            ].min()
        )

        sal_end = (
            valid_salinity[
                "datetime"
            ].max()
        )

        sal_records = len(
            valid_salinity
        )

    else:

        sal_start = pd.NaT
        sal_end = pd.NaT
        sal_records = 0


    # ========================================================
    # SPECIFIC CONDUCTANCE SUMMARY
    # ========================================================

    valid_cond = daily.dropna(
        subset=[
            "spec_cond"
        ]
    )


    if len(valid_cond) > 0:

        daily_cond_start = (
            valid_cond[
                "datetime"
            ].min()
        )

        daily_cond_end = (
            valid_cond[
                "datetime"
            ].max()
        )

        cond_records = len(
            valid_cond
        )

    else:

        daily_cond_start = pd.NaT
        daily_cond_end = pd.NaT
        cond_records = 0


    # ========================================================
    # YEARS OF DATA
    # ========================================================

    if (
        pd.notna(daily_cond_start)
        and
        pd.notna(daily_cond_end)
    ):

        cond_years = (
            (
                daily_cond_end
                -
                daily_cond_start
            ).days
            /
            365.25
        )

    else:

        cond_years = np.nan


    if (
        pd.notna(sal_start)
        and
        pd.notna(sal_end)
    ):

        sal_years = (
            (
                sal_end
                -
                sal_start
            ).days
            /
            365.25
        )

    else:

        sal_years = np.nan


    # ========================================================
    # SUMMARY ROW
    # ========================================================

    summary_rows.append({

        "site_id":
        site_id,

        "station":
        name,

        "description":
        description,

        "latitude":
        lat,

        "longitude":
        lon,

        # --------------------------------------------------------
        # Specific conductance
        # --------------------------------------------------------

        "conductance_start":
        daily_cond_start,

        "conductance_end":
        daily_cond_end,

        "conductance_years":
        cond_years,

        "conductance_daily_records":
        cond_records,

        # --------------------------------------------------------
        # Salinity
        # --------------------------------------------------------

        "salinity_start":
        sal_start,

        "salinity_end":
        sal_end,

        "salinity_years":
        sal_years,

        "salinity_daily_records":
        sal_records,

        # --------------------------------------------------------
        # Daily salinity completeness
        # --------------------------------------------------------

        "expected_daily_records":
        gap_stats["expected_daily_records"],

        "observed_daily_records":
        gap_stats["observed_daily_records"],

        "missing_daily_records":
        gap_stats["missing_daily_records"],

        "completeness_percent":
        gap_stats["completeness_percent"],

        # --------------------------------------------------------
        # Gap statistics
        # --------------------------------------------------------

        "number_of_gaps":
        gap_stats["number_of_gaps"],

        "longest_gap_days":
        gap_stats["longest_gap_days"],

        "mean_gap_days":
        gap_stats["mean_gap_days"]

    })




    # ========================================================
    # SALINITY PLOT
    # ========================================================

    if len(valid_salinity) > 0:

        plt.figure(
            figsize=(12, 4)
        )

        plt.plot(
            valid_salinity["datetime"],
            valid_salinity["salinity"],
            linewidth=1
        )

        plt.title(
            f"{description}\n"
            "Salinity"
        )

        plt.ylabel(
            "Salinity (g/kg)"
        )

        plt.xlabel(
            "Date"
        )

        plt.grid(
            True
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                station_dir,
                f"{name}_salinity.png"
            ),
            dpi=300
        )

        plt.close()


    # ========================================================
    # SPECIFIC CONDUCTANCE PLOT
    # ========================================================

    if len(valid_cond) > 0:

        plt.figure(
            figsize=(12, 4)
        )

        plt.plot(
            valid_cond["datetime"],
            valid_cond["spec_cond"],
            linewidth=1
        )

        plt.title(
            f"{description}\n"
            "Specific Conductance"
        )

        plt.ylabel(
            "Specific Conductance (µS/cm)"
        )

        plt.xlabel(
            "Date"
        )

        plt.grid(
            True
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                station_dir,
                f"{name}_specific_conductance.png"
            ),
            dpi=300
        )

        plt.close()


    # ========================================================
    # DONE
    # ========================================================

    print(
        f"\nFinished: {name}"
    )

    print(
        f"Conductance years: "
        f"{cond_years:.2f}"
        if pd.notna(cond_years)
        else "Conductance years: N/A"
    )

    print(
        f"Salinity years: "
        f"{sal_years:.2f}"
        if pd.notna(sal_years)
        else "Salinity years: N/A"
    )





# ============================================================
# RUN ALL STATIONS
# ============================================================

for site_id, info in stations.items():

    download_and_convert(

        site_id,

        info["name"],

        info["description"],

        info["lat"],

        info["lon"]

    )


# ============================================================
# SAVE SUMMARY
# ============================================================

summary = pd.DataFrame(
    summary_rows
)


summary_file = os.path.join(
    SUMMARY_DIR,
    "summary.csv"
)


summary.to_csv(
    summary_file,
    index=False
)


# ============================================================
# PRINT SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("ALL STATIONS COMPLETE")
print("=" * 70)

print(
    summary.to_string(
        index=False
    )
)

print(
    f"\nSummary saved to:\n"
    f"{summary_file}"
)