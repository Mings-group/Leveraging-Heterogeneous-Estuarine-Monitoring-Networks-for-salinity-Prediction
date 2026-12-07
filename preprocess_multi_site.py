import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

# =========================================================
# CONFIG
# =========================================================

LOOKBACK = 30
HORIZON = 14

# =========================================================
# SITE-SPECIFIC SPLITS
# =========================================================

SITE_SPLITS = {

    # Long record sites

    "penns_landing": {

        "train_end": pd.Timestamp("2018-12-31"),
        "val_end":   pd.Timestamp("2021-12-31"),
        "test_end":  pd.Timestamp("2024-12-31")
    },

    "chester": {

        "train_end": pd.Timestamp("2018-12-31"),
        "val_end":   pd.Timestamp("2021-12-31"),
        "test_end":  pd.Timestamp("2024-12-31")
    },

    "reedy_island": {

        "train_end": pd.Timestamp("2018-12-31"),
        "val_end":   pd.Timestamp("2021-12-31"),
        "test_end":  pd.Timestamp("2024-12-31")
    },

    # Short record sites

    "schulykill_river": {

        "train_end": pd.Timestamp("2022-09-30"),
        "val_end":   pd.Timestamp("2023-10-31"),
        "test_end":  pd.Timestamp("2024-12-31")
    },

    "pennypack": {

        "train_end": pd.Timestamp("2022-09-30"),
        "val_end":   pd.Timestamp("2023-10-31"),
        "test_end":  pd.Timestamp("2024-12-31")
    },

    "murder_kill_river": {
        "train_end": pd.Timestamp("2010-12-31"),
        "val_end":   pd.Timestamp("2013-10-31"),
        "test_end":  pd.Timestamp("2024-12-31")
    },

    "fort_mifflin":{
        "train_end": pd.Timestamp("2019-12-31"),
        "val_end":   pd.Timestamp("2022-12-31"),
        "test_end":  pd.Timestamp("2024-12-31")
    }
}

TARGET_FILES = {
    "penns_landing": "usgs_salinity_corrected/penns_landing_daily.csv",
    "chester": "usgs_salinity_corrected/chester_daily.csv",
    "reedy_island": "usgs_salinity_corrected/reedy_island_daily.csv",
    "murder_kill_river": "usgs_salinity_corrected/murder_kill_river_daily.csv",
    "schulykill_river": "usgs_salinity_corrected/schulykill_river_daily.csv",
    "pennypack": "usgs_salinity_corrected/pennypack_daily.csv",
    "fort_mifflin": "usgs_salinity_corrected/fort_mifflin_daily.csv"
}

MET_FILE = "..//NERRS_data/nerrs_processed_vector_wind_hourly/nerrs_2001_2024_daily_vector_wind.csv"
TIDE_FILE = "tidal_data/Lewes_8557380_daily_from_hourly.csv"
RIVER1_FILE = "discharge_data/discharge_validation_outputs/converted_csv/01463500_generated_cms.csv"
RIVER2_FILE = "discharge_data/discharge_validation_outputs/converted_csv/01474500_generated_cms.csv"

OUTPUT_FILE_BASE = "multisite_salinity_dataset_per_site_split_no_site_id_with_murder_kill_updated_wind_direction"
SCALER_FILE_BASE = "multisite_scalers_per_site_split_no_site_id_with_murder_kill_updated_wind_direction"

# =========================================================
# LOAD FUNCTION
# =========================================================

def load_and_fix_datetime(path):

    df = pd.read_csv(path)

    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df["datetime"] = df["datetime"].dt.tz_localize(None)

    return df

# =========================================================
# LOAD SHARED FORCINGS
# =========================================================

met = load_and_fix_datetime(MET_FILE)
tide = load_and_fix_datetime(TIDE_FILE)
river1 = load_and_fix_datetime(RIVER1_FILE)
river2 = load_and_fix_datetime(RIVER2_FILE)

met = met[[
    "datetime",
    "temperature",
    "air_pressure",
    "wind_speed",
    "wind_direction"
]]

tide = tide[[
    "datetime",
    "wl_range",
    "residual"
]]

river1 = river1[["datetime","generated_cms"]].rename(columns={"generated_cms":"river1_discharge"})
river2 = river2[["datetime","generated_cms"]].rename(columns={"generated_cms":"river2_discharge"})

# =========================================================
# SITE IDS
# =========================================================

site_id_map = {
    "penns_landing": 0,
    "chester": 1,
    "reedy_island": 2,
    "murder_kill_river": 3,
    "schulykill_river": 4,
    "pennypack": 5,
    "fort_mifflin":6
}

# =========================================================
# FEATURE VARIANTS
# =========================================================

feature_variants = {


    "bivariate": [
        "salinity",
        "river1_discharge",
        "river2_discharge",
        #"site_id"
    ],

    "multivariate": [
        "temperature",
        "air_pressure",
        "wind_speed",
        "wind_direction",
        "wl_range",
        "residual",
        "river1_discharge",
        "river2_discharge",
        "salinity",
        #"site_id"
    ]
}

# =========================================================
# WINDOW FUNCTION
# =========================================================

def make_windows(df, feature_cols):

    X_seq = []
    y_seq = []
    date_seq = []
    site_seq = []

    X = df[feature_cols].values.astype(np.float32)
    y = df["salinity"].values.astype(np.float32)
    dates = df["datetime"].values
    sites = df["site"].values

    for i in range(len(df) - LOOKBACK - HORIZON + 1):

        x_window = X[i:i+LOOKBACK]

        y_window = y[
            i+LOOKBACK :
            i+LOOKBACK+HORIZON
        ]

        if np.isnan(x_window).any():
            continue

        if np.isnan(y_window).any():
            continue

        X_seq.append(x_window)
        y_seq.append(y_window)

        date_seq.append(
            dates[i+LOOKBACK]
        )

        site_seq.append(
            sites[i+LOOKBACK]
        )

    return (
        np.array(X_seq),
        np.array(y_seq),
        np.array(date_seq),
        np.array(site_seq)
    )

# =========================================================
# PROCESS EACH FEATURE VARIANT
# =========================================================

for variant_name, feature_cols in feature_variants.items():

    print("\n===================================")
    print(f"PROCESSING: {variant_name}")
    print("===================================")

    # -----------------------------------------------------
    # MASTER LISTS
    # -----------------------------------------------------

    X_train_all = []
    y_train_all = []
    dates_train_all = []
    sites_train_all = []

    X_val_all = []
    y_val_all = []
    dates_val_all = []
    sites_val_all = []

    X_test_all = []
    y_test_all = []
    dates_test_all = []
    sites_test_all = []

    # =====================================================
    # LOOP THROUGH SITES
    # =====================================================

    for site_name, TARGET_FILE in TARGET_FILES.items():

        print(f"\nProcessing site: {site_name}")

        # -------------------------------------------------
        # LOAD TARGET
        # -------------------------------------------------

        target = load_and_fix_datetime(TARGET_FILE)

        target = target[[
            "datetime",
            "salinity"
        ]]

        target["site"] = site_name

        target["site_id"] = site_id_map[site_name]

        # -------------------------------------------------
        # MERGE SHARED FORCINGS
        # -------------------------------------------------

        df_site = target.merge(
            met,
            on="datetime",
            how="left"
        )

        df_site = df_site.merge(
            tide,
            on="datetime",
            how="left"
        )

        df_site = df_site.merge(
            river1,
            on="datetime",
            how="left"
        )

        df_site = df_site.merge(
            river2,
            on="datetime",
            how="left"
        )

        df_site = df_site.sort_values(
            "datetime"
        ).reset_index(drop=True)

        # -------------------------------------------------
        # CREATE WINDOWS ON ENTIRE SITE RECORD
        # -------------------------------------------------

        X_seq, y_seq, d_seq, s_seq = make_windows(
            df_site,
            feature_cols
        )

        print("Total valid windows:", X_seq.shape)

        # -------------------------------------------------
        # SPLIT WINDOWS BY FORECAST DATE
        # -------------------------------------------------

        split_cfg = SITE_SPLITS[site_name]

        train_end = split_cfg["train_end"]
        val_end   = split_cfg["val_end"]
        test_end  = split_cfg["test_end"]

        dates_pd = pd.to_datetime(d_seq)

        train_mask = dates_pd <= train_end

        val_mask = (
            (dates_pd > train_end) &
            (dates_pd <= val_end)
        )

        test_mask = (
            (dates_pd > val_end) &
            (dates_pd <= test_end)
        )

        X_train = X_seq[train_mask]
        y_train = y_seq[train_mask]
        d_train = d_seq[train_mask]
        s_train = s_seq[train_mask]

        X_val = X_seq[val_mask]
        y_val = y_seq[val_mask]
        d_val = d_seq[val_mask]
        s_val = s_seq[val_mask]

        X_test = X_seq[test_mask]
        y_test = y_seq[test_mask]
        d_test = d_seq[test_mask]
        s_test = s_seq[test_mask]

        print(
            f"{site_name}: "
            f"train <= {train_end.date()} | "
            f"val <= {val_end.date()} | "
            f"test <= {test_end.date()}"
        )

        print(
            f"Windows: "
            f"train={len(X_train)}, "
            f"val={len(X_val)}, "
            f"test={len(X_test)}"
        )
        print(
            "Train:", X_train.shape,
            "Val:", X_val.shape,
            "Test:", X_test.shape
        )

        # -------------------------------------------------
        # APPEND IF DATA EXISTS
        # -------------------------------------------------

        if len(X_train) > 0:

            X_train_all.append(X_train)
            y_train_all.append(y_train)

            dates_train_all.append(d_train)
            sites_train_all.append(s_train)

        if len(X_val) > 0:

            X_val_all.append(X_val)
            y_val_all.append(y_val)

            dates_val_all.append(d_val)
            sites_val_all.append(s_val)

        if len(X_test) > 0:

            X_test_all.append(X_test)
            y_test_all.append(y_test)

            dates_test_all.append(d_test)
            sites_test_all.append(s_test)

    # =====================================================
    # CONCATENATE ALL SITES
    # =====================================================

    X_train = np.concatenate(X_train_all, axis=0)
    y_train = np.concatenate(y_train_all, axis=0)

    X_val = np.concatenate(X_val_all, axis=0)
    y_val = np.concatenate(y_val_all, axis=0)

    X_test = np.concatenate(X_test_all, axis=0)
    y_test = np.concatenate(y_test_all, axis=0)

    dates_train = np.concatenate(dates_train_all)
    dates_val = np.concatenate(dates_val_all)
    dates_test = np.concatenate(dates_test_all)

    sites_train = np.concatenate(sites_train_all)
    sites_val = np.concatenate(sites_val_all)
    sites_test = np.concatenate(sites_test_all)

    print("\nFINAL DATASET SHAPES")
    print("Train:", X_train.shape)
    print("Val:", X_val.shape)
    print("Test:", X_test.shape)

    # =====================================================
    # SCALING
    # =====================================================

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    # ONLY FIT ON TRAINING DATA

    x_scaler.fit(
        X_train.reshape(
            -1,
            X_train.shape[2]
        )
    )

    y_scaler.fit(
        y_train.reshape(-1,1)
    )

    # -----------------------------------------------------
    # SCALE FUNCTION
    # -----------------------------------------------------

    def scale_X(X):

        shape = X.shape

        X_2d = X.reshape(
            -1,
            shape[2]
        )

        X_scaled = x_scaler.transform(X_2d)

        return X_scaled.reshape(shape)

    def scale_y(y):

        shape = y.shape

        y_2d = y.reshape(-1,1)

        y_scaled = y_scaler.transform(y_2d)

        return y_scaled.reshape(shape)

    # -----------------------------------------------------
    # APPLY SCALING
    # -----------------------------------------------------

    X_train_scaled = scale_X(X_train)
    X_val_scaled = scale_X(X_val)
    X_test_scaled = scale_X(X_test)

    y_train_scaled = scale_y(y_train)
    y_val_scaled = scale_y(y_val)
    y_test_scaled = scale_y(y_test)

    # =====================================================
    # SAVE SCALERS
    # =====================================================

    scaler_file = (
        f"{SCALER_FILE_BASE}_"
        f"{variant_name}_"
        f"LB_{LOOKBACK}_"
        f"FC_{HORIZON}.npz"
    )

    np.savez(

        scaler_file,

        X_mean=x_scaler.mean_,
        X_std=x_scaler.scale_,

        y_mean=y_scaler.mean_,
        y_std=y_scaler.scale_
    )


    split_metadata = {}

    for site_name, split_cfg in SITE_SPLITS.items():

        split_metadata[site_name] = {
            "train_end": str(split_cfg["train_end"].date()),
            "val_end": str(split_cfg["val_end"].date()),
            "test_end": str(split_cfg["test_end"].date())
        }

    # =====================================================
    # SAVE DATASET
    # =====================================================

    output_file = (
        f"{OUTPUT_FILE_BASE}_"
        f"{variant_name}.npz"
    )

    np.savez(

        output_file,

        X_train=X_train_scaled,
        y_train=y_train_scaled,

        X_val=X_val_scaled,
        y_val=y_val_scaled,

        X_test=X_test_scaled,
        y_test=y_test_scaled,

        dates_train=dates_train,
        dates_val=dates_val,
        dates_test=dates_test,

        sites_train=sites_train,
        sites_val=sites_val,
        sites_test=sites_test,

        split_metadata=np.array(
            [split_metadata],
            dtype=object
        )
    )

    print(f"\nSaved: {output_file}")

print("\n✅ MULTISITE PREPROCESSING COMPLETE")