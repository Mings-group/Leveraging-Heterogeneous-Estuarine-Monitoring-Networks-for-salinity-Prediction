import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os

# ====================================
# CONFIG
# ====================================

LOOKBACK = 30
HORIZON = 14

TARGET_FILE = "usgs_salinity_corrected/penns_landing_daily.csv"
MET_FILE = "../NERRS_data/nerrs_processed_vector_wind_hourly/nerrs_2001_2024_daily_vector_wind.csv"
TIDE_FILE = "tidal_data/Lewes_8557380_daily_from_hourly.csv"
RIVER1_FILE = "discharge_data/discharge_validation_outputs/converted_csv/01463500_generated_cms.csv"
RIVER2_FILE = "discharge_data/discharge_validation_outputs/converted_csv/01474500_generated_cms.csv"

OUTPUT_FILE_BASE = "salinity_lstm_data_updated_wind_direction_penns_landing_updated_splits_2007_2024"
SCALER_FILE_BASE = "scaler_params_updated_wind_direction"

# =========================================================
# LOAD DATA
# =========================================================

def load_and_fix_datetime(path):

    df = pd.read_csv(path)

    # Parse datetime
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)

    # Remove timezone information
    df["datetime"] = df["datetime"].dt.tz_localize(None)

    return df


target = load_and_fix_datetime(TARGET_FILE)
met = load_and_fix_datetime(MET_FILE)
tide = load_and_fix_datetime(TIDE_FILE)
river1 = load_and_fix_datetime(RIVER1_FILE)
river2 = load_and_fix_datetime(RIVER2_FILE)

# ====================================
# SELECT COLUMNS
# ====================================

target = target[["datetime","salinity"]]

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

# ====================================
# MERGE DATASETS
# ====================================

df = target.merge(met,on="datetime",how="left")
df = df.merge(tide,on="datetime",how="left")
df = df.merge(river1,on="datetime",how="left")
df = df.merge(river2,on="datetime",how="left")
df = df.sort_values("datetime").reset_index(drop=True)

# ====================================
# SEASONAL DIAGNOSTIC PLOTS
# ====================================

print("Generating seasonal diagnostic plots...")
os.makedirs("diagnostic_plots/seasonal", exist_ok=True)

df["year"] = df["datetime"].dt.year
df["doy"] = df["datetime"].dt.dayofyear

plot_cols = [
    "salinity",
    "temperature",
    "air_pressure",
    "wind_speed",
    "wind_direction",
    "wl_range",
    "residual",
    "river1_discharge",
    "river2_discharge"
]

full_dates = df["datetime"].values
full_y = df["salinity"].values

for col in plot_cols:
    plt.figure(figsize=(12,5))
    for yr, g in df.groupby("year"):
        plt.plot(g["doy"], g[col], alpha=0.7, label=str(yr))
    plt.title(f"{col} Seasonal Pattern by Year")
    plt.xlabel("Day of Year")
    plt.ylabel(col)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(f"diagnostic_plots/seasonal/{col}_seasonal.png", dpi=300)
    plt.close()

print("Seasonal plots saved to diagnostic_plots/seasonal/")

# ====================================
# FULL TIMESERIES DIAGNOSTIC PLOTS
# ====================================

print("Generating full timeseries plots...")
os.makedirs("diagnostic_plots/timeseries", exist_ok=True)

ts_cols = [
    "salinity",
    "temperature",
    "air_pressure",
    "wind_speed",
    "wind_direction",
    "wl_range",
    "residual",
    "river1_discharge",
    "river2_discharge"
]

for col in ts_cols:
    plt.figure(figsize=(14,5))
    plt.plot(df["datetime"], df[col], linewidth=0.8)
    plt.title(f"{col} Time Series")
    plt.xlabel("Date")
    plt.ylabel(col)
    plt.tight_layout()
    plt.savefig(f"diagnostic_plots/timeseries/{col}_timeseries.png", dpi=300)
    plt.close()

print("Timeseries plots saved to diagnostic_plots/timeseries/")

# ====================================
# FEATURE VARIANTS
# ====================================

feature_variants = {
    "univariate": ["salinity"],
    "bivariate": ["salinity", "river1_discharge", "river2_discharge"],
    "multivariate": [
        "temperature",
        "air_pressure",
        "wind_speed",
        "wind_direction",
        "wl_range",
        "residual",
        "river1_discharge",
        "river2_discharge",
        "salinity"
    ]
}

# ====================================
# PROCESS EACH VARIANT
# ====================================

for variant_name, feature_cols in feature_variants.items():
    print(f"\nProcessing variant: {variant_name}")

    X = df[feature_cols].values
    y = df["salinity"].values
    dates = df["datetime"].values

    # -------------------------------
    # SEQUENCE CREATION WITH GAP MASKING
    # -------------------------------
    X_seq = []
    y_seq = []
    date_seq = []

    for i in range(len(df) - LOOKBACK - HORIZON + 1):
        x_window = X[i:i+LOOKBACK]
        y_window = y[i+LOOKBACK:i+LOOKBACK+HORIZON]

        if np.isnan(x_window).any() or np.isnan(y_window).any():
            continue

        X_seq.append(x_window)
        y_seq.append(y_window)
        date_seq.append(dates[i+LOOKBACK])

    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)
    date_seq = np.array(date_seq)

    # ====================================
    # PLOT TIMESERIES ACTUALLY SEEN BY MODEL
    # AFTER WINDOWING AND GAP REMOVAL
    # ====================================

    os.makedirs(
        "diagnostic_plots/windowed_timeseries",
        exist_ok=True
    )

    # The model predicts:
    #
    # Input:
    #   t-29 ... t
    #
    # Target:
    #   t+1 ... t+14
    #
    # date_seq contains the date corresponding to t+1.
    # y_seq[:, 0] is therefore the observed value at t+1.
    #
    # Every point plotted below corresponds to a valid sequence
    # that passed the NaN filtering step.

    model_seen_dates = pd.to_datetime(date_seq)
    model_seen_values = y_seq[:, 0]

    plt.figure(figsize=(14, 5))

    plt.scatter(
        model_seen_dates,
        model_seen_values,
        linewidth=0.8,
        alpha=0.8,
        label="Salinity values used as forecast targets"
    )

    plt.xlabel("Date")
    plt.ylabel("Salinity (g/kg)")
    plt.title(
        f"Salinity Time Series Available to Model After Windowing - {variant_name}"
    )

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        f"diagnostic_plots/windowed_timeseries/"
        f"{variant_name}_model_seen_timeseries.png",
        dpi=300
    )

    plt.close()

    print(
        f"Model-visible timeseries plot saved for {variant_name}"
    )

    print(
        f"Number of valid forecast sequences: {len(date_seq)}"
    )

    print(
        f"First forecast target date: {model_seen_dates.min()}"
    )

    print(
        f"Last forecast target date: {model_seen_dates.max()}"
    )

    print("Total valid sequences:", X_seq.shape)

    dates_pd = pd.to_datetime(date_seq)

    train_end = pd.Timestamp("2018-12-31")
    val_end   = pd.Timestamp("2021-12-31")
    test_end  = pd.Timestamp("2024-12-31")

    train_mask = dates_pd <= train_end
    val_mask   = (dates_pd > train_end) & (dates_pd <= val_end)
    test_mask  = (dates_pd > val_end) & (dates_pd <= test_end)

    X_train = X_seq[train_mask]
    y_train = y_seq[train_mask]

    X_val = X_seq[val_mask]
    y_val = y_seq[val_mask]

    X_test = X_seq[test_mask]
    y_test = y_seq[test_mask]

    print("Train:", X_train.shape)
    print("Val:", X_val.shape)
    print("Test:", X_test.shape)

    # -------------------------------
    # SCALING
    # -------------------------------
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    # Scale X
    X_train_2d = X_train.reshape(-1, X_train.shape[2])
    x_scaler.fit(X_train_2d)

    def scale_X(X, scaler):
        shape = X.shape
        X_2d = X.reshape(-1, shape[2])
        X_scaled = scaler.transform(X_2d)
        return X_scaled.reshape(shape)

    X_train_scaled = scale_X(X_train, x_scaler)
    X_val_scaled   = scale_X(X_val, x_scaler)
    X_test_scaled  = scale_X(X_test, x_scaler)

    # Scale y
    y_scaler.fit(y_train.reshape(-1,1))

    def scale_y(y, scaler):
        shape = y.shape
        y_flat = y.reshape(-1,1)
        y_scaled = scaler.transform(y_flat)
        return y_scaled.reshape(shape)

    y_train_scaled = scale_y(y_train, y_scaler)
    y_val_scaled   = scale_y(y_val, y_scaler)
    y_test_scaled  = scale_y(y_test, y_scaler)

    # -------------------------------
    # SAVE SCALERS
    # -------------------------------
    scaler_file = f"{SCALER_FILE_BASE}_{variant_name}_penns_landing_updated_splits_2007_2024_LB_{LOOKBACK}_FC_{HORIZON}.npz"
    np.savez(
        scaler_file,
        X_mean=x_scaler.mean_,
        X_std=x_scaler.scale_,
        y_mean=y_scaler.mean_,
        y_std=y_scaler.scale_
    )

    # -------------------------------
    # SAVE DATASET
    # -------------------------------
    output_file = f"{OUTPUT_FILE_BASE}_{variant_name}.npz"
    np.savez(
        output_file,
        X_train=X_train_scaled,
        y_train=y_train_scaled,
        X_val=X_val_scaled,
        y_val=y_val_scaled,
        X_test=X_test_scaled,
        y_test=y_test_scaled,
        X_train_dates=date_seq[train_mask],
        X_val_dates=date_seq[val_mask],
        X_test_dates=date_seq[test_mask],
        full_dates=full_dates,
        full_y=full_y
    )

    print(f"Preprocessing complete for variant: {variant_name}")