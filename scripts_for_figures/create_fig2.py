import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(".")

VARIANT = "multivariate"
LOOKBACK = 30
HORIZON = 14

TARGET_SITE = "pennypack"
SOURCE_SITE = "penns_landing"

# Test prediction files
LOCAL_DIR = (
    BASE_DIR
    / f"../evaluation_scripts/auto_tuner_results_no_early_stoppage_{VARIANT}_"
      f"LB_{LOOKBACK}_FC_{HORIZON}_{TARGET_SITE}_"
      f"updated_wind_direction_salinity_2007_2024"
    / "predictions_csv"
)

FINETUNED_DIR = (
    BASE_DIR
    / f"../finetuning_script/fine_tuning_results_{SOURCE_SITE}_to_{TARGET_SITE}_"
      f"{VARIANT}_LB_{LOOKBACK}_FC_{HORIZON}_updated_wind_direction"
    / "predictions_csv"
)

LOCAL_PREDICTIONS_FILE = LOCAL_DIR / "pred_vs_observed.csv"

FINETUNED_PREDICTIONS_FILE = (
    FINETUNED_DIR / f"{TARGET_SITE}_fine_tuned_predictions.csv"
)

# RMSE files
LOCAL_RMSE_FILE = LOCAL_DIR / "rmse_per_split_horizon.csv"

FINETUNED_RMSE_FILE = (
    FINETUNED_DIR / "metrics_per_split_horizon.csv"
)

# Prepared Pennypack dataset.
# Used to identify Test dates if a prediction CSV does not contain
# an explicit Split column.
TARGET_DATA_FILE = (
    BASE_DIR
    / f"../preprocessing_scripts/salinity_lstm_data_updated_wind_direction_{TARGET_SITE}_"
      f"updated_splits_2007_2024_{VARIANT}.npz"
)

OUTPUT_DIR = (
    BASE_DIR
    / "pennypack_local_vs_penns_landing_transfer_comparison_updated_wind_direction"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Forecast horizon displayed in the time-series panels
TIMESERIES_HORIZON = 7

# Plot styling
OBSERVED_COLOR = "tab:blue"
LOCAL_COLOR = "red"
TRANSFER_COLOR = "red"

plt.rcParams["font.family"] = "serif"


# ============================================================
# CHECK INPUT FILES
# ============================================================

required_files = [
    LOCAL_PREDICTIONS_FILE,
    FINETUNED_PREDICTIONS_FILE,
    LOCAL_RMSE_FILE,
    FINETUNED_RMSE_FILE,
    TARGET_DATA_FILE,
]

for file_path in required_files:

    if not file_path.exists():
        raise FileNotFoundError(
            f"\nRequired file not found:\n{file_path}"
        )


# ============================================================
# LOAD PENNYPACK TEST DATES
# ============================================================

data = np.load(TARGET_DATA_FILE, allow_pickle=False)

if "X_test_dates" not in data.files:
    raise KeyError(
        "X_test_dates was not found in the Pennypack NPZ file."
    )

test_dates = pd.to_datetime(data["X_test_dates"])

test_date_set = set(test_dates)


# ============================================================
# LOAD AND FILTER TEST PREDICTIONS
# ============================================================

def load_test_predictions(csv_path, model_name):

    df = pd.read_csv(csv_path)

    # Standardize column names
    df.columns = [
        str(col).strip().lower()
        for col in df.columns
    ]

    if "datetime" not in df.columns:
        raise ValueError(
            f"'datetime' column not found in {csv_path}.\n"
            f"Found columns: {list(df.columns)}"
        )

    required_columns = [
        "observed_1",
        f"predicted_{TIMESERIES_HORIZON}",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"\nMissing prediction columns for {model_name}:\n"
            f"{missing}\n"
            f"File: {csv_path}\n"
            f"Available columns: {list(df.columns)}"
        )

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        errors="coerce"
    )

    df = df.dropna(subset=["datetime"]).copy()

    # --------------------------------------------------------
    # Select the held-out Test split
    # --------------------------------------------------------

    if "split" in df.columns:

        df["split"] = (
            df["split"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        df = df[
            df["split"].isin(["test", "testing"])
        ].copy()

    else:

        # The fine-tuning prediction CSV shown in the reference
        # script does not save a Split column. Use the exact
        # X_test_dates from the prepared Pennypack dataset.
        df = df[
            df["datetime"].isin(test_date_set)
        ].copy()

    # --------------------------------------------------------
    # Keep the columns needed for the time-series plots
    # --------------------------------------------------------

    df = df[
        [
            "datetime",
            "observed_1",
            f"predicted_{TIMESERIES_HORIZON}",
        ]
    ].copy()

    df["observed_1"] = pd.to_numeric(
        df["observed_1"],
        errors="coerce"
    )

    prediction_column = f"predicted_{TIMESERIES_HORIZON}"

    df[prediction_column] = pd.to_numeric(
        df[prediction_column],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "datetime",
            "observed_1",
            prediction_column,
        ]
    )

    df = df.sort_values("datetime").reset_index(drop=True)

    if df.empty:
        raise ValueError(
            f"No usable Test predictions found for {model_name}.\n"
            f"File: {csv_path}"
        )

    if df["datetime"].duplicated().any():
        raise ValueError(
            f"Duplicate dates found in {model_name} Test predictions."
        )

    print(f"\n{model_name} Test predictions:")
    print(f"Number of samples: {len(df)}")
    print(f"First date: {df['datetime'].min()}")
    print(f"Last date:  {df['datetime'].max()}")

    return df


local_predictions = load_test_predictions(
    LOCAL_PREDICTIONS_FILE,
    "Pennypack local model",
)

transfer_predictions = load_test_predictions(
    FINETUNED_PREDICTIONS_FILE,
    "Penns Landing to Pennypack transfer model",
)


# ============================================================
# MATCH THE TWO MODELS BY DATE
# ============================================================

# Keep the local model's observed values as the reference.
# The transfer model should be predicting the same Pennypack
# Test observations.

comparison = pd.merge(
    local_predictions[
        [
            "datetime",
            "observed_1",
            f"predicted_{TIMESERIES_HORIZON}",
        ]
    ].rename(
        columns={
            "observed_1": "observed_local",
            f"predicted_{TIMESERIES_HORIZON}": "predicted_local",
        }
    ),

    transfer_predictions[
        [
            "datetime",
            "observed_1",
            f"predicted_{TIMESERIES_HORIZON}",
        ]
    ].rename(
        columns={
            "observed_1": "observed_transfer",
            f"predicted_{TIMESERIES_HORIZON}": "predicted_transfer",
        }
    ),

    on="datetime",
    how="inner",
    validate="one_to_one",
)

comparison = comparison.sort_values(
    "datetime"
).reset_index(drop=True)

if comparison.empty:
    raise ValueError(
        "The local and transfer Test predictions have no matching dates."
    )

# Confirm that both prediction files contain the same observed
# Pennypack values for the matching dates.
if not np.allclose(
    comparison["observed_local"],
    comparison["observed_transfer"],
    rtol=1e-5,
    atol=1e-7,
):
    raise ValueError(
        "The observed Pennypack values differ between the local "
        "and transfer prediction files. Check that both files "
        "use the same target data and scaling."
    )

print("\nMatched Test predictions:")
print(f"Number of matching dates: {len(comparison)}")
print(f"First date: {comparison['datetime'].min()}")
print(f"Last date:  {comparison['datetime'].max()}")


# ============================================================
# LOAD TEST RMSE BY FORECAST HORIZON
# ============================================================

def load_test_rmse(csv_path, model_name):

    df = pd.read_csv(csv_path)

    df.columns = [
        str(col).strip().lower()
        for col in df.columns
    ]

    required_columns = {
        "split",
        "horizon",
        "rmse",
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"\nUnexpected RMSE file format for {model_name}:\n"
            f"{csv_path}\n"
            f"Required columns: {required_columns}\n"
            f"Found columns: {list(df.columns)}"
        )

    df["split"] = (
        df["split"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["horizon"] = pd.to_numeric(
        df["horizon"],
        errors="coerce"
    )

    df["rmse"] = pd.to_numeric(
        df["rmse"],
        errors="coerce"
    )

    # Held-out Test split only
    df = df[
        df["split"].isin(["test", "testing"])
    ].copy()

    df = df.dropna(
        subset=["horizon", "rmse"]
    )

    df = df[
        df["horizon"].isin(range(1, HORIZON + 1))
    ].copy()

    if df.empty:
        raise ValueError(
            f"No Test RMSE values found for {model_name}."
        )

    if df["horizon"].duplicated().any():
        raise ValueError(
            f"Duplicate Test RMSE horizons found for {model_name}."
        )

    df = df.sort_values("horizon").reset_index(drop=True)

    if len(df) != HORIZON:
        raise ValueError(
            f"{model_name} contains {len(df)} Test RMSE horizons; "
            f"expected {HORIZON}."
        )

    return df[["horizon", "rmse"]]


local_rmse = load_test_rmse(
    LOCAL_RMSE_FILE,
    "Pennypack local model",
)

transfer_rmse = load_test_rmse(
    FINETUNED_RMSE_FILE,
    "Penns Landing to Pennypack transfer model",
)

rmse_comparison = pd.merge(
    local_rmse.rename(
        columns={"rmse": "local_rmse"}
    ),

    transfer_rmse.rename(
        columns={"rmse": "transfer_rmse"}
    ),

    on="horizon",
    how="inner",
    validate="one_to_one",
)

rmse_comparison = rmse_comparison.sort_values(
    "horizon"
).reset_index(drop=True)

if len(rmse_comparison) != HORIZON:
    raise ValueError(
        "The local and transfer RMSE files do not contain "
        "matching values for all 14 forecast horizons."
    )


# ============================================================
# CREATE THREE-PANEL FIGURE
# ============================================================

fig, axes = plt.subplots(
    nrows=3,
    ncols=1,
    figsize=(9, 8.5),
    gridspec_kw={
        "height_ratios": [1, 1, 1.15]
    },
)

ax1, ax2, ax3 = axes


# ============================================================
# PANEL (a): LOCAL PENNYPACK MODEL
# ============================================================

ax1.scatter(
    comparison["datetime"],
    comparison["observed_local"],
    color=OBSERVED_COLOR,
    s=10,
    label="Observed (Test)",
    zorder=3,
)

ax1.scatter(
    comparison["datetime"],
    comparison["predicted_local"],
    color=LOCAL_COLOR,
    s=10,
    label=f"Predicted ({TIMESERIES_HORIZON}-day)",
    zorder=3,
)

ax1.set_title(
    "(a) Local model at Pennypack "
    f"({TIMESERIES_HORIZON}-day forecast)",
    loc="left",
    fontsize=12,
    fontweight="bold",
)

ax1.set_ylabel(
    "Salinity (g/kg)",
    fontsize=14,
)

ax1.legend(
    loc="upper left",
    fontsize=8,
    frameon=True,
)

ax1.grid(
    True,
    linestyle="-",
    linewidth=0.4,
    alpha=0.3,
)


# ============================================================
# PANEL (b): PENNS LANDING -> PENNYPACK TRANSFER MODEL
# ============================================================

ax2.scatter(
    comparison["datetime"],
    comparison["observed_local"],
    color=OBSERVED_COLOR,
    s=10,
    label="Observed (Test)",
    zorder=3,
)

ax2.scatter(
    comparison["datetime"],
    comparison["predicted_transfer"],
    color=TRANSFER_COLOR,
    s=10,
    label=f"Predicted ({TIMESERIES_HORIZON}-day)",
    zorder=3,
)

ax2.set_title(
    "(b) Transfer model from Penns Landing "
    f"({TIMESERIES_HORIZON}-day forecast)",
    loc="left",
    fontsize=12,
    fontweight="bold",
)

ax2.set_ylabel(
    "Salinity (g/kg)",
    fontsize=14,
)

ax2.legend(
    loc="upper left",
    fontsize=8,
    frameon=True,
)

ax2.grid(
    True,
    linestyle="-",
    linewidth=0.4,
    alpha=0.3,
)


# ============================================================
# FORMAT TIME-SERIES X-AXES
# ============================================================

for ax in [ax1, ax2]:

    ax.set_xlabel(
        "Date",
        fontsize=14,
    )

    ax.xaxis.set_major_locator(
        mdates.MonthLocator(interval=2)
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%Y-%m")
    )

    ax.tick_params(
        axis="both",
        labelsize=12,
    )

    #ax.set_xlim(
    #    comparison["datetime"].min(),
    #    comparison["datetime"].max(),
    #)


#format y-axis
# Panel (a): 0.06 to 0.16
ax1.set_yticks(np.arange(0.06, 0.161, 0.02))

# Panel (b): 0.06 to 0.14
ax2.set_yticks(np.arange(0.06, 0.141, 0.02))

for ax in [ax1, ax2]:
    ax.tick_params(axis="both", labelsize=14)

# ============================================================
# PANEL (c): RMSE ACROSS FORECAST HORIZONS
# ============================================================

ax3.plot(
    rmse_comparison["horizon"],
    rmse_comparison["local_rmse"],
    color="tab:blue",
    marker="o",
    markersize=6,
    linewidth=2,
    label="Local Model (Pennypack)",
)

ax3.plot(
    rmse_comparison["horizon"],
    rmse_comparison["transfer_rmse"],
    color="tab:orange",
    marker="o",
    markersize=6,
    linewidth=2,
    label="Transfer Model (Penns Landing)",
)

ax3.set_title(
    "(c) Prediction error across forecast horizons",
    loc="left",
    fontsize=12,
    fontweight="bold",
)

ax3.set_xlabel(
    "Forecast Horizon (days)",
    fontsize=14,
)

ax3.set_ylabel(
    "RMSE (g/kg)",
    fontsize=14,
)

ax3.set_xticks(
    range(1, HORIZON + 1),
)

ax3.tick_params(
    axis="both",
    labelsize=12,
)

ax3.legend(
    loc="upper left",
    fontsize=8,
    frameon=True,
)

ax3.grid(
    True,
    linestyle="-",
    linewidth=0.4,
    alpha=0.3,
)

ax3.set_yticks(np.arange(0, 0.0301, 0.005))
ax3.tick_params(axis="both", labelsize=14)


# ============================================================
# FINAL FIGURE FORMATTING
# ============================================================

fig.tight_layout(
    h_pad=1.5,
    pad=2.0
)


# ============================================================
# SAVE FIGURE
# ============================================================

png_path = (
    OUTPUT_DIR
    / "pennypack_local_vs_penns_landing_transfer.png"
)

pdf_path = (
    OUTPUT_DIR
    / "pennypack_local_vs_penns_landing_transfer.pdf"
)

fig.savefig(
    png_path,
    dpi=600,
    bbox_inches="tight",
)

fig.savefig(
    pdf_path,
    bbox_inches="tight",
)


# ============================================================
# SAVE COMPARISON DATA
# ============================================================

timeseries_csv = (
    OUTPUT_DIR
    / "pennypack_test_timeseries_comparison.csv"
)

comparison.to_csv(
    timeseries_csv,
    index=False,
)

rmse_csv = (
    OUTPUT_DIR
    / "pennypack_test_rmse_comparison.csv"
)

rmse_comparison.to_csv(
    rmse_csv,
    index=False,
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

plt.show()

print("\n" + "=" * 70)
print("PENNYPACK LOCAL VS TRANSFER COMPARISON COMPLETE")
print("=" * 70)

print("\nTest RMSE comparison:")
print(
    rmse_comparison.to_string(index=False)
)

print("\nFiles saved:")
print(png_path)
print(pdf_path)
print(timeseries_csv)
print(rmse_csv)