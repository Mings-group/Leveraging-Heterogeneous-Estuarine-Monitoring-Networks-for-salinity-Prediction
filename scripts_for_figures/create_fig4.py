from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(".")

VARIANT = "multivariate"
LOOKBACK = 30
HORIZON = 14

TARGET_SITE = "reedy_island"
SOURCE_SITE = "penns_landing"

TIME_SERIES_HORIZON = 7

X_AXIS_START = pd.Timestamp("2022-01-01")
X_AXIS_END = pd.Timestamp("2025-01-01")

OUTPUT_DIR = Path("reedy_island_multisite_comparison_with_murder_kill_river_updated_wind_direction")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Colors (match reference figure)
OBSERVED_COLOR = "tab:blue"
PREDICTED_COLOR = "tab:red"
LOCAL_COLOR = "tab:blue"
TRANSFER_COLOR = "tab:orange"
ONE_HOT_COLOR = "tab:green"
NO_ID_COLOR = "tab:red"
DEGRADE_COLOR = "red"
IMPROVE_COLOR = "green"

# ------------------------------------------------------------
# STYLE (tune these to match the reference figure)
# ------------------------------------------------------------
FIGSIZE = (16, 10)

TITLE_FS = 17          # panel titles (bold)
LETTER_FS = 22         # panel letters (a), (b), (c), (d) (bold)
LETTER_OFFSET_PT = 62  # how far left of the axes the letter sits (points)
XTICK_ROTATION = 30    # date labels in (a), (b)
LABEL_FS = 14          # axis labels
TICK_FS = 12           # tick labels
LEGEND_FS = 11         # legends in (a), (b), (c)
LEGEND_FS_D = 10       # legend in (d) (five entries, so a bit smaller)

SCATTER_SIZE = 28      # dot size in (a), (b)  (matplotlib "s", area in pt^2)
LINE_WIDTH = 2.0       # lines in (c), (d)
MARKER_SIZE = 6        # markers in (c), (d)
ZERO_LINE_WIDTH = 1.5  # dashed zero line in (d)
GRID_ALPHA = 0.3

plt.rcParams["font.family"] = "sans-serif"


# ============================================================
# INPUT FILE PATHS
# ============================================================

# ------------------------------------------------------------
# LOCAL MODEL
# ------------------------------------------------------------
LOCAL_DIR = (
    BASE_DIR
    / f"../evaluation_scripts/auto_tuner_results_no_early_stoppage_{VARIANT}_"
      f"LB_{LOOKBACK}_FC_{HORIZON}_"
      "reedy_island_updated_wind_direction_salinity_2007_2024"
    / "predictions_csv"
)

LOCAL_RMSE_PATH = LOCAL_DIR / "rmse_per_split_horizon.csv"

# ------------------------------------------------------------
# FINE-TUNED MODEL: Penns Landing -> Reedy Island
# ------------------------------------------------------------
FINETUNED_DIR = (
    BASE_DIR
    / f"../finetuning_script/fine_tuning_results_{SOURCE_SITE}_to_{TARGET_SITE}_"
      f"{VARIANT}_LB_{LOOKBACK}_FC_{HORIZON}_updated_wind_direction"
    / "predictions_csv"
)

FINETUNED_PREDICTIONS_FILE = FINETUNED_DIR / "reedy_island_fine_tuned_predictions.csv"

# Preferred: the RMSE file saved by the fine-tuning script.
TRANSFER_RMSE_PATH = FINETUNED_DIR / "metrics_per_split_horizon.csv"

# Fallback (only used if the RMSE file above does not exist):
# RMSE is computed from the predictions CSV on the Test dates in this NPZ.
TARGET_DATA_FILE = (
    BASE_DIR
    / f"../preprocessing_scripts/salinity_lstm_data_updated_wind_direction_{TARGET_SITE}_"
      f"updated_splits_2007_2024_{VARIANT}.npz"
)

# ------------------------------------------------------------
# MULTISITE MODEL WITH ONE-HOT SITE ID
# ------------------------------------------------------------
ONE_HOT_DIR = (
    BASE_DIR
    / f"final_model_{VARIANT}_LB_30_FC_14_"
      "multisite_one_hot_with_murder_kill_river_updated_wind_direction"
    / TARGET_SITE
)

ONE_HOT_RMSE_PATH = ONE_HOT_DIR / "metrics" / "rmse_per_horizon.csv"
ONE_HOT_PREDICTION_PATH = ONE_HOT_DIR / "predictions" / "pred_vs_observed.csv"

# ------------------------------------------------------------
# MULTISITE MODEL WITHOUT SITE ID
# ------------------------------------------------------------
NO_ID_DIR = (
    BASE_DIR
    / f"final_model_{VARIANT}_LB_30_FC_14_"
      "multisite_no_site_id_with_murder_kill_river_updated_wind_direction"
    / TARGET_SITE
)

NO_ID_RMSE_PATH = NO_ID_DIR / "metrics" / "rmse_per_horizon.csv"
NO_ID_PREDICTION_PATH = NO_ID_DIR / "predictions" / "pred_vs_observed.csv"


# ============================================================
# CHECK INPUT FILES
# ============================================================

required = [
    LOCAL_RMSE_PATH,
    ONE_HOT_PREDICTION_PATH,
    ONE_HOT_RMSE_PATH,
    NO_ID_PREDICTION_PATH,
    NO_ID_RMSE_PATH,
]

# Transfer RMSE: either the metrics file, or predictions + NPZ for fallback
if TRANSFER_RMSE_PATH.is_file():
    pass
else:
    required += [FINETUNED_PREDICTIONS_FILE, TARGET_DATA_FILE]

for path in required:
    if not path.is_file():
        raise FileNotFoundError(f"\nRequired file not found:\n{path}")


# ============================================================
# LOADERS
# ============================================================

def load_test_predictions(path, site_name, horizon=7):

    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    # Same convention as the training script's Test time-series plots:
    # the observed series is always horizon 1 (site_true[:, 0]), and the
    # prediction is the chosen horizon (site_pred[:, i]) on the same rows.
    obs_col = "observed_1"
    pred_col = f"predicted_{horizon}"

    missing = [c for c in ["datetime", obs_col, pred_col, "split"]
               if c not in df.columns]
    if missing:
        raise ValueError(
            f"\nMissing columns in {path}:\n{missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    if "site" in df.columns:
        df["site"] = df["site"].astype(str).str.strip().str.lower()
        df = df[df["site"] == site_name.lower()].copy()

    df["split"] = df["split"].astype(str).str.strip().str.lower()
    df = df[df["split"] == "test"].copy()

    df = df.dropna(subset=["datetime", obs_col, pred_col])

    df = df[
        (df["datetime"] >= X_AXIS_START) & (df["datetime"] <= X_AXIS_END)
    ].copy()

    df = df.sort_values("datetime").reset_index(drop=True)

    if df.empty:
        raise ValueError(f"No Test observations remain for {site_name}: {path}")

    df = df.rename(columns={obs_col: "observed", pred_col: "predicted"})

    print(f"\n{site_name} ({path.parent.parent.parent.name})")
    print(f"  Test records: {len(df)}")
    print(f"  Date range:   {df['datetime'].min()} -> {df['datetime'].max()}")

    return df[["datetime", "observed", "predicted"]]


def load_rmse(path, test_only=True):
    """Handles Split/Horizon/RMSE in any capitalization; Split is optional."""

    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    horizon_col = next(
        (c for c in ["horizon", "forecast_horizon"] if c in df.columns), None
    )
    rmse_col = next(
        (c for c in ["rmse", "test_rmse"] if c in df.columns), None
    )

    if horizon_col is None or rmse_col is None:
        raise ValueError(
            f"Could not find Horizon/RMSE columns in {path}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    if test_only and "split" in df.columns:
        df["split"] = df["split"].astype(str).str.strip().str.lower()
        df = df[df["split"].isin(["test", "testing"])].copy()

    df = df.rename(columns={horizon_col: "Horizon", rmse_col: "RMSE"})
    df["Horizon"] = pd.to_numeric(df["Horizon"], errors="coerce")
    df["RMSE"] = pd.to_numeric(df["RMSE"], errors="coerce")
    df = df.dropna(subset=["Horizon", "RMSE"])

    return df[["Horizon", "RMSE"]].sort_values("Horizon")


def rmse_from_predictions(pred_path, npz_path):
    """Fallback: RMSE per horizon from a fine-tuned predictions CSV,
    restricted to the Test dates stored in the prepared NPZ file."""

    df = pd.read_csv(pred_path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    if "split" in df.columns:
        df = df[df["split"].astype(str).str.strip().str.lower()
                .isin(["test", "testing"])]
    else:
        data = np.load(npz_path, allow_pickle=False)
        test_dates = pd.to_datetime(data["X_test_dates"])
        df = df[df["datetime"].isin(set(test_dates))]

    rows = []
    for k in range(1, HORIZON + 1):
        sub = df[["datetime", f"observed_{k}", f"predicted_{k}"]].dropna()
        err = sub[f"predicted_{k}"] - sub[f"observed_{k}"]
        rows.append({"Horizon": k, "RMSE": float(np.sqrt((err ** 2).mean()))})

    print(f"\nTransfer RMSE computed from predictions ({len(df)} Test rows).")
    return pd.DataFrame(rows)


# ============================================================
# LOAD DATA
# ============================================================

one_hot_df = load_test_predictions(
    ONE_HOT_PREDICTION_PATH, TARGET_SITE, TIME_SERIES_HORIZON
)
no_id_df = load_test_predictions(
    NO_ID_PREDICTION_PATH, TARGET_SITE, TIME_SERIES_HORIZON
)

local_rmse = load_rmse(LOCAL_RMSE_PATH)
if TRANSFER_RMSE_PATH.is_file():
    transfer_rmse = load_rmse(TRANSFER_RMSE_PATH)
else:
    transfer_rmse = rmse_from_predictions(
        FINETUNED_PREDICTIONS_FILE, TARGET_DATA_FILE
    )
one_hot_rmse = load_rmse(ONE_HOT_RMSE_PATH)
no_id_rmse = load_rmse(NO_ID_RMSE_PATH)

expected = set(range(1, HORIZON + 1))
for name, d in [("Local", local_rmse), ("Transfer", transfer_rmse),
                ("One-hot", one_hot_rmse), ("No-ID", no_id_rmse)]:
    miss = expected - set(d["Horizon"].astype(int))
    if miss:
        raise ValueError(f"{name} RMSE data is missing horizons: {sorted(miss)}")

rmse = pd.DataFrame({"Horizon": np.arange(1, HORIZON + 1)})
for label, d in [("Local", local_rmse), ("Transfer", transfer_rmse),
                 ("One_Hot", one_hot_rmse), ("No_ID", no_id_rmse)]:
    rmse = rmse.merge(d.rename(columns={"RMSE": label}), on="Horizon", how="left")

if rmse.isna().any().any():
    raise ValueError("Missing RMSE values after aligning horizons.")

rmse["One_Hot_Change_Percent"] = (rmse["One_Hot"] - rmse["Local"]) / rmse["Local"] * 100
rmse["No_ID_Change_Percent"] = (rmse["No_ID"] - rmse["Local"]) / rmse["Local"] * 100

rmse.to_csv(OUTPUT_DIR / "reedy_island_rmse_comparison.csv", index=False)


# ============================================================
# FIGURE
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=FIGSIZE)
ax1, ax2 = axes[0]
ax3, ax4 = axes[1]


# ---------------- Panels (a) and (b) ----------------

def set_panel_title(ax, letter, title):
    """Centered bold title; the (a)/(b)/(c)/(d) letter sits in the top-left,
    outside the axes, on the same baseline as the title."""

    title_pad = plt.rcParams["axes.titlepad"]

    ax.set_title(title, fontsize=TITLE_FS, fontweight="bold", pad=title_pad)

    ax.annotate(
        f"({letter})",
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(-LETTER_OFFSET_PT, title_pad),
        textcoords="offset points",
        ha="right",
        va="baseline",
        fontsize=LETTER_FS,
        fontweight="bold",
        annotation_clip=False,
    )


def plot_timeseries(ax, df, letter, title):

    ax.scatter(df["datetime"], df["observed"], color=OBSERVED_COLOR,
               s=SCATTER_SIZE, label="Observed", zorder=3)
    ax.scatter(df["datetime"], df["predicted"], color=PREDICTED_COLOR,
               s=SCATTER_SIZE, label=f"Predicted {TIME_SERIES_HORIZON}", zorder=3)

    set_panel_title(ax, letter, title)
    ax.set_xlabel("Date", fontsize=LABEL_FS)
    ax.set_ylabel("Salinity (g/kg)", fontsize=LABEL_FS)

    # X axis: Jan / May / Sep -> 2022-01, 2022-05, 2022-09, 2023-01, ...
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 5, 9]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    #ax.set_xlim(X_AXIS_START, X_AXIS_END)

    # Y axis: pinned so tick count never changes with font size
    ax.set_ylim(0, 12)
    ax.set_yticks(np.arange(0, 12.1, 2))

    ax.tick_params(axis="both", labelsize=TICK_FS)
    plt.setp(ax.get_xticklabels(), rotation=XTICK_ROTATION, ha="right")
    ax.legend(loc="upper left", fontsize=LEGEND_FS)
    ax.grid(True, alpha=GRID_ALPHA)


plot_timeseries(
    ax1, one_hot_df, "a",
    f"Multisite model with station ID ({TIME_SERIES_HORIZON}-day forecast)",
)
plot_timeseries(
    ax2, no_id_df, "b",
    f"Multisite model without station ID ({TIME_SERIES_HORIZON}-day forecast)",
)


# ---------------- Panel (c) ----------------

h = rmse["Horizon"]

ax3.plot(h, rmse["Local"], marker="o", color=LOCAL_COLOR,
         linewidth=LINE_WIDTH, markersize=MARKER_SIZE, label="Local Reedy Island")
ax3.plot(h, rmse["Transfer"], marker="o", color=TRANSFER_COLOR,
         linewidth=LINE_WIDTH, markersize=MARKER_SIZE, label="Transfer Model")
ax3.plot(h, rmse["One_Hot"], marker="o", color=ONE_HOT_COLOR,
         linewidth=LINE_WIDTH, markersize=MARKER_SIZE,
         label="Multisite \u2014 One-Hot Site ID")
ax3.plot(h, rmse["No_ID"], marker="o", color=NO_ID_COLOR,
         linewidth=LINE_WIDTH, markersize=MARKER_SIZE,
         label="Multisite \u2014 without Site ID")

set_panel_title(ax3, "c", "RMSE comparison across forecast horizons")
ax3.set_xlabel("Forecast Horizon", fontsize=LABEL_FS)
ax3.set_ylabel("RMSE (g/kg)", fontsize=LABEL_FS)
ax3.set_xticks(np.arange(1, HORIZON + 1))
ax3.yaxis.set_major_locator(MultipleLocator(0.2))
ax3.tick_params(axis="both", labelsize=TICK_FS)
ax3.grid(True, alpha=GRID_ALPHA)
ax3.legend(loc="upper left", fontsize=LEGEND_FS)


# ---------------- Panel (d) ----------------

""" def plot_signed_line(ax, x, y, linestyle, marker):
    Red where RMSE got worse (>0), green where it improved (<0).
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    for i in range(len(x) - 1):
        seg_color = DEGRADE_COLOR if (y[i] + y[i + 1]) / 2 >= 0 else IMPROVE_COLOR
        ax.plot(x[i:i + 2], y[i:i + 2], color=seg_color,
                linestyle=linestyle, linewidth=LINE_WIDTH, zorder=3)

    for xi, yi in zip(x, y):
        ax.plot(xi, yi, marker=marker, linestyle="none",
                color=DEGRADE_COLOR if yi >= 0 else IMPROVE_COLOR,
                markersize=MARKER_SIZE, zorder=4) """


def plot_signed_line(ax, x, y, color, linestyle, marker):
    """Use consistent model colors across RMSE and degradation plots."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # Connect all points using the model's assigned color
    ax.plot(
        x, y,
        color=color,
        linestyle=linestyle,
        linewidth=LINE_WIDTH,
        zorder=3
    )

    # Plot markers using the same model color
    ax.plot(
        x, y,
        marker=marker,
        linestyle="none",
        color=color,
        markersize=MARKER_SIZE,
        zorder=4
    )


one_hot_change = rmse["One_Hot_Change_Percent"].to_numpy()
no_id_change = rmse["No_ID_Change_Percent"].to_numpy()

all_vals = np.concatenate([one_hot_change, no_id_change])
y_top = max(all_vals.max() * 1.08, 1)
y_bottom = min(all_vals.min() - 1.0, -5)

ax4.axhspan(0, y_top, color="red", alpha=0.08, zorder=0)
ax4.axhspan(y_bottom, 0, color="green", alpha=0.08, zorder=0)
ax4.axhline(0, color="black", linestyle="--",
            linewidth=ZERO_LINE_WIDTH, zorder=2)

#plot_signed_line(ax4, h, one_hot_change, linestyle="-", marker="o")
#plot_signed_line(ax4, h, no_id_change, linestyle="--", marker="s")

plot_signed_line(
    ax4, h, one_hot_change,
    color=ONE_HOT_COLOR,
    linestyle="-",
    marker="o"
)

plot_signed_line(
    ax4, h, no_id_change,
    color=NO_ID_COLOR,
    linestyle="--",
    marker="o"
)

ax4.set_ylim(y_bottom, y_top)

legend_handles = [
    Line2D(
        [0], [0],
        color=ONE_HOT_COLOR,
        marker="o",
        linestyle="-",
        markersize=MARKER_SIZE,
        linewidth=LINE_WIDTH,
        label="Multisite One Hot Site ID"
    ),
    Line2D(
        [0], [0],
        color=NO_ID_COLOR,
        marker="s",
        linestyle="--",
        markersize=MARKER_SIZE,
        linewidth=LINE_WIDTH,
        label="Multisite without Site ID"
    ),
    Line2D(
        [0], [0],
        color="black",
        linestyle="--",
        linewidth=0.8,
        label="No Difference (0%)"
    ),
]

set_panel_title(ax4, "d", "RMSE change relative to local model")
ax4.set_xlabel("Forecast Horizon", fontsize=LABEL_FS)
ax4.set_ylabel("RMSE Change Relative to Local Model (%)", fontsize=LABEL_FS)
ax4.set_xticks(np.arange(1, HORIZON + 1))
ax4.tick_params(axis="both", labelsize=TICK_FS)
ax4.grid(True, alpha=GRID_ALPHA)
ax4.legend(handles=legend_handles, loc="upper right", fontsize=LEGEND_FS_D)


# ============================================================
# SAVE
# ============================================================

fig.tight_layout()

figure_path = OUTPUT_DIR / "reedy_island_multisite_comparison.png"
fig.savefig(figure_path, dpi=300, bbox_inches="tight")
fig.savefig(figure_path.with_suffix(".pdf"), bbox_inches="tight")
plt.show()

print(f"\nFigure saved to: {figure_path}")
print("\nRMSE comparison:")
print(rmse.to_string(index=False))