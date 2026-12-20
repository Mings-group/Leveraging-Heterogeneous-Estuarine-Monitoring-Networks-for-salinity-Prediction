
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(".")

OUTPUT_DIR = BASE_DIR / "local_vs_finetuned_rmse_comparison_penns_landing_source_transfer_updated_wind_direction"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VARIANT = "multivariate"
LOOKBACK = 30
HORIZON = 14

SOURCE_SITE = "penns_landing"

# Target site folder names and display titles
SITES = [
    ("pennypack", "Pennypack"),
    ("schulykill_river", "Schuylkill River"),
    #("penns_landing", "Penns Landing"),
    ("fort_mifflin", "Fort Mifflin"),
    ("chester", "Chester"),
    ("reedy_island", "Reedy_Island"),
    ("murder_kill_river", "Murderkill River"),
]

# Plot styling
LOCAL_COLOR = "tab:blue"
FINETUNED_COLOR = "tab:orange"

HORIZONS = range(1, HORIZON + 1)


# ============================================================
# LOAD TEST RMSE
# ============================================================

def load_test_rmse(csv_path, site_title, model_name):

    if not csv_path.exists():
        raise FileNotFoundError(
            f"\nMissing {model_name} results for {site_title}:\n"
            f"{csv_path}\n"
        )

    df = pd.read_csv(csv_path)

    # Standardize column names
    df.columns = [
        str(col).strip().lower()
        for col in df.columns
    ]

    required_columns = {"split", "horizon", "rmse"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"\nUnexpected columns in:\n{csv_path}\n"
            f"Required columns: Split, Horizon, RMSE\n"
            f"Found columns: {list(df.columns)}"
        )

    df = df[["split", "horizon", "rmse"]].copy()

    df["split"] = (
        df["split"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["horizon"] = pd.to_numeric(
        df["horizon"], errors="coerce"
    )

    df["rmse"] = pd.to_numeric(
        df["rmse"], errors="coerce"
    )

    # Use only the held-out Test split
    df = df[df["split"].isin(["test", "testing"])].copy()

    df = df.dropna(subset=["horizon", "rmse"])

    # Restrict to forecast horizons 1 through 14
    df = df[df["horizon"].isin(HORIZONS)]

    if df.empty:
        raise ValueError(
            f"No usable Test RMSE values for {site_title} "
            f"({model_name}) in:\n{csv_path}"
        )

    # Ensure there is one RMSE value per forecast horizon
    if df["horizon"].duplicated().any():
        duplicates = df.loc[
            df["horizon"].duplicated(keep=False),
            "horizon",
        ].tolist()

        raise ValueError(
            f"Duplicate Test RMSE horizons for {site_title} "
            f"({model_name}): {duplicates}\n"
            "Check the CSV before plotting; values will not "
            "be averaged automatically."
        )

    return df.sort_values("horizon")


# ============================================================
# CREATE 2 x 3 SUBPLOT FIGURE
# ============================================================

fig, axes = plt.subplots(
    nrows=2,
    ncols=3,
    figsize=(15, 9),
)

axes = axes.flatten()

for panel_index, (ax, site_info) in enumerate(
    zip(axes, SITES)
):

    site_name, site_title = site_info

    # --------------------------------------------------------
    # LOCAL MODEL PATH
    # --------------------------------------------------------

    local_folder = (
        f"../evulation_scripts/auto_tuner_results_no_early_stoppage_"
        f"{VARIANT}_LB_{LOOKBACK}_FC_{HORIZON}_"
        f"{site_name}_updated_wind_direction_salinity_2007_2024"
    )

    local_csv = (
        BASE_DIR
        / local_folder
        / "predictions_csv"
        / "rmse_per_split_horizon.csv"
    )

    # --------------------------------------------------------
    # FINE-TUNED MODEL PATH
    # --------------------------------------------------------

    finetuned_folder = (
        f"../finetuning_script/fine_tuning_results_{SOURCE_SITE}_to_{site_name}_"
        f"{VARIANT}_LB_{LOOKBACK}_FC_{HORIZON}_updated_wind_direction"
    )

    finetuned_csv = (
        BASE_DIR
        / finetuned_folder
        / "predictions_csv"
        / "metrics_per_split_horizon.csv"
    )

    # --------------------------------------------------------
    # LOAD TEST RMSE FOR BOTH MODELS
    # --------------------------------------------------------

    local_df = load_test_rmse(
        local_csv,
        site_title,
        "Local model",
    )

    finetuned_df = load_test_rmse(
        finetuned_csv,
        site_title,
        "Fine-tuned model",
    )

    # --------------------------------------------------------
    # PLOT LOCAL MODEL
    # --------------------------------------------------------

    ax.plot(
        local_df["horizon"],
        local_df["rmse"],
        color=LOCAL_COLOR,
        marker="o",
        markersize=5,
        linewidth=2,
        label="Local Model",
    )

    # --------------------------------------------------------
    # PLOT FINE-TUNED MODEL
    # --------------------------------------------------------

    ax.plot(
        finetuned_df["horizon"],
        finetuned_df["rmse"],
        color=FINETUNED_COLOR,
        marker="o",
        markersize=5,
        linewidth=2,
        label="Fine-tuned Model",
    )

    # --------------------------------------------------------
    # PANEL FORMATTING
    # --------------------------------------------------------

    panel_letter = chr(ord("a") + panel_index)

    ax.set_title(
        f"({panel_letter}) {site_title}",
        loc="left",
        fontsize=16,
        fontweight="bold",
    )

    ax.set_xlabel(
        "Forecast Horizon",
        fontsize=12,
    )

    ax.set_ylabel(
        "RMSE (g/kg)",
        fontsize=12,
    )

    ax.set_xticks(list(HORIZONS))

    ax.tick_params(
        axis="both",
        labelsize=12,
        pad=4
    )

    ax.grid(
        True,
        linestyle="-",
        linewidth=0.4,
        alpha=0.35,
    )


# ============================================================
# SHARED TITLE AND LEGEND
# ============================================================

fig.suptitle(
    "Local versus fine-tuning RMSE "
    "(source: Reedy Island)",
    fontsize=12,
    fontweight="bold",
    y=0.98,
)

# Shared legend: no repeated legends inside the panels
handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=2,
    fontsize=14,
    frameon=True,
    edgecolor="black",
    bbox_to_anchor=(0.5, 0.015),
    handlelength=2.0,
    columnspacing=2.0,
)

# Reserve room for the title and shared legend
fig.tight_layout(
    rect=[0, 0.08, 1, 0.93],
    w_pad=1.5,
    h_pad=1.5,
)


# ============================================================
# SAVE FIGURES
# ============================================================

png_path = (
    OUTPUT_DIR / "local_vs_finetuned_rmse_comparison.png"
)

pdf_path = (
    OUTPUT_DIR / "local_vs_finetuned_rmse_comparison.pdf"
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

plt.show()

print("\nFigures saved successfully:")
print(png_path)
print(pdf_path)



# ============================================================
# SECOND FIGURE: TRANSFER DEGRADATION / IMPROVEMENT
# Source model: Reedy Island
# ============================================================

from matplotlib.lines import Line2D

TRANSFER_OUTPUT_DIR = (
    BASE_DIR / "transfer_degradation_comparison_penns_landing_source_model_updated_wind_direction"
)
TRANSFER_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

fig2, axes2 = plt.subplots(
    nrows=2,
    ncols=3,
    figsize=(15, 8.5),
)

axes2 = axes2.flatten()

for panel_index, (ax, site_info) in enumerate(
    zip(axes2, SITES)
):

    site_name, site_title = site_info

    # --------------------------------------------------------
    # LOCAL MODEL FILE
    # --------------------------------------------------------

    local_folder = (
        f"../evaluation_scripts/auto_tuner_results_no_early_stoppage_"
        f"{VARIANT}_LB_{LOOKBACK}_FC_{HORIZON}_"
        f"{site_name}_updated_wind_direction_salinity_2007_2024"
    )

    local_csv = (
        BASE_DIR
        / local_folder
        / "predictions_csv"
        / "rmse_per_split_horizon.csv"
    )

    # --------------------------------------------------------
    # FINE-TUNED MODEL FILE
    # Reedy Island -> target site
    # --------------------------------------------------------

    finetuned_folder = (
        f"../finetuning_script/fine_tuning_results_{SOURCE_SITE}_to_{site_name}_"
        f"{VARIANT}_LB_{LOOKBACK}_FC_{HORIZON}_updated_wind_direction"
    )

    finetuned_csv = (
        BASE_DIR
        / finetuned_folder
        / "predictions_csv"
        / "metrics_per_split_horizon.csv"
    )

    # --------------------------------------------------------
    # LOAD TEST RMSE
    # --------------------------------------------------------

    local_df = load_test_rmse(
        local_csv,
        site_title,
        "Local model",
    )

    finetuned_df = load_test_rmse(
        finetuned_csv,
        site_title,
        "Fine-tuned model",
    )

    # Match the two models by forecast horizon
    comparison = pd.merge(
        local_df[["horizon", "rmse"]].rename(
            columns={"rmse": "local_rmse"}
        ),
        finetuned_df[["horizon", "rmse"]].rename(
            columns={"rmse": "finetuned_rmse"}
        ),
        on="horizon",
        how="inner",
        validate="one_to_one",
    ).sort_values("horizon")

    # Avoid division by zero or invalid baseline RMSE
    comparison = comparison[
        np.isfinite(comparison["local_rmse"])
        & np.isfinite(comparison["finetuned_rmse"])
        & (comparison["local_rmse"] > 0)
    ].copy()

    if comparison.empty:
        raise ValueError(
            f"No matching valid RMSE horizons for {site_title}."
        )

    # --------------------------------------------------------
    # CALCULATE TRANSFER DEGRADATION
    # --------------------------------------------------------

    comparison["transfer_degradation_pct"] = (
        (
            comparison["finetuned_rmse"]
            - comparison["local_rmse"]
        )
        / comparison["local_rmse"]
    ) * 100.0

    horizons = comparison["horizon"].to_numpy()
    degradation = comparison[
        "transfer_degradation_pct"
    ].to_numpy()

    # Separate positive and negative values so that
    # degradation is red and improvement is green.
    positive = np.where(
        degradation > 0,
        degradation,
        np.nan,
    )

    negative = np.where(
        degradation < 0,
        degradation,
        np.nan,
    )

    # --------------------------------------------------------
    # ZERO LINE AND BACKGROUND REGIONS
    # --------------------------------------------------------

    ax.axhspan(
        0,
        1,
        color="red",
        alpha=0.08,
        zorder=0,
    )

    # The positive shading should cover the actual positive
    # range, even when degradation exceeds 1%.
    ymax = max(0.0, np.nanmax(degradation))
    ymin = min(0.0, np.nanmin(degradation))

    if ymax > 0:
        ax.axhspan(
            1,
            ymax,
            color="red",
            alpha=0.08,
            zorder=0,
        )

    if ymin < 0:
        ax.axhspan(
            ymin,
            0,
            color="green",
            alpha=0.08,
            zorder=0,
        )

    ax.axhline(
        0,
        color="black",
        linewidth=0.8,
        linestyle="--",
        zorder=2,
    )

    # --------------------------------------------------------
    # PLOT DEGRADATION AND IMPROVEMENT
    # --------------------------------------------------------

    ax.plot(
        horizons,
        positive,
        color="red",
        marker="o",
        markersize=5,
        linewidth=2.0,
        zorder=3,
    )

    ax.plot(
        horizons,
        negative,
        color="green",
        marker="o",
        markersize=5,
        linewidth=2.0,
        zorder=3,
    )

    # Mark exact ties at zero
    zero_mask = np.isclose(degradation, 0.0)

    if zero_mask.any():
        ax.plot(
            horizons[zero_mask],
            degradation[zero_mask],
            linestyle="None",
            marker="o",
            color="black",
            markersize=5,
            zorder=4,
        )
    # --------------------------------------------------------
    # PANEL FORMATTING
    # --------------------------------------------------------

    panel_letter = chr(ord("a") + panel_index)

    ax.set_title(
        f"({panel_letter}) {site_title}",
        loc="left",
        fontsize=16,
        fontweight="bold",
    )

    ax.set_xlabel(
        "Forecast Horizon",
        fontsize=12,
    )

    ax.set_ylabel(
        "Transfer Degradation (%)",
        fontsize=12,
    )

    ax.set_xticks(list(HORIZONS))

    # Fixed y-axis limits for every panel
    ax.set_ylim(-60, 30)

    ax.set_yticks(
        np.arange(-60, 30, 10)
    )

    ax.tick_params(
        axis="both",
        labelsize=12,
        pad=4,
    )

    ax.grid(
        True,
        linestyle="-",
        linewidth=0.5,
        alpha=0.3,
    )

    

    # Print horizon-by-horizon values for verification
    print(f"\n{site_title}:")
    print(
        comparison[
            [
                "horizon",
                "local_rmse",
                "finetuned_rmse",
                "transfer_degradation_pct",
            ]
        ].round(5).to_string(index=False)
    )


# ============================================================
# SHARED LEGEND AND TITLE
# ============================================================

legend_handles = [
    Line2D(
        [0], [0],
        color="red",
        marker="o",
        markersize=5,
        linewidth=2.0,
        label="Transfer Degradation",
    ),
    Line2D(
        [0], [0],
        color="green",
        marker="o",
        markersize=5,
        linewidth=2.0,
        label="Transfer Improvement",
    ),
    Line2D(
        [0], [0],
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="No Difference",
    ),
    
]

#fig2.suptitle(
#    "Transfer performance using Reedy Island "
#    "as the source station",
#    fontsize=12,
#    fontweight="bold",
#    y=0.98,
#)

fig2.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=3,
    fontsize=14,
    frameon=True,
    edgecolor="black",
    facecolor="white",
    bbox_to_anchor=(0.5, 0.015),
    handlelength=2.2,
    columnspacing=2.0,
)

fig2.tight_layout(
    rect=[0, 0.08, 1, 0.93],
    w_pad=1.5,
    h_pad=1.5,
)

# ============================================================
# SAVE FIGURES
# ============================================================

transfer_png = (
    TRANSFER_OUTPUT_DIR
    / "transfer_degradation_comparison.png"
)

transfer_pdf = (
    TRANSFER_OUTPUT_DIR
    / "transfer_degradation_comparison.pdf"
)

fig2.savefig(
    transfer_png,
    dpi=600,
    bbox_inches="tight",
)

fig2.savefig(
    transfer_pdf,
    bbox_inches="tight",
)

plt.show()

print("\nTransfer degradation figures saved:")
print(transfer_png)
print(transfer_pdf)

