import numpy as np
import torch
import torch.nn as nn
import random
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import os
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

variants = [
    #"bivariate",
    "multivariate"
]

LOOKBACK = 30
HORIZON = 14

# Final model is trained for exactly this many epochs.
MAX_EPOCHS = 50


# ============================================================
# SITE NAMES
# ============================================================

SITE_NAMES = [
    "penns_landing",
    "chester",
    "reedy_island",
    "schulykill_river",
    "pennypack",
    "murder_kill_river",
    "fort_mifflin"
]


# ============================================================
# SITE-SPECIFIC TRAIN / VALIDATION / TEST SPLITS
# ============================================================

SITE_SPLITS = {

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


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {DEVICE}")


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(True)

    torch.backends.cudnn.benchmark = False


# ============================================================
# SIMPLE LSTM MODEL
# ============================================================

class SimpleLSTM(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=32,
        horizon=7,
        num_layers=1,
        dropout=0.0
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.fc = nn.Linear(
            hidden_size,
            horizon
        )

    def forward(self, x):

        out, _ = self.lstm(x)

        out = out[:, -1, :]

        out = self.fc(out)

        return out


# ============================================================
# RUN EACH VARIANT
# ============================================================

for variant in variants:

    set_seed(SEED)

    print("\n")
    print("=" * 80)
    print(f"RUNNING FINAL POOLED MULTISITE MODEL: {variant}")
    print("=" * 80)


    # ========================================================
    # LOAD BEST OPTUNA HYPERPARAMETERS
    # ========================================================

    auto_dir = (
        f"auto_tuning_results_"
        f"{variant}_LB_30_FC_14_"
        f"multisite_one_hot_with_murderkill_updated_wind_direction"
    )

    best_csv_path = os.path.join(
        auto_dir,
        "best_configuration.csv"
    )

    if not os.path.exists(best_csv_path):

        raise FileNotFoundError(
            f"\nCould not find Optuna configuration:\n"
            f"{best_csv_path}\n"
        )

    best_df = pd.read_csv(
        best_csv_path
    )

    best_row = best_df.iloc[0]


    # ========================================================
    # EXTRACT BEST PARAMETERS
    # ========================================================

    hidden_size = int(
        best_row["hidden_size"]
    )

    num_layers = int(
        best_row["num_layers"]
    )

    dropout = float(
        best_row["dropout"]
    )

    learning_rate = float(
        best_row["learning_rate"]
    )

    batch_size = int(
        best_row["batch_size"]
    )

    weight_decay = float(
        best_row["weight_decay"]
    )

    optuna_best_epoch = int(
        best_row["best_epoch"]
    )


    # ========================================================
    # PRINT BEST CONFIGURATION
    # ========================================================

    print("\nBest Optuna configuration:")
    print("----------------------------------------")

    print(
        f"hidden_size        = {hidden_size}"
    )

    print(
        f"num_layers         = {num_layers}"
    )

    print(
        f"dropout            = {dropout:.6f}"
    )

    print(
        f"learning_rate      = {learning_rate:.8f}"
    )

    print(
        f"batch_size         = {batch_size}"
    )

    print(
        f"weight_decay       = {weight_decay:.8f}"
    )

    print(
        f"Optuna best epoch  = {optuna_best_epoch}"
    )

    print(
        f"Best Optuna val MSE = "
        f"{best_row['best_val_loss']:.8f}"
    )


    # ========================================================
    # MAIN OUTPUT DIRECTORY
    # ========================================================

    base_dir = (
        f"final_model_"
        f"{variant}_LB_30_FC_14_"
        f"multisite_one_hot_with_murder_kill_river_updated_wind_direction"
    )

    os.makedirs(
        base_dir,
        exist_ok=True
    )


    # ========================================================
    # MODEL / TRAINING / POOLED DIRECTORIES
    # ========================================================

    model_dir = os.path.join(
        base_dir,
        "model"
    )

    training_dir = os.path.join(
        base_dir,
        "training"
    )

    pooled_metrics_dir = os.path.join(
        base_dir,
        "pooled_metrics"
    )

    os.makedirs(
        model_dir,
        exist_ok=True
    )

    os.makedirs(
        training_dir,
        exist_ok=True
    )

    os.makedirs(
        pooled_metrics_dir,
        exist_ok=True
    )


    # ========================================================
    # CREATE SITE DIRECTORIES
    # ========================================================

    site_directories = {}

    for site in SITE_NAMES:

        site_dir = os.path.join(
            base_dir,
            site
        )

        predictions_dir = os.path.join(
            site_dir,
            "predictions"
        )

        metrics_dir = os.path.join(
            site_dir,
            "metrics"
        )

        plots_dir = os.path.join(
            site_dir,
            "plots"
        )

        scatter_dir = os.path.join(
            plots_dir,
            "scatter"
        )

        ts_dir = os.path.join(
            plots_dir,
            "time_series"
        )

        os.makedirs(
            predictions_dir,
            exist_ok=True
        )

        os.makedirs(
            metrics_dir,
            exist_ok=True
        )

        os.makedirs(
            scatter_dir,
            exist_ok=True
        )

        os.makedirs(
            ts_dir,
            exist_ok=True
        )

        site_directories[site] = {
            "site_dir": site_dir,
            "predictions": predictions_dir,
            "metrics": metrics_dir,
            "plots": plots_dir,
            "scatter": scatter_dir,
            "time_series": ts_dir
        }


    # ========================================================
    # LOAD POOLED DATA
    # ========================================================

    data_file = (
        f"../preprocessing_scripts/multisite_salinity_dataset_one_hot_with_murder_kill_river_updated_wind_direction_"
        f"{variant}.npz"
    )

    if not os.path.exists(data_file):

        raise FileNotFoundError(
            f"\nCould not find dataset:\n"
            f"{data_file}\n"
        )

    data = np.load(
        data_file
    )


    # ========================================================
    # LOAD TRAIN / VALIDATION / TEST DATA
    # ========================================================

    X_train = torch.tensor(
        data["X_train"],
        dtype=torch.float32
    )

    y_train = torch.tensor(
        data["y_train"],
        dtype=torch.float32
    )

    X_val = torch.tensor(
        data["X_val"],
        dtype=torch.float32
    )

    y_val = torch.tensor(
        data["y_val"],
        dtype=torch.float32
    )

    X_test = torch.tensor(
        data["X_test"],
        dtype=torch.float32
    )

    y_test = torch.tensor(
        data["y_test"],
        dtype=torch.float32
    )


    # ========================================================
    # LOAD DATES
    # ========================================================

    dates_train = pd.to_datetime(
        data["dates_train"]
    )

    dates_val = pd.to_datetime(
        data["dates_val"]
    )

    dates_test = pd.to_datetime(
        data["dates_test"]
    )


    # ========================================================
    # LOAD SITE IDENTIFIERS
    # ========================================================

    sites_train = data["sites_train"].astype(str)

    sites_val = data["sites_val"].astype(str)

    sites_test = data["sites_test"].astype(str)


    # ========================================================
    # BASIC DATASET INFORMATION
    # ========================================================

    print("\nDataset information:")
    print("----------------------------------------")

    print(
        f"X_train shape: {X_train.shape}"
    )

    print(
        f"y_train shape: {y_train.shape}"
    )

    print(
        f"X_val shape:   {X_val.shape}"
    )

    print(
        f"y_val shape:   {y_val.shape}"
    )

    print(
        f"X_test shape:  {X_test.shape}"
    )

    print(
        f"y_test shape:  {y_test.shape}"
    )

    print(
        f"\nNumber of input features: "
        f"{X_train.shape[2]}"
    )

    print(
        f"Forecast horizon: "
        f"{y_train.shape[1]}"
    )


    # ========================================================
    # SITE COUNTS
    # ========================================================

    print("\nWindows by site:")
    print("----------------------------------------")

    for site in SITE_NAMES:

        train_count = np.sum(
            sites_train == site
        )

        val_count = np.sum(
            sites_val == site
        )

        test_count = np.sum(
            sites_test == site
        )

        print(
            f"{site:<25} "
            f"Train: {train_count:6d} | "
            f"Val: {val_count:6d} | "
            f"Test: {test_count:6d}"
        )


    # ========================================================
    # LOAD SCALER PARAMETERS
    # ========================================================

    scaler_file = (
        f"../preprocessing_scripts/multisite_scalers_one_hot_with_murder_kill_river_updated_wind_direction_"
        f"{variant}_LB_30_FC_14.npz"
    )

    if not os.path.exists(scaler_file):

        raise FileNotFoundError(
            f"\nCould not find scaler file:\n"
            f"{scaler_file}\n"
        )

    scaler_data = np.load(
        scaler_file
    )


    # ========================================================
    # TARGET SCALER
    # ========================================================

    y_mean = scaler_data["y_mean"]

    y_std = scaler_data["y_std"]


    def inverse_scale(y_scaled):

        return (
            y_scaled * y_std
            + y_mean
        )


    # ========================================================
    # DATA LOADERS
    # ========================================================

    generator = torch.Generator()

    generator.manual_seed(
        SEED
    )

    train_loader = DataLoader(
        TensorDataset(
            X_train,
            y_train
        ),
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )

    val_loader = DataLoader(
        TensorDataset(
            X_val,
            y_val
        ),
        batch_size=batch_size,
        shuffle=False
    )


    # ========================================================
    # MODEL
    # ========================================================

    model = SimpleLSTM(
        input_size=X_train.shape[2],
        hidden_size=hidden_size,
        horizon=y_train.shape[1],
        num_layers=num_layers,
        dropout=dropout
    ).to(DEVICE)


    # ========================================================
    # LOSS
    # ========================================================

    criterion = nn.MSELoss()


    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )


    # ========================================================
    # TRAINING
    # ========================================================

    train_losses = []
    val_losses = []


    print("\n")
    print("=" * 80)
    print("TRAINING FINAL POOLED MULTISITE MODEL")
    print("=" * 80)

    print(
        f"Maximum epochs: {MAX_EPOCHS}"
    )

    print(
        "Early stopping: DISABLED"
    )

    print(
        f"Optuna best epoch "
        f"(informational only): "
        f"{optuna_best_epoch}"
    )

    print(
        f"Final model will train for exactly "
        f"{MAX_EPOCHS} epochs."
    )


    for epoch in range(MAX_EPOCHS):

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        model.train()

        train_loss = 0.0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(
                DEVICE
            )

            y_batch = y_batch.to(
                DEVICE
            )

            optimizer.zero_grad()

            preds = model(
                X_batch
            )

            loss = criterion(
                preds,
                y_batch
            )

            loss.backward()

            optimizer.step()

            train_loss += loss.item()


        train_loss /= len(
            train_loader
        )

        train_losses.append(
            train_loss
        )


        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        model.eval()

        val_loss = 0.0

        with torch.no_grad():

            for X_batch, y_batch in val_loader:

                X_batch = X_batch.to(
                    DEVICE
                )

                y_batch = y_batch.to(
                    DEVICE
                )

                preds = model(
                    X_batch
                )

                loss = criterion(
                    preds,
                    y_batch
                )

                val_loss += loss.item()


        val_loss /= len(
            val_loader
        )

        val_losses.append(
            val_loss
        )


        # ----------------------------------------------------
        # PRINT PROGRESS
        # ----------------------------------------------------

        print(
            f"Epoch {epoch + 1:03d}/{MAX_EPOCHS} | "
            f"Train MSE: {train_loss:.6f} | "
            f"Val MSE: {val_loss:.6f}"
        )


    # ========================================================
    # FINAL TRAINING SUMMARY
    # ========================================================

    print("\n")
    print("=" * 80)
    print("FINAL MODEL TRAINING COMPLETE")
    print("=" * 80)

    print(
        f"Epochs actually trained: "
        f"{len(train_losses)}"
    )

    print(
        f"Final training MSE: "
        f"{train_losses[-1]:.8f}"
    )

    print(
        f"Final validation MSE: "
        f"{val_losses[-1]:.8f}"
    )

    print(
        f"Optuna best epoch "
        f"(informational only): "
        f"{optuna_best_epoch}"
    )


    # ========================================================
    # LEARNING CURVE
    # ========================================================

    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(
        range(1, MAX_EPOCHS + 1),
        train_losses,
        label="Train"
    )

    plt.plot(
        range(1, MAX_EPOCHS + 1),
        val_losses,
        label="Validation"
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "MSE Loss"
    )

    plt.title(
        f"Pooled Multisite Learning Curve ({variant})"
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            training_dir,
            "learning_curve.png"
        ),
        dpi=300
    )

    plt.close()


    # ========================================================
    # SAVE TRAINING SUMMARY
    # ========================================================

    training_summary = pd.DataFrame({
        "variant": [variant],
        "epochs_trained": [MAX_EPOCHS],
        "hidden_size": [hidden_size],
        "num_layers": [num_layers],
        "dropout": [dropout],
        "learning_rate": [learning_rate],
        "batch_size": [batch_size],
        "weight_decay": [weight_decay],
        "optuna_best_epoch": [optuna_best_epoch],
        "final_train_mse": [train_losses[-1]],
        "final_val_mse": [val_losses[-1]]
    })

    training_summary.to_csv(
        os.path.join(
            training_dir,
            "training_summary.csv"
        ),
        index=False
    )


    # ========================================================
    # SAVE MODEL
    # ========================================================

    model_path = os.path.join(
        model_dir,
        f"model_{variant}.pt"
    )

    torch.save(
        {
            "model_state_dict":
                model.state_dict(),

            "input_size":
                X_train.shape[2],

            "hidden_size":
                hidden_size,

            "num_layers":
                num_layers,

            "dropout":
                dropout,

            "horizon":
                y_train.shape[1],

            "learning_rate":
                learning_rate,

            "batch_size":
                batch_size,

            "weight_decay":
                weight_decay,

            "epochs_trained":
                MAX_EPOCHS,

            "optuna_best_epoch":
                optuna_best_epoch,

            "final_train_loss":
                train_losses[-1],

            "final_val_loss":
                val_losses[-1],

            "variant":
                variant,

            "lookback":
                LOOKBACK,

            "site_names":
                SITE_NAMES
        },
        model_path
    )

    print(
        f"\nModel saved → {model_path}"
    )


    # ========================================================
    # PREDICTION FUNCTION
    # ========================================================

    def predict_dataset(
        model,
        X_tensor,
        batch_size=64
    ):

        loader = DataLoader(
            TensorDataset(
                X_tensor
            ),
            batch_size=batch_size,
            shuffle=False
        )

        model.eval()

        preds = []

        with torch.no_grad():

            for (X_batch,) in loader:

                X_batch = X_batch.to(
                    DEVICE
                )

                preds_batch = model(
                    X_batch
                )

                preds.append(
                    preds_batch.cpu()
                )

        return torch.cat(
            preds,
            dim=0
        ).numpy()


    # ========================================================
    # GENERATE PREDICTIONS
    # ========================================================

    y_train_pred = predict_dataset(
        model,
        X_train
    )

    y_val_pred = predict_dataset(
        model,
        X_val
    )

    y_test_pred = predict_dataset(
        model,
        X_test
    )


    # ========================================================
    # INVERSE SCALE PREDICTIONS
    # ========================================================

    y_train_pred_inv = inverse_scale(
        y_train_pred
    )

    y_val_pred_inv = inverse_scale(
        y_val_pred
    )

    y_test_pred_inv = inverse_scale(
        y_test_pred
    )


    # ========================================================
    # INVERSE SCALE OBSERVED VALUES
    # ========================================================

    y_train_true_inv = inverse_scale(
        y_train.numpy()
    )

    y_val_true_inv = inverse_scale(
        y_val.numpy()
    )

    y_test_true_inv = inverse_scale(
        y_test.numpy()
    )


    # ========================================================
    # BASIC DATA CHECK
    # ========================================================

    print("\n")
    print("=" * 80)
    print("INVERSE-SCALED DATA RANGES")
    print("=" * 80)

    print("TRAIN:")

    print(
        f"  Min  = {y_train_true_inv.min():.6f}"
    )

    print(
        f"  Max  = {y_train_true_inv.max():.6f}"
    )

    print(
        f"  Mean = {y_train_true_inv.mean():.6f}"
    )

    print("VALIDATION:")

    print(
        f"  Min  = {y_val_true_inv.min():.6f}"
    )

    print(
        f"  Max  = {y_val_true_inv.max():.6f}"
    )

    print(
        f"  Mean = {y_val_true_inv.mean():.6f}"
    )

    print("TEST:")

    print(
        f"  Min  = {y_test_true_inv.min():.6f}"
    )

    print(
        f"  Max  = {y_test_true_inv.max():.6f}"
    )

    print(
        f"  Mean = {y_test_true_inv.mean():.6f}"
    )


    # ========================================================
    # COMBINE ALL SPLITS
    # ========================================================

    all_dates = np.concatenate(
        [
            dates_train,
            dates_val,
            dates_test
        ]
    )

    all_pred = np.concatenate(
        [
            y_train_pred_inv,
            y_val_pred_inv,
            y_test_pred_inv
        ]
    )

    all_true = np.concatenate(
        [
            y_train_true_inv,
            y_val_true_inv,
            y_test_true_inv
        ]
    )

    all_sites = np.concatenate(
        [
            sites_train,
            sites_val,
            sites_test
        ]
    )

    all_splits = np.concatenate(
        [
            np.repeat(
                "Train",
                len(dates_train)
            ),

            np.repeat(
                "Validation",
                len(dates_val)
            ),

            np.repeat(
                "Test",
                len(dates_test)
            )
        ]
    )


    # ========================================================
    # HORIZONS
    # ========================================================

    horizons = list(
        range(
            1,
            all_pred.shape[1] + 1
        )
    )


    # ========================================================
    # SAVE POOLED PREDICTIONS
    # ========================================================
    #
    # This is retained as a model-level file.
    # Site-specific prediction files are also saved below.
    # ========================================================

    pooled_pred_dict = {

        "site":
            all_sites,

        "split":
            all_splits,

        "datetime":
            all_dates
    }

    for i, h in enumerate(horizons):

        pooled_pred_dict[
            f"observed_{h}"
        ] = all_true[:, i]

        pooled_pred_dict[
            f"predicted_{h}"
        ] = all_pred[:, i]


    pooled_pred_df = pd.DataFrame(
        pooled_pred_dict
    )

    pooled_pred_path = os.path.join(
        pooled_metrics_dir,
        "pred_vs_observed_all_sites.csv"
    )

    pooled_pred_df.to_csv(
        pooled_pred_path,
        index=False
    )

    print(
        f"\nPooled predictions saved → "
        f"{pooled_pred_path}"
    )


    # ========================================================
    # POOLED RMSE + MAE PER SPLIT AND HORIZON
    # ========================================================

    splits = [
        "Train",
        "Validation",
        "Test"
    ]

    split_preds = [
        y_train_pred_inv,
        y_val_pred_inv,
        y_test_pred_inv
    ]

    split_true = [
        y_train_true_inv,
        y_val_true_inv,
        y_test_true_inv
    ]


    metrics_dict = {

        "Split": [],

        "Horizon": [],

        "RMSE": [],

        "MAE": []
    }


    for (
        split_name,
        y_pred_split,
        y_true_split
    ) in zip(
        splits,
        split_preds,
        split_true
    ):

        for i, h in enumerate(
            horizons
        ):

            errors = (
                y_true_split[:, i]
                -
                y_pred_split[:, i]
            )

            rmse = np.sqrt(
                np.mean(
                    errors ** 2
                )
            )

            mae = np.mean(
                np.abs(
                    errors
                )
            )

            metrics_dict[
                "Split"
            ].append(
                split_name
            )

            metrics_dict[
                "Horizon"
            ].append(
                h
            )

            metrics_dict[
                "RMSE"
            ].append(
                rmse
            )

            metrics_dict[
                "MAE"
            ].append(
                mae
            )


    metrics_df = pd.DataFrame(
        metrics_dict
    )


    pooled_metrics_path = os.path.join(
        pooled_metrics_dir,
        "rmse_mae_per_split_horizon.csv"
    )

    metrics_df.to_csv(
        pooled_metrics_path,
        index=False
    )

    print(
        f"\nPooled RMSE/MAE saved → "
        f"{pooled_metrics_path}"
    )


    # ========================================================
    # POOLED RMSE PLOT
    # ========================================================

    plt.figure(
        figsize=(8, 5)
    )

    for split_name in splits:

        df_split = metrics_df[
            metrics_df["Split"]
            ==
            split_name
        ]

        plt.plot(
            df_split["Horizon"],
            df_split["RMSE"],
            marker="o",
            label=split_name
        )

    plt.xlabel(
        "Forecast Horizon",
        fontsize=20
    )

    plt.xticks(
        np.arange(1, HORIZON + 1),
        size=18
    )

    plt.ylabel(
        "RMSE (g/kg)",
        fontsize=20
    )

    plt.yticks(
        size=18
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            pooled_metrics_dir,
            "rmse_per_split_horizon_pooled.png"
        ),
        dpi=300
    )

    plt.close()


    # ========================================================
    # POOLED MAE PLOT
    # ========================================================

    plt.figure(
        figsize=(8, 5)
    )

    for split_name in splits:

        df_split = metrics_df[
            metrics_df["Split"]
            ==
            split_name
        ]

        plt.plot(
            df_split["Horizon"],
            df_split["MAE"],
            marker="o",
            label=split_name
        )

    plt.xlabel(
        "Forecast Horizon",
        fontsize=20
    )

    plt.xticks(
        np.arange(1, HORIZON + 1),
        size=18
    )

    plt.ylabel(
        "MAE (g/kg)",
        fontsize=20
    )

    plt.yticks(
        size=18
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            pooled_metrics_dir,
            "mae_per_split_horizon_pooled.png"
        ),
        dpi=300
    )

    plt.close()


    # ========================================================
    # SITE-SPECIFIC EVALUATION
    # ========================================================

    print("\n")
    print("=" * 80)
    print("CREATING SITE-SPECIFIC RESULTS")
    print("=" * 80)


    for site in SITE_NAMES:

        print("\n")
        print("-" * 80)
        print(f"PROCESSING SITE: {site}")
        print("-" * 80)


        site_dirs = site_directories[
            site
        ]


        # ====================================================
        # SITE-SPECIFIC METRICS
        # ====================================================

        site_metrics = {

            "Site": [],

            "Split": [],

            "Horizon": [],

            "RMSE": [],

            "MAE": []
        }


        # ====================================================
        # PROCESS EACH SPLIT
        # ====================================================

        for split_name in splits:

            mask = (
                (all_sites == site)
                &
                (all_splits == split_name)
            )

            if not np.any(mask):

                print(
                    f"WARNING: No {split_name} "
                    f"data found for {site}"
                )

                continue


            site_pred = all_pred[
                mask
            ]

            site_true = all_true[
                mask
            ]


            # ================================================
            # RMSE + MAE FOR EACH HORIZON
            # ================================================

            for i, h in enumerate(
                horizons
            ):

                errors = (
                    site_true[:, i]
                    -
                    site_pred[:, i]
                )

                rmse = np.sqrt(
                    np.mean(
                        errors ** 2
                    )
                )

                mae = np.mean(
                    np.abs(
                        errors
                    )
                )


                site_metrics[
                    "Site"
                ].append(
                    site
                )

                site_metrics[
                    "Split"
                ].append(
                    split_name
                )

                site_metrics[
                    "Horizon"
                ].append(
                    h
                )

                site_metrics[
                    "RMSE"
                ].append(
                    rmse
                )

                site_metrics[
                    "MAE"
                ].append(
                    mae
                )


        site_metrics_df = pd.DataFrame(
            site_metrics
        )


        # ====================================================
        # SAVE SITE-SPECIFIC RMSE + MAE
        # ====================================================

        site_metrics_path = os.path.join(
            site_dirs["metrics"],
            "rmse_mae_per_split_horizon.csv"
        )

        site_metrics_df.to_csv(
            site_metrics_path,
            index=False
        )

        print(
            f"Saved site metrics → "
            f"{site_metrics_path}"
        )


        # ====================================================
        # SAVE TEST RMSE PER HORIZON
        # ====================================================

        site_test_metrics = site_metrics_df[
            site_metrics_df["Split"] == "Test"
        ].copy()

        site_test_metrics = (
            site_test_metrics
            .sort_values("Horizon")
        )


        site_rmse_df = pd.DataFrame({

            "horizon":
                site_test_metrics["Horizon"].values,

            "test_rmse":
                site_test_metrics["RMSE"].values

        })


        site_rmse_path = os.path.join(
            site_dirs["metrics"],
            "rmse_per_horizon.csv"
        )

        site_rmse_df.to_csv(
            site_rmse_path,
            index=False
        )

        print(
            f"Saved test RMSE → "
            f"{site_rmse_path}"
        )


        # ====================================================
        # SAVE SITE-SPECIFIC PREDICTIONS
        # ====================================================

        site_pred_dict = {

            "site": [],

            "split": [],

            "datetime": []
        }


        for i, h in enumerate(
            horizons
        ):

            site_pred_dict[
                f"observed_{h}"
            ] = []

            site_pred_dict[
                f"predicted_{h}"
            ] = []


        # ----------------------------------------------------
        # Add Train / Validation / Test data
        # ----------------------------------------------------

        for split_name in splits:

            mask = (
                (all_sites == site)
                &
                (all_splits == split_name)
            )

            if not np.any(mask):

                continue


            split_dates = all_dates[
                mask
            ]

            split_true_values = all_true[
                mask
            ]

            split_pred_values = all_pred[
                mask
            ]


            for row in range(
                len(split_dates)
            ):

                site_pred_dict[
                    "site"
                ].append(
                    site
                )

                site_pred_dict[
                    "split"
                ].append(
                    split_name
                )

                site_pred_dict[
                    "datetime"
                ].append(
                    split_dates[row]
                )


                for i, h in enumerate(
                    horizons
                ):

                    site_pred_dict[
                        f"observed_{h}"
                    ].append(
                        split_true_values[
                            row,
                            i
                        ]
                    )

                    site_pred_dict[
                        f"predicted_{h}"
                    ].append(
                        split_pred_values[
                            row,
                            i
                        ]
                    )


        site_pred_df = pd.DataFrame(
            site_pred_dict
        )


        # Sort chronologically
        site_pred_df = (
            site_pred_df
            .sort_values("datetime")
            .reset_index(drop=True)
        )


        site_pred_path = os.path.join(
            site_dirs["predictions"],
            "pred_vs_observed.csv"
        )

        site_pred_df.to_csv(
            site_pred_path,
            index=False
        )

        print(
            f"Saved predictions → "
            f"{site_pred_path}"
        )


        # ====================================================
        # SITE RMSE PLOT
        # ====================================================

        plt.figure(
            figsize=(8, 5)
        )

        for split_name in splits:

            df_split = site_metrics_df[
                site_metrics_df["Split"]
                ==
                split_name
            ]

            if df_split.empty:

                continue


            plt.plot(
                df_split["Horizon"],
                df_split["RMSE"],
                marker="o",
                label=split_name
            )


        plt.xlabel(
            "Forecast Horizon",
            fontsize=20
        )

        plt.xticks(
            np.arange(1, HORIZON + 1),
            size=18
        )

        plt.ylabel(
            "RMSE (g/kg)",
            fontsize=20
        )

        plt.yticks(
            size=18
        )

        plt.title(
            f"{site.replace('_', ' ').title()} "
            f"RMSE by Forecast Horizon",
            fontsize=20
        )

        plt.legend()

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                site_dirs["plots"],
                "rmse_per_horizon.png"
            ),
            dpi=300
        )

        plt.close()


        # ====================================================
        # SITE MAE PLOT
        # ====================================================

        plt.figure(
            figsize=(8, 5)
        )

        for split_name in splits:

            df_split = site_metrics_df[
                site_metrics_df["Split"]
                ==
                split_name
            ]

            if df_split.empty:

                continue


            plt.plot(
                df_split["Horizon"],
                df_split["MAE"],
                marker="o",
                label=split_name
            )


        plt.xlabel(
            "Forecast Horizon",
            fontsize=20
        )

        plt.xticks(
            np.arange(1, HORIZON + 1),
            size=18
        )

        plt.ylabel(
            "MAE (g/kg)",
            fontsize=20
        )

        plt.yticks(
            size=18
        )

        plt.title(
            f"{site.replace('_', ' ').title()} "
            f"MAE by Forecast Horizon",
            fontsize=20
        )

        plt.legend()

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                site_dirs["plots"],
                "mae_per_horizon.png"
            ),
            dpi=300
        )

        plt.close()


        # ====================================================
        # SITE-SPECIFIC SCATTER PLOTS
        # ====================================================

        print(
            f"Creating scatter plots for {site}..."
        )


        for split_name in splits:

            mask = (
                (all_sites == site)
                &
                (all_splits == split_name)
            )

            if not np.any(mask):

                continue


            site_pred = all_pred[
                mask
            ]

            site_true = all_true[
                mask
            ]


            for i, h in enumerate(
                horizons
            ):

                plt.figure(
                    figsize=(6, 6)
                )


                plt.scatter(
                    site_true[:, i],
                    site_pred[:, i],
                    alpha=0.4,
                    s=10
                )


                min_val = min(
                    site_true[:, i].min(),
                    site_pred[:, i].min()
                )

                max_val = max(
                    site_true[:, i].max(),
                    site_pred[:, i].max()
                )


                plt.plot(
                    [min_val, max_val],
                    [min_val, max_val],
                    'r--'
                )


                plt.xlabel(
                    "Observed Salinity"
                )

                plt.ylabel(
                    "Predicted Salinity"
                )

                plt.title(
                    f"{site.replace('_', ' ').title()} — "
                    f"{split_name} — Horizon {h}"
                )

                plt.grid(True)

                plt.tight_layout()


                plt.savefig(
                    os.path.join(
                        site_dirs["scatter"],
                        f"scatter_{split_name}_"
                        f"horizon_{h}.png"
                    ),
                    dpi=300
                )

                plt.close()


        # ====================================================
        # FULL TIMESERIES PLOTS
        # ====================================================

        print(
            f"Creating full timeseries plots for {site}..."
        )


        # ----------------------------------------------------
        # Observed values
        #
        # Horizon 1 is used for the observed series.
        # ----------------------------------------------------

        observed_mask = (
            all_sites == site
        )


        observed_dates = all_dates[
            observed_mask
        ]

        observed_values = all_true[
            observed_mask,
            0
        ]


        observed_order = np.argsort(
            observed_dates
        )


        observed_dates = (
            observed_dates[
                observed_order
            ]
        )

        observed_values = (
            observed_values[
                observed_order
            ]
        )


        # ----------------------------------------------------
        # Site-specific split dates
        # ----------------------------------------------------

        train_end = SITE_SPLITS[
            site
        ]["train_end"]

        val_end = SITE_SPLITS[
            site
        ]["val_end"]


        val_start = (
            train_end
            +
            pd.Timedelta(days=1)
        )

        test_start = (
            val_end
            +
            pd.Timedelta(days=1)
        )


        # ----------------------------------------------------
        # One full timeseries plot per horizon
        # ----------------------------------------------------

        for i, h in enumerate(
            horizons
        ):


            pred_mask = (
                all_sites == site
            )


            pred_dates = all_dates[
                pred_mask
            ]

            predicted_values = all_pred[
                pred_mask,
                i
            ]


            pred_order = np.argsort(
                pred_dates
            )


            pred_dates = (
                pred_dates[
                    pred_order
                ]
            )

            predicted_values = (
                predicted_values[
                    pred_order
                ]
            )


            # ================================================
            # CREATE FIGURE
            # ================================================

            plt.figure(
                figsize=(15, 4)
            )


            # ================================================
            # OBSERVED
            # ================================================

            plt.scatter(
                observed_dates,
                observed_values,
                color="tab:blue",
                s=10,
                alpha=0.6,
                label="Observed"
            )


            # ================================================
            # PREDICTED
            # ================================================

            plt.scatter(
                pred_dates,
                predicted_values,
                color="tab:red",
                s=10,
                alpha=0.6,
                label=f"Predicted {h}"
            )


            # ================================================
            # VALIDATION START
            # ================================================

            plt.axvline(
                val_start,
                color="black",
                linestyle="--",
                alpha=0.7,
                linewidth=1.5,
                label="Validation start"
                if i == 0 else ""
            )


            # ================================================
            # TEST START
            # ================================================

            plt.axvline(
                test_start,
                color="grey",
                linestyle="--",
                alpha=0.7,
                linewidth=1.5,
                label="Test start"
                if i == 0 else ""
            )


            # ================================================
            # LABELS
            # ================================================

            plt.xlabel(
                "Date",
                fontsize=20
            )

            plt.xticks(
                size=18
            )

            plt.ylabel(
                "Salinity (g/kg)",
                fontsize=20
            )

            plt.yticks(
                size=18
            )


            # ================================================
            # TITLE
            # ================================================

            plt.title(
                f"{site.replace('_', ' ').title()} "
                f"— Full Timeseries — "
                f"Horizon {h}",
                fontsize=20
            )


            plt.legend()

            plt.grid(
                False
            )

            plt.tight_layout()


            plt.savefig(
                os.path.join(
                    site_dirs["time_series"],
                    f"timeseries_FULL_horizon_{h}.png"
                ),
                dpi=300
            )

            plt.close()


        # ====================================================
        # TEST-ONLY TIMESERIES
        # ====================================================

        print(
            f"Creating test timeseries plots for {site}..."
        )


        site_test_mask = (
            (all_sites == site)
            &
            (all_splits == "Test")
        )


        if np.any(site_test_mask):


            site_dates = all_dates[
                site_test_mask
            ]

            site_true = all_true[
                site_test_mask
            ]

            site_pred = all_pred[
                site_test_mask
            ]


            # Sort chronologically
            order = np.argsort(
                site_dates
            )


            site_dates = site_dates[
                order
            ]

            site_true = site_true[
                order
            ]

            site_pred = site_pred[
                order
            ]


            for i, h in enumerate(
                horizons
            ):

                plt.figure(
                    figsize=(15, 4)
                )


                plt.scatter(
                    site_dates,
                    site_true[:, 0],
                    label="Observed",
                    color="tab:blue"
                )


                plt.scatter(
                    site_dates,
                    site_pred[:, i],
                    label=f"Predicted {h}",
                    color="tab:red"
                )


                plt.xlabel(
                    "Date",
                    fontsize=18
                )

                plt.xticks(
                    size=15
                )

                plt.ylabel(
                    "Salinity (g/kg)",
                    fontsize=18
                )

                plt.yticks(
                    size=15
                )


                plt.title(
                    f"{site.replace('_', ' ').title()} "
                    f"— Test — Horizon {h}"
                )


                plt.legend()

                plt.grid(
                    False
                )

                plt.tight_layout()


                plt.savefig(
                    os.path.join(
                        site_dirs["time_series"],
                        f"TEST_horizon_{h}.png"
                    ),
                    dpi=300
                )

                plt.close()


        # ====================================================
        # PRINT SITE PERFORMANCE
        # ====================================================

        print(
            f"\n{site} TEST PERFORMANCE:"
        )

        site_test_metrics = site_metrics_df[
            site_metrics_df["Split"] == "Test"
        ]


        if not site_test_metrics.empty:

            h1 = site_test_metrics[
                site_test_metrics["Horizon"] == 1
            ].iloc[0]

            h14 = site_test_metrics[
                site_test_metrics["Horizon"] == 14
            ].iloc[0]


            print(
                f"  H1  RMSE = "
                f"{h1['RMSE']:.4f} | "
                f"MAE = "
                f"{h1['MAE']:.4f}"
            )

            print(
                f"  H14 RMSE = "
                f"{h14['RMSE']:.4f} | "
                f"MAE = "
                f"{h14['MAE']:.4f}"
            )


        print(
            f"\nFinished site: {site}"
        )


    # ========================================================
    # PRINT FINAL POOLED METRICS
    # ========================================================

    print("\n")
    print("=" * 80)
    print("FINAL POOLED MODEL PERFORMANCE")
    print("=" * 80)


    for split_name in splits:

        df_split = metrics_df[
            metrics_df["Split"]
            ==
            split_name
        ]


        print(
            f"\n{split_name}:"
        )


        print(
            f"  Horizon 1 RMSE: "
            f"{df_split.iloc[0]['RMSE']:.4f}"
        )

        print(
            f"  Horizon 1 MAE:  "
            f"{df_split.iloc[0]['MAE']:.4f}"
        )

        print(
            f"  Horizon 14 RMSE: "
            f"{df_split.iloc[-1]['RMSE']:.4f}"
        )

        print(
            f"  Horizon 14 MAE:  "
            f"{df_split.iloc[-1]['MAE']:.4f}"
        )


    # ========================================================
    # FINISHED VARIANT
    # ========================================================

    print("\n")
    print("=" * 80)
    print(
        f"FINISHED FINAL POOLED MODEL: {variant}"
    )
    print("=" * 80)


print("\n")
print("=" * 80)
print("ALL FINAL POOLED MULTISITE MODELS FINISHED")
print("=" * 80)