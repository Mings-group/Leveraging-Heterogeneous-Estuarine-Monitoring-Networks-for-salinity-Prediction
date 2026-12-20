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
    #"univariate"
    #"bivariate",
    "multivariate"
]

LOOKBACK = 30
HORIZON = 14

MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10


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
    print(f"RUNNING FINAL MODEL: {variant}")
    print("=" * 80)


    # ========================================================
    # LOAD BEST OPTUNA HYPERPARAMETERS
    # ========================================================

    auto_dir = (
        f"auto_tuning_results_no_early_stoppage_multivariate_"
        f"LB_30_FC_14_penns_landing_updated_wind_direction_2007_2024"
    )

    best_csv_path = os.path.join(
        auto_dir,
        "best_configuration.csv"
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
        f"hidden_size   = {hidden_size}"
    )

    print(
        f"num_layers    = {num_layers}"
    )

    print(
        f"dropout       = {dropout:.6f}"
    )

    print(
        f"learning_rate = {learning_rate:.8f}"
    )

    print(
        f"batch_size    = {batch_size}"
    )

    print(
        f"weight_decay  = {weight_decay:.8f}"
    )

    print(
        f"optuna_best_epoch    = {optuna_best_epoch}"
    )

    print(
        f"best_val_MSE  = {best_row['best_val_loss']:.8f}"
    )


    # ========================================================
    # OUTPUT DIRECTORIES
    # ========================================================

    base_dir = (
        f"auto_tuner_results_no_early_stoppage_{variant}_"
        f"LB_30_FC_14_"
        f"penns_landing_"
        f"updated_wind_direction_salinity_2007_2024"
    )

    scatter_dir = os.path.join(
        base_dir,
        "scatter_plots"
    )

    ts_dir = os.path.join(
        base_dir,
        "time_series_plots_updated"
    )

    csv_dir = os.path.join(
        base_dir,
        "predictions_csv"
    )

    model_dir = os.path.join(
        base_dir,
        "saved_models"
    )

    os.makedirs(
        base_dir,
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

    os.makedirs(
        csv_dir,
        exist_ok=True
    )

    os.makedirs(
        model_dir,
        exist_ok=True
    )


    # ========================================================
    # LOAD DATA
    # ========================================================

    data = np.load(
        f"../preprocessing_scripts/salinity_lstm_data_updated_wind_direction_"
        f"penns_landing_"
        f"updated_splits_2007_2024_"
        f"{variant}.npz"
    )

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
    # LOAD SCALER PARAMETERS
    # ========================================================

    scaler_data = np.load(
        f"preprocessing_scripts/scaler_params_updated_wind_direction_{variant}_"
        f"penns_landing_"
        f"updated_splits_2007_2024_"
        f"LB_30_FC_14.npz"
    )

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

    """ best_val_loss = float("inf")
    best_final_epoch = 0
    epochs_without_improvement = 0

    best_model_state = None """


    print("\n")
    print("=" * 80)
    print("TRAINING FINAL MODEL")
    print("=" * 80)

    print(
        f"Maximum epochs: {MAX_EPOCHS}"
    )

    print(
        f"Early stopping Disabled: "
        f"{EARLY_STOPPING_PATIENCE}"
    )

    print(
        f"Optuna best epoch "
        f"(informational only): "
        f"{optuna_best_epoch}"
    )


    for epoch in range(MAX_EPOCHS):

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        model.train()

        train_loss = 0.0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()

            preds = model(X_batch)

            loss = criterion(
                preds,
                y_batch
            )

            loss.backward()

            optimizer.step()

            train_loss += loss.item()


        train_loss /= len(train_loader)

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

                X_batch = X_batch.to(DEVICE)
                y_batch = y_batch.to(DEVICE)

                preds = model(X_batch)

                loss = criterion(
                    preds,
                    y_batch
                )

                val_loss += loss.item()


        val_loss /= len(val_loader)

        val_losses.append(
            val_loss
        )


        """ # ----------------------------------------------------
        # CHECK FOR BEST FINAL MODEL
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_final_epoch = epoch + 1

            epochs_without_improvement = 0

            best_model_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        else:

            epochs_without_improvement += 1 """


        # ----------------------------------------------------
        # PRINT PROGRESS
        # ----------------------------------------------------

        print(
            f"Epoch {epoch + 1:03d}/{MAX_EPOCHS} | "
            f"Train MSE: {train_loss:.6f} | "
            f"Val MSE: {val_loss:.6f}"
        )


        """ # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            print(
                f"\nEarly stopping triggered at "
                f"epoch {epoch + 1}"
            )

            print(
                f"Best final-model validation MSE "
                f"occurred at epoch "
                f"{best_final_epoch}"
            )

            break """


    """ # ========================================================
    # RESTORE BEST FINAL MODEL
    # ========================================================

    if best_model_state is not None:

        model.load_state_dict(
            best_model_state
        )

        model.to(DEVICE) """


    print("\n")
    print("=" * 80)
    print("FINAL MODEL TRAINING COMPLETE")
    print("=" * 80)

    """ print(
        f"Epochs actually trained: "
        f"{len(train_losses)}"
    )

    print(
        f"Best final-model epoch: "
        f"{best_final_epoch}"
    )

    print(
        f"Best final-model validation MSE: "
        f"{best_val_loss:.8f}"
    ) """


    # ========================================================
    # LEARNING CURVE
    # ========================================================

    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(
        train_losses,
        label="Train"
    )

    plt.plot(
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
        f"Learning Curve ({variant})"
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            base_dir,
            "learning_curve.png"
        ),
        dpi=300
    )

    plt.close()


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
                len(train_losses),

           """  "best_epoch":
                best_final_epoch,

            "best_val_loss":
                best_val_loss, """

            "optuna_best_epoch":
                optuna_best_epoch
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
            TensorDataset(X_tensor),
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
    # INVERSE SCALE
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

    print("\nData ranges:")
    print(
        "TRAIN:",
        y_train_true_inv.min(),
        y_train_true_inv.max(),
        y_train_true_inv.mean()
    )

    print(
        "VAL:",
        y_val_true_inv.min(),
        y_val_true_inv.max(),
        y_val_true_inv.mean()
    )

    print(
        "TEST:",
        y_test_true_inv.min(),
        y_test_true_inv.max(),
        y_test_true_inv.mean()
    )


    # ========================================================
    # DATES
    # ========================================================

    dates_train = pd.to_datetime(
        data["X_train_dates"]
    )

    dates_val = pd.to_datetime(
        data["X_val_dates"]
    )

    dates_test = pd.to_datetime(
        data["X_test_dates"]
    )

    val_start = dates_val[0]

    test_start = dates_test[0]


    # ========================================================
    # CONCATENATE SPLITS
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


    horizons = list(
        range(
            1,
            all_pred.shape[1] + 1
        )
    )


    # ========================================================
    # SAVE PREDICTIONS VS OBSERVED
    # ========================================================

    pred_dict = {
        "datetime": all_dates
    }

    for i, h in enumerate(horizons):

        pred_dict[
            f"observed_{h}"
        ] = all_true[:, i]

        pred_dict[
            f"predicted_{h}"
        ] = all_pred[:, i]


    pred_df = pd.DataFrame(
        pred_dict
    )

    pred_path = os.path.join(
        csv_dir,
        "pred_vs_observed.csv"
    )

    pred_df.to_csv(
        pred_path,
        index=False
    )

    print(
        f"\nPredictions saved → {pred_path}"
    )


    # ========================================================
    # SCATTER PLOTS
    # ========================================================

    for i, h in enumerate(horizons):

        plt.figure(
            figsize=(6, 6)
        )

        plt.scatter(
            all_true[:, i],
            all_pred[:, i],
            alpha=0.4,
            s=10
        )

        min_val = min(
            all_true[:, i].min(),
            all_pred[:, i].min()
        )

        max_val = max(
            all_true[:, i].max(),
            all_pred[:, i].max()
        )

        plt.plot(
            [min_val, max_val],
            [min_val, max_val],
            'r--'
        )

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                scatter_dir,
                f"scatter_{h}.png"
            ),
            dpi=300
        )

        plt.close()


    # ========================================================
    # OBSERVED VALUES FOR TIMESERIES
    # ========================================================

    all_observed_dates = np.concatenate(
        [
            dates_train,
            dates_val,
            dates_test
        ]
    )

    all_observed_values = np.concatenate(
        [
            y_train_true_inv[:, 0],
            y_val_true_inv[:, 0],
            y_test_true_inv[:, 0]
        ]
    )


    # ========================================================
    # FULL TIMESERIES PLOTS
    # ========================================================

    for i, h in enumerate(horizons):

        plt.figure(
            figsize=(15, 4)
        )

        plt.scatter(
            all_observed_dates,
            all_observed_values,
            color="tab:blue",
            label="Observed"
        )

        plt.scatter(
            all_dates,
            all_pred[:, i],
            color="tab:red",
            label=f"Predicted {h}"
        )

        plt.axvline(
            val_start,
            color="black",
            linestyle="--",
            alpha=0.7,
            label="Validation start"
            if i == 0 else ""
        )

        plt.axvline(
            test_start,
            color="grey",
            linestyle="--",
            alpha=0.7,
            label="Test start"
            if i == 0 else ""
        )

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

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                ts_dir,
                f"timeseries_{h}.png"
            ),
            dpi=300
        )

        plt.close()


    # ========================================================
    # TEST-ONLY TIMESERIES
    # ========================================================

    test_dates = dates_test

    test_observed = y_test_true_inv[:, 0]


    for i, h in enumerate(horizons):

        plt.figure(
            figsize=(15, 4)
        )

        plt.scatter(
            test_dates,
            test_observed,
            color="tab:blue",
            label="Observed (Test)"
        )

        plt.scatter(
            test_dates,
            y_test_pred_inv[:, i],
            color="tab:red",
            label=f"Predicted {h}"
        )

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

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                ts_dir,
                f"timeseries_TEST_{h}.png"
            ),
            dpi=300
        )

        plt.close()


    # ========================================================
    # 2023–2024 FOCUSED TIMESERIES
    # ========================================================

    focus_start = pd.Timestamp(
        "2023-01-01"
    )

    focus_end = pd.Timestamp(
        "2024-12-31"
    )


    observed_focus_mask = (
        (all_observed_dates >= focus_start)
        &
        (all_observed_dates <= focus_end)
    )

    observed_focus_dates = (
        all_observed_dates[
            observed_focus_mask
        ]
    )

    observed_focus_values = (
        all_observed_values[
            observed_focus_mask
        ]
    )


    pred_focus_mask = (
        (all_dates >= focus_start)
        &
        (all_dates <= focus_end)
    )

    focus_dates = (
        all_dates[
            pred_focus_mask
        ]
    )

    focus_preds = (
        all_pred[
            pred_focus_mask
        ]
    )


    for i, h in enumerate(horizons):

        plt.figure(
            figsize=(15, 4)
        )

        plt.scatter(
            observed_focus_dates,
            observed_focus_values,
            color="tab:blue",
            s=10,
            label="Observed"
        )

        plt.scatter(
            focus_dates,
            focus_preds[:, i],
            color="tab:red",
            s=10,
            label=f"Predicted {h}"
        )

        plt.xlabel(
            "Date"
        )

        plt.ylabel(
            "Salinity (g/kg)"
        )

        plt.title(
            f"2023-2024 Observed vs Predicted "
            f"Salinity - Horizon {h}"
        )

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                ts_dir,
                f"timeseries_2023_2024_{h}.png"
            ),
            dpi=300
        )

        plt.close()


    # ========================================================
    # RMSE PER SPLIT AND HORIZON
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


    rmse_dict = {
        "Split": [],
        "Horizon": [],
        "RMSE": []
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

        for i, h in enumerate(horizons):

            rmse = np.sqrt(
                np.mean(
                    (
                        y_true_split[:, i]
                        -
                        y_pred_split[:, i]
                    ) ** 2
                )
            )

            rmse_dict[
                "Split"
            ].append(
                split_name
            )

            rmse_dict[
                "Horizon"
            ].append(
                h
            )

            rmse_dict[
                "RMSE"
            ].append(
                rmse
            )


    rmse_df = pd.DataFrame(
        rmse_dict
    )


    rmse_path = os.path.join(
        csv_dir,
        "rmse_per_split_horizon.csv"
    )

    rmse_df.to_csv(
        rmse_path,
        index=False
    )

    print(
        f"RMSE saved → {rmse_path}"
    )


    # ========================================================
    # RMSE PLOT
    # ========================================================

    plt.figure(
        figsize=(8, 5)
    )

    colors = {
        "Train": "blue",
        "Validation": "green",
        "Test": "red"
    }

    for split_name in splits:

        df_split = rmse_df[
            rmse_df["Split"] == split_name
        ]

        plt.plot(
            df_split["Horizon"],
            df_split["RMSE"],
            marker="o",
            label=split_name,
            color=colors[split_name]
        )

    plt.xlabel(
        "Forecast Horizon",
        fontsize=20
    )

    plt.xticks(
        np.arange(1, 15),
        size=18
    )

    #plt.ylim(
    #    0,
    #    0.025
    #)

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
            ts_dir,
            "rmse_per_split_horizon.png"
        ),
        dpi=300
    )

    plt.close()


    print(
        f"\nFinished variant: {variant}\n"
    )


print("\n")
print("=" * 80)
print("ALL FINAL MODELS FINISHED")
print("=" * 80)