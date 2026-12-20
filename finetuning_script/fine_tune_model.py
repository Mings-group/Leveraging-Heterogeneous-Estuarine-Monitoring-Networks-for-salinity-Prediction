
import os
import copy
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

VARIANT = "multivariate"

LOOKBACK = 30
HORIZON = 14

MAX_EPOCHS = 50

# Fine-tuning learning rate = source learning rate * this factor.
# A smaller learning rate helps preserve useful source-site weights.
FINE_TUNE_LR_FACTOR = 0.1

# Stop if validation loss has not improved for this many epochs.
# The best validation checkpoint is restored before testing.
EARLY_STOPPING_PATIENCE = 10

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Device: {DEVICE}")


# ============================================================
# SOURCE AND TARGET PATHS
# ============================================================

SOURCE_SITE = "reedy_island"
TARGET_SITE = "fort_mifflin"

SOURCE_DIR = (
    f"../evaluation_scripts/auto_tuner_results_no_early_stoppage_{VARIANT}_"
    f"LB_30_FC_14_{SOURCE_SITE}_"
    f"updated_wind_direction_salinity_2007_2024"
)

SOURCE_MODEL_PATH = os.path.join(
    SOURCE_DIR,
    "saved_models",
    f"model_{VARIANT}.pt"
)

# fort_mifflin prepared data.
TARGET_DATA_PATH = (
    f"../preprocessing_scripts_salinity_lstm_data_updated_wind_direction_{TARGET_SITE}_"
    f"updated_splits_2007_2024_{VARIANT}.npz"
)

SOURCE_SCALER_PATH = (
    f"../preprocessing_scripts/scaler_params_updated_wind_direction_{VARIANT}_{SOURCE_SITE}_"
    f"updated_splits_2007_2024_"
    f"LB_{LOOKBACK}_FC_{HORIZON}.npz"
)

TARGET_SCALER_PATH = (
    f"../preprocessing_scripts/scaler_params_updated_wind_direction_{VARIANT}_{TARGET_SITE}_"
    f"updated_splits_2007_2024_"
    f"LB_{LOOKBACK}_FC_{HORIZON}.npz"
)

# All outputs go into a new directory.
# The source model and original target-site files are not overwritten.
OUTPUT_DIR = (
    f"fine_tuning_results_{SOURCE_SITE}_to_{TARGET_SITE}_"
    f"{VARIANT}_LB_{LOOKBACK}_FC_{HORIZON}_updated_wind_direction"
)

MODEL_DIR = os.path.join(OUTPUT_DIR, "saved_models")
CSV_DIR = os.path.join(OUTPUT_DIR, "predictions_csv")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")

for directory in [OUTPUT_DIR, MODEL_DIR, CSV_DIR, PLOT_DIR]:
    os.makedirs(directory, exist_ok=True)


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


set_seed(SEED)


# ============================================================
# MODEL ARCHITECTURE
# Must match the saved Fort Mifflin model.
# ============================================================

class SimpleLSTM(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=32,
        horizon=14,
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

        self.fc = nn.Linear(hidden_size, horizon)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)


# ============================================================
# CHECK INPUT FILES
# ============================================================

for path in [
    SOURCE_MODEL_PATH,
    TARGET_DATA_PATH,
    TARGET_SCALER_PATH,
    SOURCE_SCALER_PATH
]:
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"\nRequired file not found:\n{path}\n"
            "Check the configuration paths and filenames."
        )


# ============================================================
# LOAD PRETRAINED Fort Mifflin MODEL
# ============================================================

print("\n" + "=" * 75)
print("LOADING PRETRAINED SOURCE MODEL")
print("=" * 75)

checkpoint = torch.load(
    SOURCE_MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

# Read the architecture and training settings saved with the model.
hidden_size = int(checkpoint["hidden_size"])
num_layers = int(checkpoint["num_layers"])
dropout = float(checkpoint["dropout"])
source_input_size = int(checkpoint["input_size"])
source_horizon = int(checkpoint["horizon"])

source_learning_rate = float(checkpoint["learning_rate"])
batch_size = int(checkpoint["batch_size"])
weight_decay = float(checkpoint["weight_decay"])

if source_horizon != HORIZON:
    raise ValueError(
        f"Source model predicts {source_horizon} steps, "
        f"but HORIZON is configured as {HORIZON}."
    )

fine_tune_learning_rate = (
    source_learning_rate * FINE_TUNE_LR_FACTOR
)

print(f"Source model: {SOURCE_MODEL_PATH}")
print(f"Hidden size: {hidden_size}")
print(f"Number of layers: {num_layers}")
print(f"Dropout: {dropout}")
print(f"Input features: {source_input_size}")
print(f"Forecast horizon: {source_horizon}")
print(f"Original learning rate: {source_learning_rate:.8f}")
print(f"Fine-tuning learning rate: {fine_tune_learning_rate:.8f}")
print(f"Batch size: {batch_size}")
print(f"Weight decay: {weight_decay}")


# ============================================================
# LOAD fort_mifflin DATA
# ============================================================

print("\n" + "=" * 75)
print("LOADING fort_mifflin DATA")
print("=" * 75)

data = np.load(TARGET_DATA_PATH, allow_pickle=False)

required_keys = [
    "X_train", "y_train",
    "X_val", "y_val",
    "X_test", "y_test",
    "X_train_dates", "X_val_dates", "X_test_dates"
]

missing_keys = [
    key for key in required_keys if key not in data.files
]

if missing_keys:
    raise KeyError(
        f"Missing keys in target dataset: {missing_keys}"
    )


def make_tensor(key):
    return torch.as_tensor(
        data[key],
        dtype=torch.float32
    )


X_train = make_tensor("X_train")
y_train = make_tensor("y_train")

X_val = make_tensor("X_val")
y_val = make_tensor("y_val")

X_test = make_tensor("X_test")
y_test = make_tensor("y_test")


# ============================================================
# DATA VALIDATION
# ============================================================

if X_train.ndim != 3:
    raise ValueError(
        "Expected X arrays to have shape "
        "(samples, lookback, features)."
    )

if y_train.ndim != 2:
    raise ValueError(
        "Expected y arrays to have shape (samples, horizon)."
    )

if X_train.shape[1] != LOOKBACK:
    raise ValueError(
        f"fort_mifflin lookback is {X_train.shape[1]}, "
        f"not the configured {LOOKBACK}."
    )

if X_train.shape[2] != source_input_size:
    raise ValueError(
        "\nInput feature count mismatch!\n"
        f"Fort Mifflin model expects {source_input_size} features.\n"
        f"fort_mifflin data contains {X_train.shape[2]} features.\n"
        "The source and target must have the same input features "
        "in the same order. Do not fix this by simply changing "
        "the model's input_size."
    )

if y_train.shape[1] != HORIZON:
    raise ValueError(
        f"fort_mifflin targets contain {y_train.shape[1]} horizons, "
        f"not {HORIZON}."
    )

for split_name, X, y in [
    ("Train", X_train, y_train),
    ("Validation", X_val, y_val),
    ("Test", X_test, y_test)
]:
    if len(X) != len(y):
        raise ValueError(
            f"{split_name}: X and y have different sample counts."
        )

    if len(X) == 0:
        raise ValueError(
            f"{split_name} split is empty."
        )

    if not torch.isfinite(X).all():
        raise ValueError(
            f"{split_name} inputs contain NaN or infinite values."
        )

    if not torch.isfinite(y).all():
        raise ValueError(
            f"{split_name} targets contain NaN or infinite values."
        )

print(f"X_train: {tuple(X_train.shape)}")
print(f"y_train: {tuple(y_train.shape)}")
print(f"X_val:   {tuple(X_val.shape)}")
print(f"y_val:   {tuple(y_val.shape)}")
print(f"X_test:  {tuple(X_test.shape)}")
print(f"y_test:  {tuple(y_test.shape)}")


# ============================================================
# LOAD fort_mifflin TARGET SCALER
# ============================================================

scaler_data = np.load(TARGET_SCALER_PATH)

y_mean = np.asarray(scaler_data["y_mean"])
y_std = np.asarray(scaler_data["y_std"])

if np.any(y_std == 0):
    raise ValueError("Target salinity scaler has zero standard deviation.")


def inverse_scale(y_scaled):
    return y_scaled * y_std + y_mean


print("\nfort_mifflin output scaler:")
print(f"y_mean: {y_mean}")
print(f"y_std:  {y_std}")


# ============================================================
# IMPORTANT SCALING CHECK
# ============================================================

print("\nScaling assumption:")
print(
    "This script assumes the fort_mifflin X arrays were prepared "
    "with compatible input-feature scaling and feature order "
    "for the pretrained Fort Mifflin model."
)
print(
    "The fort_mifflin y scaler is used to convert target predictions "
    "back to fort_mifflin salinity units."
)


# ============================================================
# DATA LOADERS
# ============================================================

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=batch_size,
    shuffle=True,
    generator=generator,
    num_workers=0
)

val_loader = DataLoader(
    TensorDataset(X_val, y_val),
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)


# ============================================================
# INITIALIZE MODEL AND LOAD SOURCE WEIGHTS
# ============================================================

model = SimpleLSTM(
    input_size=source_input_size,
    hidden_size=hidden_size,
    horizon=source_horizon,
    num_layers=num_layers,
    dropout=dropout
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])

print("\nPretrained Fort Mifflin weights loaded successfully.")
print("The model will now be fine-tuned on fort_mifflin.")


# ============================================================
# FINE-TUNING
# ============================================================

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=fine_tune_learning_rate,
    weight_decay=weight_decay
)

train_losses = []
val_losses = []

best_val_loss = float("inf")
best_epoch = 0
epochs_without_improvement = 0
best_model_state = None

print("\n" + "=" * 75)
print("FINE-TUNING ON fort_mifflin")
print("=" * 75)

for epoch in range(MAX_EPOCHS):

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    model.train()
    running_train_loss = 0.0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(X_batch)
        loss = criterion(predictions, y_batch)

        loss.backward()
        optimizer.step()

        running_train_loss += loss.item()

    train_loss = running_train_loss / len(train_loader)
    train_losses.append(train_loss)

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()
    running_val_loss = 0.0

    with torch.no_grad():

        for X_batch, y_batch in val_loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)

            running_val_loss += loss.item()

    val_loss = running_val_loss / len(val_loader)
    val_losses.append(val_loss)

    # --------------------------------------------------------
    # KEEP THE BEST VALIDATION CHECKPOINT
    # --------------------------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch + 1
        epochs_without_improvement = 0

        best_model_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    else:
        epochs_without_improvement += 1

    print(
        f"Epoch {epoch + 1:03d}/{MAX_EPOCHS} | "
        f"Train MSE: {train_loss:.6f} | "
        f"Validation MSE: {val_loss:.6f} | "
        f"Best epoch: {best_epoch}"
    )

    #if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
    #
    #    print(
    #        f"\nEarly stopping at epoch {epoch + 1}; "
    #        f"best validation epoch was {best_epoch}."
    #    )
    #    break


# ============================================================
# RESTORE BEST VALIDATION MODEL
# ============================================================

if best_model_state is None:
    raise RuntimeError("No valid fine-tuned model checkpoint was saved.")

model.load_state_dict(best_model_state)
model.to(DEVICE)

print("\nFine-tuning complete.")
print(f"Best epoch: {best_epoch}")
print(f"Best validation MSE: {best_val_loss:.8f}")


# ============================================================
# SAVE LEARNING CURVE
# ============================================================

plt.figure(figsize=(9, 5))

plt.plot(
    np.arange(1, len(train_losses) + 1),
    train_losses,
    label="Fort Mifflin Train"
)

plt.plot(
    np.arange(1, len(val_losses) + 1),
    val_losses,
    label="Fort Mifflin Validation"
)

plt.axvline(
    best_epoch,
    color="black",
    linestyle="--",
    alpha=0.7,
    label=f"Best epoch ({best_epoch})"
)

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Reedy Island → Fort Mifflin Fine-Tuning")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "learning_curve.png"),
    dpi=300
)

plt.close()


# ============================================================
# SAVE FINE-TUNED MODEL
# ============================================================

fine_tuned_model_path = os.path.join(
    MODEL_DIR,
    f"fine_tuned_{SOURCE_SITE}_to_{TARGET_SITE}_{VARIANT}.pt"
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "source_site": SOURCE_SITE,
        "target_site": TARGET_SITE,
        "variant": VARIANT,
        "seed": SEED,
        "input_size": source_input_size,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "dropout": dropout,
        "horizon": source_horizon,
        "lookback": LOOKBACK,
        "source_learning_rate": source_learning_rate,
        "fine_tune_learning_rate": fine_tune_learning_rate,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
        "epochs_trained": len(train_losses),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "target_y_mean": y_mean,
        "target_y_std": y_std
    },
    fine_tuned_model_path
)

print(f"\nFine-tuned model saved to:\n{fine_tuned_model_path}")


# ============================================================
# PREDICTIONS
# ============================================================

def predict_dataset(model, X_tensor, prediction_batch_size=64):

    loader = DataLoader(
        TensorDataset(X_tensor),
        batch_size=prediction_batch_size,
        shuffle=False
    )

    model.eval()
    predictions = []

    with torch.no_grad():

        for (X_batch,) in loader:

            X_batch = X_batch.to(DEVICE)

            batch_predictions = model(X_batch)

            predictions.append(batch_predictions.cpu().numpy())

    return np.concatenate(predictions, axis=0)


y_train_pred = predict_dataset(model, X_train)
y_val_pred = predict_dataset(model, X_val)
y_test_pred = predict_dataset(model, X_test)

y_train_pred_inv = inverse_scale(y_train_pred)
y_val_pred_inv = inverse_scale(y_val_pred)
y_test_pred_inv = inverse_scale(y_test_pred)

y_train_true_inv = inverse_scale(y_train.numpy())
y_val_true_inv = inverse_scale(y_val.numpy())
y_test_true_inv = inverse_scale(y_test.numpy())


# ============================================================
# LOAD DATES
# ============================================================

dates_train = pd.to_datetime(data["X_train_dates"])
dates_val = pd.to_datetime(data["X_val_dates"])
dates_test = pd.to_datetime(data["X_test_dates"])

if not (
    len(dates_train) == len(y_train)
    and len(dates_val) == len(y_val)
    and len(dates_test) == len(y_test)
):
    raise ValueError(
        "Date-array lengths do not match the number of samples "
        "in the target dataset."
    )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

all_dates = np.concatenate([
    dates_train,
    dates_val,
    dates_test
])

all_pred = np.concatenate([
    y_train_pred_inv,
    y_val_pred_inv,
    y_test_pred_inv
])

all_true = np.concatenate([
    y_train_true_inv,
    y_val_true_inv,
    y_test_true_inv
])

prediction_dict = {"datetime": all_dates}

for i in range(HORIZON):

    prediction_dict[f"observed_{i + 1}"] = all_true[:, i]
    prediction_dict[f"predicted_{i + 1}"] = all_pred[:, i]

prediction_df = pd.DataFrame(prediction_dict)

prediction_path = os.path.join(
    CSV_DIR,
    "fort_mifflin_fine_tuned_predictions.csv"
)

prediction_df.to_csv(prediction_path, index=False)

print(f"Predictions saved to:\n{prediction_path}")


# ============================================================
# RMSE AND MAE BY SPLIT AND HORIZON
# ============================================================

splits = {
    "Train": (y_train_true_inv, y_train_pred_inv),
    "Validation": (y_val_true_inv, y_val_pred_inv),
    "Test": (y_test_true_inv, y_test_pred_inv)
}

metric_rows = []

for split_name, (truth, prediction) in splits.items():

    for i in range(HORIZON):

        errors = truth[:, i] - prediction[:, i]

        rmse = float(np.sqrt(np.mean(errors ** 2)))
        mae = float(np.mean(np.abs(errors)))

        metric_rows.append({
            "Split": split_name,
            "Horizon": i + 1,
            "RMSE": rmse,
            "MAE": mae
        })

metrics_df = pd.DataFrame(metric_rows)

metrics_path = os.path.join(
    CSV_DIR,
    "metrics_per_split_horizon.csv"
)

metrics_df.to_csv(metrics_path, index=False)

print(f"Metrics saved to:\n{metrics_path}")

print("\nTest RMSE and MAE by horizon:")
print(
    metrics_df[metrics_df["Split"] == "Test"].to_string(index=False)
)


# ============================================================
# RMSE BY HORIZON PLOT
# ============================================================

colors = {
    "Train": "blue",
    "Validation": "green",
    "Test": "red"
}

plt.figure(figsize=(9, 5))

for split_name in ["Train", "Validation", "Test"]:

    subset = metrics_df[metrics_df["Split"] == split_name]

    plt.plot(
        subset["Horizon"],
        subset["RMSE"],
        marker="o",
        label=split_name,
        color=colors[split_name]
    )

plt.xlabel("Forecast Horizon")
plt.ylabel("RMSE (g/kg)")
plt.xticks(range(1, HORIZON + 1))
plt.title("Fort Mifflin Fine-Tuned Model: RMSE by Horizon")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(PLOT_DIR, "rmse_per_split_horizon.png"),
    dpi=300
)

plt.close()



# ============================================================
# FULL TIMESERIES PLOTS
# Train + Validation + Test
# ============================================================

# Observed salinity reference series, using horizon 1
all_observed_dates = np.concatenate([
    dates_train,
    dates_val,
    dates_test
])

all_observed_values = np.concatenate([
    y_train_true_inv[:, 0],
    y_val_true_inv[:, 0],
    y_test_true_inv[:, 0]
])

# Predictions from all three splits
all_dates = np.concatenate([
    dates_train,
    dates_val,
    dates_test
])

all_pred = np.concatenate([
    y_train_pred_inv,
    y_val_pred_inv,
    y_test_pred_inv
])

val_start = dates_val[0]
test_start = dates_test[0]

for i in range(HORIZON):

    h = i + 1

    plt.figure(figsize=(15, 4))

    plt.scatter(
        all_observed_dates,
        all_observed_values,
        color="tab:blue",
        s=10,
        label="Observed"
    )

    plt.scatter(
        all_dates,
        all_pred[:, i],
        color="tab:red",
        s=10,
        label=f"Predicted {h}"
    )

    plt.axvline(
        val_start,
        color="black",
        linestyle="--",
        alpha=0.7,
        label="Validation start" if i == 0 else None
    )

    plt.axvline(
        test_start,
        color="grey",
        linestyle="--",
        alpha=0.7,
        label="Test start" if i == 0 else None
    )

    plt.xlabel("Date", fontsize=20)
    plt.xticks(fontsize=18)
    plt.ylabel("Salinity (g/kg)", fontsize=20)
    plt.yticks(fontsize=18)

    plt.title(
        f"Fort Mifflin Fine-Tuned Model: "
        f"Full Time Series — Horizon {h}"
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            f"full_timeseries_horizon_{h}.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# TEST-ONLY TIMESERIES
# ============================================================

for i in range(HORIZON):

    h = i + 1

    plt.figure(figsize=(15, 4))

    plt.scatter(
        dates_test,
        y_test_true_inv[:, 0],
        color="tab:blue",
        s=10,
        label="Observed (Test)"
    )

    plt.scatter(
        dates_test,
        y_test_pred_inv[:, i],
        color="tab:red",
        s=10,
        label=f"Predicted {h}"
    )

    plt.xlabel("Date", fontsize=20)
    plt.xticks(fontsize=18)
    plt.ylabel("Salinity (g/kg)", fontsize=20)
    plt.yticks(fontsize=18)

    plt.title(
        f"Fort Mifflin Fine-Tuned Model: "
        f"Test Time Series — Horizon {h}"
    )

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            f"test_timeseries_horizon_{h}.png"
        ),
        dpi=300
    )

    plt.close()


print("Full, test-only, time-series plots saved.")



# ============================================================
# TEST SCATTER PLOTS
# ============================================================

for i in range(HORIZON):

    truth = y_test_true_inv[:, i]
    prediction = y_test_pred_inv[:, i]

    lower = min(truth.min(), prediction.min())
    upper = max(truth.max(), prediction.max())

    plt.figure(figsize=(6, 6))

    plt.scatter(
        truth,
        prediction,
        alpha=0.5,
        s=15
    )

    plt.plot(
        [lower, upper],
        [lower, upper],
        "r--",
        label="1:1 line"
    )

    plt.xlabel(f"Observed salinity (horizon {i + 1})")
    plt.ylabel(f"Predicted salinity (horizon {i + 1})")
    plt.title(f"Fort Mifflin Test Scatter: Horizon {i + 1}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            f"test_scatter_horizon_{i + 1}.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# SUMMARY
# ============================================================

test_metrics = metrics_df[metrics_df["Split"] == "Test"]

summary = pd.DataFrame([{
    "Source_Site": SOURCE_SITE,
    "Target_Site": TARGET_SITE,
    "Variant": VARIANT,
    "Seed": SEED,
    "Best_Epoch": best_epoch,
    "Best_Validation_MSE": best_val_loss,
    "Mean_Test_RMSE_Across_Horizons": test_metrics["RMSE"].mean(),
    "Std_Test_RMSE_Across_Horizons": test_metrics["RMSE"].std(),
    "Mean_Test_MAE_Across_Horizons": test_metrics["MAE"].mean()
}])

summary_path = os.path.join(
    CSV_DIR,
    "fine_tuning_summary.csv"
)

summary.to_csv(summary_path, index=False)

print("\n" + "=" * 75)
print("Fort Mifflin FINE-TUNING FINISHED")
print("=" * 75)
print(summary.to_string(index=False))
print(f"\nAll outputs saved under:\n{OUTPUT_DIR}")
