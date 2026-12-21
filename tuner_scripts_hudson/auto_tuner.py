import numpy as np
import torch
import torch.nn as nn
import random
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import os
import pandas as pd
import optuna
import gc


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

VARIANTS = [
    #"bivariate",
    "multivariate"
]

LOOKBACK = 30
HORIZON = 14

N_TRIALS = 100
MAX_EPOCHS = 50


# ============================================================
# EARLY STOPPING
# ============================================================
#
# IMPORTANT:
#
# Early stopping is intentionally DISABLED.
#
# Every trial is allowed to train for the full
# MAX_EPOCHS unless Optuna's pruning mechanism
# terminates the trial.
#
# ============================================================

EARLY_STOPPING_ENABLED = False


# ============================================================
# OPTUNA SEARCH SPACE
# ============================================================
#
# These are intentionally broad and follow the structure
# of the Murder Kill River autotuner.
#
# Optuna decides which combinations to test.
#
# ============================================================

HIDDEN_SIZE_VALUES = [
    16,
    32,
    64,
    96,
    128,
    192,
    256
]

NUM_LAYERS_MIN = 1
NUM_LAYERS_MAX = 4

DROPOUT_MIN = 0.0
DROPOUT_MAX = 0.5

LR_MIN = 1e-5
LR_MAX = 1e-2

WEIGHT_DECAY_MIN = 1e-8
WEIGHT_DECAY_MAX = 1e-2

BATCH_SIZE_VALUES = [
    16,
    32,
    64,
    128,
    256
]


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
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {DEVICE}")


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

        # Use final timestep
        out = out[:, -1, :]

        out = self.fc(out)

        return out


# ============================================================
# RUN AUTO-TUNING PER VARIANT
# ============================================================

for variant in VARIANTS:

    print("\n")
    print("=" * 80)
    print(f"AUTO-TUNING: {variant}")
    print("=" * 80)

    set_seed(SEED)


    # ========================================================
    # OUTPUT DIRECTORIES
    # ========================================================

    base_dir = (
        f"auto_tuning_results_"
        f"{variant}_LB_{LOOKBACK}_FC_{HORIZON}_"
        f"port_albany_updated_wind_direction"
    )

    lc_dir = os.path.join(
        base_dir,
        "learning_curves"
    )

    os.makedirs(
        base_dir,
        exist_ok=True
    )

    os.makedirs(
        lc_dir,
        exist_ok=True
    )


    # ========================================================
    # LOAD DATA
    # ========================================================

    data = np.load(
        f"../preprocess_hudson/salinity_lstm_data_hudson_port_albany_updated_wind_direction_{variant}.npz"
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


    # ========================================================
    # LOAD SCALER
    # ========================================================

    scaler_data = np.load(
        f"../preprocess_hudson/scaler_params_hudson_updated_wind_direction_{variant}_"
        f"port_albany_"
        f"LB_{LOOKBACK}_FC_{HORIZON}.npz"
    )

    y_mean = scaler_data["y_mean"]
    y_std = scaler_data["y_std"]


    # ========================================================
    # DATASETS
    # ========================================================

    train_dataset = TensorDataset(
        X_train,
        y_train
    )

    val_dataset = TensorDataset(
        X_val,
        y_val
    )


    # ========================================================
    # OPTUNA OBJECTIVE
    # ========================================================

    def objective(trial):

        # ----------------------------------------------------
        # Trial-specific seed
        # ----------------------------------------------------
        #
        # This follows the Murder Kill tuner.
        #
        # Trial 0 -> seed 42
        # Trial 1 -> seed 43
        # Trial 2 -> seed 44
        # etc.
        #
        # ----------------------------------------------------

        trial_seed = SEED + trial.number

        set_seed(trial_seed)


        # ----------------------------------------------------
        # HYPERPARAMETERS
        # ----------------------------------------------------

        hidden_size = trial.suggest_categorical(
            "hidden_size",
            HIDDEN_SIZE_VALUES
        )

        n_layer = trial.suggest_int(
            "num_layers",
            NUM_LAYERS_MIN,
            NUM_LAYERS_MAX
        )

        dropout = trial.suggest_float(
            "dropout",
            DROPOUT_MIN,
            DROPOUT_MAX
        )

        lr = trial.suggest_float(
            "learning_rate",
            LR_MIN,
            LR_MAX,
            log=True
        )

        batch_size = trial.suggest_categorical(
            "batch_size",
            BATCH_SIZE_VALUES
        )

        weight_decay = trial.suggest_float(
            "weight_decay",
            WEIGHT_DECAY_MIN,
            WEIGHT_DECAY_MAX,
            log=True
        )


        # ----------------------------------------------------
        # PRINT TRIAL CONFIGURATION
        # ----------------------------------------------------

        print("\n")
        print("-" * 80)
        print(
            f"Trial {trial.number + 1}/{N_TRIALS}"
        )
        print("-" * 80)

        print(
            f"Trial seed    = {trial_seed}"
        )

        print(
            f"hidden_size   = {hidden_size}"
        )

        print(
            f"num_layers    = {n_layer}"
        )

        print(
            f"dropout       = {dropout:.4f}"
        )

        print(
            f"learning_rate = {lr:.8f}"
        )

        print(
            f"batch_size    = {batch_size}"
        )

        print(
            f"weight_decay  = {weight_decay:.10f}"
        )


        # ----------------------------------------------------
        # DATA LOADERS
        # ----------------------------------------------------

        generator = torch.Generator()

        generator.manual_seed(
            trial_seed
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False
        )


        # ----------------------------------------------------
        # MODEL
        # ----------------------------------------------------

        model = SimpleLSTM(
            input_size=X_train.shape[2],
            hidden_size=hidden_size,
            horizon=y_train.shape[1],
            num_layers=n_layer,
            dropout=dropout
        ).to(DEVICE)


        # ----------------------------------------------------
        # LOSS
        # ----------------------------------------------------

        criterion = nn.MSELoss()


        # ----------------------------------------------------
        # OPTIMIZER
        # ----------------------------------------------------

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )


        # ----------------------------------------------------
        # TRACKING
        # ----------------------------------------------------

        train_losses = []

        val_losses = []

        best_val_loss = float("inf")

        best_epoch = 0

        best_model_state = None


        # ====================================================
        # TRAINING LOOP
        # ====================================================

        for epoch in range(MAX_EPOCHS):


            # ------------------------------------------------
            # TRAIN
            # ------------------------------------------------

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


            # ------------------------------------------------
            # VALIDATION
            # ------------------------------------------------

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


            # ------------------------------------------------
            # PRINT PROGRESS
            # ------------------------------------------------

            print(
                f"Epoch {epoch + 1:03d}/{MAX_EPOCHS} | "
                f"Train MSE: {train_loss:.6f} | "
                f"Val MSE: {val_loss:.6f}"
            )


            # ------------------------------------------------
            # SAVE BEST VALIDATION RESULT
            # ------------------------------------------------
            #
            # This does NOT stop training.
            #
            # We simply remember which epoch produced
            # the lowest validation MSE.
            #
            # ------------------------------------------------

            if val_loss < best_val_loss:

                best_val_loss = val_loss

                best_epoch = epoch + 1

                best_model_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                }


            # ------------------------------------------------
            # REPORT TO OPTUNA
            # ------------------------------------------------

            trial.report(
                val_loss,
                epoch
            )


            # ------------------------------------------------
            # OPTUNA HYPERBAND PRUNING
            # ------------------------------------------------
            #
            # IMPORTANT:
            #
            # This is NOT manual early stopping.
            #
            # Hyperband decides whether a trial is
            # sufficiently poor compared with other
            # trials to justify stopping it.
            #
            # ------------------------------------------------

            if trial.should_prune():

                print(
                    f"Trial {trial.number} PRUNED at "
                    f"epoch {epoch + 1}"
                )


                # --------------------------------------------
                # Save learning curve before pruning
                # --------------------------------------------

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
                    f"{variant} | "
                    f"Trial {trial.number} | "
                    f"PRUNED"
                )

                plt.legend()

                plt.grid(True)

                plt.tight_layout()


                filename = os.path.join(
                    lc_dir,
                    f"trial_{trial.number:03d}_pruned.png"
                )

                plt.savefig(
                    filename,
                    dpi=300
                )

                plt.close()


                # --------------------------------------------
                # Clean up before pruning
                # --------------------------------------------

                del model

                del optimizer

                gc.collect()

                if torch.cuda.is_available():

                    torch.cuda.empty_cache()


                raise optuna.TrialPruned()


        # ====================================================
        # NO EARLY STOPPING
        # ====================================================
        #
        # If the trial was not pruned by Hyperband,
        # it reaches this point only after completing
        # ALL MAX_EPOCHS.
        #
        # There is intentionally NO:
        #
        #     if epochs_without_improvement >= patience:
        #         break
        #
        # ====================================================


        # ====================================================
        # SAVE LEARNING CURVE
        # ====================================================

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
            f"{variant} | "
            f"Trial {trial.number} | "
            f"h={hidden_size} | "
            f"layers={n_layer} | "
            f"do={dropout:.3f} | "
            f"lr={lr:.5f} | "
            f"bs={batch_size}"
        )

        plt.legend()

        plt.grid(True)

        plt.tight_layout()


        filename = os.path.join(
            lc_dir,
            f"trial_{trial.number:03d}_"
            f"h{hidden_size}_"
            f"l{n_layer}_"
            f"d{dropout:.3f}_"
            f"lr{lr:.6f}_"
            f"bs{batch_size}.png"
        )

        plt.savefig(
            filename,
            dpi=300
        )

        plt.close()


        # ====================================================
        # SAVE TRIAL INFORMATION
        # ====================================================

        trial.set_user_attr(
            "best_epoch",
            best_epoch
        )

        trial.set_user_attr(
            "actual_epochs",
            len(train_losses)
        )

        trial.set_user_attr(
            "final_train_loss",
            train_losses[-1]
        )

        trial.set_user_attr(
            "final_val_loss",
            val_losses[-1]
        )

        trial.set_user_attr(
            "best_val_loss",
            best_val_loss
        )


        # ====================================================
        # CLEAN UP
        # ====================================================

        del best_model_state

        del model

        del optimizer

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()


        # ====================================================
        # OBJECTIVE VALUE
        # ====================================================
        #
        # Optuna minimizes the BEST validation MSE
        # encountered during the trial.
        #
        # ====================================================

        return best_val_loss


    # ========================================================
    # CREATE OPTUNA STUDY
    # ========================================================

    sampler = optuna.samplers.TPESampler(
        seed=SEED,
        multivariate=True
    )


    # ========================================================
    # HYPERBAND PRUNER
    # ========================================================

    pruner = optuna.pruners.HyperbandPruner(
        min_resource=5,
        max_resource=MAX_EPOCHS,
        reduction_factor=3
    )


    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        study_name=f"salinity_{variant}"
    )


    # ========================================================
    # RUN AUTO-TUNING
    # ========================================================

    print("\n")
    print("=" * 80)
    print(f"STARTING OPTUNA FOR {variant}")
    print("=" * 80)

    print(
        f"Number of trials: {N_TRIALS}"
    )

    print(
        f"Maximum epochs per trial: {MAX_EPOCHS}"
    )

    print(
        "Early stopping: DISABLED"
    )

    print(
        "Sampler: Multivariate TPE"
    )

    print(
        "Pruner: Hyperband"
    )


    study.optimize(
        objective,
        n_trials=N_TRIALS,
        gc_after_trial=True
    )


    # ========================================================
    # SAVE ALL TRIAL RESULTS
    # ========================================================

    results_df = study.trials_dataframe()

    results_df = results_df.sort_values(
        "value",
        ascending=True
    ).reset_index(
        drop=True
    )


    results_path = os.path.join(
        base_dir,
        "auto_tuning_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )


    # ========================================================
    # BEST CONFIGURATION
    # ========================================================

    best_trial = study.best_trial

    best_params = best_trial.params


    best_results = {
        "variant": variant,
        "trial": best_trial.number,
        "best_val_loss": best_trial.value,
        "best_epoch": best_trial.user_attrs.get(
            "best_epoch",
            np.nan
        ),
        "actual_epochs": best_trial.user_attrs.get(
            "actual_epochs",
            np.nan
        ),
        **best_params
    }


    best_df = pd.DataFrame(
        [best_results]
    )


    best_path = os.path.join(
        base_dir,
        "best_configuration.csv"
    )

    best_df.to_csv(
        best_path,
        index=False
    )


    # ========================================================
    # TOP 10 TRIALS
    # ========================================================

    completed_trials = [
        trial
        for trial in study.trials
        if trial.state
        == optuna.trial.TrialState.COMPLETE
    ]


    if len(completed_trials) > 0:

        top_trials = sorted(
            completed_trials,
            key=lambda x: x.value
        )[:10]


        top10 = []


        for trial in top_trials:

            row = {
                "trial": trial.number,
                "val_loss": trial.value,
                "best_epoch":
                    trial.user_attrs.get(
                        "best_epoch",
                        np.nan
                    ),
                **trial.params
            }

            top10.append(
                row
            )


        top10_df = pd.DataFrame(
            top10
        )


        top10_path = os.path.join(
            base_dir,
            "top_10_configurations.csv"
        )

        top10_df.to_csv(
            top10_path,
            index=False
        )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print("\n")
    print("=" * 80)
    print(f"AUTO-TUNING COMPLETE: {variant}")
    print("=" * 80)


    print("\nBEST TRIAL:")

    print(
        f"Trial number: {best_trial.number}"
    )

    print(
        f"Best validation MSE: "
        f"{best_trial.value:.8f}"
    )

    print(
        f"Best epoch: "
        f"{best_trial.user_attrs.get('best_epoch', 'N/A')}"
    )


    print("\nBEST HYPERPARAMETERS:")

    for parameter, value in best_trial.params.items():

        print(
            f"  {parameter}: {value}"
        )


    print("\nTOP 10 CONFIGURATIONS:")

    if len(completed_trials) > 0:

        print(
            top10_df.to_string(
                index=False
            )
        )


    print("\nResults saved to:")

    print(
        base_dir
    )


print("\n")
print("=" * 80)
print("ALL AUTO-TUNING RUNS COMPLETE")
print("=" * 80)