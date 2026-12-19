#! python3

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

BATCH_SIZE = 2048
TRAIN_EPOCHS = 80

FEATURE_COLS = [
    "year",
    "month",
    "day",
    "hour",
    "minute",
    "bath_is_color",
    "ph",
    "conductivity_us_cm",
    "temperature_c",
    "solids_pct",
    "titration_pts",
    "viscosity_sec",
    "color_delta_e",
    "bath_level_l",
]

TARGET_COLS = [
    "add_di_water_l",
    "add_ph_adjuster_ml",
    "add_cleaner_surfactant_l",
    "add_resin_binder_l",
    "add_pigment_paste_ml",
    "add_solvent_ml",
    "add_defoamer_ml",
    "add_biocide_ml",
]


class BathDosingMLP(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x)
        # Smooth non-negative chemical quantities
        return F.softplus(raw)


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("Reading Train and Test CSV....")
    train_df = pd.read_csv("train_bath_data.csv")
    test_df = pd.read_csv("test_bath_data.csv")

    print("Building Train and Test numpy arrays")
    X_train_raw = train_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    Y_train_raw = train_df[TARGET_COLS].to_numpy(dtype=np.float32)
    X_test_raw = test_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    Y_test_raw = test_df[TARGET_COLS].to_numpy(dtype=np.float32)

    # Fit normalization ONLY on train data to prevent data leakage
    x_mean = X_train_raw.mean(axis=0, keepdims=True)
    x_std = np.where(X_train_raw.std(axis=0, keepdims=True) < 1e-6, 1.0, X_train_raw.std(axis=0, keepdims=True))

    y_scale = np.where(Y_train_raw.max(axis=0, keepdims=True) < 1e-6, 1.0, Y_train_raw.max(axis=0, keepdims=True))
    y_scale_test = torch.tensor(y_scale, dtype=torch.float32, device=device)

    X_train = torch.tensor((X_train_raw - x_mean) / x_std, dtype=torch.float32)
    Y_train_scaled = torch.tensor(Y_train_raw / y_scale, dtype=torch.float32)

    X_test = torch.tensor((X_test_raw - x_mean) / x_std, dtype=torch.float32)
    Y_test = torch.tensor(Y_test_raw, dtype=torch.float32)

    print("creating train and test data loaders...")
    train_loader = DataLoader(TensorDataset(X_train, Y_train_scaled), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, Y_test), batch_size=BATCH_SIZE, shuffle=False)

    model = BathDosingMLP(in_features=len(FEATURE_COLS), out_features=len(TARGET_COLS)).to(device)
    criterion = nn.SmoothL1Loss(beta=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    print(model)

    print("starting training...")
    epochs = TRAIN_EPOCHS
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred_scaled = model(bx)
            loss = criterion(pred_scaled, by)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * bx.size(0)

        print(f"Epoch {epoch:02d}/{epochs} | Train Scaled Loss: {running_loss / len(X_train):.5f}")

    # Test evaluation: collect per-row test losses and print overall loss + avg, std, min, max
    model.eval()
    per_row_criterion = nn.SmoothL1Loss(beta=0.1, reduction="none")
    test_row_losses = []

    with torch.no_grad():
        for bx, by_real in test_loader:
            bx = bx.to(device)
            by_real = by_real.to(device)
            by_scaled = by_real / y_scale_test

            pred_scaled = model(bx)
            # Average across the 8 targets per row -> 1 loss value per test row
            row_loss = per_row_criterion(pred_scaled, by_scaled).mean(dim=1)
            test_row_losses.append(row_loss.cpu().numpy())

    all_test_losses = np.concatenate(test_row_losses)
    print(f"\nTest Loss (all together): {all_test_losses.mean():.5f}")
    print(
        f"Test Loss Stats | avg={all_test_losses.mean():.5f} | "
        f"std={all_test_losses.std():.5f} | "
        f"min={all_test_losses.min():.5f} | "
        f"max={all_test_losses.max():.5f}"
    )

    # Single test sample .eval() run: print only input values and output values
    sample_idx = 0
    single_x_norm = X_test[sample_idx : sample_idx + 1].to(device)
    single_x_real = X_test_raw[sample_idx]

    model.eval()
    with torch.no_grad():
        single_pred_scaled = model(single_x_norm)
        single_pred_real = (single_pred_scaled * y_scale_test).cpu().numpy()[0]

    print(f"\nSingle Test Sample #{sample_idx} — Input:")
    for f_col, f_val in zip(FEATURE_COLS, single_x_real):
        print(f"  {f_col:22s}: {f_val:.3f}")

    print(f"\nSingle Test Sample #{sample_idx} — Output:")
    for t_col, p_val in zip(TARGET_COLS, single_pred_real):
        print(f"  {t_col:26s}: {p_val:.2f}")


if __name__ == "__main__":
    main()
