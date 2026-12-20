#! python3

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from const import DEVICE as device
from dataset import (
    BINARY_TARGET_COLS,
    CONTINUOUS_TARGET_COLS,
    FEATURE_COLS,
    MODEL_INPUT_DIM,
    NUM_TIME_FEATURES,
    TARGET_COLS,
    ToyDataset,
    encode_raw_features,
    prepare_training_dataframe,
)
from model import Network
from torch import nn
from torch.utils.data import DataLoader

BATCH_SIZE = 24
TRAIN_EPOCHS = 150
LEARNING_RATE = 1.5e-3
WEIGHT_DECAY = 2e-3
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
TIME_BLACKOUT_P = 0.50
MAX_TIME_SCALE = 0.08
DROPOUT_P = 0.15
RECENCY_DECAY = 0.20
SEED = 42

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "data" / "213" / "bath_213.csv"
MODEL_PATH = BASE_DIR / "bath_213_model.pt"

DEFAULT_SAMPLE: dict[str, float] = {
    "month": 12.0,
    "day": 16.0,
    "day_of_week": 2.0,
    "hour": 6.0,
    "minute": 30.0,
    "total_acid": 14.1,
    "cr3": 54.4,
    "ph_lab": 4.8,
    "fe_ppm": 13.0,
    "zr": 151.0,
    "baskets_since_dose": 90.0,
    "days_since_last_dose": 7.6,
    "days_since_filter_change": 37.0,
}


def _stratified_split(
    df: pd.DataFrame,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratify Train / Val / Test across years so all protocol eras are balanced."""
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    group_col = "year" if "year" in df.columns else "month"
    for _, grp in df.groupby(group_col):
        perm = rng.permutation(grp.index.to_numpy())
        n = len(perm)
        n_test = max(1, int(round(test_frac * n)))
        n_val = max(1, int(round(val_frac * n)))
        test_idx.extend(perm[:n_test].tolist())
        val_idx.extend(perm[n_test : n_test + n_val].tolist())
        train_idx.extend(perm[n_test + n_val :].tolist())

    return (
        df.loc[train_idx].reset_index(drop=True),
        df.loc[val_idx].reset_index(drop=True),
        df.loc[test_idx].reset_index(drop=True),
    )


def _compute_train_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Sharp SmoothL1 on continuous dosing + standard SmoothL1 on binary targets."""
    num_cont = len(CONTINUOUS_TARGET_COLS)
    loss_cont = F.smooth_l1_loss(
        pred[:, :num_cont],
        target[:, :num_cont],
        beta=0.02,
        reduction="none",
    ).mean(dim=1)
    loss_bin = F.smooth_l1_loss(
        pred[:, num_cont:],
        target[:, num_cont:],
        beta=0.10,
        reduction="none",
    ).mean(dim=1)
    per_row = 0.6 * loss_cont + 0.4 * loss_bin
    return (per_row * weights).mean()


def _evaluate_split(
    model: Network,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    y_scale: torch.Tensor,
    eval_criterion: nn.Module,
    split_name: str,
) -> None:
    model.eval()
    preds_list: list[np.ndarray] = []
    trues_list: list[np.ndarray] = []
    scale_np = y_scale.cpu().numpy()
    total_scaled_loss = 0.0
    total_rows = 0

    with torch.no_grad():
        for bx, by, _ in loader:
            pred_scaled = model(bx.to(device))
            batch_loss = eval_criterion(pred_scaled, by.to(device))
            total_scaled_loss += float(batch_loss.item()) * bx.size(0)
            total_rows += bx.size(0)

            preds_list.append(pred_scaled.cpu().numpy() * scale_np)
            trues_list.append(by.numpy() * scale_np)

    preds = np.concatenate(preds_list, axis=0)
    trues = np.concatenate(trues_list, axis=0)
    scaled_loss = total_scaled_loss / max(1, total_rows)

    mae_l = float(np.abs(preds[:, 0] - trues[:, 0]).mean())
    rmse_l = float(np.sqrt(((preds[:, 0] - trues[:, 0]) ** 2).mean()))
    mae_s = float(np.abs(preds[:, 1] - trues[:, 1]).mean())
    ph_acc = float(((preds[:, 2] >= 0.5) == (trues[:, 2] >= 0.5)).mean())
    rf_acc = float(((preds[:, 3] >= 0.5) == (trues[:, 3] >= 0.5)).mean())

    print(
        f"[{split_name:5s}] Scaled Loss: {scaled_loss:.5f} | "
        f"SurTec MAE: {mae_l:5.2f} L (RMSE: {rmse_l:5.2f} L) | "
        f"Pump MAE: {mae_s:6.1f} s | "
        f"pH Acc: {ph_acc:.1%} | Filter Acc: {rf_acc:.1%}",
    )


def train_and_save(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
) -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    full_df = prepare_training_dataframe(pd.read_csv(data_path))
    train_df, val_df, test_df = _stratified_split(
        full_df,
        val_frac=VAL_FRACTION,
        test_frac=TEST_FRACTION,
        seed=SEED,
    )

    train_dataset = ToyDataset(dataframe=train_df, recency_decay=RECENCY_DECAY)
    norm_stats = train_dataset.get_norm_stats()
    val_dataset = ToyDataset(
        dataframe=val_df,
        x_mean=norm_stats["x_mean"],
        x_std=norm_stats["x_std"],
        y_scale=norm_stats["y_scale"],
    )
    test_dataset = ToyDataset(
        dataframe=test_df,
        x_mean=norm_stats["x_mean"],
        x_std=norm_stats["x_std"],
        y_scale=norm_stats["y_scale"],
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=len(val_dataset), shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset), shuffle=False)

    model = Network(
        num_inputs=MODEL_INPUT_DIM,
        num_outputs=len(TARGET_COLS),
        hidden_width=96,
        num_blocks=2,
        num_time_features=NUM_TIME_FEATURES,
        num_binary_outputs=len(BINARY_TARGET_COLS),
        time_blackout_p=TIME_BLACKOUT_P,
        max_time_scale=MAX_TIME_SCALE,
        dropout_p=DROPOUT_P,
        use_hurdle_gate=True,
    ).to(device)

    eval_criterion = nn.SmoothL1Loss(beta=0.1)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=TRAIN_EPOCHS,
        eta_min=1e-5,
    )

    print(
        f"Training on {device} | Train: {len(train_dataset)}, "
        f"Val: {len(val_dataset)}, Test: {len(test_dataset)} rows...",
    )

    best_val_loss = float("inf")
    best_epoch = 1

    for epoch in range(1, TRAIN_EPOCHS + 1):
        model.train()
        running_train_scaled = 0.0
        for bx, by, bw in train_loader:
            bx_dev = bx.to(device)
            by_dev = by.to(device)
            bw_dev = bw.to(device)

            optimizer.zero_grad()
            pred = model(bx_dev)
            loss = _compute_train_loss(pred, by_dev, bw_dev)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                running_train_scaled += float(
                    eval_criterion(pred, by_dev).item(),
                ) * bx.size(0)

        scheduler.step()
        train_scaled_loss = running_train_scaled / len(train_dataset)

        model.eval()
        running_val_scaled = 0.0
        with torch.no_grad():
            for vx, vy, _ in val_loader:
                v_loss = eval_criterion(model(vx.to(device)), vy.to(device))
                running_val_scaled += float(v_loss.item()) * vx.size(0)
        val_scaled_loss = running_val_scaled / len(val_dataset)

        if val_scaled_loss < best_val_loss:
            best_val_loss = val_scaled_loss
            best_epoch = epoch
            model.save_checkpoint(
                str(model_path),
                optimizer=optimizer,
                epoch=epoch,
                loss=val_scaled_loss,
                norm_stats=norm_stats,
            )

        if epoch == 1 or epoch % 15 == 0 or epoch == TRAIN_EPOCHS:
            print(
                f"Epoch {epoch:03d}/{TRAIN_EPOCHS} | "
                f"Train Scaled Loss: {train_scaled_loss:.5f} | "
                f"Val Scaled Loss: {val_scaled_loss:.5f} "
                f"(Best: {best_val_loss:.5f} @ ep {best_epoch})",
            )

    best_model, _ = Network.load_checkpoint(str(model_path), device=device)
    print(f"\nLoaded best model from epoch {best_epoch}:")
    _evaluate_split(
        best_model,
        train_loader,
        norm_stats["y_scale"],
        eval_criterion,
        "TRAIN",
    )
    _evaluate_split(
        best_model,
        val_loader,
        norm_stats["y_scale"],
        eval_criterion,
        "VAL",
    )
    _evaluate_split(
        best_model,
        test_loader,
        norm_stats["y_scale"],
        eval_criterion,
        "TEST",
    )


def predict_sample(
    model: Network,
    norm_stats: dict[str, torch.Tensor],
    values: dict[str, float],
) -> dict[str, float]:
    enriched = dict(values)
    if "day_of_week" not in enriched:
        today_yr = date.today().year
        month = max(1, min(12, int(round(enriched["month"]))))
        day = max(1, min(28, int(round(enriched["day"]))))
        enriched["day_of_week"] = float(date(today_yr, month, day).weekday())

    raw_row = np.array(
        [[float(enriched[col]) for col in FEATURE_COLS]],
        dtype=np.float32,
    )
    enc_row = encode_raw_features(raw_row)

    x_enc = torch.tensor(enc_row, dtype=torch.float32, device=device)
    x_norm = (x_enc - norm_stats["x_mean"].to(device)) / norm_stats["x_std"].to(device)

    model.eval()
    with torch.no_grad():
        pred_real = (model(x_norm) * norm_stats["y_scale"].to(device)).cpu().tolist()[0]

    return dict(zip(TARGET_COLS, pred_real, strict=True))


def use_model(
    model_path: Path = MODEL_PATH,
    sample_input: dict[str, float] | None = None,
) -> dict[str, float]:
    model, checkpoint = Network.load_checkpoint(
        str(model_path),
        device=device,
        for_training=False,
    )
    values = sample_input if sample_input is not None else DEFAULT_SAMPLE
    result = predict_sample(model, checkpoint["norm_stats"], values)

    print("\nSingle Sample — Input:")
    for col in FEATURE_COLS:
        print(f"  {col:24s}: {values[col]:.3f}")

    print("\nSingle Sample — Predicted Output:")
    for col, val in result.items():
        print(f"  {col:26s}: {val:.2f}")

    print("\nTime Boundary Check (Same Bath Chemistry):")
    for label, overrides in [
        ("00:00 (hour=0, min=0)", {"hour": 0.0, "minute": 0.0}),
        ("00:59 (hour=0, min=59)", {"hour": 0.0, "minute": 59.0}),
        ("06:30 (default morning)", {"hour": 6.0, "minute": 30.0}),
        ("23:00 (hour=23, min=0)", {"hour": 23.0, "minute": 0.0}),
        ("23:59 (hour=23, min=59)", {"hour": 23.0, "minute": 59.0}),
    ]:
        probe = {**values, **overrides}
        probe_out = predict_sample(model, checkpoint["norm_stats"], probe)
        print(
            f"  {label:25s} -> SurTec: {probe_out['add_surtec_l']:5.2f} L | "
            f"Pump: {probe_out['add_seconds']:5.0f} s",
        )

    return result


if __name__ == "__main__":
    train_and_save()
    use_model()