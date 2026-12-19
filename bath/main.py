#! python3

from pathlib import Path

import torch
from dataset import FEATURE_COLS, TARGET_COLS, ToyDataset
from model import Network
from torch import nn
from torch.utils.data import DataLoader

BATCH_SIZE = 16
TRAIN_EPOCHS = 120
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-3

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "data" / "213" / "bath_213.csv"
MODEL_PATH = BASE_DIR / "bath_213_model.pt"

DEFAULT_SAMPLE: dict[str, float] = {
    "month": 12.0,
    "day": 16.0,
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

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu",
)


def train_and_save(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
) -> None:
    dataset = ToyDataset(str(data_path))
    train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = Network(num_inputs=len(FEATURE_COLS), num_outputs=len(TARGET_COLS)).to(
        device,
    )
    criterion = nn.SmoothL1Loss(beta=0.1)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    print(f"Training on {device} with {len(dataset)} rows...")
    avg_loss = 0.0
    for epoch in range(1, TRAIN_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x.to(device)), batch_y.to(device))
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * batch_x.size(0)

        avg_loss = running_loss / len(dataset)
        if epoch == 1 or epoch % 10 == 0 or epoch == TRAIN_EPOCHS:
            print(
                f"Epoch {epoch:02d}/{TRAIN_EPOCHS} | Train Scaled Loss: {avg_loss:.5f}",
            )

    model.save_checkpoint(
        str(model_path),
        optimizer=optimizer,
        epoch=TRAIN_EPOCHS,
        loss=avg_loss,
        norm_stats=dataset.get_norm_stats(),
    )
    print(f"Saved model checkpoint to {model_path}")


def predict_sample(
    model: Network,
    norm_stats: dict[str, torch.Tensor],
    values: dict[str, float],
) -> dict[str, float]:
    raw_row = [float(values[col]) for col in FEATURE_COLS]
    x_raw = torch.tensor([raw_row], dtype=torch.float32, device=device)
    x_norm = (x_raw - norm_stats["x_mean"].to(device)) / norm_stats["x_std"].to(device)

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
        print(f"  {col:22s}: {values[col]:.3f}")

    print("\nSingle Sample — Predicted Output:")
    for col, val in result.items():
        print(f"  {col:26s}: {val:.2f}")

    return result


if __name__ == "__main__":
    train_and_save()
    use_model()
