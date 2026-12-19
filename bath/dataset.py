import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, TensorDataset

# Note: 'year' is stored in bath_213.csv for reference, intentionally excluded here.
FEATURE_COLS: list[str] = [
    "month",
    "day",
    "hour",
    "minute",
    "total_acid",
    "cr3",
    "ph_lab",
    "fe_ppm",
    "zr",
    "baskets_since_dose",
    "days_since_last_dose",
    "days_since_filter_change",
]

TARGET_COLS: list[str] = [
    "add_surtec_l",
    "add_seconds",
    "ph_balance",
    "replace_filter",
]


class ToyDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        file_path: str,
        x_mean: torch.Tensor | None = None,
        x_std: torch.Tensor | None = None,
        y_scale: torch.Tensor | None = None,
    ) -> None:
        self.x_mean: torch.Tensor
        self.x_std: torch.Tensor
        self.y_scale: torch.Tensor
        self._dataset: TensorDataset = self._load_data(
            file_path,
            x_mean=x_mean,
            x_std=x_std,
            y_scale=y_scale,
        )

    def _load_data(
        self,
        file_name: str,
        x_mean: torch.Tensor | None = None,
        x_std: torch.Tensor | None = None,
        y_scale: torch.Tensor | None = None,
    ) -> TensorDataset:
        data = pd.read_csv(file_name)
        x_raw = data[FEATURE_COLS].to_numpy(dtype=np.float32)
        y_raw = data[TARGET_COLS].to_numpy(dtype=np.float32)

        if x_mean is None:
            self.x_mean = torch.tensor(x_raw.mean(axis=0, keepdims=True), dtype=torch.float32)
        else:
            self.x_mean = x_mean.detach().cpu().to(dtype=torch.float32)

        if x_std is None:
            std_raw = x_raw.std(axis=0, keepdims=True)
            self.x_std = torch.tensor(np.where(std_raw < 1e-6, 1.0, std_raw), dtype=torch.float32)
        else:
            self.x_std = x_std.detach().cpu().to(dtype=torch.float32)

        if y_scale is None:
            max_raw = y_raw.max(axis=0, keepdims=True)
            self.y_scale = torch.tensor(
                np.where(max_raw < 1e-6, 1.0, max_raw),
                dtype=torch.float32,
            )
        else:
            self.y_scale = y_scale.detach().cpu().to(dtype=torch.float32)

        x_norm = (torch.tensor(x_raw, dtype=torch.float32) - self.x_mean) / self.x_std
        y_scaled = torch.tensor(y_raw, dtype=torch.float32) / self.y_scale
        return TensorDataset(x_norm, y_scaled)

    def get_norm_stats(self) -> dict[str, torch.Tensor]:
        return {
            "x_mean": self.x_mean,
            "x_std": self.x_std,
            "y_scale": self.y_scale,
        }

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self._dataset[index]
        return x, y

    def __len__(self) -> int:
        return len(self._dataset)
