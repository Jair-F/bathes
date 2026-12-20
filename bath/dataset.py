import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from torch.utils.data import Dataset, TensorDataset

FloatArray = npt.NDArray[np.float32]

# External API contract used by app.py and 213.html
FEATURE_COLS: list[str] = [
    "month",
    "day",
    "day_of_week",  # 0 = Monday .. 6 = Sunday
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

ENCODED_TIME_COLS: list[str] = [
    "doy_sin",
    "doy_cos",
    "dow_sin",
    "dow_cos",
    "tod_sin",
    "tod_cos",
]
CHEM_COLS: list[str] = FEATURE_COLS[5:]
ENGINEERED_COLS: list[str] = [
    "baskets_per_day",
    "cr3_to_acid",
    "log_baskets_since_dose",
    "log_days_since_last_dose",
    "log_days_since_filter_change",
]

NUM_TIME_FEATURES: int = len(ENCODED_TIME_COLS)  # 6
MODEL_INPUT_DIM: int = (
    len(ENCODED_TIME_COLS) + len(CHEM_COLS) + len(ENGINEERED_COLS)
)  # 19

CONTINUOUS_TARGET_COLS: list[str] = [
    "add_surtec_l",
    "add_seconds",
]
BINARY_TARGET_COLS: list[str] = [
    "ph_balance",
    "replace_filter",
]
TARGET_COLS: list[str] = CONTINUOUS_TARGET_COLS + BINARY_TARGET_COLS

_DAYS_BEFORE_MONTH: FloatArray = np.array(
    [0, 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334],
    dtype=np.float32,
)


def prepare_training_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure day_of_week exists and replace legacy 00:00 CSV placeholders with 08:00."""
    out = df.copy()
    if "day_of_week" not in out.columns:
        dt = pd.to_datetime(out[["year", "month", "day"]])
        out["day_of_week"] = dt.dt.dayofweek.astype(np.float32)

    legacy_missing_time = (out["hour"] == 0) & (out["minute"] == 0)
    if legacy_missing_time.any():
        out.loc[legacy_missing_time, "hour"] = 8.0
    return out


def encode_raw_features(x_raw: FloatArray) -> FloatArray:
    """
    Transform raw (N, 13) array matching FEATURE_COLS into (N, 19) smooth cyclical
    time coordinates in [-1, 1] + bath chemistry + operational domain ratios.
    """
    month_idx = np.clip(np.rint(x_raw[:, 0]).astype(np.int64), 1, 12)
    day = np.clip(x_raw[:, 1], 1.0, 31.0)
    dow = np.clip(x_raw[:, 2], 0.0, 6.0)
    hour = np.clip(x_raw[:, 3], 0.0, 23.0)
    minute = np.clip(x_raw[:, 4], 0.0, 59.0)

    # 1. Day of year circle (smoothly wraps Dec 31 -> Jan 1)
    doy = _DAYS_BEFORE_MONTH[month_idx] + day
    doy_rad = 2.0 * np.pi * (doy - 1.0) / 365.0
    doy_sin = np.sin(doy_rad)
    doy_cos = np.cos(doy_rad)

    # 2. Day of week circle (smoothly wraps Sun -> Mon)
    dow_rad = 2.0 * np.pi * dow / 7.0
    dow_sin = np.sin(dow_rad)
    dow_cos = np.cos(dow_rad)

    # 3. Time of day circle (smoothly wraps 23:59 -> 00:00 -> 00:01 with no step jump)
    mins = hour * 60.0 + minute
    tod_rad = 2.0 * np.pi * mins / 1440.0
    tod_sin = np.sin(tod_rad)
    tod_cos = np.cos(tod_rad)

    time_block = np.stack(
        [doy_sin, doy_cos, dow_sin, dow_cos, tod_sin, tod_cos],
        axis=1,
    ).astype(np.float32)

    chem = x_raw[:, 5:].astype(np.float32)
    total_acid = np.maximum(chem[:, 0:1], 0.0)
    cr3 = np.maximum(chem[:, 1:2], 0.0)
    bsk = np.maximum(chem[:, 5:6], 0.0)
    d_dose = np.maximum(chem[:, 6:7], 0.0)
    d_filt = np.maximum(chem[:, 7:8], 0.0)

    baskets_per_day = bsk / (d_dose + 0.5)
    cr3_to_acid = cr3 / (total_acid + 0.5)
    eng_block = np.concatenate(
        [
            baskets_per_day,
            cr3_to_acid,
            np.log1p(bsk),
            np.log1p(d_dose),
            np.log1p(d_filt),
        ],
        axis=1,
    ).astype(np.float32)

    encoded: FloatArray = np.concatenate(
        [time_block, chem, eng_block],
        axis=1,
    ).astype(np.float32)
    return encoded


class ToyDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        file_path: str | None = None,
        dataframe: pd.DataFrame | None = None,
        x_mean: torch.Tensor | None = None,
        x_std: torch.Tensor | None = None,
        y_scale: torch.Tensor | None = None,
        recency_decay: float = 0.0,
    ) -> None:
        if dataframe is None:
            if file_path is None:
                raise ValueError("Provide either file_path or dataframe.")
            dataframe = pd.read_csv(file_path)

        cleaned_df = prepare_training_dataframe(dataframe)

        self.x_mean: torch.Tensor
        self.x_std: torch.Tensor
        self.y_scale: torch.Tensor
        self._dataset: TensorDataset = self._build_tensors(
            cleaned_df,
            x_mean=x_mean,
            x_std=x_std,
            y_scale=y_scale,
            recency_decay=recency_decay,
        )

    def _build_tensors(
        self,
        data: pd.DataFrame,
        x_mean: torch.Tensor | None,
        x_std: torch.Tensor | None,
        y_scale: torch.Tensor | None,
        recency_decay: float,
    ) -> TensorDataset:
        x_raw: FloatArray = data[FEATURE_COLS].to_numpy(dtype=np.float32)
        x_enc = encode_raw_features(x_raw)
        y_raw: FloatArray = data[TARGET_COLS].to_numpy(dtype=np.float32)

        if x_mean is None:
            self.x_mean = torch.tensor(
                x_enc.mean(axis=0, keepdims=True),
                dtype=torch.float32,
            )
        else:
            self.x_mean = x_mean.detach().cpu().to(dtype=torch.float32)

        if x_std is None:
            std_raw = x_enc.std(axis=0, keepdims=True)
            self.x_std = torch.tensor(
                np.where(std_raw < 1e-6, 1.0, std_raw),
                dtype=torch.float32,
            )
        else:
            self.x_std = x_std.detach().cpu().to(dtype=torch.float32)

        if y_scale is None:
            max_raw = y_raw.max(axis=0, keepdims=True)
            num_cont = len(CONTINUOUS_TARGET_COLS)
            max_raw[:, num_cont:] = 1.0
            self.y_scale = torch.tensor(
                np.where(max_raw < 1e-6, 1.0, max_raw),
                dtype=torch.float32,
            )
        else:
            self.y_scale = y_scale.detach().cpu().to(dtype=torch.float32)

        if recency_decay > 0.0 and "year" in data.columns:
            yrs = data["year"].to_numpy(dtype=np.float32)
            raw_w = np.exp(-recency_decay * (yrs.max() - yrs))
            weights = (raw_w / raw_w.mean()).astype(np.float32)
        else:
            weights = np.ones(len(data), dtype=np.float32)

        x_norm = (torch.tensor(x_enc, dtype=torch.float32) - self.x_mean) / self.x_std
        y_scaled = torch.tensor(y_raw, dtype=torch.float32) / self.y_scale
        w_tensor = torch.tensor(weights, dtype=torch.float32)
        return TensorDataset(x_norm, y_scaled, w_tensor)

    def get_norm_stats(self) -> dict[str, torch.Tensor]:
        return {
            "x_mean": self.x_mean,
            "x_std": self.x_std,
            "y_scale": self.y_scale,
        }

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._dataset[index]

    def __len__(self) -> int:
        return len(self._dataset)