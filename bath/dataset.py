import torch
from torch.utils.data import Dataset, TensorDataset
import pandas as pd
import numpy as np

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

class ToyDataset(Dataset):
    def _load_data(self, file_name:str, device:torch.Device) -> torch.Tensor:
        data = pd.read_csv(file_name)

        data_x_raw = data[FEATURE_COLS].to_numpy(dtype=np.float32)
        data_y_raw = data[TARGET_COLS].to_numpy(dtype=np.float32)

        self.x_mean = data_x_raw.mean(axis=0, keepdims=True)
        self.x_std = np.where(data_x_raw.std(axis=0, keepdims=True) < 1e-6, 1.0, data_x_raw.std(axis=0, keepdims=True))
    
        y_scale = np.where(data_y_raw.max(axis=0, keepdims=True) < 1e-6, 1.0, data_y_raw.max(axis=0, keepdims=True))
        self.y_scale = torch.tensor(y_scale, dtype=torch.float32, device=device)
    
        X_train = torch.tensor((data_x_raw - self.x_mean) / self.x_std, dtype=torch.float32)
        Y_train_scaled = torch.tensor(data_y_raw / y_scale, dtype=torch.float32)

        self._dataset = TensorDataset(X_train, Y_train_scaled)


    def __init__(self, file_path: str):
        self._data = self._load_data()

    def __getitem__(self, index) -> torch.Tensor:
        return self._data[index]

    def __len__(self) -> torch.Size:
        return self._data.shape # ? shape[0]
