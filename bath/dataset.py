import torch
from torch.utils.data import Dataset

class ToyDataset(Dataset):
    def _load_data(self) -> torch.Tensor:
        pass

    def __init__(self, file_path: str):
        self._data = self._load_data()

    def __getitem__(self, index) -> torch.Tensor:
        return self._data[index]

    def __len__(self) -> torch.Size:
        return self._data.shape # ? shape[0]
