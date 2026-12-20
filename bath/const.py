from pathlib import Path

import torch
from version import VERSION as vversion

BASE_DIR = Path(__file__).resolve().parent
VERSION = vversion
DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu",
)