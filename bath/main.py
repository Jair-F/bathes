#! python3

from datasets import load_dataset
from transformers import AutoTokenizer
import torch

import os
import platform
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

def train_and_save():
    pass

def use_model():
    pass

if __name__ == "__main__":
    pass
