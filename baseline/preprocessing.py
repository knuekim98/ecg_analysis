"""PTB-XL loading and reproducible patient-safe data splits."""
from __future__ import annotations

import ast
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
import wfdb

SEED = 42
DATA_DIR = Path(__file__).resolve().parents[1] / "data/ptb-xl/1.0.3"


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


class PTBXLDataset(Dataset):
    """Reads WFDB records on demand; labels are multi-hot diagnostic classes."""
    def __init__(self, frame: pd.DataFrame, data_dir: Path, label_names: list[str],
                 code_to_class: dict[str, str], sampling_rate: int = 100):
        self.frame = frame.reset_index(drop=True)
        self.data_dir = data_dir
        self.label_names = label_names
        self.code_to_class = code_to_class
        self.sampling_rate = sampling_rate
        self.file_col = "filename_lr" if sampling_rate == 100 else "filename_hr"

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        signal, _ = wfdb.rdsamp(str(self.data_dir / row[self.file_col]))
        # [time, leads] -> [leads, time]; per-record normalization is fit-free.
        signal = np.nan_to_num(signal.astype(np.float32))
        signal = (signal - signal.mean(axis=0, keepdims=True)) / (signal.std(axis=0, keepdims=True) + 1e-6)
        codes = ast.literal_eval(row["scp_codes"])
        labels = np.zeros(len(self.label_names), dtype=np.float32)
        for code in codes:
            label = self.code_to_class.get(code)
            if label in self.label_to_index:
                labels[self.label_to_index[label]] = 1.0
        return torch.from_numpy(signal.T.copy()), torch.from_numpy(labels), torch.tensor(int("NORM" in codes))

    @property
    def label_to_index(self):
        return {name: i for i, name in enumerate(self.label_names)}

def build_dataloaders(data_dir: Path = DATA_DIR, batch_size: int = 64,
                      sampling_rate: int = 100, seed: int = SEED, num_workers: int = 0):
    """Use official strat_fold 1–8/9/10 (~80/10/10), patient-disjoint."""
    seed_everything(seed)
    metadata = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)
    diagnostic = statements[statements["diagnostic"] == 1]
    code_to_class = diagnostic["diagnostic_class"].dropna().astype(str).to_dict()
    classes = sorted(set(code_to_class.values()) - {"NORM"})

    train_df = metadata[metadata.strat_fold <= 8]
    val_df = metadata[metadata.strat_fold == 9]
    test_df = metadata[metadata.strat_fold == 10]
    ds = lambda df: PTBXLDataset(df, data_dir, classes, code_to_class, sampling_rate)
    generator = torch.Generator().manual_seed(seed)
    loader_options = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    loaders = {
        "train": DataLoader(ds(train_df), batch_size=batch_size, shuffle=True,
                            generator=generator, **loader_options),
        "val": DataLoader(ds(val_df), batch_size=batch_size, shuffle=False, **loader_options),
        "test": DataLoader(ds(test_df), batch_size=batch_size, shuffle=False, **loader_options),
    }
    return loaders, classes

