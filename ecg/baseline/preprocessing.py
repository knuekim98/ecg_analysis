"""PTB-XL loading and reproducible patient-safe data splits."""
from __future__ import annotations

import ast
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from ecg.baseline.cache_utils import load_signal_cache
from ecg.baseline.normalization import fit_train_rms, normalize_signal

SEED = 42
DATA_DIR = Path(__file__).resolve().parents[2] / "data/ptb-xl/1.0.3"
CACHE_DIR = Path(__file__).resolve().parents[2] / "data/cache"
SUPERCLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]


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
    """Read physical-unit cached records and apply the checkpoint's scaling."""
    def __init__(self, frame, label_names, code_to_class, signals, signal_indices, normalization):
        self.frame = frame.reset_index(drop=True)
        self.label_names = label_names
        self.code_to_class = code_to_class
        self.signals = signals
        self.signal_indices = signal_indices
        self.normalization = normalization

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        signal = normalize_signal(self.signals[self.signal_indices[index]], self.normalization)
        codes = ast.literal_eval(row["scp_codes"])
        labels = np.zeros(len(self.label_names), dtype=np.float32)
        for code in codes:
            label = self.code_to_class.get(code)
            if label in self.label_to_index:
                labels[self.label_to_index[label]] = 1.0
        return torch.from_numpy(signal.copy()), torch.from_numpy(labels), torch.tensor(int("NORM" in codes))

    @property
    def label_to_index(self):
        return {name: i for i, name in enumerate(self.label_names)}

def build_dataloaders(data_dir: Path = DATA_DIR, batch_size: int = 64,
                      sampling_rate: int = 100, seed: int = SEED, num_workers: int = 0,
                      cache_dir: Path | None = None, local_cache_dir: Path | None = None,
                      normalization: dict | None = None):
    """Use folds 1-8 for training and 9 for validation; leave fold 10 untouched."""
    seed_everything(seed)
    metadata = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    all_metadata = metadata
    statements = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)
    diagnostic = statements[statements["diagnostic"] == 1]
    code_to_class = diagnostic["diagnostic_class"].dropna().astype(str).to_dict()
    classes = SUPERCLASSES
    labeled = metadata["scp_codes"].map(
        lambda value: any(code_to_class.get(code) in classes for code in ast.literal_eval(value))
    )
    metadata = metadata[labeled]

    train_df = metadata[metadata.strat_fold <= 8]
    val_df = metadata[metadata.strat_fold == 9]
    signals = load_signal_cache(all_metadata, sampling_rate, cache_dir or CACHE_DIR, local_cache_dir)
    signal_indices = all_metadata.index.get_indexer
    if normalization is None:
        normalization = fit_train_rms(signals, signal_indices(train_df.index))
    def ds(df):
        return PTBXLDataset(df, classes, code_to_class, signals, signal_indices(df.index), normalization)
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
    }
    return loaders, classes
