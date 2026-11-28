"""PTB-XL loading and reproducible patient-safe data splits."""
from __future__ import annotations

import ast
import shutil
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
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
                 code_to_class: dict[str, str], sampling_rate: int = 100,
                 signals=None, signal_indices=None):
        self.frame = frame.reset_index(drop=True)
        self.data_dir = data_dir
        self.label_names = label_names
        self.code_to_class = code_to_class
        self.sampling_rate = sampling_rate
        self.file_col = "filename_lr" if sampling_rate == 100 else "filename_hr"
        self.signals = signals
        self.signal_indices = signal_indices

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        if self.signals is None:
            signal, _ = wfdb.rdsamp(str(self.data_dir / row[self.file_col]))
            # [time, leads] -> [leads, time]; per-record normalization is fit-free.
            signal = np.nan_to_num(signal.astype(np.float32))
            signal = (signal - signal.mean(axis=0, keepdims=True)) / (signal.std(axis=0, keepdims=True) + 1e-6)
            signal = signal.T.copy()
        else:
            signal = np.asarray(self.signals[self.signal_indices[index]], dtype=np.float32)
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

def _prepare_signal_cache(metadata, data_dir, sampling_rate, cache_dir, local_cache_dir):
    samples = 1000 if sampling_rate == 100 else 5000
    cache_dir.mkdir(parents=True, exist_ok=True)
    if local_cache_dir is not None:
        local_cache_dir.mkdir(parents=True, exist_ok=True)
    persistent = cache_dir / f"ptbxl_{sampling_rate}hz_f32.npy"
    shape = (len(metadata), 12, samples)

    def valid_cache(path):
        if not path.exists():
            return False
        try:
            cached = np.load(path, mmap_mode="r")
            valid = cached.shape == shape and cached.dtype == np.float32
            del cached
            return valid
        except (OSError, ValueError):
            return False

    local = local_cache_dir / persistent.name if local_cache_dir is not None else None
    persistent_valid = valid_cache(persistent)
    local_valid = valid_cache(local) if local is not None else False
    built_local = False

    if not persistent_valid:
        # Build on Colab's local disk, then write one large file back to Drive.
        target = local if local is not None else persistent
        partial = target.with_suffix(".partial.npy")
        partial.unlink(missing_ok=True)
        signals = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=shape)
        file_col = "filename_lr" if sampling_rate == 100 else "filename_hr"
        try:
            for i, (_, row) in enumerate(tqdm(metadata.iterrows(), total=len(metadata), desc="Caching ECGs from Drive")):
                signal, _ = wfdb.rdsamp(str(data_dir / row[file_col]))
                signal = np.nan_to_num(signal.astype(np.float32))
                signal = (signal - signal.mean(axis=0, keepdims=True)) / (signal.std(axis=0, keepdims=True) + 1e-6)
                signals[i] = signal.T
            signals.flush()
            del signals
            partial.replace(target)
            built_local = local is not None
        except Exception:
            del signals
            partial.unlink(missing_ok=True)
            raise

        if local is not None:
            with local.open("rb") as src, persistent.with_suffix(".partial.npy").open("wb") as dst:
                with tqdm(total=local.stat().st_size, unit="B", unit_scale=True,
                          desc="Saving packed cache to Drive") as bar:
                    while chunk := src.read(8 * 1024 * 1024):
                        dst.write(chunk)
                        bar.update(len(chunk))
            persistent.with_suffix(".partial.npy").replace(persistent)

    if local_cache_dir is not None:
        local_cache_dir.mkdir(parents=True, exist_ok=True)
        if not built_local and not local_valid:
            with persistent.open("rb") as src, local.open("wb") as dst:
                with tqdm(total=persistent.stat().st_size, unit="B", unit_scale=True,
                          desc="Loading cached array to Colab") as bar:
                    while chunk := src.read(8 * 1024 * 1024):
                        dst.write(chunk)
                        bar.update(len(chunk))
        return np.load(local, mmap_mode="r"), local
    return np.load(persistent, mmap_mode="r"), persistent


def build_dataloaders(data_dir: Path = DATA_DIR, batch_size: int = 64,
                      sampling_rate: int = 100, seed: int = SEED, num_workers: int = 0,
                      cache_dir: Path | None = None, local_cache_dir: Path | None = None):
    """Use official strat_fold 1–8/9/10 (~80/10/10), patient-disjoint."""
    seed_everything(seed)
    metadata = pd.read_csv(data_dir / "ptbxl_database.csv", index_col="ecg_id")
    statements = pd.read_csv(data_dir / "scp_statements.csv", index_col=0)
    diagnostic = statements[statements["diagnostic"] == 1]
    code_to_class = diagnostic["diagnostic_class"].dropna().astype(str).to_dict()
    classes = sorted(set(code_to_class.values()) - {"NORM"})

    signals = None
    signal_indices = None
    if cache_dir is not None:
        signals, _ = _prepare_signal_cache(metadata, data_dir, sampling_rate,
                                           Path(cache_dir), Path(local_cache_dir) if local_cache_dir else None)
        signal_indices = metadata.index.get_indexer

    train_df = metadata[metadata.strat_fold <= 8]
    val_df = metadata[metadata.strat_fold == 9]
    test_df = metadata[metadata.strat_fold == 10]
    def ds(df):
        indices = signal_indices(df.index) if signals is not None else None
        return PTBXLDataset(df, data_dir, classes, code_to_class, sampling_rate, signals, indices)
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

