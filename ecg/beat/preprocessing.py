"""Record-level loaders with variable-length, masked QRS context windows."""
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .cache import CLASSES, PEAK_FILE, ROOT, load_peak_cache, read_metadata
from .tokenization import extract_windows, jitter_windows, uniform_control

from ecg.baseline.cache_utils import load_signal_cache
from ecg.baseline.normalization import fit_train_rms, normalize_signal


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class BeatDataset(Dataset):
    def __init__(self, frame, labels, signal_indices, signal_path, records, normalization,
                 uniform=False, jitter=0, paired=False):
        self.frame = frame
        self.labels = labels
        self.signal_indices = signal_indices
        self.signal_path = str(signal_path)
        self.signals = None
        self.records = records
        self.normalization = normalization
        self.uniform = uniform
        if jitter not in (0, 4) or (jitter and uniform):
            raise ValueError("Use crop jitter 0 or 4, only with QRS-aligned windows")
        self.jitter = jitter
        if paired and (uniform or jitter):
            raise ValueError("Paired record crops replace independent beat jitter")
        self.paired = paired
        self.raw_transform = None
        self.supervised_weights = None

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        # Each worker opens the memory map itself; Windows spawn never pickles the full array.
        if self.signals is None:
            self.signals = np.load(self.signal_path, mmap_mode="r")
        ecg_id = int(self.frame.index[index])
        record = self.records[str(ecg_id)]
        raw = self.signals[self.signal_indices[index]]
        if self.raw_transform is not None:
            raw = self.raw_transform(raw, ecg_id)
        scale = self.normalization["scale_mv"]
        token = (uniform_control(raw, record["n_complete"], scale) if self.uniform else
                 extract_windows(raw, record["qrs500"], scale))
        if self.jitter:
            offsets = np.random.randint(-self.jitter, self.jitter + 1, size=len(token["beats"]))
            token = jitter_windows(raw, token, scale, offsets)
        row = {"signal": torch.from_numpy(normalize_signal(raw, self.normalization)),
                "beats": torch.from_numpy(token["beats"]), "timing": torch.from_numpy(token["timing"]),
                "labels": torch.from_numpy(self.labels[index]), "ecg_id": ecg_id,
                "source": record["source"]}
        if self.supervised_weights is not None:
            row['supervised_weights']=torch.from_numpy(self.supervised_weights[index])
        if self.paired:
            offsets = np.random.randint(-4, 5, size=2)
            for key, offset in zip(("beats", "beats2"), offsets):
                shifted = jitter_windows(raw, token, scale, np.full(len(token["beats"]), offset, dtype=np.int64))
                row[key] = torch.from_numpy(shifted["beats"])
        return row

    def __getstate__(self):
        state = self.__dict__.copy()
        state["signals"] = None
        return state


def collate_records(records):
    batch_size = len(records)
    maximum = max(1, max(len(row["beats"]) for row in records))
    beats = torch.zeros(batch_size, maximum, 12, records[0]['beats'].shape[-1])
    timing = torch.zeros(batch_size, maximum, 5)
    mask = torch.zeros(batch_size, maximum, dtype=torch.bool)
    for i, row in enumerate(records):
        n = len(row["beats"])
        beats[i, :n] = row["beats"]
        timing[i, :n] = row["timing"]
        mask[i, :n] = True
    batch = {"signal": torch.stack([row["signal"] for row in records]),
            "beats": beats, "timing": timing, "beat_mask": mask,
            "labels": torch.stack([row["labels"] for row in records]),
            "ecg_id": [row["ecg_id"] for row in records], "source": [row["source"] for row in records]}
    if 'supervised_weights' in records[0]:
        batch['supervised_weights']=torch.stack([row['supervised_weights'] for row in records])
    if "beats2" in records[0]:
        batch["beats2"] = torch.zeros_like(beats)
        for i, row in enumerate(records):
            if row["beats2"].shape != row["beats"].shape:
                raise ValueError("Both crops must retain identical tokens")
            batch["beats2"][i, :len(row["beats2"])] = row["beats2"]
    return batch


def build_dataloaders(data_dir=ROOT / "data/ptb-xl/1.0.3", cache_dir=ROOT / "data/cache",
                      local_cache_dir=None, batch_size=128, seed=42, num_workers=0,
                      uniform=False, normalization=None, train_jitter=0, paired_train=False,
                      validation_fold=9):
    if validation_fold not in (7,8,9):
        raise ValueError("Use fold 7 for checkpoint selection, 8 for development or 9 for validation")
    seed_everything(seed)
    metadata, frame, labels = read_metadata(data_dir)
    peaks = load_peak_cache(cache_dir / PEAK_FILE, metadata, frame)
    signals = load_signal_cache(metadata, 100, cache_dir, local_cache_dir)
    selected = frame.strat_fold.le(validation_fold).to_numpy()
    frame, labels = frame.loc[selected], labels[selected]
    train_mask = frame.strat_fold.lt(validation_fold).to_numpy()
    indices = metadata.index.get_indexer(frame.index)
    if set(frame.loc[train_mask].patient_id) & set(frame.loc[~train_mask].patient_id):
        raise ValueError("Train and validation share patients")
    if normalization is None:
        normalization = fit_train_rms(signals, indices[train_mask],
            fit_split=f"labeled_train_folds_1_to_{validation_fold-1}")
    if normalization["method"] != "train_rms_v1":
        raise ValueError("Approach A uses voltage-preserving train RMS scaling")
    options = {"num_workers": num_workers, "pin_memory": torch.cuda.is_available(),
               "persistent_workers": num_workers > 0, "collate_fn": collate_records}
    generator = torch.Generator().manual_seed(seed)
    loaders = {}
    for name, keep in [("train", train_mask), ("val", ~train_mask)]:
        dataset = BeatDataset(frame.loc[keep], labels[keep], indices[keep], signals.filename,
                              peaks["records"], normalization, uniform,
                              jitter=train_jitter if name == "train" else 0,
                              paired=paired_train and name == "train")
        loaders[name] = DataLoader(dataset, batch_size=batch_size, shuffle=name == "train",
                                    generator=generator if name == "train" else None, **options)
    return loaders, CLASSES, peaks["manifest"]
