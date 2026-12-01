"""Same labeled cohort as A, without reading QRS or fold-9/10 waveforms."""
import hashlib
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from ecg.beat.cache import read_metadata
from ecg.baseline.cache_utils import load_signal_cache, cache_manifest
from ecg.baseline.normalization import fit_train_rms


def verify_normalization(fitted, saved):
    if any(fitted[key] != saved[key] for key in ('method', 'fit_split')):
        raise ValueError('Wrong normalization method or training cohort')
    # NumPy 1/2 float64 summation can differ by an ulp; far below float32 input precision.
    if not np.isclose(fitted['scale_mv'], saved['scale_mv'], rtol=1e-12, atol=0):
        raise ValueError('Checkpoint train-only RMS differs')


class Waveforms(Dataset):
    def __init__(self, signals, indices, labels, ids, normalization, transform=None):
        self.signals, self.indices, self.labels, self.ids = signals, indices, labels, ids
        self.normalization, self.transform = normalization, transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        raw = np.array(self.signals[self.indices[index]], dtype=np.float32, copy=True)
        if self.transform is not None:
            raw = self.transform(raw, int(self.ids[index]))
        raw /= np.float32(self.normalization['scale_mv'])
        return torch.from_numpy(raw), torch.from_numpy(self.labels[index].copy())


def prepare(data_dir, cache_dir, normalization=None):
    metadata, frame, y = read_metadata(data_dir)
    keep = frame.strat_fold.le(8).to_numpy()
    frame, y = frame.loc[keep], y[keep]
    train = frame.strat_fold.le(7).to_numpy()
    val = frame.strat_fold.eq(8).to_numpy()
    if set(frame.loc[train].patient_id) & set(frame.loc[val].patient_id):
        raise ValueError('Patient leakage')
    signals = load_signal_cache(metadata, 100, cache_dir)
    indices = metadata.index.get_indexer(frame.index)
    if (indices < 0).any():
        raise ValueError('Missing records in waveform cache')
    fitted = fit_train_rms(signals, indices[train], 'labeled_train_folds_1_to_7')
    if normalization is not None:
        verify_normalization(fitted, normalization)
        fitted = normalization
    datasets = {key: Waveforms(signals, indices[mask], y[mask], frame.index[mask].to_numpy(), fitted)
                for key, mask in (('train', train), ('val', val))}
    info = dict(normalization=fitted, raw_manifest=cache_manifest(metadata, 100),
                train_records_sha256=hashlib.sha256(frame.index[train].to_numpy(dtype='<i8').tobytes()).hexdigest(),
                validation_records_sha256=hashlib.sha256(frame.index[val].to_numpy(dtype='<i8').tobytes()).hexdigest(),
                n_train=int(train.sum()), n_validation=int(val.sum()),
                train_folds=list(range(1, 8)), validation_fold=8)
    return datasets, frame.loc[val], y[val], info


def loaders(datasets, workers, seed=42):
    options = dict(batch_size=128, num_workers=workers, pin_memory=torch.cuda.is_available(),
                   persistent_workers=workers > 0)
    return {key: DataLoader(ds, shuffle=key == 'train', generator=torch.Generator().manual_seed(seed), **options)
            for key, ds in datasets.items()}
