"""Train-only common RMS scaling that preserves voltage and lead relations."""
import numpy as np
from tqdm.auto import tqdm


def fit_train_rms(signals, train_indices, fit_split="labeled_train_folds_1_to_8"):
    if len(train_indices) == 0:
        raise ValueError("Cannot fit a scale without training records")
    sum_squares, count = 0.0, 0
    for start in tqdm(range(0, len(train_indices), 128), desc=f"Fitting RMS: {fit_split}"):
        batch = np.asarray(signals[train_indices[start:start + 128]], dtype=np.float64)
        if not np.isfinite(batch).all():
            raise ValueError("Non-finite training signals")
        sum_squares += np.square(batch).sum()
        count += batch.size
    scale = float(np.sqrt(sum_squares / count))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training RMS must be positive and finite")
    return {"method": "train_rms_v1", "scale_mv": scale,
            "fit_split": fit_split}


def normalize_signal(signal, normalization):
    """Accept [leads, time]; old checkpoints retain their record-wise transform."""
    signal = np.asarray(signal, dtype=np.float32)
    if normalization["method"] == "record_zscore":
        return (signal - signal.mean(axis=-1, keepdims=True)) / (signal.std(axis=-1, keepdims=True) + 1e-6)
    if normalization["method"] != "train_rms_v1":
        raise ValueError(f"Unknown normalization: {normalization['method']}")
    scale = float(normalization["scale_mv"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid checkpoint normalization scale")
    return signal / scale
