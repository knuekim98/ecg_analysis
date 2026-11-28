"""Create a reusable packed signal array from PTB-XL WFDB records."""
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm
import wfdb


def prepare_signal_cache(metadata, data_dir, sampling_rate, cache_dir, local_cache_dir=None):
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
        # Build on local disk, then write one large file back to Drive.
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
            drive_partial = persistent.with_suffix(".partial.npy")
            with local.open("rb") as src, drive_partial.open("wb") as dst:
                with tqdm(total=local.stat().st_size, unit="B", unit_scale=True,
                          desc="Saving packed cache to Drive") as bar:
                    while chunk := src.read(8 * 1024 * 1024):
                        dst.write(chunk)
                        bar.update(len(chunk))
            drive_partial.replace(persistent)

    if local_cache_dir is not None:
        if not built_local and not local_valid:
            with persistent.open("rb") as src, local.open("wb") as dst:
                with tqdm(total=persistent.stat().st_size, unit="B", unit_scale=True,
                          desc="Loading cached array to Colab") as bar:
                    while chunk := src.read(8 * 1024 * 1024):
                        dst.write(chunk)
                        bar.update(len(chunk))
        return np.load(local, mmap_mode="r"), local
    return np.load(persistent, mmap_mode="r"), persistent
