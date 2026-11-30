"""Versioned physical-unit ECG caches; training only loads prepared files."""
import hashlib
import json
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def cache_name(sampling_rate):
    return f"ptbxl_{sampling_rate}hz_raw_mv_v1.npy"


def cache_manifest(metadata, sampling_rate):
    column = "filename_lr" if sampling_rate == 100 else "filename_hr"
    records = json.dumps([(str(i), str(value)) for i, value in metadata[column].items()],
                         separators=(",", ":")).encode("utf-8")
    return {"schema": "raw_mv_v1", "units": "mV", "leads": LEADS,
            "sampling_rate": sampling_rate, "dtype": "float32",
            "shape": [len(metadata), 12, sampling_rate * 10],
            "record_order_sha256": hashlib.sha256(records).hexdigest()}


def valid_cache(path, expected):
    try:
        if json.loads(path.with_suffix(".json").read_text(encoding="utf-8")) != expected:
            return False
        cached = np.load(path, mmap_mode="r")
        return list(cached.shape) == expected["shape"] and cached.dtype == np.float32
    except (OSError, ValueError):
        return False


def prepare_signal_cache(metadata, data_dir, sampling_rate, cache_dir):
    """Run locally once, then upload both the .npy and .json to Drive."""
    import wfdb

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / cache_name(sampling_rate)
    expected = cache_manifest(metadata, sampling_rate)
    if valid_cache(target, expected):
        return target
    if target.exists() or target.with_suffix(".json").exists():
        raise ValueError(f"Invalid cache pair: {target}. Use a new output folder to rebuild.")
    partial = target.with_suffix(".partial.npy")
    signals = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32,
                                      shape=tuple(expected["shape"]))
    column = "filename_lr" if sampling_rate == 100 else "filename_hr"
    try:
        for i, (_, row) in enumerate(tqdm(metadata.iterrows(), total=len(metadata),
                                        desc="Packing raw ECGs (mV)")):
            signal, fields = wfdb.rdsamp(str(Path(data_dir) / row[column]))
            if ([lead.upper() for lead in fields["sig_name"]] != LEADS
                    or any(unit != "mV" for unit in fields["units"])
                    or fields["fs"] != sampling_rate):
                raise ValueError(f"Unexpected leads, units or sampling rate: {row[column]}")
            if signal.shape != (sampling_rate * 10, 12) or not np.isfinite(signal).all():
                raise ValueError(f"Invalid waveform: {row[column]}")
            signals[i] = signal.T
        signals.flush()
    except BaseException:
        del signals
        partial.unlink(missing_ok=True)
        raise
    del signals
    partial.replace(target)
    target.with_suffix(".json").write_text(json.dumps(expected, indent=2), encoding="utf-8")
    return target


def load_signal_cache(metadata, sampling_rate, cache_dir, local_cache_dir=None):
    expected = cache_manifest(metadata, sampling_rate)
    source = Path(cache_dir) / cache_name(sampling_rate)
    if not valid_cache(source, expected):
        raise ValueError(f"Missing/incompatible raw cache: {source}. Prepare it locally with "
                         "ecg/baseline/prepare_cache.py and upload the .npy and .json together.")
    target = source
    if local_cache_dir is not None:
        target = Path(local_cache_dir) / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not valid_cache(target, expected):
            partial = target.with_suffix(".partial.npy")
            with source.open("rb") as src, partial.open("wb") as dst:
                with tqdm(total=source.stat().st_size, unit="B", unit_scale=True,
                          desc="Copying packed raw cache to local disk") as bar:
                    while chunk := src.read(8 * 1024 * 1024):
                        dst.write(chunk)
                        bar.update(len(chunk))
            partial.replace(target)
            target.with_suffix(".json").write_text(json.dumps(expected, indent=2), encoding="utf-8")
    return np.load(target, mmap_mode="r")
