"""Export five fold-9 example traces from the frozen ensemble used in the paper."""

import base64
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ecg.baseline.cache_utils import LEADS, load_signal_cache
from ecg.beat.cache import CLASSES, PEAK_FILE, load_peak_cache, read_metadata
from ecg.beat.preprocessing import BeatDataset, collate_records
from ecg.beat.tokenization import extract_windows
from experiments.active.candidate_finalization.specs import make_model
from experiments.active.ensemble_selection.benchmark_fold10 import CACHE, DATA, SEEDS, SOURCE, TRAIN, sha
from experiments.active.global_architectures.analyze import load_checkpoint
from experiments.active.sampling_grid.data import GridDataset

ARMS = ("ema", "grid", "bigru")


def thumbnail(values, shape=None):
    """Sample up to 10 × 30 cells. Keep the original tensor shape for the label."""
    values = np.atleast_2d(np.asarray(values, dtype=np.float64))
    rows, cols = values.shape
    take_rows = np.rint(np.linspace(0, rows - 1, min(rows, 10))).astype(int)
    take_cols = np.rint(np.linspace(0, cols - 1, min(cols, 30))).astype(int)
    cells = values[np.ix_(take_rows, take_cols)]
    scale = max(float(np.abs(cells).max()), 1e-12)
    return {"shape": list(shape or values.shape), "rows": len(take_rows), "cols": len(take_cols),
            "cells": np.rint(100 * cells / scale).astype(int).ravel().tolist()}


def trace(model, arm, batch, beat_index):
    maps = {}

    def capture(key):
        def hook(_module, _args, output):
            maps[key] = output.detach().numpy()
        return hook

    if arm == "bigru":
        features = [block[-1] for block in model.stem]

        def gru_output(_module, _args, output):
            maps["encode"] = output[0][0].T.detach().numpy()

        handles = [model.context.register_forward_hook(gru_output)]
    else:
        encoder = model.local.encoder
        features = [encoder.features[i] for i in (2, 5, 8)]

        def beat_output(_module, _args, output):
            maps["encode"] = output[0].detach().numpy()

        def attention_output(_module, _args, output):
            maps["pool"] = output[1][0].detach().numpy()

        handles = [encoder.register_forward_hook(beat_output),
                   model.attention.register_forward_hook(attention_output)]
    handles += [layer.register_forward_hook(capture(f"conv{i}")) for i, layer in enumerate(features, 1)]

    try:
        logits = model(batch["signal"] if arm == "bigru" else batch)
    finally:
        for handle in handles:
            handle.remove()

    active = beat_index if arm != "bigru" else 0
    if arm == "bigru":
        sequence = maps["encode"]
        maps["pool"] = np.stack([sequence.mean(axis=1), sequence.max(axis=1)])
        routing = batch["signal"][0]
        route_shape = routing.shape
    else:
        beats = batch["beats"][0]
        routing = beats[beat_index]
        route_shape = beats.shape
        np.testing.assert_allclose(maps["pool"].sum(axis=0), 1, atol=1e-6)

    images = {"route": thumbnail(routing, route_shape)}
    images.update({key: thumbnail(maps[key][active]) for key in ("conv1", "conv2", "conv3")})
    images["encode"] = thumbnail(maps["encode"])
    images["pool"] = thumbnail(maps["pool"])
    return logits, images


def main():
    torch.set_num_threads(2)
    metadata, development, labels = read_metadata(DATA)
    peaks = load_peak_cache(CACHE / PEAK_FILE, metadata, development)["records"]
    signals = load_signal_cache(metadata, 100, CACHE)
    study = json.loads((SOURCE / "study.json").read_bytes())
    entries = {(entry["arm"], entry["seed"]): entry for entry in study["entries"]
               if entry["stage"] == "confirmation"}

    examples = []
    for class_index in (3, 0, 1, 2, 4):  # NORM first; then each abnormal superclass.
        indices = np.flatnonzero((development.strat_fold.to_numpy() == 9) &
                                 (labels.sum(axis=1) == 1) & (labels[:, class_index] == 1))
        # Pick in record order using signal coverage. Model scores do not participate.
        for position in indices:
            ecg_id = int(development.index[position])
            peak = peaks[str(ecg_id)]
            if peak["source"] == "consensus" and 9 <= peak["n_complete"] <= 12:
                examples.append((position, ecg_id, CLASSES[class_index]))
                break
        else:
            raise ValueError(f"No demonstration recording for {CLASSES[class_index]}")

    positions, ids, _ = zip(*examples)
    frame = development.iloc[list(positions)]
    selected_labels = labels[list(positions)]
    signal_indices = metadata.index.get_indexer(ids)
    samples = []
    for (_, ecg_id, label), signal_index in zip(examples, signal_indices):
        raw = signals[signal_index]
        wave_uv = np.rint(raw * 1000)
        assert np.isfinite(wave_uv).all() and np.abs(wave_uv).max() <= 32767
        centres = extract_windows(raw, peaks[str(ecg_id)]["qrs500"], 1.0)["centres100"]
        beat_index = int(np.abs(centres - 500).argmin())
        samples.append({"id": ecg_id, "label": label, "qrs": centres.tolist(), "beat": beat_index,
                        "signal": base64.b64encode(wave_uv.astype("<i2").tobytes()).decode("ascii"),
                        "members": {}})

    with torch.inference_mode():
        for arm in ARMS:
            scores = []
            for seed in SEEDS:
                entry = entries[arm, seed]
                path = SOURCE / entry["checkpoint"]
                assert sha(path) == entry["checkpoint_sha256"]
                state = load_checkpoint(path)
                assert state["train_folds"] == TRAIN and state["evaluation_folds"] == [9]
                assert state["classes"] == CLASSES and state["arm"] == arm and state["seed"] == seed
                model = make_model(arm).eval()
                model.load_state_dict(state["model"])
                dataset_class = GridDataset if arm == "grid" else BeatDataset
                dataset = dataset_class(frame, selected_labels, signal_indices, signals.filename,
                                        peaks, state["normalization"])
                if arm == "grid":
                    dataset.arm = "interpolated"
                probabilities = []
                for index, sample in enumerate(samples):
                    batch = collate_records([dataset[index]])
                    if seed == SEEDS[0]:
                        logits, images = trace(model, arm, batch, sample["beat"])
                        sample["members"][arm] = {"layers": images}
                    else:
                        logits = model(batch["signal"] if arm == "bigru" else batch)
                    probabilities.append(logits[0].sigmoid().double().numpy())
                prediction = pd.read_csv(path.with_name(f"{arm}_predictions.csv"), index_col="ecg_id")
                expected = prediction.loc[list(ids), ["p_" + label for label in CLASSES]]
                np.testing.assert_allclose(probabilities, expected.to_numpy(), atol=1e-5, rtol=1e-5)
                scores.append(probabilities)
            for sample, probabilities in zip(samples, np.mean(scores, axis=0)):
                sample["members"][arm]["probabilities"] = probabilities.round(7).tolist()

    for sample in samples:
        print(f"Record {sample['id']} · {sample['label']} · {len(sample['qrs'])} beats")
    output = ROOT / "docs" / "demo-data.js"
    output.parent.mkdir(exist_ok=True)
    data = {"classes": CLASSES, "leads": LEADS, "samples": samples}
    output.write_text("// Generated by tools/export_ensemble_demo.py\nwindow.ECG_DEMO = " +
                      json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
