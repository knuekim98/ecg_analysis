"""Synthetic system checks; no model fitting or optimizer steps."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.cache import PEAK_FILE, load_peak_cache, peak_manifest, read_metadata
from approach_a.evaluate import evaluate_model
from approach_a.models import MODEL_NAMES, ApproachAModel
from approach_a.preprocessing import build_dataloaders, collate_records
from approach_a.tokenization import complete_mask
from baseline.cache_utils import cache_manifest, cache_name

torch.set_num_threads(1)


def records():
    generator = torch.Generator().manual_seed(1)
    rows = []
    for i in range(10):
        n = i % 3
        rows.append({"signal": torch.randn(12, 1000, generator=generator),
                     "beats": torch.randn(n, 12, 80, generator=generator),
                     "timing": torch.zeros(n, 5), "labels": torch.eye(5)[i % 5],
                     "ecg_id": 100 + i, "source": "consensus" if n else "few_or_no_beats"})
    return rows


class SystemChecks(unittest.TestCase):
    def test_models_ignore_padding_and_handle_all_missing_rows(self):
        batch = collate_records(records()[:3])
        padded = dict(batch)
        padded["beats"] = torch.cat([batch["beats"], torch.full((3, 4, 12, 80), 1e5)], dim=1)
        padded["timing"] = torch.cat([batch["timing"], torch.full((3, 4, 5), 1e5)], dim=1)
        padded["beat_mask"] = torch.cat([batch["beat_mask"], torch.zeros(3, 4, dtype=torch.bool)], dim=1)
        for name in MODEL_NAMES:
            model = ApproachAModel(name).eval()
            with torch.no_grad():
                output, extra = model(batch), model(padded)
                self.assertEqual(tuple(output.shape), (3, 5), name)
                self.assertTrue(torch.isfinite(output).all(), name)
                torch.testing.assert_close(output, extra, atol=2e-5, rtol=2e-5)
                empty = collate_records([records()[0]])
                self.assertTrue(torch.isfinite(model(empty)).all(), name)

    def test_beat_encoder_receives_only_valid_windows_and_has_gradient_path(self):
        model = ApproachAModel("fusion-transformer").eval()
        batch = collate_records(records()[:3])
        shapes = []
        handle = model.local.encoder.features[0].register_forward_pre_hook(
            lambda module, args: shapes.append(tuple(args[0].shape)))
        output = model(batch)
        output.sum().backward()  # Graph connectivity only; no optimizer/weight update.
        handle.remove()
        self.assertEqual(shapes[0][0], int(batch["beat_mask"].sum()))
        self.assertGreater(float(model.local.encoder.features[0].weight.grad.abs().sum()), 0)

    def test_dataset_alignment_saved_scaler_and_empty_beats(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            metadata = pd.DataFrame({"strat_fold": [8, 9, 10, 1],
                "patient_id": [1, 2, 3, 4], "scp_codes": ["{'NORM': 100}"] * 4,
                "filename_lr": ["a", "b", "c", "d"], "filename_hr": ["A", "B", "C", "D"]},
                index=pd.Index([30, 10, 20, 40], name="ecg_id"))
            metadata.to_csv(path / "ptbxl_database.csv")
            pd.DataFrame({"diagnostic": [1], "diagnostic_class": ["NORM"]}, index=["NORM"]).to_csv(
                path / "scp_statements.csv")
            raw = np.stack([np.full((12, 1000), i + 1, dtype=np.float32) for i in range(4)])
            np.save(path / cache_name(100), raw)
            (path / cache_name(100)).with_suffix(".json").write_text(json.dumps(cache_manifest(metadata, 100)))
            m, frame, _ = read_metadata(path)
            peaks = {}
            for ecg_id in frame.index:
                qrs = [] if ecg_id == 10 else [500, 1000, 1500]
                peaks[str(ecg_id)] = {"qrs500": qrs, "support": [2] * len(qrs),
                    "source": "consensus" if qrs else "few_or_no_beats", "n_complete": int(complete_mask(qrs).sum())}
            (path / PEAK_FILE).write_text(json.dumps({"manifest": peak_manifest(m, frame), "records": peaks}))
            loaders, _, _ = build_dataloaders(path, path, batch_size=2,
                normalization={"method": "train_rms_v1", "scale_mv": 2.0})
            batch = next(iter(loaders["val"]))
            self.assertEqual(batch["ecg_id"], [10])
            torch.testing.assert_close(batch["signal"], torch.ones(1, 12, 1000))
            self.assertEqual(int(batch["beat_mask"].sum()), 0)
            del loaders
            with self.assertRaisesRegex(ValueError, "configuration or records"):
                load_peak_cache(path / PEAK_FILE, m, frame.iloc[::-1])

    def test_evaluation_exports_all_records_including_no_beats(self):
        loader = DataLoader(records(), batch_size=4, collate_fn=collate_records)
        model = ApproachAModel("beat-transformer").eval()
        with tempfile.TemporaryDirectory() as folder:
            metrics = evaluate_model(model, loader, torch.device("cpu"), folder)
            exported = pd.read_csv(Path(folder) / "validation_predictions.csv")
            self.assertEqual(exported.ecg_id.tolist(), list(range(100, 110)))
            self.assertEqual(metrics["records_without_beats"], 4)
            self.assertEqual(metrics["n_records"], 10)
            self.assertTrue(0 <= metrics["overall"]["macro_auroc"] <= 1)


if __name__ == "__main__":
    unittest.main()
