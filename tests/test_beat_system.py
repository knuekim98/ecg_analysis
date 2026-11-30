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
from ecg.beat.cache import PEAK_FILE, load_peak_cache, peak_manifest, read_metadata
from ecg.beat.attention_pooling import GatedBeatPooling
from ecg.beat.check_alignment import shifted_windows
from ecg.beat.evaluate import evaluate_model
from ecg.beat.models import ATTENTION_NAMES, MODEL_NAMES, ApproachAModel
from ecg.beat.preprocessing import build_dataloaders, collate_records
from ecg.beat.tokenization import complete_mask, extract_windows, jitter_windows
from ecg.beat.train import epoch_loss
from ecg.baseline.cache_utils import cache_manifest, cache_name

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
    def test_attention_starts_as_mean_with_matching_encoder_and_classifier(self):
        torch.manual_seed(42)
        reference = ApproachAModel("beat-mean-jitter").eval()
        batch = collate_records(records()[:3])
        for name in ATTENTION_NAMES:
            torch.manual_seed(42)
            candidate = ApproachAModel(name).eval()
            for key, value in reference.state_dict().items():
                self.assertTrue(torch.equal(value, candidate.state_dict()[key]), (name, key))
            with torch.no_grad():
                torch.testing.assert_close(candidate(batch), reference(batch), atol=2e-6, rtol=2e-6)

    def test_learned_attention_masks_padding_normalizes_and_is_permutation_invariant(self):
        pooling = GatedBeatPooling(5)
        with torch.no_grad():
            pooling.score.weight.normal_()
        encoded = torch.randn(3, 5, 128)
        mask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]], dtype=torch.bool)
        pooled, weights = pooling(encoded, mask)
        torch.testing.assert_close(weights.sum(1), mask.any(1)[:, None].expand(3, 5).float())
        self.assertEqual(int(torch.count_nonzero(weights[~mask])), 0)
        torch.testing.assert_close(pooled[2], torch.zeros(5, 128))
        changed = encoded.clone()
        changed[~mask] = 1e5
        torch.testing.assert_close(pooling(changed, mask)[0], pooled)
        order = torch.tensor([3, 0, 4, 2, 1])
        torch.testing.assert_close(pooling(encoded[:, order], mask[:, order])[0], pooled)

    def test_attention_query_and_encoder_have_record_loss_gradient_paths(self):
        batch = collate_records(records()[:3])
        for name in ATTENTION_NAMES:
            model = ApproachAModel(name).eval()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(batch), batch["labels"])
            loss.backward()  # Graph connectivity only; no optimizer/weight update.
            for parameter in [model.attention.score.weight, model.head.weight,
                              model.local.encoder.features[0].weight]:
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                self.assertGreater(float(parameter.grad.abs().sum()), 0, name)

    def test_f1_definitions_are_not_interchangeable(self):
        from experiments.reference.beat_models.analyze import f1_diagnostics

        labels = np.array([[1, 0], [1, 1], [0, 1]])
        probabilities = np.array([[.9, .2], [.4, .8], [.7, .3]])
        rows = f1_diagnostics(labels, probabilities, .3)
        self.assertAlmostEqual(rows[0]["micro_f1"], 4 / 7)
        self.assertAlmostEqual(rows[0]["macro_f1"], 7 / 12)
        self.assertAlmostEqual(rows[1]["micro_f1"], 8 / 9)
        self.assertAlmostEqual(rows[1]["macro_f1"], .9)
        self.assertEqual(rows[2]["thresholds"], [.4, .3])

    def test_training_jitter_preserves_timing_voltage_count_and_clips_edges(self):
        raw = np.broadcast_to(np.arange(1000, dtype=np.float32), (12, 1000)).copy()
        tokens = extract_windows(raw, np.array([30, 500, 950]) * 5, 2.)
        moved = jitter_windows(raw, tokens, 2., np.array([4, 2, -4]))
        np.testing.assert_array_equal(moved["beats"][:, 0, 0], np.array([4, 472, 916]) / 2)
        for key in ("timing", "centres100"):
            np.testing.assert_array_equal(moved[key], tokens[key])
        clipped = jitter_windows(raw, tokens, 2., np.array([-4, 0, 4]))
        np.testing.assert_array_equal(clipped["beats"], tokens["beats"])
        empty = extract_windows(raw, [], 2.)
        self.assertEqual(jitter_windows(raw, empty, 2., np.array([], dtype=int))["beats"].shape, (0, 12, 80))
        with self.assertRaises(ValueError):
            jitter_windows(raw, tokens, 2., np.array([5, 0, 0]))

    def test_jitter_model_has_same_initial_weights_and_forward_as_reference(self):
        torch.manual_seed(42)
        reference = ApproachAModel("beat-mean").eval()
        torch.manual_seed(42)
        jitter = ApproachAModel("beat-mean-jitter").eval()
        self.assertTrue(all(torch.equal(v, jitter.state_dict()[k]) for k, v in reference.state_dict().items()))
        batch = collate_records(records()[:3])
        with torch.no_grad():
            torch.testing.assert_close(reference(batch), jitter(batch), rtol=0, atol=0)

    def test_alignment_offsets_use_matched_tokens_and_preserve_voltage(self):
        raw = np.broadcast_to(np.arange(1000, dtype=np.float32), (12, 1000)).copy()
        # 30 and 950 are complete but cannot support both +/-40-ms shifts.
        peaks = np.array([30, 34, 500, 946, 950]) * 5
        reference_timing = None
        for offset in (-4, -2, 0, 2, 4):
            beats, timing = shifted_windows(raw, peaks, 2., offset)
            self.assertEqual(beats.shape, (3, 12, 80))
            np.testing.assert_array_equal(beats[:, 0, 0], (np.array([34, 500, 946]) + offset - 30) / 2)
            if reference_timing is None:
                reference_timing = timing
            np.testing.assert_array_equal(timing, reference_timing)
        beats, timing = shifted_windows(raw, [], 2., 0)
        self.assertEqual(beats.shape, (0, 12, 80))
        self.assertEqual(timing.shape, (0, 5))

    def test_no_rr_control_matches_parameters_and_ignores_only_rr_inputs(self):
        torch.manual_seed(42)
        full = ApproachAModel("beat-transformer").eval()
        torch.manual_seed(42)
        no_rr = ApproachAModel("beat-transformer-no-rr").eval()
        self.assertTrue(all(torch.equal(v, no_rr.state_dict()[k]) for k, v in full.state_dict().items()))
        batch = collate_records(records()[:3])
        batch["timing"] = torch.rand_like(batch["timing"])
        altered = dict(batch)
        altered["timing"] = batch["timing"].clone()
        altered["timing"][:, :, [0, 1, 3, 4]] += 10
        with torch.no_grad():
            torch.testing.assert_close(no_rr(batch), no_rr(altered))
            self.assertGreater(float((full(batch) - full(altered)).abs().max()), 1e-4)

    def test_shared_progress_counts_batches_and_preserves_weighted_validation_loss(self):
        from unittest.mock import Mock

        class ConstantModel(torch.nn.Module):
            def forward(self, batch):
                return torch.full_like(batch["labels"], -0.7)

        loader = DataLoader(records(), batch_size=4, collate_fn=collate_records)
        progress, postfix = Mock(), {"train": "0.1234"}
        criterion = torch.nn.BCEWithLogitsLoss()
        value = epoch_loss(ConstantModel(), loader, torch.device("cpu"), criterion,
                            progress=progress, postfix=postfix)
        expected = criterion(torch.full((10, 5), -.7), torch.stack([r["labels"] for r in records()])).item()
        self.assertAlmostEqual(value, expected, places=6)
        self.assertEqual(progress.update.call_count, 3)
        self.assertEqual(postfix["train"], "0.1234")
        self.assertEqual(postfix["val"], f"{value:.4f}")
        self.assertTrue(all(call.kwargs == {"refresh": False} for call in progress.set_postfix.call_args_list))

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
                normalization={"method": "train_rms_v1", "scale_mv": 2.0}, train_jitter=4)
            self.assertEqual(loaders["train"].dataset.jitter, 4)
            self.assertEqual(loaders["val"].dataset.jitter, 0)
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
