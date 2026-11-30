"""Lead algebra, matched initialization and pipeline checks; no model fitting."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecg.beat.evaluate import evaluate_model
from ecg.beat.models import ApproachAModel
from ecg.beat.preprocessing import collate_records
from tests.test_beat_system import records
from experiments.archive.lead_geometry.models import INDEPENDENT_INDICES, LEAD_INPUT_NAMES, LeadAdapter, LeadBeatModel

torch.set_num_threads(1)


class LeadChecks(unittest.TestCase):
    def test_reconstruction_preserves_independent_leads_and_limb_equations(self):
        raw = torch.randn(2, 3, 12, 80)
        independent = raw[:, :, INDEPENDENT_INDICES, :]
        restored = LeadAdapter("beat-reconstructed-jitter")(raw)
        torch.testing.assert_close(restored[:, :, INDEPENDENT_INDICES], independent, rtol=0, atol=0)
        first, second = independent[:, :, 0], independent[:, :, 1]
        expected = [second - first, -(first + second) / 2, first - second / 2, second - first / 2]
        for k, value in enumerate(expected, start=2):
            torch.testing.assert_close(restored[:, :, k], value)
        torch.testing.assert_close(LeadAdapter("beat-8lead-jitter")(raw), independent)

    def test_all_candidates_start_with_the_same_reconstructed_function(self):
        batch = collate_records(records()[:3])
        torch.manual_seed(42)
        reference = ApproachAModel("beat-class-attention-jitter").eval()
        restored = LeadAdapter("beat-reconstructed-jitter")(batch["beats"])
        with torch.no_grad():
            expected = reference({**batch, "beats": restored})
        for name in LEAD_INPUT_NAMES:
            torch.manual_seed(42)
            model = LeadBeatModel(name).eval()
            with torch.no_grad():
                torch.testing.assert_close(model(batch), expected, atol=3e-6, rtol=3e-6)
            for key, value in reference.state_dict().items():
                if key != "local.encoder.features.0.weight":
                    self.assertTrue(torch.equal(value, model.backbone.state_dict()[key]), (name, key))

    def test_models_ignore_derived_input_leads_padding_and_handle_missing_beats(self):
        batch = collate_records(records()[:3])
        altered = {**batch, "beats": batch["beats"].clone()}
        altered["beats"][:, :, 2:6] += 1e4
        padded = {**batch,
                  "beats": torch.cat([batch["beats"], torch.full((3, 4, 12, 80), 1e4)], dim=1),
                  "beat_mask": torch.cat([batch["beat_mask"], torch.zeros(3, 4, dtype=torch.bool)], dim=1)}
        for name in LEAD_INPUT_NAMES:
            model = LeadBeatModel(name).eval()
            with torch.no_grad():
                expected = model(batch)
                self.assertEqual(tuple(expected.shape), (3, 5))
                torch.testing.assert_close(model(altered), expected, rtol=0, atol=0)
                torch.testing.assert_close(model(padded), expected, atol=2e-5, rtol=2e-5)
                self.assertTrue(torch.isfinite(model(collate_records([records()[0]]))).all())

    def test_record_loss_reaches_encoder_and_lead_gate(self):
        batch = collate_records(records()[:3])
        for name in LEAD_INPUT_NAMES:
            model = LeadBeatModel(name).eval()
            torch.nn.functional.binary_cross_entropy_with_logits(model(batch), batch["labels"]).backward()
            parameters = [model.backbone.local.encoder.features[0].weight]
            if name == "beat-lead-gated-jitter":
                parameters.append(model.leads.gate[-1].weight)
            for parameter in parameters:
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                self.assertGreater(float(parameter.grad.abs().sum()), 0, name)

    def test_evaluation_and_state_roundtrip_preserve_all_records(self):
        model = LeadBeatModel("beat-lead-gated-jitter").eval()
        loader = DataLoader(records(), batch_size=4, collate_fn=collate_records)
        restored = LeadBeatModel("beat-lead-gated-jitter").eval()
        restored.load_state_dict(model.state_dict())
        batch = next(iter(loader))
        with torch.no_grad():
            torch.testing.assert_close(model(batch), restored(batch))
        with tempfile.TemporaryDirectory() as folder:
            metrics = evaluate_model(model, loader, torch.device("cpu"), folder, show_progress=False)
            frame = pd.read_csv(Path(folder) / "validation_predictions.csv")
            np.testing.assert_array_equal(frame.ecg_id, np.arange(100, 110))
            self.assertEqual(metrics["records_without_beats"], 4)


if __name__ == "__main__":
    unittest.main()
