"""Signed geometry, capacity controls and preservation of the original beat path."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecg.beat.models import ApproachAModel
from ecg.beat.preprocessing import collate_records
from tests.test_beat_system import records
from experiments.archive.lead_geometry.contrast import CABRERA_ORDER, CONTRAST_NAMES, contrast_matrix
from experiments.archive.lead_geometry.models import LeadBeatModel

torch.set_num_threads(1)


class ContrastChecks(unittest.TestCase):
    def test_signed_open_chains_and_matched_linear_information(self):
        raw = torch.randn(3, 12, 80)
        signed = raw.clone()
        signed[:, 3] *= -1
        expected = torch.cat([signed[:, CABRERA_ORDER].diff(dim=1), signed[:, 6:].diff(dim=1)], dim=1)
        adjacent = contrast_matrix()
        torch.testing.assert_close(adjacent @ raw, expected)
        shuffled = contrast_matrix(True)
        self.assertEqual(adjacent.shape, (10, 12))
        self.assertTrue(torch.all((adjacent != 0).sum(1) == 2))
        self.assertEqual(int(torch.count_nonzero(adjacent[:5, 6:])), 0)
        self.assertEqual(int(torch.count_nonzero(adjacent[5:, :6])), 0)
        a, b = adjacent.numpy().astype(float), shuffled.numpy().astype(float)
        np.testing.assert_allclose(np.linalg.eigvalsh(a.T @ a), np.linalg.eigvalsh(b.T @ b), atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(a @ np.linalg.pinv(b) @ b, a, atol=1e-10, rtol=1e-10)

    def test_both_models_start_as_the_original_A_function_with_same_capacity(self):
        batch = collate_records(records()[:3])
        torch.manual_seed(42)
        reference = ApproachAModel("beat-class-attention-jitter").eval()
        with torch.no_grad():
            expected = reference(batch)
        counts = []
        for name in CONTRAST_NAMES:
            torch.manual_seed(42)
            model = LeadBeatModel(name).eval()
            counts.append(sum(p.numel() for p in model.parameters()))
            with torch.no_grad():
                torch.testing.assert_close(model(batch), expected, atol=0, rtol=0)
            for key, value in reference.local.encoder.state_dict().items():
                self.assertTrue(torch.equal(value, model.backbone.local.encoder.raw.state_dict()[key]))
        self.assertEqual(counts, [268917, 268917])

    def test_padding_empty_records_and_state_roundtrip(self):
        batch = collate_records(records()[:3])
        padded = {**batch,
            "beats": torch.cat([batch["beats"], torch.full((3, 4, 12, 80), 1e6)], dim=1),
            "beat_mask": torch.cat([batch["beat_mask"], torch.zeros(3, 4, dtype=torch.bool)], dim=1)}
        for name in CONTRAST_NAMES:
            model = LeadBeatModel(name).eval()
            # Activate the auxiliary path so padding is tested beyond its zero initialization.
            with torch.no_grad():
                model.backbone.local.encoder.projection.weight.normal_(std=.01)
            restored = LeadBeatModel(name).eval()
            restored.load_state_dict(model.state_dict(), strict=True)
            shapes = []
            handle = model.backbone.local.encoder.features[0].register_forward_pre_hook(
                lambda module, args: shapes.append(tuple(args[0].shape)))
            with torch.no_grad():
                expected = model(batch)
                torch.testing.assert_close(model(padded), expected)
                torch.testing.assert_close(restored(batch), expected)
                self.assertTrue(torch.isfinite(model(collate_records([records()[0]]))).all())
            handle.remove()
            self.assertEqual(shapes[0], (int(batch["beat_mask"].sum()) * 10, 1, 80))

    def test_gradients_reach_joint_path_projection_and_contrast_encoder(self):
        batch = collate_records(records()[:3])
        for name in CONTRAST_NAMES:
            torch.manual_seed(42)
            model = LeadBeatModel(name).eval()
            encoder = model.backbone.local.encoder
            torch.nn.functional.binary_cross_entropy_with_logits(model(batch), batch["labels"]).backward()
            for parameter in (encoder.raw.features[0].weight, encoder.projection.weight):
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(float(parameter.grad.abs().sum()), 0)
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                encoder.projection.weight.normal_(std=.01)
            torch.nn.functional.binary_cross_entropy_with_logits(model(batch), batch["labels"]).backward()
            self.assertTrue(torch.isfinite(encoder.features[0].weight.grad).all())
            self.assertGreater(float(encoder.features[0].weight.grad.abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
