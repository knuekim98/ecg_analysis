"""Geometric priors, matched readouts, and record-level gradients; no fitting."""
import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecg.beat.preprocessing import collate_records
from tests.test_beat_system import records
from experiments.archive.lead_geometry.geometry import CABRERA_ORDER, SPATIAL_NAMES, TIME_NAMES, PlaneLeadMix, geometry_relations
from experiments.archive.lead_geometry.models import LeadBeatModel, RECONSTRUCTION

torch.set_num_threads(1)


class GeometryChecks(unittest.TestCase):
    def test_frontal_angles_chest_order_and_plane_relations_are_distinct(self):
        prior = geometry_relations()
        self.assertAlmostEqual(float(prior[0, 0, 1]), .5, places=6)
        self.assertAlmostEqual(float(prior[0, 0, 3]), math.cos(math.pi / 6), places=6)  # -AVR
        self.assertAlmostEqual(float(prior[0, 2, 4]), math.cos(5 * math.pi / 6), places=6)
        self.assertAlmostEqual(float(prior[1, 6, 7]), math.exp(-1), places=6)
        self.assertAlmostEqual(float(prior[1, 6, 11]), math.exp(-5), places=6)
        self.assertEqual(int(torch.count_nonzero(prior[:, :6, 6:])), 0)
        self.assertEqual(float(prior[2, 0, 5]), 1)

    def test_cabrera_is_an_open_chain_with_canonical_readout(self):
        mixer = PlaneLeadMix(True)
        self.assertEqual(mixer.order.tolist(), list(CABRERA_ORDER))
        tokens = torch.randn(2, 12, 32)
        torch.testing.assert_close(mixer(tokens), tokens, atol=0, rtol=0)
        with torch.no_grad():
            mixer.frontal.weight.fill_(1)
        impulse = torch.zeros(1, 12, 32)
        impulse[:, 2] = 1  # III is the last Cabrera lead; AVL is the first.
        response = mixer(impulse)
        torch.testing.assert_close(response[:, 4], torch.zeros(1, 32))
        self.assertGreater(float(response[:, 5].abs().sum()), 0)  # AVF is adjacent to III.
        torch.testing.assert_close(response[:, 6:], impulse[:, 6:])

    def test_all_spatial_variants_have_the_same_initial_function(self):
        batch = collate_records(records()[:3])
        reference = None
        for name in SPATIAL_NAMES:
            torch.manual_seed(42)
            model = LeadBeatModel(name).eval()
            with torch.no_grad():
                output = model(batch)
            if reference is None:
                reference = output
            torch.testing.assert_close(output, reference, atol=2e-6, rtol=2e-6)

    def test_padding_missing_rows_and_valid_only_shared_lead_encoding(self):
        batch = collate_records(records()[:3])
        padded = {**batch,
            "beats": torch.cat([batch["beats"], torch.full((3, 4, 12, 80), 1e5)], dim=1),
            "beat_mask": torch.cat([batch["beat_mask"], torch.zeros(3, 4, dtype=torch.bool)], dim=1)}
        for name in SPATIAL_NAMES:
            model = LeadBeatModel(name).eval()
            shapes = []
            handle = model.backbone.local.encoder.temporal[0].register_forward_pre_hook(
                lambda module, args: shapes.append(tuple(args[0].shape)))
            with torch.no_grad():
                output = model(batch)
                self.assertEqual(output.shape, (3, 5))
                torch.testing.assert_close(model(padded), output, atol=2e-5, rtol=2e-5)
                self.assertTrue(torch.isfinite(model(collate_records([records()[0]]))).all())
            handle.remove()
            self.assertEqual(shapes[0][0], int(batch["beat_mask"].sum()) * 12)

    # This local oneDNN build miscomputes backward for zero-initialized Conv1d.
    @torch.backends.mkldnn.flags(enabled=False)
    def test_record_loss_reaches_spatial_mixers_and_geometry_strength(self):
        batch = collate_records(records()[:3])
        for name in SPATIAL_NAMES:
            torch.manual_seed(42)
            model = LeadBeatModel(name).eval()
            encoder = model.backbone.local.encoder
            if "geometry" in name:
                # Activate the residual branch to inspect its internal gradient path.
                with torch.no_grad():
                    encoder.mixer.projection.weight.copy_(torch.eye(32))
            torch.nn.functional.binary_cross_entropy_with_logits(model(batch), batch["labels"]).backward()
            parameters = [encoder.temporal[0].weight]
            parameters.append(encoder.mixer.frontal.weight if "plane-" in name else encoder.mixer.projection.weight)
            if "geometry" in name:
                parameters.append(encoder.mixer.strength)
            for parameter in parameters:
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                self.assertGreater(float(parameter.grad.abs().sum()), 0, name)

    def test_time_attention_preserves_feature_positions_and_parameter_budget(self):
        from torch import nn
        batch = collate_records(records()[:3])
        for control, candidate in zip(("beat-lead-attention-jitter", "beat-lead-geometry-jitter"), TIME_NAMES):
            torch.manual_seed(42)
            post = LeadBeatModel(control).eval()
            torch.manual_seed(42)
            pre = LeadBeatModel(candidate).eval()
            self.assertEqual(sum(p.numel() for p in post.parameters()), sum(p.numel() for p in pre.parameters()))
            # With spatial mixing/identity disabled, patching must preserve the full CNN output.
            for model in (post, pre):
                model.backbone.local.encoder.mixer = nn.Identity()
                with torch.no_grad():
                    model.backbone.local.encoder.lead_embedding.zero_()
            with torch.no_grad():
                torch.testing.assert_close(pre(batch), post(batch), atol=2e-6, rtol=2e-6)
            calls = []
            pre = LeadBeatModel(candidate).eval()
            handle = pre.backbone.local.encoder.mixer.register_forward_pre_hook(
                lambda module, args: calls.append(tuple(args[0].shape)))
            with torch.no_grad():
                pre(batch)
            handle.remove()
            self.assertEqual(calls, [(int(batch["beat_mask"].sum()) * 10, 12, 32)])

    def test_einthoven_residual_does_not_identify_consistent_arm_reversal(self):
        independent = torch.randn(8, 80, dtype=torch.float64)
        raw = torch.tensor(RECONSTRUCTION, dtype=torch.float64) @ independent
        swapped = raw.clone()
        swapped[:6] = torch.stack([-raw[0], raw[2], raw[1], raw[4], raw[3], raw[5]])
        self.assertGreater(float((swapped[0] - raw[0]).abs().max()), 0)
        self.assertLess(float((raw[0] + raw[2] - raw[1]).abs().max()), 1e-10)
        self.assertLess(float((swapped[0] + swapped[2] - swapped[1]).abs().max()), 1e-10)


if __name__ == "__main__":
    unittest.main()
