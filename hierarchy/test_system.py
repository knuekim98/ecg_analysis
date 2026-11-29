"""Matched capacity, primary-output compatibility and loss/gradient isolation; no fitting."""
import unittest
import torch
from torch.nn import functional as F

from approach_a.models import ApproachAModel
from approach_a.preprocessing import collate_records
from approach_a.test_system import records
from approach_a.train import epoch_loss
from hierarchy.models import MODEL_NAMES, SUBCLASSES, SubclassModel
from hierarchy.train import make_loss, subclass_target

torch.set_num_threads(1)


class HierarchyChecks(unittest.TestCase):
    def test_same_primary_initial_function_and_capacity(self):
        batch = collate_records(records()[:3])
        torch.manual_seed(42)
        reference = ApproachAModel("beat-class-attention-jitter").eval()
        for name in MODEL_NAMES:
            torch.manual_seed(42)
            model = SubclassModel(name).eval()
            with torch.no_grad():
                primary, auxiliary = model.forward_with_aux(batch)
                torch.testing.assert_close(primary, reference(batch), atol=0, rtol=0)
            self.assertEqual(tuple(auxiliary.shape), (3, 23))
            self.assertEqual(sum(p.numel() for p in model.parameters()), 218428)

    def test_padding_empty_records_and_roundtrip(self):
        batch = collate_records(records()[:3])
        padded = {**batch, "beats": torch.cat([batch["beats"], torch.full((3, 2, 12, 80), 1e5)], dim=1),
                  "beat_mask": torch.cat([batch["beat_mask"], torch.zeros(3, 2, dtype=torch.bool)], dim=1)}
        model = SubclassModel(MODEL_NAMES[1]).eval()
        restored = SubclassModel(MODEL_NAMES[1]).eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(model(batch), model(padded))
            torch.testing.assert_close(model(batch), restored(batch))
            self.assertTrue(torch.isfinite(model(collate_records([records()[0]]))).all())

    def test_validation_loss_ignores_auxiliary_targets_and_weight(self):
        model = SubclassModel(MODEL_NAMES[1]).eval()
        batch = collate_records(records()[:3])
        with torch.no_grad():
            expected = F.binary_cross_entropy_with_logits(model(batch), batch["labels"])
            torch.testing.assert_close(make_loss({}, .3)(model, batch), expected)
            torch.testing.assert_close(make_loss({}, 0)(model, batch), expected)

    def test_auxiliary_gradients_only_when_enabled(self):
        batch = collate_records(records()[:3])
        targets = {ecg_id: torch.eye(23)[i] for i, ecg_id in enumerate(batch["ecg_id"])}
        for weight in (0, .3):
            torch.manual_seed(42)
            model = SubclassModel(MODEL_NAMES[1]).train()
            make_loss(targets, weight)(model, batch).backward()
            self.assertGreater(float(model.local.encoder.features[0].weight.grad.abs().sum()), 0)
            if weight:
                self.assertGreater(float(model.auxiliary.weight.grad.abs().sum()), 0)
            else:
                self.assertIsNone(model.auxiliary.weight.grad)

    def test_unspecified_likelihood_remains_positive_and_unknown_codes_are_ignored(self):
        target = subclass_target({"1AVB": 0, "NORM": 100, "unknown": 100}, {"1AVB": "_AVB", "NORM": "NORM"})
        self.assertEqual(int(target.sum()), 2)
        self.assertEqual(float(target[SUBCLASSES.index("_AVB")]), 1)

    def test_shared_validation_runner_uses_only_primary_loss(self):
        loader = torch.utils.data.DataLoader(records(), batch_size=4, collate_fn=collate_records)
        model = SubclassModel(MODEL_NAMES[1]).eval()
        with torch.no_grad():
            expected = sum(float(F.binary_cross_entropy_with_logits(model(batch), batch["labels"])) * len(batch["labels"])
                           for batch in loader) / len(loader.dataset)
        actual = epoch_loss(model, loader, torch.device("cpu"), torch.nn.BCEWithLogitsLoss(),
                            batch_loss=make_loss({}, .3))
        self.assertAlmostEqual(actual, expected, places=7)


if __name__ == "__main__":
    unittest.main()
