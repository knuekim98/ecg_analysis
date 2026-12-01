import unittest
import numpy as np
import pandas as pd
import torch
from ecg.beat.preprocessing import BeatDataset
from ecg.beat.check_alignment import shifted_windows
from experiments.active.global_architectures.train import state_hash
from experiments.active.normalization_context.model import WeightedBatchNorm, NormalizationModel, InputTransform, MODELS
from experiments.active.normalization_context.run import CorrectedShiftedValidation


class NormalizationContextChecks(unittest.TestCase):
    def test_uniform_forward_gradient_running_statistics_match_native(self):
        torch.manual_seed(3)
        x = torch.randn(6, 4, 20, requires_grad=True)
        x2 = x.detach().clone().requires_grad_()
        a, b = torch.nn.BatchNorm1d(4), WeightedBatchNorm(4)
        b.load_state_dict(a.state_dict())
        b.weights = torch.ones(6)
        y, y2 = a(x), b(x2)
        torch.testing.assert_close(y, y2, rtol=1e-5, atol=1e-6)
        target = torch.randn_like(y)
        (y*target).sum().backward()
        (y2*target).sum().backward()
        torch.testing.assert_close(x.grad, x2.grad, rtol=1e-5, atol=2e-6)
        for k, v in a.state_dict().items():
            torch.testing.assert_close(v, b.state_dict()[k], rtol=1e-5, atol=1e-6)
        a.eval();b.eval()
        torch.testing.assert_close(a(x), b(x), rtol=1e-5, atol=1e-6)

    def test_each_record_has_equal_moment_weight_despite_duplicated_beats(self):
        a, b = WeightedBatchNorm(1), WeightedBatchNorm(1)
        x = torch.tensor([10., 0., 0.])[:, None, None].expand(-1, 1, 20)
        a.weights = torch.tensor([1., .5, .5])
        first = a(x)
        b.weights = torch.tensor([1., 1/3, 1/3, 1/3])
        second = b(torch.cat((x, x[-1:])))
        torch.testing.assert_close(first, second[:3])
        torch.testing.assert_close(a.running_mean, torch.tensor([.5]))
        torch.testing.assert_close(a.running_mean, b.running_mean)

    def test_all_arms_initial_state_same_and_masked_zeros_safe(self):
        hashes = []
        for name in MODELS:
            torch.manual_seed(42)
            model = NormalizationModel(name)
            hashes.append(state_hash(model))
            mask = torch.tensor([[True, True, False], [True, False, False], [False, False, False]])
            batch = dict(beats=torch.randn(3, 3, 12, 80), beat_mask=mask)
            logits = model(batch)
            self.assertEqual(logits.shape, (3, 5))
            logits.square().mean().backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertEqual(len(set(hashes)), 1)

    def test_detrending_preserves_scaling_lead_relations_and_does_not_modify_cache(self):
        rng = np.random.default_rng(42)
        raw = rng.normal(size=(12, 1000)).astype(np.float32)
        raw[2] = raw[1]-raw[0]
        saved = raw.copy()
        transform = InputTransform('detrend')
        corrected = transform(raw, 1)
        ramp = np.linspace(-2, 3, 1000, dtype=np.float32)
        np.testing.assert_allclose(transform(raw+ramp, 1), corrected, atol=2e-6)
        np.testing.assert_allclose(transform(2*raw, 1), 2*corrected, atol=2e-6)
        np.testing.assert_allclose(corrected[2], corrected[1]-corrected[0], atol=2e-6)
        np.testing.assert_array_equal(raw, saved)
        for stress in ('gaussian_0.02mv', 'wander_0.05mv'):
            a = InputTransform('detrend', stress)(raw, 1)
            b = transform(InputTransform('native', stress)(raw, 1), 1)
            np.testing.assert_array_equal(a, b)

    def test_offset_evaluation_crops_corrected_signal(self):
        raw = np.random.default_rng(42).normal(size=(12, 1000)).astype(np.float32)
        qrs = [1000, 2000, 3000, 4000]
        base = BeatDataset(pd.DataFrame(index=[10]), np.ones((1, 5), dtype=np.float32), [0], 'unused',
                           {'10': dict(qrs500=qrs, source='consensus')},
                           dict(method='train_rms_v1', scale_mv=1.))
        base.signals = raw[None]
        base.raw_transform = InputTransform('detrend')
        for offset in (-4, 0, 4):
            row = CorrectedShiftedValidation(base, offset)[0]
            expected, _ = shifted_windows(base.raw_transform(raw, 10), qrs, 1., offset)
            np.testing.assert_array_equal(row['beats'], expected)


if __name__ == '__main__':
    unittest.main()
