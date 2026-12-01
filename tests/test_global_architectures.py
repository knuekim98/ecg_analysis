import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from experiments.active.global_architectures.model import make_model, MODELS, STFTCNN
from experiments.active.global_architectures.data import prepare, Waveforms, loaders, verify_normalization
from experiments.active.global_architectures.train import state_hash
from experiments.active.global_architectures.analyze import load_checkpoint


class GlobalArchitectureChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_all_architectures_backward_and_saved_state(self):
        for name in MODELS:
            with self.subTest(name=name):
                torch.manual_seed(42)
                model = make_model(name)
                x = torch.randn(2, 12, 1000)
                logits = model(x)
                self.assertEqual(logits.shape, (2, 5))
                torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.rand(2, 5)).backward()
                invalid = [key for key,p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
                self.assertFalse(invalid, f'Invalid gradients: {invalid}')
                model.eval()
                other = make_model(name).eval()
                other.load_state_dict(model.state_dict())
                torch.testing.assert_close(model(x), other(x), rtol=0, atol=0)

    def test_local_checkpoint_and_ulp_rms_compatibility(self):
        model = make_model('bigru')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'own_checkpoint.pt'
            torch.save(dict(model=model.state_dict(), name='bigru', seed=42), path)
            saved = load_checkpoint(path)
            self.assertEqual(saved['seed'], 42)
            copy = make_model('bigru')
            copy.load_state_dict(saved['model'])
            self.assertEqual(state_hash(model), state_hash(copy))
        fitted = dict(method='train_rms_v1', fit_split='labeled_train_folds_1_to_7', scale_mv=.2330642199671367)
        verify_normalization(fitted, dict(fitted, scale_mv=np.nextafter(fitted['scale_mv'], 0)))
        with self.assertRaises(ValueError):
            verify_normalization(fitted, dict(fitted, scale_mv=fitted['scale_mv']*1.001))
        with self.assertRaises(ValueError):
            verify_normalization(fitted, dict(fitted, fit_split='fold8'))

    def test_recurrent_control_shares_stem_head_and_similar_capacity(self):
        torch.manual_seed(42)
        cnn = make_model('cnn')
        after_cnn = torch.get_rng_state()
        torch.manual_seed(42)
        gru = make_model('bigru')
        self.assertTrue(torch.equal(after_cnn, torch.get_rng_state()))
        for prefix in ('stem.', 'head.'):
            self.assertEqual(state_hash(cnn, prefix), state_hash(gru, prefix))
        self.assertLess(abs(sum(p.numel() for p in cnn.parameters())-sum(p.numel() for p in gru.parameters())), 1000)

    def test_fourier_polarity_and_amplitude_are_explicit(self):
        x = torch.randn(2, 12, 1000)
        power, complex_model = STFTCNN('power'), STFTCNN('complex')
        p, z = power.transform(x), complex_model.transform(x)
        self.assertEqual(p.shape, (2, 12, 65, 63))
        self.assertEqual(z.shape, (2, 24, 65, 63))
        torch.testing.assert_close(p, power.transform(-x), rtol=0, atol=0)
        torch.testing.assert_close(z, -complex_model.transform(-x), rtol=0, atol=0)
        torch.testing.assert_close(power.transform(2*x), torch.log1p(4*torch.expm1(p)))
        with self.assertRaises(ValueError):
            power.transform(x[:, :, :-1])

    def test_train_only_rms_and_fold_exclusion(self):
        metadata = pd.DataFrame(dict(patient_id=[1, 2, 3, 4], strat_fold=[1, 8, 9, 10],
                                     filename_lr=['a', 'b', 'c', 'd']), index=[10, 11, 12, 13])
        signals = np.ones((4, 12, 1000), dtype=np.float32)
        signals[1:] = 100
        labels = np.ones((3, 5), dtype=np.float32)
        with patch('experiments.active.global_architectures.data.read_metadata', return_value=(metadata, metadata.iloc[:3], labels)), \
             patch('experiments.active.global_architectures.data.load_signal_cache', return_value=signals):
            datasets, frame, _, info = prepare(None, None)
            self.assertEqual(info['normalization']['scale_mv'], 1.)
            self.assertEqual(datasets['train'].ids.tolist(), [10])
            self.assertEqual(frame.index.tolist(), [11])
            torch.testing.assert_close(datasets['val'][0][0], torch.full((12, 1000), 100.))
            with self.assertRaises(ValueError):
                prepare(None, None, dict(method='train_rms_v1', scale_mv=100., fit_split='labeled_train_folds_1_to_7'))
            metadata.loc[11, 'patient_id'] = 1
            with self.assertRaises(ValueError):
                prepare(None, None)

    def test_transforms_do_not_mutate_packed_signal_and_loaders_repeat_order(self):
        signals = np.arange(6*12*1000, dtype=np.float32).reshape(6, 12, 1000)
        saved = signals.copy()
        ds = Waveforms(signals, np.arange(6), np.eye(6, 5, dtype=np.float32), np.arange(6),
                       dict(scale_mv=2.), lambda raw, _: raw+1)
        np.testing.assert_array_equal(ds[0][0], (saved[0]+1)/2)
        np.testing.assert_array_equal(signals, saved)
        first = next(iter(loaders({'train': ds}, 0)['train']))[1]
        second = next(iter(loaders({'train': ds}, 0)['train']))[1]
        torch.testing.assert_close(first, second, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
