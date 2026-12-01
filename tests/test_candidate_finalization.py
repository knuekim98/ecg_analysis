import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from experiments.active.global_architectures.model import make_model, arm_name
from experiments.active.global_architectures.train import state_hash
from experiments.active.sampling_grid.data import GridDataset, ShiftedGrid, interpolate
from experiments.active.input_resolution.data import windows250
from experiments.active.candidate_finalization.specs import planned_fits, SEEDS, reference_path


class CandidateChecks(unittest.TestCase):
    def test_dropout_changes_no_initial_weights_or_eval_function(self):
        torch.set_num_threads(4)
        torch.manual_seed(43); a=make_model('bigru',.2).eval()
        torch.manual_seed(43); b=make_model('bigru',.4).eval()
        self.assertEqual(state_hash(a),state_hash(b))
        x=torch.randn(2,12,1000)
        torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)
        self.assertEqual(b.head[2].p,.4)
        self.assertNotEqual(arm_name('bigru',.001,43),arm_name('bigru',.001,43,.4))
        with self.assertRaises(ValueError):make_model('cnn',.4)
        with self.assertRaises(ValueError):arm_name('bigru',.001,43,.3)

    def test_grid_stress_precedes_interpolation_and_does_not_modify_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'signals.npy'
            raw=np.random.default_rng(1).normal(size=(1,12,1000)).astype(np.float32)
            np.save(path,raw)
            args=(pd.DataFrame(index=[100]),np.zeros((1,5),np.float32),[0],str(path),
                  {'100':dict(qrs500=[1000,2500],source='test')},dict(scale_mv=.25,method='train_rms_v1'))
            ds=GridDataset(*args);ds.arm='interpolated'
            clean=ds[0]['beats'].clone()
            ds.raw_transform=lambda x,ecg_id:x+np.float32(.1)
            changed=ds[0]
            expected=windows250(interpolate(raw[0]+np.float32(.1)),np.array([200,500]),.25)
            np.testing.assert_allclose(changed['beats'],expected,rtol=0,atol=0)
            self.assertFalse(torch.equal(clean,changed['beats']))
            shifted=ShiftedGrid(ds,2)[0]
            expected=windows250(interpolate(raw[0]+np.float32(.1)),np.array([202,502]),.25)
            np.testing.assert_allclose(shifted['beats'],expected,rtol=0,atol=0)
            np.testing.assert_array_equal(np.load(path),raw)
            ds.signals._mmap.close();ds.signals=None

    def test_bounded_fits_keep_rng_matched_augmentation_controls(self):
        fits=planned_fits()
        self.assertEqual(len(fits),21)
        self.assertEqual(len(set(fits)),21)
        for seed in SEEDS[1:]:
            for arm in ('noise','noise_control','wander','wander_control'):
                self.assertIn((arm,seed),fits)
        self.assertTrue(all(seed in SEEDS for _,seed in fits))
        with self.assertRaises(ValueError):reference_path(Path('.'),'detrend',43)


if __name__=='__main__':unittest.main()
