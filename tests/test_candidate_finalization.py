import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from experiments.active.global_architectures.model import make_model, arm_name
from experiments.active.global_architectures.train import state_hash
from experiments.active.sampling_grid.data import GridDataset, ShiftedGrid, interpolate
from experiments.active.input_resolution.data import windows250
from experiments.active.candidate_finalization.specs import planned_fits, SEEDS, reference_path
from experiments.active.candidate_finalization.analyze import paired_bootstrap, decision, assign_priorities, METRICS


class CandidateChecks(unittest.TestCase):
    def test_frozen_priorities_partition_candidates_without_changing_eligibility(self):
        selected=['base','bigru','ema','gelu','detrend','wander','noise','grid']
        frozen=dict(selected=selected,selected_recurrent_version='bigru',
                    candidates={a:{} for a in selected},decisions={'detrend':{'eligible':True}})
        assign_priorities(frozen)
        self.assertEqual(frozen['selected'],selected)
        self.assertTrue(frozen['decisions']['detrend']['eligible'])
        self.assertEqual(frozen['priorities']['primary'],['bigru','ema','grid'])
        self.assertEqual(frozen['priorities']['reserve'],['noise','detrend','gelu','wander'])
        self.assertEqual(frozen['candidates']['detrend']['priority'],'reserve')
        self.assertNotIn('bigru_dropout',frozen['candidates'])
        self.assertEqual(set(frozen['excluded_from_first_combination']),set(frozen['priorities']['reserve']))

    def test_bootstrap_compares_per_seed_scores_and_keeps_patient_pairing(self):
        y=np.tile(np.array([[0,1,0,1,0],[1,0,1,0,1]],dtype=float),(10,1))
        control=.2+.3*y
        candidate=.1+.8*y
        arrays=np.asarray([[control,candidate] for _ in SEEDS])
        interval,changes=paired_bootstrap(y,arrays,np.repeat(np.arange(10),2),repetitions=8)
        self.assertEqual(len(interval),2*len(METRICS))
        np.testing.assert_allclose(changes.mean_delta,0,rtol=0,atol=0)
        np.testing.assert_allclose(interval[['delta','ci95_low','ci95_high']],0,rtol=0,atol=0)
        with self.assertRaises(ValueError):paired_bootstrap(y,arrays[:2],np.arange(len(y)),8)
        # A score averaged over seeds is different from an ensemble's score.
        varied=np.random.default_rng(43).uniform(size=(3,2,*y.shape))
        _,scores=paired_bootstrap(y,varied,np.repeat(np.arange(10),2),repetitions=8)
        expected=np.mean([roc_auc_score(y,p[1])-roc_auc_score(y,p[0]) for p in varied])
        ensemble_delta=roc_auc_score(y,varied[:,1].mean(0))-roc_auc_score(y,varied[:,0].mean(0))
        self.assertAlmostEqual(scores.set_index('metric').loc['macro_auroc','mean_delta'],expected)
        self.assertGreater(abs(expected-ensemble_delta),.001)

    def test_selection_preserves_small_signals_but_guards_repeated_class_harm(self):
        changes=pd.DataFrame([dict(metric=m,mean_delta=.001,positive_seeds=3,negative_seeds=0) for m in METRICS])
        self.assertTrue(decision(changes)['eligible'])
        changes.loc[changes.metric.eq('STTC_auroc'),['mean_delta','positive_seeds','negative_seeds']]=[-.004,1,2]
        self.assertEqual(decision(changes)['class_harm'],['STTC'])
        self.assertFalse(decision(changes)['eligible'])
        changes.loc[changes.metric.eq('STTC_auroc'),'negative_seeds']=1
        self.assertTrue(decision(changes)['eligible'])
        changes['mean_delta']=.0001
        self.assertFalse(decision(changes,costly=True)['eligible'])
        changes.loc[changes.metric.eq('macro_ap'),'mean_delta']=.0021
        self.assertTrue(decision(changes,costly=True)['eligible'])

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
