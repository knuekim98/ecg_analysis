import json
import unittest
import numpy as np
from experiments.active.ensemble_selection.combine import METHODS,fit,predict,crossfit


class EnsembleChecks(unittest.TestCase):
    def test_cohort_excludes_test_even_from_fixture_population(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import pandas as pd
        from experiments.active.ensemble_selection.data import Cohort,PEAK_FILE
        frame=pd.DataFrame(dict(strat_fold=[1,10,9],patient_id=[1,2,3]),index=[11,22,33])
        labels=np.arange(15).reshape(3,5)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/PEAK_FILE).write_text('{}')
            with patch('experiments.active.ensemble_selection.data.read_metadata',return_value=(frame,frame,labels)), \
                 patch('experiments.active.ensemble_selection.data.load_peak_cache',return_value={}), \
                 patch('experiments.active.ensemble_selection.data.load_signal_cache',return_value=np.zeros((3,12,1000))):
                cohort=Cohort(root,root)
            self.assertEqual(cohort.frame.index.tolist(),[11,33])
            np.testing.assert_array_equal(cohort.y,labels[[0,2]])
            np.testing.assert_array_equal(cohort.indices,[0,2])

    def test_paired_patient_interval_is_zero_for_identical_predictions(self):
        from experiments.active.ensemble_selection.summarize import paired_interval
        rng=np.random.default_rng(12);y=rng.integers(0,2,(200,5));p=rng.random(y.shape)
        result=paired_interval(y,p,p,np.repeat(np.arange(100),2),repetitions=20)
        np.testing.assert_array_equal(result[['delta','ci95_low','ci95_high']],0.)
        pairs=np.stack([p,p*.9],axis=1)
        result=paired_interval(y,pairs,pairs,np.repeat(np.arange(100),2),repetitions=20)
        np.testing.assert_array_equal(result[['delta','ci95_low','ci95_high']],0.)

    def test_deployment_batch_matches_training_preprocessing(self):
        import tempfile
        from pathlib import Path
        import pandas as pd
        import torch
        from ecg.beat.preprocessing import BeatDataset,collate_records
        from experiments.active.sampling_grid.data import GridDataset
        from experiments.active.normalization_context.model import InputTransform
        from experiments.active.ensemble_selection.inference import input_batch
        rng=np.random.default_rng(8);raw=rng.normal(size=(2,12,1000)).astype(np.float32)
        qrs=[[600,1500,2700,3900],[]];norm=dict(method='train_rms_v1',scale_mv=.27)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'x.npy';np.save(path,raw)
            frame=pd.DataFrame(index=[1,2]);records={str(i+1):dict(qrs500=qrs[i],source='test') for i in range(2)}
            for arm in ('ema','grid','detrend'):
                cls=GridDataset if arm=='grid' else BeatDataset
                ds=cls(frame,np.zeros((2,5),np.float32),[0,1],path,records,norm)
                if arm=='grid':ds.arm='interpolated'
                if arm=='detrend':ds.raw_transform=InputTransform('detrend')
                expected=collate_records([ds[0],ds[1]]);actual=input_batch(raw,qrs,arm,norm)
                for k in ('signal','beats','timing','beat_mask'):torch.testing.assert_close(actual[k],expected[k],rtol=0,atol=0)
                ds.signals._mmap.close();ds.signals=None
            torch.testing.assert_close(input_batch(raw,qrs,'bigru',norm),torch.from_numpy(raw/np.float32(.27)),rtol=0,atol=0)
            np.testing.assert_array_equal(np.load(path),raw)
        with self.assertRaises(ValueError):input_batch(raw,[[1.5],[]],'ema',norm)

    def test_probability_average_does_not_clip_extreme_scores(self):
        p=np.zeros((2,3,5));p[1]=1
        np.testing.assert_array_equal(predict(p,{'method':'probability','models':3}),p.mean(1))

    def test_convex_fit_handles_exact_zero_one_scores(self):
        rng=np.random.default_rng(15);y=rng.integers(0,2,(100,5))
        p=np.stack([y,1-y],axis=1).astype(float)
        for method in ('convex_global','convex_class'):
            state=fit(p,y,method)
            self.assertTrue(np.isfinite(predict(p,state)).all())
            self.assertTrue((np.asarray(state['weights'])[0]>.99).all())

    def test_confirmation_follows_frozen_order_and_class_guard(self):
        import pandas as pd
        from experiments.active.ensemble_selection.confirm import choose_confirmation
        from ecg.beat.cache import CLASSES
        ref=dict(name='ema_reference',macro_auroc=.94,macro_ap=.85,**{c+'_auroc':.94 for c in CLASSES})
        simple=dict(ref,name='simple',macro_auroc=.941,macro_ap=.851,STTC_auroc=.936)
        best=dict(ref,name='best',macro_auroc=.942,macro_ap=.852)
        table=pd.DataFrame([simple,best,ref])
        self.assertEqual(choose_confirmation(table,['simple','best','ema_reference']),'best')
        table.loc[table.name.eq('best'),'macro_ap']=.848
        self.assertEqual(choose_confirmation(table,['simple','best','ema_reference']),'ema_reference')

    def test_fast_fmax_matches_existing_definition_including_ties(self):
        from ecg.baseline.metrics import evaluate
        from experiments.active.ensemble_selection.metrics import sample_fmax
        rng=np.random.default_rng(41);y=rng.integers(0,2,(30,5));y[:,0]=1;y[0,0]=0;y[0,1]=1
        for p in (rng.random(y.shape),np.round(rng.random(y.shape),1),np.full(y.shape,.5)):
            a=sample_fmax(y,p);b=evaluate(y,p)
            self.assertAlmostEqual(a['fmax'],b['fmax'],places=12)
            self.assertAlmostEqual(a['fmax_threshold'],b['fmax_threshold'],places=12)

    def test_smallest_near_best_oof_recipe_is_selected(self):
        import pandas as pd
        from experiments.active.ensemble_selection.analyze_oof import select_recipe
        table=pd.DataFrame([
            dict(name='pair',mean_fold_auroc=.9482,mean_fold_ap=.86,n_families=2,complexity=0,eligible=True),
            dict(name='stack',mean_fold_auroc=.9485,mean_fold_ap=.861,n_families=4,complexity=3,eligible=True),
            dict(name='bad_class',mean_fold_auroc=.95,mean_fold_ap=.87,n_families=4,complexity=0,eligible=False),
            dict(name='stack_sensitivity_1',mean_fold_auroc=.95,mean_fold_ap=.87,n_families=4,complexity=3,eligible=True)])
        self.assertEqual(select_recipe(table),('pair','stack'))

    def test_oof_menu_checks_each_standalone_before_adding_complexity(self):
        from experiments.active.ensemble_selection.analyze_oof import menu
        families=['ema','bigru','grid','detrend'];recipes=menu(families)
        self.assertEqual(len(recipes),25)
        for arm in families:
            self.assertIn(dict(name=arm+'_reference',families=[arm],method='probability'),recipes)

    def test_development_splits_exclude_test_and_shared_patients(self):
        import pandas as pd
        from experiments.active.ensemble_selection.data import split_masks
        frame=pd.DataFrame(dict(strat_fold=[1,2,8,9,10],patient_id=[1,2,3,4,5]))
        a,b=split_masks(frame,[1,2],[8]);self.assertEqual(a.sum(),2);self.assertEqual(b.sum(),1)
        self.assertFalse(a[-1] or b[-1])
        for train,evaluation in (([1,10],[8]),([1],[10]),([1,8],[8]),([],[8])):
            with self.assertRaises(ValueError):split_masks(frame,train,evaluation)
        frame.loc[2,'patient_id']=1
        with self.assertRaises(ValueError):split_masks(frame,[1,2],[8])

    def test_existing_models_accept_new_loader_batch_and_ema_updates(self):
        import torch
        from experiments.active.candidate_finalization.specs import make_model
        from experiments.active.weight_averaging.model import make_average
        torch.set_num_threads(4)
        for arm in ('ema','bigru','grid','detrend'):
            torch.manual_seed(42);model=make_model(arm)
            x=torch.randn(2,12,1000)
            batch=dict(signal=x,beats=torch.randn(2,3,12,200 if arm=='grid' else 80),
                       timing=torch.zeros(2,3,5),beat_mask=torch.ones(2,3,dtype=torch.bool))
            average=make_average(model) if arm=='ema' else None
            logits=model(x if arm=='bigru' else batch)
            self.assertEqual(tuple(logits.shape),(2,5))
            torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.zeros_like(logits)).backward()
            if average is not None:
                average.update_parameters(model);self.assertEqual(int(average.n_averaged),1)

    def test_combiners_serialize_and_obey_probability_bounds(self):
        rng=np.random.default_rng(42);y=rng.integers(0,2,size=(100,5))
        p=rng.uniform(.05,.95,size=(100,3,5));p[:,0]=.2+.6*y
        for method in METHODS:
            state=fit(p,y,method);q=predict(p,state)
            np.testing.assert_allclose(q,predict(p,json.loads(json.dumps(state))),rtol=0,atol=0)
            self.assertTrue(np.isfinite(q).all() and ((q>=0)&(q<=1)).all())
            if method.startswith('convex'):
                w=np.array(state['weights']);np.testing.assert_allclose(w.sum(0),1,atol=1e-8)
                self.assertTrue((w>=-1e-10).all())
        with self.assertRaises(ValueError):fit(p[:,:,:4],y,'probability')
        with self.assertRaises(ValueError):predict(p[:,:2],state)

    def test_crossfit_never_fits_validation_patients(self):
        from unittest.mock import patch
        rng=np.random.default_rng(4);y=rng.integers(0,2,size=(100,5));p=rng.uniform(.1,.9,(100,3,5))
        groups=np.repeat(np.arange(50),2)
        # Fit rows and prediction rows must be disjoint, including siblings from one patient.
        seen=[];original=fit
        def checked_fit(x,labels,*args):
            seen.append({int(np.flatnonzero((p==row).all((1,2)))[0])//2 for row in x})
            return original(x,labels,*args)
        with patch('experiments.active.ensemble_selection.combine.fit',side_effect=checked_fit):
            out,states=crossfit(p,y,groups,'convex_global')
        self.assertEqual(out.shape,y.shape);self.assertEqual(len(states),5)
        self.assertTrue(all(len(s)==40 for s in seen))
        self.assertTrue(all(sum(g not in s for s in seen)==1 for g in range(50)))


if __name__=='__main__':unittest.main()
