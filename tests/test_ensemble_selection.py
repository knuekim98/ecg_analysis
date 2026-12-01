import json
import unittest
import numpy as np
from experiments.active.ensemble_selection.combine import METHODS,fit,predict,crossfit


class EnsembleChecks(unittest.TestCase):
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
